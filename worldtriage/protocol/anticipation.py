#!/usr/bin/env python3
"""Frozen audiovisual world-model probe for one-second-gap next-verb anticipation."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
from worldtriage.protocol.causal_data import CausalEventWindowDataset, assert_causal_sample
from worldtriage.protocol.paired import (ANNO, ClusterBootstrap, apply_operator,
                                 digest_tensors, pinned_rng)
from worldtriage.protocol.padding_safe_world import PaddingSafeWorld
from worldtriage.data.corruptions import CorruptionPipeline
from worldtriage.data.events import split_videos
from worldtriage.eval.restoration import build_bank
from worldtriage.eval.sampling import split_video_ids, video_balanced_indices
from worldtriage.eval.typed_repair import (BinaryRepairRouter, WindowConflictRouter,
    contextual_features, route_binary_masks, route_window_conflict)
from worldtriage.models.core import Config
from worldtriage.paths import CHECKPOINTS

OPERATORS = ('identity', 'typed', 'conflict_only', 'noise_neighbor_conflict_delete')
INPUT_KEYS = ('t', 'mod', 'mask', 'corrupted', 'emb_video', 'emb_audio',
              'emb_text', 'act_t', 'act_verb', 'act_noun', 'act_mask', 'window_end')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp(value):
    h, m, s = value.split(':')
    return 3600 * int(h) + 60 * int(m) + float(s)


def eligible_targets(rows, window=16.0, gap=1.0):
    """A unique onset with no intervening onset after the decision cutoff."""
    ordered = sorted(rows, key=lambda r: (r['onset'], r['sample_id']))
    starts = np.asarray([row['onset'] for row in ordered], dtype=np.float64)
    eligible = []
    for i, row in enumerate(ordered):
        onset = row['onset']
        if np.count_nonzero(np.isclose(starts, onset, rtol=0, atol=1e-7)) != 1:
            continue
        cutoff = onset - gap
        if cutoff < window or (i and starts[i - 1] > cutoff):
            continue
        eligible.append(dict(row, cutoff=float(cutoff), start=float(cutoff - window)))
    return eligible


def read_targets(split):
    grouped = {}
    with (ANNO / f'EPIC_100_{split}.csv').open() as handle:
        for row in csv.DictReader(handle):
            grouped.setdefault(row['video_id'], []).append({
                'sample_id': row['narration_id'], 'onset': timestamp(row['start_timestamp']),
                'label': int(row['verb_class'])})
    return grouped


class AnticipationDataset(CausalEventWindowDataset):
    def __init__(self, cache, video_ids, annotations, window=16.0):
        super().__init__(cache, video_ids, window_s=window, horizons=(1, 2, 4, 8),
                         seed=41, corruption=None)
        self.index, self.records = [], []
        for vi, video in enumerate(self.videos):
            for record in eligible_targets(annotations.get(video.video_id, []), window):
                if record['onset'] <= video.t_max:
                    self.index.append((vi, record['start']))
                    self.records.append(dict(record, video_id=video.video_id))

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        record = self.records[index]
        sample['anticipation_label'] = torch.tensor(record['label'], dtype=torch.long)
        sample['sample_id'] = record['sample_id']
        sample['video_id'] = record['video_id']
        return sample


def model_inputs(batch):
    """Whitelist observations; strip annotation conditioning and all targets."""
    out = {key: batch[key] for key in INPUT_KEYS}
    out['mask'] = out['mask'] & (out['mod'] >= 0) & (out['mod'] <= 1)
    out['emb_text'] = torch.zeros_like(out['emb_text'])
    out['act_mask'] = torch.zeros_like(out['act_mask'])
    out['act_t'] = torch.zeros_like(out['act_t'])
    out['act_verb'] = torch.full_like(out['act_verb'], -1)
    out['act_noun'] = torch.full_like(out['act_noun'], -1)
    return out


@torch.no_grad()
def imagined_features(world, batch, draws=4, seed=7101):
    total = None
    for draw in range(draws):
        with pinned_rng(seed + draw):
            belief, _ = world.filter(batch)
            b, k = belief.h.shape[:2]
            h, mu, std = (x.flatten(0, 1) for x in (belief.h, belief.mu, belief.std))
            z = mu + std * torch.randn_like(std) if world.cfg.stochastic else mu
            h = world.dyn(h, z, torch.ones(b * k, device=h.device))
            mu, _ = world._prior(h)
            state = torch.cat((h, mu), -1).view(b, k, -1)
            value = (belief.logw.softmax(-1).unsqueeze(-1) * state).sum(1)
        total = value if total is None else total + value
    return total / draws


def standardization(features):
    return features.mean(0), features.std(0, unbiased=False).clamp(min=1e-4)


def fit_probe(train_x, train_y, dev_x, dev_y, steps=150,
              regularization=(0.0001, 0.01, 1.0)):
    mean, std = standardization(train_x)
    train_x, dev_x = (x.sub(mean).div(std) for x in (train_x, dev_x))
    candidates, states = [], []
    for penalty in regularization:
        head = torch.nn.Linear(train_x.shape[1], 97, device=train_x.device)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        optimizer = torch.optim.Adam(head.parameters(), lr=0.03)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(train_x), train_y)
            loss = loss + 0.5 * penalty * head.weight.square().sum()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = head(dev_x)
            score = float(F.cross_entropy(logits, dev_y))
            accuracy = float((logits.argmax(-1) == dev_y).float().mean())
        candidates.append({'l2': penalty, 'clean_dev_nll': score,
                           'clean_dev_top1': accuracy})
        states.append({key: value.detach().clone() for key, value in head.state_dict().items()})
    chosen = min(range(len(candidates)), key=lambda i: candidates[i]['clean_dev_nll'])
    head.load_state_dict(states[chosen])
    head.eval()
    return head, mean, std, {'candidates': candidates, 'chosen_index': chosen,
                            'criterion': 'minimum clean-development NLL only'}


def decision_scores(logits, labels):
    top5 = logits.topk(5, -1).indices
    return {'top1': (top5[:, 0] == labels).float(),
            'top5': (top5 == labels[:, None]).any(-1).float(),
            'nll': F.cross_entropy(logits, labels, reduction='none')}


def summarize_decisions(rows, replicates=10000):
    bootstrap = ClusterBootstrap([r['video_id'] for r in rows], replicates, 2027)
    labels = np.asarray([r['label'] for r in rows])
    values = {op: {key: np.asarray([r['scores'][op][key] for r in rows])
                    for key in ('top1', 'top5', 'nll')} for op in OPERATORS}
    absolute = {op: {key: bootstrap.interval(array) for key, array in val.items()}
                for op, val in values.items()}
    for op in OPERATORS:
        absolute[op]['macro_top1_recall'] = float(np.mean([
            values[op]['top1'][labels == c].mean() for c in np.unique(labels)]))
    def compare(left, right):
        return {key: bootstrap.interval((values[right][key] - values[left][key])
                if key == 'nll' else values[left][key] - values[right][key])
                for key in ('top1', 'top5', 'nll')}
    return {'n_examples': len(rows), 'n_videos': bootstrap.clusters,
            'absolute': absolute,
            'gain_over_identity': {op: compare(op, 'identity') for op in OPERATORS[1:]},
            'typed_minus_control': {op: compare('typed', op) for op in OPERATORS[2:]},
            'replicates': replicates,
            'ci': '95% paired video-cluster percentile bootstrap; accuracy is a fraction'}


def selection(dataset, maximum):
    indices = video_balanced_indices(dataset, maximum, seed=83)
    if not indices:
        raise ValueError('No eligible anticipation examples')
    return indices


def selection_metadata(dataset, indices):
    records = [dataset.records[i] for i in indices]
    serialized = json.dumps(records, sort_keys=True).encode()
    return {'n_examples': len(records), 'n_videos': len({r['video_id'] for r in records}),
            'records_sha256': hashlib.sha256(serialized).hexdigest(), 'records': records}


@torch.no_grad()
def clean_features(world, dataset, indices, batch_size, draws, name):
    features, labels = [], []
    for bi, batch in enumerate(DataLoader(Subset(dataset, indices), batch_size=batch_size)):
        assert_causal_sample(batch)
        observed = {k: v.cuda() for k, v in model_inputs(batch).items()}
        value = imagined_features(world, observed, draws=draws, seed=7101 + bi * 1009)
        features.append(value.cpu())
        labels.append(batch['anticipation_label'])
        if bi % 25 == 0:
            print(f'{name}: batch {bi}, accumulated {sum(len(x) for x in labels)}', flush=True)
    return torch.cat(features).cuda(), torch.cat(labels).cuda()


def load_models(seed):
    paths = {'world': CHECKPOINTS / f'epic/world_s{seed}.pt',
             'noise': CHECKPOINTS / f'epic/noise_router_s{seed}.pt',
             'conflict': CHECKPOINTS / f'epic/conflict_router_s{seed}.pt',
             'policy': CHECKPOINTS / f'epic/policy_s{seed}.json'}
    checkpoint = torch.load(paths['world'], map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(checkpoint['cfg'])
    config = OmegaConf.to_container(cfg.model)
    config.pop('arch', None)
    world = PaddingSafeWorld(Config(**config)).cuda().eval()
    world.load_state_dict(checkpoint['model'])
    noise_ckpt = torch.load(paths['noise'], map_location='cpu', weights_only=False)
    conflict_ckpt = torch.load(paths['conflict'], map_location='cpu', weights_only=False)
    noise = BinaryRepairRouter(noise_ckpt['input_dim'], noise_ckpt['hidden_dim']).cuda().eval()
    noise.load_state_dict(noise_ckpt['router'])
    conflict = WindowConflictRouter(conflict_ckpt['input_dim'], conflict_ckpt['hidden_dim'],
                                    conflict_ckpt['layers']).cuda().eval()
    conflict.load_state_dict(conflict_ckpt['router'])
    for module in (world, noise, conflict):
        module.requires_grad_(False)
    return world, noise, conflict, json.loads(paths['policy'].read_text()), cfg, paths


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--train-examples', type=int, default=8192)
    parser.add_argument('--dev-examples', type=int, default=2048)
    parser.add_argument('--test-examples', type=int, default=2048)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--draws', type=int, default=4)
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--limit-videos', type=int)
    parser.add_argument('--smoke', action='store_true')
    return parser.parse_args()


def main():
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required')
    args.out_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(2027)
    np.random.seed(2027)
    world, noise_router, conflict_router, policy, cfg, paths = load_models(args.seed)
    train_ids = split_videos(str(ANNO), 'train')
    val_ids = split_videos(str(ANNO), 'validation')
    dev_ids = split_video_ids(val_ids, 'dev', 0.5, 2027)
    test_ids = split_video_ids(val_ids, 'test', 0.5, 2027)
    assert not set(train_ids) & set(val_ids)
    assert not set(dev_ids) & set(test_ids)
    if args.limit_videos:
        train_ids, dev_ids, test_ids = [x[:args.limit_videos] for x in
                                      (train_ids, dev_ids, test_ids)]
    annotations = {'train': read_targets('train'), 'validation': read_targets('validation')}
    datasets = {name: AnticipationDataset(str(cfg.data.cache), ids,
                  annotations['train' if name == 'train' else 'validation'])
                for name, ids in (('train', train_ids), ('dev', dev_ids), ('test', test_ids))}
    selected = {name: selection(datasets[name], getattr(args, name + '_examples'))
                for name in datasets}
    metadata = {name: selection_metadata(datasets[name], selected[name]) for name in datasets}
    output = {'experiment_kind': 'one_second_gap_audiovisual_next_verb_linear_probe',
              'completed': False, 'seed': args.seed, 'smoke': args.smoke,
              'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'command': shlex.join([sys.executable, *sys.argv]),
              'gpu': torch.cuda.get_device_name(), 'source_sha256': sha256(__file__),
              'protocol_sha256': sha256(HERE / 'anticipation_protocol.txt'),
              'inference_sha256': sha256(HERE / 'padding_safe_world.py'),
              'checkpoint_sha256': {str(p): sha256(p) for p in paths.values()},
              'annotation_sha256': {split: sha256(ANNO / f'EPIC_100_{split}.csv')
                                     for split in ('train', 'validation')},
              'selection': metadata, 'policy': policy,
              'scope': 'AV-only next-verb probe; paper video split; no narration/action conditioning; frozen source routers; not official leaderboard/control',
              'families': {}}
    write_json(args.out_dir / 'results.json', output)
    train_x, train_y = clean_features(world, datasets['train'], selected['train'],
                                     args.batch_size, args.draws, 'train')
    dev_x, dev_y = clean_features(world, datasets['dev'], selected['dev'],
                                 args.batch_size, args.draws, 'dev')
    torch.save({'train_x': train_x.cpu(), 'train_y': train_y.cpu(),
                'dev_x': dev_x.cpu(), 'dev_y': dev_y.cpu()}, args.out_dir / 'clean_features.pt')
    head, mean, std, fitting = fit_probe(train_x, train_y, dev_x, dev_y, steps=args.steps)
    output['probe_fitting'] = fitting
    output['train_majority_class'] = int(train_y.bincount(minlength=97).argmax())
    prior = (train_y.bincount(minlength=97).float() + 1) / (len(train_y) + 97)
    output['clean_dev_prior_baseline'] = {
        'nll': float(-prior[dev_y].log().mean()),
        'top1': float((dev_y == prior.argmax()).float().mean()),
        'definition': 'training class frequencies with add-one smoothing'}
    torch.save({'head': head.state_dict(), 'mean': mean, 'std': std, 'fitting': fitting},
               args.out_dir / 'probe.pt')
    del train_x, train_y, dev_x, dev_y
    # Training-video donors are source-disjoint from all test examples.
    bank_dataset = copy.copy(datasets['train'])
    bank_dataset.videos = datasets['train'].videos[:64]
    bank = [(mod, emb) for mod, emb in build_bank(bank_dataset, seed=97) if mod in ('video', 'audio')]
    bank_hash = hashlib.sha256()
    for mod, emb in bank:
        bank_hash.update(mod.encode())
        bank_hash.update(emb.tobytes())
    output['donor_bank'] = {'source': 'training videos only', 'n_payloads': len(bank),
         'video_ids': [v.video_id for v in bank_dataset.videos], 'sha256': bank_hash.hexdigest()}
    head.requires_grad_(False)
    for family in ('clean', 'noise', 'conflict', 'joint'):
        dataset = copy.copy(datasets['test'])
        dataset.rng = np.random.default_rng(41)
        dataset.corruption = None if family == 'clean' else CorruptionPipeline(
            [family], p_apply=1.0, severity=(3, 3), mods=('video', 'audio'), conflict_bank=bank)
        rows, batches, saved_logits = [], [], {op: [] for op in OPERATORS}
        for bi, batch in enumerate(DataLoader(Subset(dataset, selected['test']), batch_size=args.batch_size)):
            assert_causal_sample(batch)
            observed = {key: value.cuda() for key, value in model_inputs(batch).items()}
            original_hash = digest_tensors(observed)
            offset = int.from_bytes(hashlib.sha256(family.encode()).digest()[:4], 'little') % 1000000
            with torch.no_grad(), pinned_rng(2027 + offset + bi * 1009):
                features = contextual_features(world, observed)
                noise, _ = route_binary_masks(noise_router(features), observed['mask'],
                                              float(policy['noise_threshold']), 2.0)
                conflict = route_window_conflict(conflict_router(features, observed['mod'], observed['mask']),
                                                 observed, float(policy['conflict_threshold']))
                noise &= ~conflict
            route_hash = digest_tensors({'noise': noise, 'conflict': conflict})
            scores, top5, actual = {}, {}, {}
            for op in OPERATORS:
                repaired = apply_operator(op, observed, noise, conflict, policy)
                with torch.no_grad():
                    state = imagined_features(world, repaired, args.draws, seed=7101 + bi * 1009)
                    logits = head((state - mean) / std)
                    labels = batch['anticipation_label'].cuda()
                    scores[op] = {k: v.cpu().tolist() for k, v in decision_scores(logits, labels).items()}
                    top5[op] = logits.topk(5, -1).indices.cpu().tolist()
                    saved_logits[op].append(logits.cpu())
                altered = observed['mask'] & ~repaired['mask']
                for name in ('video', 'audio'):
                    altered |= ((observed['emb_' + name] != repaired['emb_' + name]).any(-1)
                                & observed['mask'])
                actual[op] = altered.cpu()
                assert digest_tensors({'noise': noise, 'conflict': conflict}) == route_hash
            assert digest_tensors(observed) == original_hash
            for r in range(len(batch['anticipation_label'])):
                rows.append({'sample_id': batch['sample_id'][r], 'video_id': batch['video_id'][r],
                    'label': int(batch['anticipation_label'][r]),
                    'cutoff': float(batch['causal_cutoff'][r]),
                    'noise_indices': torch.where(noise[r])[0].cpu().tolist(),
                    'conflict_indices': torch.where(conflict[r])[0].cpu().tolist(),
                    'changed_indices': {op: torch.where(actual[op][r])[0].tolist() for op in OPERATORS},
                    'top5_classes': {op: top5[op][r] for op in OPERATORS},
                    'scores': {op: {k: v[r] for k, v in scores[op].items()} for op in OPERATORS}})
            batches.append({'batch': bi, 'input_sha256': original_hash, 'route_sha256': route_hash})
            if bi % 10 == 0:
                print(f'{family}: batch {bi}, {len(rows)} examples', flush=True)
        logits_path = args.out_dir / f'{family}_logits.pt'
        torch.save({op: torch.cat(values) for op, values in saved_logits.items()}, logits_path)
        output['families'][family] = {'rows': rows, 'batches': batches,
            'summary': summarize_decisions(rows, args.replicates),
            'logits_file': str(logits_path), 'logits_sha256': sha256(logits_path)}
        write_json(args.out_dir / 'results.json', output)
        print(f'{family} complete: {output["families"][family]["summary"]["gain_over_identity"]["typed"]}', flush=True)
    output['completed'] = True
    output['probe_sha256'] = sha256(args.out_dir / 'probe.pt')
    output['clean_features_sha256'] = sha256(args.out_dir / 'clean_features.pt')
    write_json(args.out_dir / 'results.json', output)
    print('ANTICIPATION COMPLETE', args.out_dir, flush=True)


if __name__ == '__main__':
    main()
