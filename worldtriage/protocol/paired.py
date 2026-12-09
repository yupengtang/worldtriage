#!/usr/bin/env python3
"""Frozen-policy controls with one materialized batch and one shared route.

Every operator receives the exact same tensors, frozen noise/conflict masks,
gallery, and Monte-Carlo seed stream. Outputs retain per-window values and
actual mask indices so paired estimates can be independently recomputed.
Checkpoints and caches are read only.
"""
import argparse
from contextlib import contextmanager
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

REPO = Path(__file__).resolve().parents[2]
from worldtriage.data import corruptions as corr
from worldtriage.data.events import EventWindowDataset, observed_modalities, source_video_ids, split_videos
from worldtriage.eval.restoration import build_bank, build_sequence_bank
from worldtriage.eval.risk import FixedGalleryRisk
from worldtriage.eval.sampling import split_video_ids, video_balanced_indices, video_ids_for_indices
from worldtriage.eval.temporal_repair import shrink_to_last_trusted, shrink_to_neighbors
from worldtriage.eval.typed_repair import BinaryRepairRouter, WindowConflictRouter, contextual_features, route_binary_masks, route_window_conflict, typed_conservative_repair
from worldtriage.eval.typed_repair_eval import delete_selected
from worldtriage.models.core import Config, EventWorldModel
from worldtriage.utils import seed_all
from worldtriage.paths import ANNO, CHECKPOINTS, DATA_ROOT

ROOT = DATA_ROOT
DEFAULT_OPERATORS = ('identity', 'typed', 'noise_neighbor_conflict_delete', 'conflict_only', 'noise_only', 'swapped')


def digest_tensors(mapping):
    digest = hashlib.sha256()
    for key, value in sorted(mapping.items()):
        if torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            digest.update(key.encode())
            digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def pinned_rng(seed):
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        yield


def apply_operator(operator, batch, noise, conflict, policy):
    nb, cb = float(policy['noise_blend']), float(policy['conflict_blend'])
    if operator == 'identity':
        return batch
    if operator == 'typed':
        return typed_conservative_repair(batch, noise, conflict, nb, cb)
    if operator == 'noise_neighbor_conflict_delete':
        return shrink_to_neighbors(delete_selected(batch, conflict), noise, nb)
    if operator == 'conflict_only':
        return shrink_to_last_trusted(batch, conflict, cb)
    if operator == 'noise_only':
        return shrink_to_neighbors(batch, noise, nb)
    if operator == 'swapped':
        return shrink_to_neighbors(shrink_to_last_trusted(batch, noise, nb), conflict, cb)
    if operator == 'delete':
        return delete_selected(batch, noise | conflict)
    raise ValueError(f'Unsupported operator: {operator}')


class CombinedScores(FixedGalleryRisk):
    """Compute the original risk and retrieval in the same stochastic draw."""

    @torch.no_grad()
    def one_draw(self, batch):
        belief, _ = self.model.filter(batch)
        preds = self.model.rollout_predict(belief, batch)
        result = {}
        risk = torch.zeros(batch['mask'].shape[0], device=self.device)
        for name, gallery in (('video', self.gal_v), ('audio', self.gal_a)):
            predicted = F.normalize(preds['cproj_' + name], dim=-1)
            target = F.normalize(self.model.cproj_targ[name](batch['fut_' + name]), dim=-1)
            valid = batch['fut_' + name + '_ok'].float()
            denominator = valid.sum(1).clamp(min=1)
            positive = (predicted * target).sum(-1)
            negative = torch.einsum('bhd,gd->bhg', predicted, gallery)
            logits = torch.cat([positive.unsqueeze(-1), negative], -1) / self.temp
            ce = -torch.log_softmax(logits, -1)[..., 0]
            risk += (ce * valid).sum(1) / denominator
            result[name + '_r1'] = ((positive > negative.max(-1).values).float() * valid).sum(1) / denominator
            cosine = F.cosine_similarity(preds[name], batch['fut_' + name], dim=-1)
            result[name + '_cosine'] = (cosine * valid).sum(1) / denominator
        for name, n in (('verbs', 97), ('sounds', 44)):
            ce = F.binary_cross_entropy_with_logits(preds[name], batch['fut_' + name], reduction='none',
                                                    pos_weight=torch.full((n,), 20.0, device=self.device))
            risk += 0.5 * ce.mean(-1).mean(-1)
        result['risk'] = risk
        try:
            from worldtriage.protocol.change_metrics import prediction_metrics
        except ImportError:
            prediction_metrics = None
        if prediction_metrics is not None:
            result.update(prediction_metrics(preds, batch))
        return result

    @torch.no_grad()
    def scores(self, batch, block=0):
        totals = None
        for draw in range(self.n_mc):
            with pinned_rng(self.crn_seed + 100003 * block + draw):
                values = self.one_draw(batch)
            totals = values if totals is None else {key: totals[key] + values[key] for key in totals}
        return {key: value / self.n_mc for key, value in totals.items()}


class ClusterBootstrap:
    """Exact video-cluster resampling, preserving each sampled video's windows."""

    def __init__(self, video_ids, replicates=10000, seed=0):
        unique, self.inverse = np.unique(video_ids, return_inverse=True)
        self.clusters = len(unique)
        rng = np.random.default_rng(seed)
        sampled = rng.integers(self.clusters, size=(replicates, self.clusters))
        self.weights = np.zeros((replicates, self.clusters), np.int32)
        np.add.at(self.weights, (np.repeat(np.arange(replicates), self.clusters), sampled.ravel()), 1)

    def draws(self, values):
        values = np.asarray(values, np.float64)
        valid = np.isfinite(values)
        sums = np.bincount(self.inverse[valid], weights=values[valid], minlength=self.clusters)
        counts = np.bincount(self.inverse[valid], minlength=self.clusters)
        numer = self.weights @ sums
        denom = self.weights @ counts
        return np.divide(numer, denom, out=np.full(len(numer), np.nan), where=denom > 0)

    def interval(self, values):
        values = np.asarray(values, np.float64)
        draws = self.draws(values)
        if not np.isfinite(values).any():
            return [None, None, None]
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        return [float(np.nanmean(values)), float(lo), float(hi)]


def summarize_rows(rows, operators, replicates, bootstrap_seed):
    bootstrap = ClusterBootstrap([row['video_id'] for row in rows], replicates, bootstrap_seed)
    metrics = [key for key in rows[0]['scores']['identity']
               if not key.endswith(('_eligible', '_top1_hit'))]
    arrays = {op: {key: np.asarray([row['scores'][op][key] for row in rows]) for key in metrics} for op in operators}
    absolute = {op: {key: bootstrap.interval(values) for key, values in data.items()} for op, data in arrays.items()}
    def difference(left, right):
        # Positive means left is better for risk, retrieval and cosine.
        return {key: bootstrap.interval((arrays[right][key] - arrays[left][key]) if key == 'risk' or key.endswith(('_bce', '_brier'))
                                         else (arrays[left][key] - arrays[right][key])) for key in metrics}
    gains = {op: difference(op, 'identity') for op in operators if op != 'identity'}
    paired = {op: difference('typed', op) for op in operators if op not in ('identity', 'typed')}
    auxiliary = {}
    for name in ('verbs', 'sounds'):
        for suffix in ('', 'last_'):
            hit_key, eligible_key = name + '_' + suffix + 'top1_hit', name + '_' + suffix + 'eligible'
            if hit_key not in rows[0]['scores']['identity']:
                continue
            hit = {op: np.asarray([row['scores'][op][hit_key] for row in rows]) for op in operators}
            eligible = np.asarray([row['scores']['identity'][eligible_key] for row in rows])
            if eligible.sum() == 0:
                auxiliary[name + '_' + suffix + 'top1_hit_rate'] = {'eligible_horizons': 0, 'not_reportable': True}
                continue
            denom = bootstrap.draws(eligible)
            samples = {op: np.divide(bootstrap.draws(hit[op]), denom,
                       out=np.full(len(denom), np.nan), where=denom > 0) for op in operators}
            means = {op: float(hit[op].sum() / eligible.sum()) for op in operators}
            def interval(point, draws):
                return [point, *[float(x) for x in np.nanpercentile(draws, [2.5, 97.5])]]
            auxiliary[name + '_' + suffix + 'top1_hit_rate'] = {
                'eligible_horizons': float(eligible.sum()),
                'absolute': {op: interval(means[op], samples[op]) for op in operators},
                'gain_over_identity': {op: interval(means[op] - means['identity'], samples[op] - samples['identity'])
                                       for op in operators if op != 'identity'},
                'typed_minus_control': {op: interval(means['typed'] - means[op], samples['typed'] - samples[op])
                                        for op in operators if op not in ('identity', 'typed')},
                'definition': 'MC-expected top-scored-class hit among horizons with a positive multilabel target; aggregate hit sum / eligible sum'}
    return {'absolute': absolute, 'gain_over_identity': gains, 'typed_minus_control': paired,
            'auxiliary_label_rates': auxiliary,
            'ci_definition': '95% percentile CI; resample videos with replacement and keep all their windows',
            'difference_direction': 'risk/BCE/Brier: control minus typed; retrieval/cosine/label-rate: typed minus control; positive favors WorldTriage',
            'bootstrap_replicates': replicates, 'n_videos': bootstrap.clusters, 'n_windows': len(rows)}


def make_data(args, cache, ids, cfg, corruption=None, seed=41):
    kwargs = dict(window_s=cfg.data.window_s, horizons=tuple(cfg.model.horizons), stride_s=8.0,
                  seed=seed, corruption=corruption)
    if args.protocol == 'legacy':
        return EventWindowDataset(cache, ids, **kwargs)
    from worldtriage.protocol.causal_data import make_dataset
    return make_dataset(cache, ids, protocol=args.protocol, **kwargs)


def init_gallery(score, dataset, causal):
    if not causal:
        score.fit(DataLoader(dataset, batch_size=32))
    else:
        chunks = {'video': [], 'audio': []}
        counts = {'video': 0, 'audio': 0}
        for batch in DataLoader(dataset, batch_size=32):
            for name in chunks:
                chosen = batch['fut_' + name][batch['fut_' + name + '_ok']]
                chunks[name].append(chosen)
                counts[name] += len(chosen)
            if all(count >= score.size for count in counts.values()):
                break
        for name, attr in (('video', 'raw_v'), ('audio', 'raw_a')):
            values = torch.cat(chunks[name])[:score.size]
            if len(values) != score.size:
                raise ValueError(f'Only {len(values)} valid {name} gallery entries, need {score.size}')
            setattr(score, attr, values.to(score.device))
    score.refresh()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0, choices=(0, 1, 2))
    parser.add_argument('--dataset', choices=('epic', 'ave'), default='epic')
    parser.add_argument('--protocol', choices=('legacy', 'causal'), default='legacy')
    parser.add_argument('--partition', choices=('dev', 'test'), default='test')
    parser.add_argument('--families', default='clean,delay,stale,noise,conflict,joint')
    parser.add_argument('--operators', default=','.join(DEFAULT_OPERATORS))
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--batches', '--max-batches', type=int, default=12)
    parser.add_argument('--gallery', type=int, default=512)
    parser.add_argument('--mc', type=int, default=8)
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--bootstrap-seed', type=int, default=0)
    parser.add_argument('--route-seed', type=int, default=2027)
    parser.add_argument('--severity', type=int)
    parser.add_argument('--limit-videos', type=int)
    parser.add_argument('--out', required=True)
    parser.add_argument('--verify-original-score', action='store_true')
    parser.add_argument('--change-metadata', action='store_true')
    return parser.parse_args()


@torch.no_grad()
def main():
    args = arguments()
    destination = Path(args.out)
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required')
    seed_all(2027)
    device = 'cuda'
    seed = args.seed
    if args.dataset == 'epic':
        world_path = CHECKPOINTS / f'epic/world_s{seed}.pt'
        noise_path = CHECKPOINTS / f'epic/noise_router_s{seed}.pt'
        conflict_path = CHECKPOINTS / f'epic/conflict_router_s{seed}.pt'
        policy_path = CHECKPOINTS / f'epic/policy_s{seed}.json'
    else:
        world_path = CHECKPOINTS / f'ave/world_s{seed}.pt'
        noise_path = CHECKPOINTS / f'ave/noise_router_s{seed}.pt'
        conflict_path = CHECKPOINTS / f'ave/conflict_router_s{seed}.pt'
        policy_path = CHECKPOINTS / f'ave/policy_s{seed}.json'
    checkpoint = torch.load(world_path, map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(checkpoint['cfg'])
    model_cfg = OmegaConf.to_container(cfg.model)
    model_cfg.pop('arch', None)
    world = EventWorldModel(Config(**model_cfg)).to(device).eval()
    world.load_state_dict(checkpoint['model'])
    noise_ckpt = torch.load(noise_path, map_location='cpu', weights_only=False)
    conflict_ckpt = torch.load(conflict_path, map_location='cpu', weights_only=False)
    noise_router = BinaryRepairRouter(noise_ckpt['input_dim'], noise_ckpt['hidden_dim']).to(device).eval()
    noise_router.load_state_dict(noise_ckpt['router'])
    conflict_router = WindowConflictRouter(conflict_ckpt['input_dim'], conflict_ckpt['hidden_dim'], conflict_ckpt['layers']).to(device).eval()
    conflict_router.load_state_dict(conflict_ckpt['router'])
    policy = json.loads(policy_path.read_text())
    cache = str(cfg.data.cache)
    if args.dataset == 'epic':
        ids = split_video_ids(split_videos(str(ANNO), 'validation'), args.partition, 0.5, 2027)
    else:
        ids = source_video_ids(cache, 'ave', 'validation' if args.partition == 'dev' else 'test', str(ANNO))
    if args.limit_videos:
        ids = ids[:args.limit_videos]
    clean = make_data(args, cache, ids, cfg)
    score = CombinedScores(world, None, device, gallery_size=args.gallery, n_mc=args.mc)
    init_gallery(score, clean, args.protocol == 'causal')
    bank = build_bank(clean)
    modalities = observed_modalities(clean)
    families = args.families.split(',')
    operators = args.operators.split(',')
    if 'identity' not in operators or 'typed' not in operators:
        raise ValueError('operators must include identity and typed')
    severity = args.severity if args.severity is not None else (3 if args.dataset == 'epic' else 2)
    sequence_bank = None
    if 'conflict_coherent' in families:
        train = source_video_ids(cache, args.dataset, 'train', str(ANNO))
        donors = sorted(set(train))[:64]
        assert not set(donors) & set(ids)
        sequence_bank = build_sequence_bank(make_data(args, cache, donors, cfg, seed=97))
    output = {'protocol': args.protocol, 'dataset': args.dataset, 'partition': args.partition,
              'seed': seed, 'severity': severity, 'settings': vars(args), 'frozen_policy': policy,
              'command': shlex.join([sys.executable, *sys.argv]),
              'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
              'gpu_name': torch.cuda.get_device_name(),
              'checkpoint_paths': [str(p) for p in (world_path, noise_path, conflict_path)],
              'checkpoint_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (world_path, noise_path, conflict_path)},
              'gallery_sha256': digest_tensors({'video': score.raw_v, 'audio': score.raw_a}),
              'route_protocol': 'One corruption materialization and one pinned route per batch, shared by every operator',
              'crn_protocol': 'Each operator starts each MC draw at the same seed; RNG restored after every draw',
              'families': {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    for family in families:
        pipe = None if family == 'clean' else corr.CorruptionPipeline([family], p_apply=1.0,
                   severity=(severity, severity), mods=modalities, conflict_bank=bank, conflict_sequences=sequence_bank)
        dataset = make_data(args, cache, ids, cfg, corruption=pipe)
        indices = video_balanced_indices(dataset, args.batch_size * args.batches, seed=83)
        video_ids = video_ids_for_indices(dataset, indices)
        rows, batch_records = [], []
        selected_count = noise_count = conflict_count = valid_count = 0
        # A family-local route seed makes all masks independent of the order
        # in which families or control operators happen to be requested.
        family_offset = int.from_bytes(hashlib.sha256(family.encode()).digest()[:4], 'little') % 1000000
        for bi, cpu_batch in enumerate(DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=0)):
            if args.protocol == 'causal':
                from worldtriage.protocol.causal_data import assert_causal_sample
                assert_causal_sample(cpu_batch)
            batch_sha = digest_tensors(cpu_batch)
            batch = {key: value.to(device) for key, value in cpu_batch.items()}
            with pinned_rng(args.route_seed + family_offset + 1009 * bi):
                features = contextual_features(world, batch)
                outputs = conflict_router(features, batch['mod'], batch['mask'])
                noise, _ = route_binary_masks(noise_router(features), batch['mask'], float(policy['noise_threshold']), 2.0)
                conflict = route_window_conflict(outputs, batch, float(policy['conflict_threshold']))
                noise &= ~conflict
            original_noise, original_conflict = noise.clone(), conflict.clone()
            route_sha = digest_tensors({'noise': noise, 'conflict': conflict})
            results, actual_changes = {}, {}
            for operator in operators:
                changed = apply_operator(operator, batch, noise, conflict, policy)
                results[operator] = score.scores(changed)
                altered = batch['mask'] & ~changed['mask']
                for name in ('video', 'audio', 'text'):
                    altered |= (batch['emb_' + name] != changed['emb_' + name]).any(-1) & batch['mask']
                actual_changes[operator] = altered.detach().cpu()
                assert torch.equal(noise, original_noise) and torch.equal(conflict, original_conflict)
            if args.verify_original_score and bi == 0:
                legacy_risk = score(batch, crn_block=0)
                legacy_metrics = score.metrics(batch, crn_block=0)
                torch.testing.assert_close(results['identity']['risk'], legacy_risk, rtol=1e-5, atol=1e-5)
                for key, value in legacy_metrics.items():
                    torch.testing.assert_close(results['identity'][key], value, rtol=1e-5, atol=1e-5)
            assert digest_tensors(batch) == batch_sha, 'An operator mutated the shared input'
            metadata = None
            start = bi * args.batch_size
            subset_indices = indices[start:start + batch['mask'].shape[0]]
            if family == 'clean' and args.change_metadata:
                from worldtriage.protocol.change_metrics import clean_batch_metadata
                metadata = clean_batch_metadata(dataset, subset_indices, batch, features, noise, conflict)
            for row_index in range(batch['mask'].shape[0]):
                index = subset_indices[row_index]
                row = {'dataset_index': index, 'video_id': video_ids[start + row_index],
                       'window_start': float(dataset.index[index][1]),
                       'window_end': float(dataset.index[index][1] + dataset.window_s),
                       'valid_event_indices': torch.where(batch['mask'][row_index])[0].tolist(),
                       'noise_mask_indices': torch.where(noise[row_index])[0].tolist(),
                       'conflict_mask_indices': torch.where(conflict[row_index])[0].tolist(),
                       'corrupted_event_indices': torch.where(batch['corrupted'][row_index] & batch['mask'][row_index])[0].tolist(),
                       'actual_changed_indices': {op: torch.where(actual_changes[op][row_index])[0].tolist() for op in operators},
                       'valid_future_video': batch['fut_video_ok'][row_index].tolist(),
                       'valid_future_audio': batch['fut_audio_ok'][row_index].tolist(),
                       'scores': {op: {key: float(value[row_index]) for key, value in results[op].items()} for op in operators}}
                if metadata is not None:
                    row['change_metadata'] = metadata[row_index]
                rows.append(row)
            valid_count += int(batch['mask'].sum())
            noise_count += int(noise.sum())
            conflict_count += int(conflict.sum())
            selected_count += int((noise | conflict).sum())
            batch_records.append({'batch': bi, 'examples_sha256': batch_sha, 'route_sha256': route_sha,
                                  'route_seed': args.route_seed + family_offset + 1009 * bi,
                                  'operator_route_sha256': {op: route_sha for op in operators}})
            print(f'{family} batch={bi + 1} windows={len(rows)} shared_route={route_sha[:12]}', flush=True)
        summary = summarize_rows(rows, operators, args.replicates, args.bootstrap_seed)
        summary['routing'] = {'selected_fraction': selected_count / max(1, valid_count),
                              'noise_fraction': noise_count / max(1, valid_count),
                              'conflict_fraction': conflict_count / max(1, valid_count),
                              'valid_event_count': valid_count, 'selected_event_count': selected_count,
                              'identical_masks_for_all_operators': True}
        output['families'][family] = {'summary': summary, 'batches': batch_records, 'rows': rows}
        destination.write_text(json.dumps(output, indent=1))
        print(f'{family}: typed-risk={summary["gain_over_identity"]["typed"]["risk"]}; '
              f'typed-hybrid={summary["typed_minus_control"].get("noise_neighbor_conflict_delete", {}).get("risk")}', flush=True)
    print(f'WROTE {destination}', flush=True)


if __name__ == '__main__':
    main()
