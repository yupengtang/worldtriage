#!/usr/bin/env python3
"""Strict-protocol evaluator for the remaining camera-ready controls.

Extends the paired evaluator (one materialized corrupted batch and one
pinned route per batch, shared by every operator) with:
  * checkpoint/router/policy overrides (posterior-mean and clean-only models),
  * the remaining fixed-route operators (deletion, soft gate, neighbor-all,
    last-trusted-all),
  * router variants (pointwise, mean-score suffix, sequence, payload-only
    window router, payload-cosine change point),
  * test-only diagnostic bounds (clean restoration and label deletion).
Inference always uses the padding-safe filter, the strict causal feature
protocol, and source-video-disjoint development negatives (512 EPIC / 256 AVE).
Weights, routers and frozen policies are never changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from worldtriage.protocol.causal_data import assert_causal_sample, make_dataset
from worldtriage.protocol.gallery import DevelopmentGallery, GALLERY_PROTOCOL
from worldtriage.protocol.paired import (ANNO, ROOT, CombinedScores, apply_operator,
                                  digest_tensors, pinned_rng, summarize_rows)
from worldtriage.protocol.padding_safe_world import PaddingSafeWorld
from worldtriage.data import corruptions as corr
from worldtriage.data.events import observed_modalities, source_video_ids, split_videos
from worldtriage.eval.restoration import build_bank, build_sequence_bank, restore_batch
from worldtriage.eval.sampling import split_video_ids, video_balanced_indices, video_ids_for_indices
from worldtriage.eval.temporal_repair import shrink_to_last_trusted, shrink_to_neighbors
from worldtriage.eval.typed_repair import (BinaryRepairRouter, SequenceRepairRouter,
                                      WindowConflictRouter, contextual_features,
                                      features_for_router, route_binary_masks,
                                      route_conflict_suffix, route_cosine_changepoint,
                                      route_window_conflict)
from worldtriage.eval.typed_repair_eval import attenuate_selected, delete_selected
from worldtriage.models.core import Config
from worldtriage.utils import seed_all
from worldtriage.paths import CHECKPOINTS

ROUTINGS = ('worldtriage', 'pointwise', 'structured', 'sequence', 'payload', 'changepoint')
EXTRA_OPERATORS = ('soft_gate', 'neighbors_all', 'last_all', 'conflict_delete_only',
                   'clean_restore', 'label_delete')


def load_router(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    kind = checkpoint.get('router_type')
    if kind == 'window_conflict':
        router = WindowConflictRouter(checkpoint['input_dim'], checkpoint['hidden_dim'], checkpoint['layers'])
    elif kind == 'sequence':
        router = SequenceRepairRouter(checkpoint['input_dim'], checkpoint['hidden_dim'], checkpoint['layers'])
    elif kind == 'binary':
        router = BinaryRepairRouter(checkpoint['input_dim'], checkpoint['hidden_dim'])
    else:
        raise ValueError(f'Unsupported router type {kind!r} in {path}')
    router.load_state_dict(checkpoint['router'])
    return router.to(device).eval(), checkpoint


def extended_operator(operator, batch, noise, conflict, policy, probabilities):
    nb, cb = float(policy['noise_blend']), float(policy['conflict_blend'])
    if operator == 'soft_gate':
        return attenuate_selected(batch, noise, conflict, *probabilities)
    if operator == 'neighbors_all':
        return shrink_to_neighbors(batch, noise | conflict, nb)
    if operator == 'last_all':
        return shrink_to_last_trusted(batch, noise | conflict, cb)
    if operator == 'conflict_delete_only':
        return delete_selected(batch, conflict)
    if operator == 'clean_restore':
        return restore_batch(batch)
    if operator == 'label_delete':
        return delete_selected(batch, batch['corrupted'] & batch['mask'])
    return apply_operator(operator, batch, noise, conflict, policy)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0, choices=(0, 1, 2))
    parser.add_argument('--dataset', choices=('epic', 'ave'), default='epic')
    parser.add_argument('--families', default='clean,delay,stale,noise,conflict,joint')
    parser.add_argument('--operators', default='identity,typed')
    parser.add_argument('--routing', choices=ROUTINGS, default='worldtriage')
    parser.add_argument('--world')
    parser.add_argument('--noise-router')
    parser.add_argument('--conflict-router')
    parser.add_argument('--policy')
    parser.add_argument('--severity', type=int)
    parser.add_argument('--oracle', action='store_true',
                        help='Keep clean payloads for the test-only restoration bound')
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--batches', type=int, default=12)
    parser.add_argument('--mc', type=int, default=8)
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--bootstrap-seed', type=int, default=0)
    parser.add_argument('--route-seed', type=int, default=2027)
    parser.add_argument('--label', required=True)
    parser.add_argument('--out', required=True)
    return parser.parse_args()


def default_paths(args):
    seed = args.seed
    if args.dataset == 'epic':
        paths = dict(world=CHECKPOINTS / f'epic/world_s{seed}.pt',
                     noise=CHECKPOINTS / f'epic/noise_router_s{seed}.pt',
                     conflict=CHECKPOINTS / f'epic/conflict_router_s{seed}.pt',
                     policy=CHECKPOINTS / f'epic/policy_s{seed}.json')
    else:
        paths = dict(world=CHECKPOINTS / f'ave/world_s{seed}.pt',
                     noise=CHECKPOINTS / f'ave/noise_router_s{seed}.pt',
                     conflict=CHECKPOINTS / f'ave/conflict_router_s{seed}.pt',
                     policy=CHECKPOINTS / f'ave/policy_s{seed}.json')
    for key, override in (('world', args.world), ('noise', args.noise_router),
                          ('conflict', args.conflict_router), ('policy', args.policy)):
        if override:
            paths[key] = Path(override)
    return paths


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
    paths = default_paths(args)
    checkpoint = torch.load(paths['world'], map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(checkpoint['cfg'])
    model_cfg = OmegaConf.to_container(cfg.model)
    model_cfg.pop('arch', None)
    world = PaddingSafeWorld(Config(**model_cfg)).to(device).eval()
    world.load_state_dict(checkpoint['model'])
    noise_router, _ = load_router(paths['noise'], device)
    conflict_router, conflict_ckpt = load_router(paths['conflict'], device)
    policy = json.loads(Path(paths['policy']).read_text())
    if policy.get('identity'):
        print('Frozen policy is the identity candidate: every route is empty', flush=True)
    operators = args.operators.split(',')
    if 'identity' not in operators or 'typed' not in operators:
        raise ValueError('operators must include identity and typed')
    cache = str(ROOT / 'cache' / args.dataset)
    if str(cfg.data.cache).rstrip('/') != cache:
        print(f'Note: checkpoint cache {cfg.data.cache} -> {cache}', flush=True)
    if args.dataset == 'epic':
        ids = split_video_ids(split_videos(str(ANNO), 'validation'), 'test', 0.5, 2027)
    else:
        ids = source_video_ids(cache, 'ave', 'test', str(ANNO))
    kwargs = dict(window_s=cfg.data.window_s, horizons=tuple(cfg.model.horizons), stride_s=8.0,
                  protocol='causal')
    clean = make_dataset(cache, ids, seed=41, **kwargs)
    capacity = 512 if args.dataset == 'epic' else 256
    score = CombinedScores(world, None, device, gallery_size=capacity, n_mc=args.mc)
    gallery = DevelopmentGallery(args.dataset, capacity)
    gallery(score, clean, True)
    bank = build_bank(clean)
    modalities = observed_modalities(clean)
    severity = args.severity if args.severity is not None else (3 if args.dataset == 'epic' else 2)
    families = args.families.split(',')
    sequence_bank = None
    if 'conflict_coherent' in families:
        train = source_video_ids(cache, args.dataset, 'train', str(ANNO))
        donors = sorted(set(train))[:64]
        assert not set(donors) & set(ids)
        sequence_bank = build_sequence_bank(make_dataset(cache, donors, seed=97, **kwargs))
    checked = [paths['world'], paths['noise'], paths['conflict']]
    output = {'label': args.label, 'protocol': 'causal', 'dataset': args.dataset, 'partition': 'test',
              'seed': args.seed, 'severity': severity, 'routing': args.routing, 'settings': vars(args),
              'frozen_policy': policy, 'policy_path': str(paths['policy']),
              'command': shlex.join([sys.executable, *sys.argv]),
              'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'torch_version': torch.__version__, 'gpu_name': torch.cuda.get_device_name(),
              'checkpoint_paths': [str(p) for p in checked],
              'checkpoint_sha256': {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in checked},
              'gallery_sha256': digest_tensors({'video': score.raw_v, 'audio': score.raw_a}),
              'gallery_protocol': GALLERY_PROTOCOL, 'gallery_audit': gallery.audit,
              'inference_protocol': 'padding_safe_event_filter',
              'route_protocol': 'One corruption materialization and one pinned route per batch, shared by every operator',
              'families': {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    nt, ct = float(policy['noise_threshold']), float(policy['conflict_threshold'])
    for family in families:
        pipe = None if family == 'clean' else corr.CorruptionPipeline(
            [family], p_apply=1.0, severity=(severity, severity), mods=modalities,
            conflict_bank=bank, conflict_sequences=sequence_bank, preserve_clean=args.oracle)
        dataset = make_dataset(cache, ids, seed=41, corruption=pipe, return_clean=args.oracle, **kwargs)
        indices = video_balanced_indices(dataset, args.batch_size * args.batches, seed=83)
        video_ids = video_ids_for_indices(dataset, indices)
        rows, batch_records = [], []
        counts = dict(valid=0, noise=0, conflict=0, corrupted=0, true_noise=0, true_conflict=0)
        family_offset = int.from_bytes(hashlib.sha256(family.encode()).digest()[:4], 'little') % 1000000
        for bi, cpu_batch in enumerate(DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=0)):
            assert_causal_sample(cpu_batch)
            batch_sha = digest_tensors(cpu_batch)
            batch = {key: value.to(device) for key, value in cpu_batch.items()}
            with pinned_rng(args.route_seed + family_offset + 1009 * bi):
                features = contextual_features(world, batch)
                noise_logits = noise_router(features)
                noise_probability = noise_logits[..., 0].sigmoid()
                conflict_probability = torch.zeros_like(noise_probability)
                if args.routing == 'worldtriage':
                    outputs = conflict_router(features, batch['mod'], batch['mask'])
                    noise, _ = route_binary_masks(noise_logits, batch['mask'], nt, 2.0)
                    conflict = route_window_conflict(outputs, batch, ct)
                    conflict_probability = outputs[0].sigmoid()[:, None].expand_as(batch['t'])
                elif args.routing == 'payload':
                    payload = features_for_router(world, batch, conflict_ckpt)
                    outputs = conflict_router(payload, batch['mod'], batch['mask'])
                    noise, _ = route_binary_masks(noise_logits, batch['mask'], nt, 2.0)
                    conflict = route_window_conflict(outputs, batch, ct)
                    conflict_probability = outputs[0].sigmoid()[:, None].expand_as(batch['t'])
                elif args.routing in ('pointwise', 'structured'):
                    logits = conflict_router(features)
                    logits = logits.clone()
                    logits[..., 0] = noise_logits[..., 0]
                    noise, conflict = route_binary_masks(logits, batch['mask'], nt, ct)
                    conflict_probability = logits[..., 1].sigmoid()
                    if args.routing == 'structured':
                        conflict = route_conflict_suffix(logits[..., 1], batch['mod'], batch['mask'], ct, 2)
                elif args.routing == 'sequence':
                    logits = conflict_router(features, batch['mod'], batch['mask']).clone()
                    logits[..., 0] = noise_logits[..., 0]
                    noise, conflict = route_binary_masks(logits, batch['mask'], nt, ct)
                    conflict_probability = logits[..., 1].sigmoid()
                else:  # payload-cosine change point; conflict-only policy
                    noise = torch.zeros_like(batch['mask'])
                    conflict = route_cosine_changepoint(batch, ct, 2) if ct <= 1.0 else torch.zeros_like(batch['mask'])
                if policy.get('identity'):
                    noise = torch.zeros_like(batch['mask'])
                    conflict = torch.zeros_like(batch['mask'])
                noise = noise & batch['mask'] & ~conflict
                conflict = conflict & batch['mask']
            route_sha = digest_tensors({'noise': noise, 'conflict': conflict})
            frozen = (noise.clone(), conflict.clone())
            results, changes = {}, {}
            for operator in operators:
                changed = extended_operator(operator, batch, noise, conflict, policy,
                                            (noise_probability, conflict_probability))
                results[operator] = score.scores(changed)
                altered = batch['mask'] & ~changed['mask']
                for name in ('video', 'audio', 'text'):
                    altered |= (batch['emb_' + name] != changed['emb_' + name]).any(-1) & batch['mask']
                changes[operator] = altered.detach().cpu()
                assert torch.equal(noise, frozen[0]) and torch.equal(conflict, frozen[1])
            assert digest_tensors(batch) == batch_sha, 'An operator mutated the shared input'
            start = bi * args.batch_size
            subset = indices[start:start + batch['mask'].shape[0]]
            corrupted = batch['corrupted'] & batch['mask']
            for r in range(batch['mask'].shape[0]):
                rows.append({'dataset_index': subset[r], 'video_id': video_ids[start + r],
                             'noise_mask_indices': torch.where(noise[r])[0].tolist(),
                             'conflict_mask_indices': torch.where(conflict[r])[0].tolist(),
                             'corrupted_event_indices': torch.where(corrupted[r])[0].tolist(),
                             'actual_changed_indices': {op: torch.where(changes[op][r])[0].tolist() for op in operators},
                             'scores': {op: {k: float(v[r]) for k, v in results[op].items()} for op in operators}})
            counts['valid'] += int(batch['mask'].sum())
            counts['noise'] += int(noise.sum())
            counts['conflict'] += int(conflict.sum())
            counts['corrupted'] += int(corrupted.sum())
            counts['true_noise'] += int((noise & corrupted).sum())
            counts['true_conflict'] += int((conflict & corrupted).sum())
            batch_records.append({'batch': bi, 'examples_sha256': batch_sha, 'route_sha256': route_sha})
            print(f'{args.label} {family} batch={bi + 1} windows={len(rows)}', flush=True)
        summary = summarize_rows(rows, operators, args.replicates, args.bootstrap_seed)
        selected = counts['noise'] + counts['conflict']
        summary['routing'] = {
            'selected_fraction': selected / max(1, counts['valid']),
            'noise_fraction': counts['noise'] / max(1, counts['valid']),
            'conflict_fraction': counts['conflict'] / max(1, counts['valid']),
            'precision': (counts['true_noise'] + counts['true_conflict']) / max(1, selected),
            'recall': (counts['true_noise'] + counts['true_conflict']) / max(1, counts['corrupted']),
            'counts': counts, 'identical_masks_for_all_operators': True}
        output['families'][family] = {'summary': summary, 'batches': batch_records, 'rows': rows}
        destination.write_text(json.dumps(output, indent=1))
        gain = summary['gain_over_identity']['typed']['risk']
        print(f'{args.label} {family}: typed risk gain {gain}', flush=True)
    print(f'WROTE {destination}', flush=True)


if __name__ == '__main__':
    main()
