#!/usr/bin/env python3
"""Transfer frozen source-model WorldTriage repairs to an independent evidence encoder.

The router always uses the original event world's belief features. Repaired
payloads are then evaluated by a separately trained synchronized Transformer
evidence encoder with an RSSM rollout. This measures cross-encoder payload
transfer, NOT a native WorldTriage router on the second architecture.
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

from worldtriage.protocol.paired import (ANNO, CombinedScores, apply_operator,
                                 digest_tensors, init_gallery, make_data,
                                 pinned_rng, summarize_rows)
from worldtriage.data import corruptions as corr
from worldtriage.data.events import observed_modalities, split_videos
from worldtriage.eval.restoration import build_bank
from worldtriage.eval.sampling import split_video_ids, video_balanced_indices, video_ids_for_indices
from worldtriage.eval.typed_repair import (BinaryRepairRouter, WindowConflictRouter,
                                     contextual_features, route_binary_masks,
                                     route_window_conflict)
from worldtriage.models.core import Config, EventWorldModel
from worldtriage.models.sync_baseline import SyncBaseline
from worldtriage.utils import seed_all
from worldtriage.paths import CHECKPOINTS


class UnavailableDiagnosticHead(torch.nn.Module):
    """Fail if a historical checkpoint's absent, unused diagnostic is called."""

    def forward(self, *args, **kwargs):
        raise RuntimeError('Historical SyncBaseline checkpoint has no trained iv_head; it must not be used')


def load_target_checkpoint(target, state_dict):
    """Allow only the complete absent diagnostic head in historical sync runs.

SyncBaseline.filter overrides event filtering and never calls _alpha; its
rollout_predict also does not call iv_head. A fail-fast replacement makes this
assumption executable instead of silently using random initialized weights.
    """
    allowed = {'iv_head.0.weight', 'iv_head.0.bias', 'iv_head.2.weight', 'iv_head.2.bias'}
    incompatible = target.load_state_dict(state_dict, strict=False)
    missing = set(incompatible.missing_keys)
    if incompatible.unexpected_keys or (missing and missing != allowed):
        raise RuntimeError(f'Unsafe target checkpoint mismatch: missing={sorted(missing)}, '
                           f'unexpected={incompatible.unexpected_keys}')
    if missing:
        target.iv_head = UnavailableDiagnosticHead()
    return {'missing_keys': sorted(missing), 'unexpected_keys': list(incompatible.unexpected_keys),
            'allowed_missing_keys': sorted(allowed),
            'missing_component': 'unused diagnostic intervention-value head' if missing else None,
            'missing_component_evaluated': False,
            'untrained_head_replaced_with_fail_fast_guard': bool(missing)}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--protocol', choices=('legacy', 'causal'), default='causal')
    parser.add_argument('--partition', choices=('dev', 'test'), default='test')
    parser.add_argument('--families', default='clean,noise,conflict,joint')
    parser.add_argument('--operators', default='identity,typed,noise_neighbor_conflict_delete')
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--batches', '--max-batches', type=int, default=12)
    parser.add_argument('--gallery', type=int, default=512)
    parser.add_argument('--mc', type=int, default=8)
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--bootstrap-seed', type=int, default=0)
    parser.add_argument('--route-seed', type=int, default=2027)
    parser.add_argument('--severity', type=int, default=3)
    parser.add_argument('--limit-videos', type=int)
    parser.add_argument('--verify-original-score', action='store_true')
    parser.add_argument('--out', required=True)
    return parser.parse_args()


def checkpoint_metadata(path, checkpoint, model):
    cfg = checkpoint['cfg']
    logs = path.parent / 'log.jsonl'
    evaluations = [row['eval'] for row in map(json.loads, logs.read_text().splitlines()) if 'eval' in row]
    matched = [value for value in evaluations if value.get('step') == checkpoint.get('step')]
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'training_config': cfg, 'selected_step': int(checkpoint['step']),
            'trainable_parameter_count': sum(value.numel() for value in model.parameters()),
            'saved_evaluation_at_selected_step': matched,
            'training_log_sha256': hashlib.sha256(logs.read_bytes()).hexdigest()}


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
    source_path = CHECKPOINTS / f'epic/world_s{args.seed}.pt'
    noise_path = CHECKPOINTS / f'epic/noise_router_s{args.seed}.pt'
    conflict_path = CHECKPOINTS / f'epic/conflict_router_s{args.seed}.pt'
    policy_path = CHECKPOINTS / f'epic/policy_s{args.seed}.json'
    target_path = CHECKPOINTS / f'epic_receivers/world_s{args.seed}.pt'
    source_ckpt = torch.load(source_path, map_location='cpu', weights_only=False)
    target_ckpt = torch.load(target_path, map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(source_ckpt['cfg'])
    target_cfg = OmegaConf.create(target_ckpt['cfg'])
    assert target_cfg.model.arch == 'sync'
    assert cfg.data.cache == target_cfg.data.cache
    assert cfg.data.window_s == target_cfg.data.window_s
    assert tuple(cfg.model.horizons) == tuple(target_cfg.model.horizons)
    assert int(target_cfg.run.seed) == args.seed
    source_model_cfg = OmegaConf.to_container(cfg.model)
    source_model_cfg.pop('arch', None)
    source = EventWorldModel(Config(**source_model_cfg)).to(device).eval()
    source.load_state_dict(source_ckpt['model'])
    target_model_cfg = OmegaConf.to_container(target_cfg.model)
    target_model_cfg.pop('arch', None)
    target = SyncBaseline(Config(**target_model_cfg)).to(device).eval()
    target_load_audit = load_target_checkpoint(target, target_ckpt['model'])
    noise_ckpt = torch.load(noise_path, map_location='cpu', weights_only=False)
    conflict_ckpt = torch.load(conflict_path, map_location='cpu', weights_only=False)
    noise_router = BinaryRepairRouter(noise_ckpt['input_dim'], noise_ckpt['hidden_dim']).to(device).eval()
    noise_router.load_state_dict(noise_ckpt['router'])
    conflict_router = WindowConflictRouter(conflict_ckpt['input_dim'], conflict_ckpt['hidden_dim'], conflict_ckpt['layers']).to(device).eval()
    conflict_router.load_state_dict(conflict_ckpt['router'])
    policy = json.loads(policy_path.read_text())
    cache = str(cfg.data.cache)
    ids = split_video_ids(split_videos(str(ANNO), 'validation'), args.partition, 0.5, 2027)
    if args.limit_videos:
        ids = ids[:args.limit_videos]
    clean = make_data(args, cache, ids, cfg)
    score = CombinedScores(target, None, device, gallery_size=args.gallery, n_mc=args.mc)
    init_gallery(score, clean, args.protocol == 'causal')
    bank, modalities = build_bank(clean), observed_modalities(clean)
    operators = args.operators.split(',')
    if not {'identity', 'typed'} <= set(operators):
        raise ValueError('identity and typed are required')
    settings = vars(args).copy()
    settings['dataset'] = 'epic'
    paths = [source_path, noise_path, conflict_path, target_path]
    output = {'experiment_kind': 'cross_encoder_payload_transfer',
              'scope': 'Frozen source-event-world routes and repair transferred to independent synchronized Transformer evidence encoder; shared RSSM rollout family; no native target router',
              'dataset': 'epic', 'protocol': args.protocol, 'partition': args.partition,
              'seed': args.seed, 'severity': args.severity, 'settings': settings,
              'command': shlex.join([sys.executable, *sys.argv]),
              'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'shared_evaluator_sha256': hashlib.sha256(Path(__file__).with_name('eval_paired_controls.py').read_bytes()).hexdigest(),
              'source_model': checkpoint_metadata(source_path, source_ckpt, source),
              'target_model': checkpoint_metadata(target_path, target_ckpt, target),
              'target_checkpoint_load_audit': target_load_audit,
              'checkpoint_paths': [str(path) for path in paths],
              'checkpoint_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
              'frozen_policy': policy, 'policy_path': str(policy_path),
              'target_model_used_for_routing': False, 'target_specific_calibration': False,
              'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
              'gpu_name': torch.cuda.get_device_name(),
              'gallery_sha256': digest_tensors({'video': score.raw_v, 'audio': score.raw_a}),
              'families': {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    for family in args.families.split(','):
        pipe = None if family == 'clean' else corr.CorruptionPipeline([family], p_apply=1.0,
                      severity=(args.severity, args.severity), mods=modalities, conflict_bank=bank)
        dataset = make_data(args, cache, ids, cfg, corruption=pipe)
        indices = video_balanced_indices(dataset, args.batch_size * args.batches, seed=83)
        video_ids = video_ids_for_indices(dataset, indices)
        family_offset = int.from_bytes(hashlib.sha256(family.encode()).digest()[:4], 'little') % 1000000
        rows, batches = [], []
        selected = valid = noise_count = conflict_count = 0
        for bi, cpu_batch in enumerate(DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=0)):
            if args.protocol == 'causal':
                from worldtriage.protocol.causal_data import assert_causal_sample
                assert_causal_sample(cpu_batch)
            example_sha = digest_tensors(cpu_batch)
            batch = {key: value.to(device) for key, value in cpu_batch.items()}
            route_seed = args.route_seed + family_offset + 1009 * bi
            with pinned_rng(route_seed):
                features = contextual_features(source, batch)
                logits = noise_router(features)
                noise, _ = route_binary_masks(logits, batch['mask'], float(policy['noise_threshold']), 2.0)
                conflict = route_window_conflict(conflict_router(features, batch['mod'], batch['mask']), batch,
                                                 float(policy['conflict_threshold']))
                noise &= ~conflict
            route_sha = digest_tensors({'noise': noise, 'conflict': conflict})
            scores, actual = {}, {}
            for operator in operators:
                repaired = apply_operator(operator, batch, noise, conflict, policy)
                scores[operator] = score.scores(repaired)
                changed = batch['mask'] & ~repaired['mask']
                for name in ('video', 'audio', 'text'):
                    changed |= (batch['emb_' + name] != repaired['emb_' + name]).any(-1) & batch['mask']
                actual[operator] = changed.detach().cpu()
                assert digest_tensors({'noise': noise, 'conflict': conflict}) == route_sha
            assert digest_tensors(batch) == example_sha
            if args.verify_original_score and bi == 0:
                torch.testing.assert_close(scores['identity']['risk'], score(batch), rtol=1e-5, atol=1e-5)
                for key, value in score.metrics(batch).items():
                    torch.testing.assert_close(scores['identity'][key], value, rtol=1e-5, atol=1e-5)
            offset = bi * args.batch_size
            for row_index in range(batch['mask'].shape[0]):
                index = indices[offset + row_index]
                row = {'dataset_index': index, 'video_id': video_ids[offset + row_index],
                       'window_start': float(dataset.index[index][1]),
                       'window_end': float(dataset.index[index][1] + dataset.window_s),
                       'valid_event_indices': torch.where(batch['mask'][row_index])[0].tolist(),
                       'noise_mask_indices': torch.where(noise[row_index])[0].tolist(),
                       'conflict_mask_indices': torch.where(conflict[row_index])[0].tolist(),
                       'corrupted_event_indices': torch.where(batch['corrupted'][row_index] & batch['mask'][row_index])[0].tolist(),
                       'actual_changed_indices': {op: torch.where(actual[op][row_index])[0].tolist() for op in operators},
                       'valid_future_video': batch['fut_video_ok'][row_index].tolist(),
                       'valid_future_audio': batch['fut_audio_ok'][row_index].tolist(),
                       'scores': {op: {key: float(value[row_index]) for key, value in data.items()} for op, data in scores.items()}}
                rows.append(row)
            selected += int((noise | conflict).sum())
            noise_count += int(noise.sum())
            conflict_count += int(conflict.sum())
            valid += int(batch['mask'].sum())
            batches.append({'batch': bi, 'examples_sha256': example_sha, 'route_sha256': route_sha,
                            'route_seed': route_seed, 'operator_route_sha256': {op: route_sha for op in operators}})
            print(f'{family} batch={bi + 1} windows={len(rows)} shared_source_route={route_sha[:12]}', flush=True)
        summary = summarize_rows(rows, operators, args.replicates, args.bootstrap_seed)
        summary['routing'] = {'selected_fraction': selected / max(1, valid), 'noise_fraction': noise_count / max(1, valid),
                              'conflict_fraction': conflict_count / max(1, valid), 'selected_event_count': selected,
                              'valid_event_count': valid, 'identical_masks_for_all_operators': True}
        output['families'][family] = {'summary': summary, 'batches': batches, 'rows': rows}
        destination.write_text(json.dumps(output, indent=1))
        print(f'{family}: target-world WorldTriage risk gain {summary["gain_over_identity"]["typed"]["risk"]}', flush=True)
    print(f'WROTE {destination}', flush=True)


if __name__ == '__main__':
    main()
