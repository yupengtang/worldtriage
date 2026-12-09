#!/usr/bin/env python3
"""Run an existing paired evaluator with held-out development negatives.

The gallery is constructed from separate source videos, never from the test
partition or its target candidates. Only the evaluator's init_gallery binding
is replaced in this process; source files, checkpoint weights, frozen policies,
corruption banks and test-window selection are retained. The optional
--padding-safe correction changes masked-step inference semantics and is
explicitly recorded separately from the gallery control.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import shlex
import sys

import torch
from torch.utils.data import DataLoader

from worldtriage.protocol.causal_data import assert_causal_sample, make_dataset
from worldtriage.protocol.paired import ANNO, ROOT, digest_tensors
from worldtriage.data.events import source_video_ids, split_videos
from worldtriage.eval.sampling import split_video_ids

GALLERY_PROTOCOL = 'source_video_disjoint_development_negatives'


def assert_video_disjoint(gallery_ids, evaluation_ids):
    overlap = sorted(set(gallery_ids) & set(evaluation_ids))
    if overlap:
        raise ValueError(f'Gallery/evaluation source-video overlap: {overlap[:5]}')
    if not gallery_ids or not evaluation_ids:
        raise ValueError('Both gallery and evaluation video-ID sets must be nonempty')


@contextmanager
def override_gallery(evaluator, initializer):
    original = evaluator.init_gallery
    evaluator.init_gallery = initializer
    try:
        yield
    finally:
        evaluator.init_gallery = original


@contextmanager
def override_model(evaluator, model_class=None):
    original = evaluator.EventWorldModel
    if model_class is not None:
        evaluator.EventWorldModel = model_class
    try:
        yield
    finally:
        evaluator.EventWorldModel = original


class DevelopmentGallery:
    def __init__(self, source, capacity):
        self.source, self.capacity = source, capacity
        self.audit = None

    def __call__(self, score, evaluation_dataset, causal):
        if not causal:
            raise ValueError('Disjoint gallery control requires --protocol causal')
        if score.size != self.capacity:
            raise ValueError(f'Gallery size {score.size} differs from required {self.capacity}')
        cache = ROOT / 'cache' / self.source
        if self.source == 'epic':
            gallery_ids = split_video_ids(split_videos(str(ANNO), 'validation'), 'dev', 0.5, 2027)
            full_test_ids = split_video_ids(split_videos(str(ANNO), 'validation'), 'test', 0.5, 2027)
            source_split = 'dev'
        else:
            gallery_ids = source_video_ids(str(cache), self.source, 'validation', str(ANNO))
            full_test_ids = source_video_ids(str(cache), self.source, 'test', str(ANNO))
            source_split = 'validation'
        evaluation_ids = sorted({video.video_id for video in evaluation_dataset.videos})
        if not set(evaluation_ids) <= set(full_test_ids):
            raise ValueError('Evaluation dataset is not contained in the declared held-out test split')
        assert_video_disjoint(gallery_ids, full_test_ids)
        assert_video_disjoint(gallery_ids, evaluation_ids)
        gallery = make_dataset(str(cache), gallery_ids, window_s=evaluation_dataset.window_s,
                               horizons=evaluation_dataset.horizons, stride_s=8.0, seed=41,
                               corruption=None, protocol='causal')
        chunks = {'video': [], 'audio': []}
        provenance = {'video': [], 'audio': []}
        offset = 0
        for batch in DataLoader(gallery, batch_size=32, num_workers=0):
            assert_causal_sample(batch)
            for name in chunks:
                remaining = self.capacity - len(provenance[name])
                if remaining <= 0:
                    continue
                positions = torch.nonzero(batch['fut_' + name + '_ok'], as_tuple=False)[:remaining]
                if not len(positions):
                    continue
                chunks[name].append(batch['fut_' + name][positions[:, 0], positions[:, 1]])
                for row, horizon in positions.tolist():
                    dataset_index = offset + row
                    video_index, start = gallery.index[dataset_index]
                    provenance[name].append({
                        'video_id': gallery.videos[video_index].video_id,
                        'dataset_index': dataset_index, 'window_start': float(start),
                        'horizon_index': horizon, 'horizon_seconds': float(gallery.horizons[horizon]),
                        'target_center': float(batch['causal_fut_' + name + '_center'][row, horizon]),
                        'target_support_start': float(batch['causal_fut_' + name + '_start'][row, horizon]),
                        'target_support_end': float(batch['causal_fut_' + name + '_end'][row, horizon])})
            offset += len(batch['mask'])
            if all(len(entries) == self.capacity for entries in provenance.values()):
                break
        for name, attr in (('video', 'raw_v'), ('audio', 'raw_a')):
            if len(provenance[name]) != self.capacity:
                raise ValueError(f'Development partition supplies only {len(provenance[name])} '
                                 f'valid {name} negatives; requested {self.capacity}; no test fallback allowed')
            setattr(score, attr, torch.cat(chunks[name]).to(score.device))
        score.refresh()
        used_ids = {name: sorted({entry['video_id'] for entry in entries}) for name, entries in provenance.items()}
        for values in used_ids.values():
            assert_video_disjoint(values, full_test_ids)
        self.audit = {
            'protocol': GALLERY_PROTOCOL, 'source_dataset': self.source, 'source_split': source_split,
            'evaluation_partition': 'test', 'capacity_per_modality': self.capacity,
            'source_video_overlap_count': 0, 'overlap_count': 0, 'full_test_source_video_ids': full_test_ids,
            'evaluation_source_video_ids': evaluation_ids, 'gallery_candidate_source_video_ids': gallery_ids,
            'gallery_used_source_video_ids': used_ids, 'target_validity_masks_respected': True,
            'test_source_fallback_allowed': False,
            'raw_features_sha256': digest_tensors({'video': score.raw_v, 'audio': score.raw_a}),
            'entry_provenance': provenance,
            'entry_provenance_sha256': hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest(),
            'sampling': 'Deterministic source-sorted development windows; first N valid future embeddings per modality'}
        print(f'DISJOINT_GALLERY {self.source} split={source_split} N={self.capacity} '
              f'overlap=0 hash={self.audit["raw_features_sha256"][:12]}', flush=True)


def option_value(arguments, name, default=None):
    for index, value in enumerate(arguments):
        if value == name:
            if index + 1 == len(arguments):
                raise ValueError(f'Missing value for {name}')
            return arguments[index + 1]
        if value.startswith(name + '='):
            return value.split('=', 1)[1]
    return default


def set_option(arguments, name, value):
    result = []
    skip = False
    for arg in arguments:
        if skip:
            skip = False
            continue
        if arg == name:
            skip = True
            continue
        if arg.startswith(name + '='):
            continue
        result.append(arg)
    return [*result, name, str(value)]


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--evaluator', choices=('paired', 'cross_encoder', 'offgrid'), required=True)
    parser.add_argument('--padding-safe', action='store_true')
    own, remaining = parser.parse_known_args(argv)
    source = option_value(remaining, '--dataset', 'epic')
    if source not in ('epic', 'ave') or (own.evaluator == 'cross_encoder' and source != 'epic'):
        raise ValueError('Unsupported dataset/evaluator combination')
    if option_value(remaining, '--partition', 'test') != 'test':
        raise ValueError('This wrapper is test-only; development videos provide the negatives')
    if option_value(remaining, '--protocol', 'causal') != 'causal':
        raise ValueError('This control requires the strict causal feature protocol')
    capacity = 512 if source == 'epic' else 256
    explicit_capacity = option_value(remaining, '--gallery')
    if explicit_capacity is not None and int(explicit_capacity) != capacity:
        raise ValueError(f'Use exactly {capacity} development negatives for {source}')
    remaining = set_option(remaining, '--gallery', capacity)
    remaining = set_option(remaining, '--protocol', 'causal')
    destination = option_value(remaining, '--out')
    if not destination:
        raise ValueError('--out is required')
    if Path(destination).exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    module_name = {'paired': 'worldtriage.protocol.paired', 'cross_encoder': 'worldtriage.protocol.cross_encoder',
                   'offgrid': 'worldtriage.protocol.offgrid'}[own.evaluator]
    module = importlib.import_module(module_name)
    owner = module.paired if own.evaluator == 'offgrid' else module
    model_class = None
    inference_correction = None
    if own.padding_safe:
        padding_module = importlib.import_module('worldtriage.protocol.padding_safe_world')
        model_class = padding_module.PaddingSafeWorld
        inference_correction = {
            'name': 'masked_event_steps_are_exact_state_noops',
            'description': 'Correct event-model filtering so masked or padded observation steps preserve belief and latent state; checkpoint weights and frozen policy unchanged',
            'module_path': str(Path(padding_module.__file__).resolve()),
            'module_sha256': hashlib.sha256(Path(padding_module.__file__).read_bytes()).hexdigest(),
            'source_event_model_corrected': True,
            'target_sync_filter_corrected': False if own.evaluator == 'cross_encoder' else None}
    initializer = DevelopmentGallery(source, capacity)
    original_argv = sys.argv
    invocation = shlex.join([sys.executable, *sys.argv])
    complete = False
    try:
        with override_gallery(owner, initializer), override_model(owner, model_class):
            sys.argv = [str(module.__file__), *remaining]
            if own.evaluator == 'offgrid':
                module.main(remaining)
            else:
                module.main()
            complete = True
    finally:
        sys.argv = original_argv
        if initializer.audit is not None and Path(destination).exists():
            result = json.loads(Path(destination).read_text())
            if result['gallery_sha256'] != initializer.audit['raw_features_sha256']:
                raise AssertionError('Evaluator gallery differs from recorded disjoint gallery')
            result['gallery_protocol'] = GALLERY_PROTOCOL
            result['gallery_audit'] = initializer.audit
            result['inference_protocol'] = 'padding_safe_event_filter' if own.padding_safe else 'original_event_filter'
            result['inference_correction'] = inference_correction
            result['gallery_wrapper'] = {'path': str(Path(__file__).resolve()),
                'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'command': invocation, 'underlying_evaluator': own.evaluator,
                'evaluation_completed': complete}
            Path(destination).write_text(json.dumps(result, indent=1))
    print(f'DISJOINT_GALLERY_RESULT {destination}', flush=True)


if __name__ == '__main__':
    main()
