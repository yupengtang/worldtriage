#!/usr/bin/env python3
"""Validate three completed anticipation runs and summarize aligned effects."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from worldtriage.protocol.anticipation import OPERATORS, decision_scores
from worldtriage.protocol.paired import ClusterBootstrap


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_runs(paths):
    if len(paths) != 3:
        raise ValueError('Exactly three independently trained model seeds are required')
    runs = [json.loads(Path(p).read_text()) for p in paths]
    assert {r['seed'] for r in runs} == {0, 1, 2}
    runs.sort(key=lambda r: r['seed'])
    for path, run in zip(sorted(paths, key=lambda p: json.loads(Path(p).read_text())['seed']), runs):
        assert run['completed'] is True and run['smoke'] is False
        assert run['settings']['draws'] == 4 and run['settings']['steps'] == 150
        assert run['settings']['replicates'] == 10000
        assert set(run['families']) == {'clean', 'noise', 'conflict', 'joint'}
        assert run['protocol_sha256'] == sha256(HERE / 'anticipation_protocol.txt')
        assert run['source_sha256'] == sha256(HERE / 'anticipation_eval.py')
        assert run['inference_sha256'] == sha256(HERE / 'padding_safe_world.py')
        directory = Path(path).parent
        for name in ('probe', 'clean_features'):
            assert run[name + '_sha256'] == sha256(directory / (name + '.pt'))
        for file, digest in run['checkpoint_sha256'].items():
            assert sha256(file) == digest
        split_videos = {name: {r['video_id'] for r in meta['records']}
                        for name, meta in run['selection'].items()}
        assert not split_videos['train'] & split_videos['test']
        assert not split_videos['train'] & split_videos['dev']
        assert not split_videos['dev'] & split_videos['test']
        fit = run['probe_fitting']
        assert fit['chosen_index'] == min(range(3), key=lambda i: fit['candidates'][i]['clean_dev_nll'])
        reference = run['selection']['test']['records']
        for family, result in run['families'].items():
            assert sha256(result['logits_file']) == result['logits_sha256']
            rows = result['rows']
            assert len(rows) == len(reference)
            for row, record in zip(rows, reference):
                assert row['sample_id'] == record['sample_id']
                assert row['video_id'] == record['video_id'] and row['label'] == record['label']
                assert abs(row['cutoff'] - (record['onset'] - 1)) < 1e-6
                assert not row['changed_indices']['identity']
            logits = torch.load(result['logits_file'], map_location='cpu', weights_only=True)
            labels = torch.tensor([r['label'] for r in rows])
            assert set(logits) == set(OPERATORS)
            for operator, predictions in logits.items():
                assert predictions.shape == (len(rows), 97)
                assert torch.isfinite(predictions).all()
                actual = decision_scores(predictions, labels)
                for key, scores in actual.items():
                    expected = torch.tensor([r['scores'][operator][key] for r in rows])
                    torch.testing.assert_close(scores, expected, rtol=1e-4, atol=1e-5)
        for name in ('train', 'dev', 'test'):
            assert run['selection'][name]['records_sha256'] == runs[0]['selection'][name]['records_sha256']
        assert run['donor_bank']['sha256'] == runs[0]['donor_bank']['sha256']
        assert not set(run['donor_bank']['video_ids']) & split_videos['test']
        for family in run['families']:
            assert [b['input_sha256'] for b in run['families'][family]['batches']] == [
                b['input_sha256'] for b in runs[0]['families'][family]['batches']]
    return runs


def summarize(runs):
    output = {'model_seeds': [0, 1, 2], 'n_fixed_models': 3,
        'primary_endpoint': 'conflict: WorldTriage-minus-identity top1 next-verb accuracy',
        'scope': runs[0]['scope'],
        'ci_definition': '95% paired video-cluster bootstrap of aligned effects averaged over three fixed trained models; 10000 replicates',
        'selection_counts': {name: {k: v for k, v in meta.items() if k != 'records'}
                             for name, meta in runs[0]['selection'].items()},
        'probe_fitting': {str(r['seed']): r['probe_fitting'] for r in runs},
        'clean_dev_prior_baseline': {str(r['seed']): r['clean_dev_prior_baseline'] for r in runs},
        'families': {}}
    for family in ('clean', 'noise', 'conflict', 'joint'):
        rows = runs[0]['families'][family]['rows']
        bootstrap = ClusterBootstrap([row['video_id'] for row in rows], 10000, 2027)
        labels = np.asarray([row['label'] for row in rows])
        values = {op: {key: np.mean([[row['scores'][op][key] for row in run['families'][family]['rows']]
                           for run in runs], axis=0) for key in ('top1', 'top5', 'nll')}
                  for op in OPERATORS}
        absolute = {op: {key: bootstrap.interval(value) for key, value in vals.items()}
                    for op, vals in values.items()}
        for op in OPERATORS:
            absolute[op]['macro_top1_recall'] = float(np.mean([
                values[op]['top1'][labels == label].mean() for label in np.unique(labels)]))
        def compare(left, right):
            return {key: bootstrap.interval((values[right][key] - values[left][key])
                    if key == 'nll' else values[left][key] - values[right][key])
                    for key in ('top1', 'top5', 'nll')}
        output['families'][family] = {'n_examples': len(rows), 'n_videos': bootstrap.clusters,
            'absolute': absolute,
            'gain_over_identity': {op: compare(op, 'identity') for op in OPERATORS[1:]},
            'typed_minus_control': {op: compare('typed', op) for op in OPERATORS[2:]},
            'per_seed': {str(run['seed']): run['families'][family]['summary'] for run in runs}}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', nargs=3, type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = validate_runs(args.results)
    result = summarize(runs)
    result['sources'] = [{'file': str(p.resolve()), 'sha256': sha256(p)} for p in args.results]
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({family: item['gain_over_identity']['typed']
                      for family, item in result['families'].items()}, indent=2))


if __name__ == '__main__':
    main()
