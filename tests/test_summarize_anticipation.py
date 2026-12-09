from copy import deepcopy

import pytest

from worldtriage.protocol.anticipation import OPERATORS
from worldtriage.protocol.summarize_anticipation import summarize


def test_three_models_average_aligned_effects_before_video_resampling():
    rows = []
    for video in ('a', 'b', 'c'):
        for label in (0, 1):
            rows.append({'video_id': video, 'label': label, 'scores': {
                op: {'top1': 0., 'top5': 0., 'nll': 2.} for op in OPERATORS}})
    runs = []
    for seed in (0, 1, 2):
        seed_rows = deepcopy(rows)
        if seed == 0:
            for row in seed_rows:
                row['scores']['typed'] = {'top1': 1., 'top5': 1., 'nll': 1.}
        runs.append({'seed': seed, 'scope': 'test',
            'selection': {'train': {'n_examples': 6, 'records': []}},
            'probe_fitting': {}, 'clean_dev_prior_baseline': {},
            'families': {name: {'rows': deepcopy(seed_rows), 'summary': {}}
                         for name in ('clean', 'noise', 'conflict', 'joint')}})
    result = summarize(runs)
    family = result['families']['conflict']
    assert family['n_examples'] == 6 and family['n_videos'] == 3
    for metric in ('top1', 'top5', 'nll'):
        assert family['gain_over_identity']['typed'][metric] == pytest.approx([1/3]*3)
    assert family['absolute']['typed']['macro_top1_recall'] == pytest.approx(1/3)
