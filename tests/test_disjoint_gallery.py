"""Unit checks for disjoint source partitions and scoped function overrides."""
from types import SimpleNamespace

import pytest
import torch

from worldtriage.protocol.gallery import assert_video_disjoint, option_value, override_gallery, override_model, set_option
from worldtriage.protocol import gallery as wrapper


def test_disjoint_source_ids_reject_overlap_and_empty_sources():
    assert_video_disjoint(['dev1', 'dev2'], ['test1'])
    with pytest.raises(ValueError, match='overlap'):
        assert_video_disjoint(['dev1', 'test1'], ['test1'])
    with pytest.raises(ValueError, match='nonempty'):
        assert_video_disjoint([], ['test1'])


def test_function_override_is_local_and_restored():
    original = lambda *args: 'original'
    replacement = lambda *args: 'development'
    evaluator = SimpleNamespace(init_gallery=original)
    unrelated = SimpleNamespace(init_gallery=original)
    with override_gallery(evaluator, replacement):
        assert evaluator.init_gallery() == 'development'
        assert unrelated.init_gallery() == 'original'
    assert evaluator.init_gallery is original
    with pytest.raises(RuntimeError):
        with override_gallery(evaluator, replacement):
            raise RuntimeError('failure')
    assert evaluator.init_gallery is original


def test_explicit_options_are_replaced_once():
    args = ['--gallery', '32', '--protocol=legacy', '--seed', '2']
    replaced = set_option(set_option(args, '--gallery', 512), '--protocol', 'causal')
    assert option_value(replaced, '--gallery') == '512'
    assert option_value(replaced, '--protocol') == 'causal'
    assert option_value(replaced, '--seed') == '2'
    assert replaced.count('--gallery') == 1


def test_model_override_is_local_and_restored():
    original, corrected = object(), object()
    evaluator = SimpleNamespace(EventWorldModel=original)
    with override_model(evaluator, corrected):
        assert evaluator.EventWorldModel is corrected
    assert evaluator.EventWorldModel is original
    with override_model(evaluator):
        assert evaluator.EventWorldModel is original


def test_gallery_excludes_invalid_future_targets_and_records_source(monkeypatch):
    class Gallery:
        videos = [SimpleNamespace(video_id='dev1')]
        index = [(0, 0.0), (0, 8.0)]
        horizons = (1, 2)

        def __len__(self):
            return 2

        def __getitem__(self, i):
            cutoff = 16.0 + 8.0 * i
            sample = {'mask': torch.ones(1, dtype=torch.bool),
                      'causal_cutoff': torch.tensor(cutoff),
                      'causal_latest_context_availability': torch.tensor(cutoff)}
            for name in ('video', 'audio'):
                sample['fut_' + name] = torch.tensor([[99.], [float(i + 1)]])
                sample['fut_' + name + '_ok'] = torch.tensor([False, True])
                sample['causal_fut_' + name + '_start'] = torch.tensor([cutoff - 1, cutoff])
                sample['causal_fut_' + name + '_center'] = torch.tensor([cutoff + 1, cutoff + 2])
                sample['causal_fut_' + name + '_end'] = torch.tensor([cutoff + 3, cutoff + 4])
            return sample

    monkeypatch.setattr(wrapper, 'split_videos', lambda *args: ['dev1', 'test1'])
    monkeypatch.setattr(wrapper, 'split_video_ids', lambda ids, partition, *args: ['dev1'] if partition == 'dev' else ['test1'])
    monkeypatch.setattr(wrapper, 'make_dataset', lambda *args, **kwargs: Gallery())
    evaluation = SimpleNamespace(videos=[SimpleNamespace(video_id='test1')], window_s=16.0, horizons=(1, 2))
    score = SimpleNamespace(size=2, device='cpu', refresh=lambda: None)
    initializer = wrapper.DevelopmentGallery('epic', 2)
    initializer(score, evaluation, True)
    assert score.raw_v.tolist() == [[1.], [2.]]
    assert score.raw_a.tolist() == [[1.], [2.]]
    assert initializer.audit['gallery_used_source_video_ids'] == {'video': ['dev1'], 'audio': ['dev1']}
    assert initializer.audit['overlap_count'] == 0
