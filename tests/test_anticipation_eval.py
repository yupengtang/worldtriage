import numpy as np
import pandas as pd
import pytest
import torch

from worldtriage.models.core import Config
from worldtriage.protocol.anticipation import (
    AnticipationDataset, OPERATORS, decision_scores, eligible_targets, fit_probe,
    imagined_features, model_inputs, standardization, summarize_decisions,
)
from worldtriage.protocol.paired import pinned_rng
from worldtriage.protocol.padding_safe_world import PaddingSafeWorld
from test_padding_safe_world import batch


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_unique_target_with_one_second_gap_and_exact_boundary():
    starts = [5, 17, 17, 20, 20.5, 21.5, 25]
    records = [{'onset': x, 'sample_id': str(i), 'label': i} for i, x in enumerate(starts)]
    result = eligible_targets(records)
    assert [r['onset'] for r in result] == [20, 21.5, 25]
    assert result[0]['cutoff'] == 19 and result[0]['start'] == 3
    assert eligible_targets([{'onset': 17, 'sample_id': 'a', 'label': 0}])[0]['start'] == 0


def test_dataset_places_cutoff_before_target_and_gates_full_raw_support(tmp_path):
    rows = []
    for center in range(2, 40):
        for name, width in [('video', 1024), ('audio', 768), ('text', 384)]:
            rows.append({'t': float(center), 'modality': name,
                         'emb': np.full(width, center, np.float16)})
    rows.append({'t': 20., 't_end': 22., 'modality': 'action_start',
                 'verb_class': 4, 'noun_class': 3})
    pd.DataFrame(rows).sort_values('t').to_parquet(tmp_path / 'clip.parquet')
    data = AnticipationDataset(tmp_path, ['clip'], {'clip': [
        {'onset': 20., 'sample_id': 'target', 'label': 4}]})
    sample = data[0]
    assert sample['causal_cutoff'] == 19
    assert sample['anticipation_label'] == 4
    assert sample['sample_id'] == 'target'
    inputs = model_inputs(sample)
    assert not inputs['act_mask'].any()
    assert not (inputs['mask'] & (inputs['mod'] == 2)).any()
    for name, mid, offset in [('video', 0, 2.), ('audio', 1, 1.)]:
        valid = inputs['mask'] & (inputs['mod'] == mid)
        assert torch.all(inputs['emb_' + name][valid, 0] + offset <= 19)
    assert 'anticipation_label' not in inputs and 'fut_verbs' not in inputs


@pytest.mark.parametrize('stochastic', [False, True])
def test_labels_future_targets_text_and_action_annotations_cannot_enter_features(stochastic):
    torch.manual_seed(1)
    world = PaddingSafeWorld(Config(D=8, H=12, Z=4, tdim=8, stochastic=stochastic)).eval()
    original = batch([3, 3])
    original['mod'][:, 1] = 1
    original['mod'][:, 2] = 2
    original['anticipation_label'] = torch.tensor([0, 1])
    original['fut_verbs'] = torch.zeros(2, 4, 97)
    changed = {key: value.clone() for key, value in original.items()}
    changed['anticipation_label'].fill_(96)
    changed['fut_verbs'].fill_(1)
    changed['emb_text'].fill_(100)
    changed['act_verb'].fill_(50)
    changed['act_noun'].fill_(100)
    changed['act_t'].fill_(3)
    changed['act_mask'].fill_(True)
    x, y = model_inputs(original), model_inputs(changed)
    assert x.keys() == y.keys()
    for key in x:
        torch.testing.assert_close(x[key], y[key], rtol=0, atol=0)
    torch.testing.assert_close(imagined_features(world, x, 2), imagined_features(world, y, 2), rtol=0, atol=0)
    changed_flags = {key: value.clone() for key, value in x.items()}
    changed_flags['corrupted'].logical_not_()
    torch.testing.assert_close(imagined_features(world, x, 2), imagined_features(world, changed_flags, 2), rtol=0, atol=0)


def test_imagined_features_match_actual_one_second_rollout_latent_readout():
    torch.manual_seed(4)
    world = PaddingSafeWorld(Config(D=8, H=12, Z=4, tdim=8, horizons=(1,), stochastic=True)).eval()
    inputs = model_inputs(batch([2, 2]))
    state = imagined_features(world, inputs, draws=1, seed=45)
    with pinned_rng(45):
        belief, _ = world.filter(inputs)
        preds = world.rollout_predict(belief, inputs)
    torch.testing.assert_close(world.cproj_pred['video'](state), preds['cproj_video'][:, 0], rtol=0, atol=0)


def test_probe_standardization_is_clean_train_only_and_selection_repeats():
    train = torch.tensor([[-1., 1.], [-2., 1.], [1., 1.], [2., 1.]])
    labels = torch.tensor([0, 0, 1, 1])
    mean, std = standardization(train)
    assert mean.tolist() == [0., 1.]
    assert std[1] == pytest.approx(0.0001)
    first = fit_probe(train, labels, train + 0.1, labels, steps=15)
    second = fit_probe(train, labels, train + 0.1, labels, steps=15)
    torch.testing.assert_close(first[1], mean)
    for key, value in first[0].state_dict().items():
        torch.testing.assert_close(value, second[0].state_dict()[key], rtol=0, atol=0)
    assert first[3] == second[3]
    assert first[3]['chosen_index'] == min(range(3), key=lambda i: first[3]['candidates'][i]['clean_dev_nll'])


def test_decision_metrics_and_paired_video_intervals_have_expected_direction():
    logits = torch.zeros(2, 97)
    logits[0, 3], logits[1, 4] = 10, 10
    metrics = decision_scores(logits, torch.tensor([3, 5]))
    assert metrics['top1'].tolist() == [1., 0.]
    rows = []
    for video in ('a', 'b', 'c'):
        for label in (0, 1):
            scores = {op: {'top1': 0., 'top5': 1., 'nll': 2.} for op in OPERATORS}
            scores['typed'] = {'top1': 1., 'top5': 1., 'nll': 1.}
            rows.append({'video_id': video, 'label': label, 'scores': scores})
    summary = summarize_decisions(rows, replicates=100)
    assert summary['n_videos'] == 3
    assert summary['gain_over_identity']['typed']['top1'] == [1., 1., 1.]
    assert summary['gain_over_identity']['typed']['nll'] == [1., 1., 1.]
    assert summary['typed_minus_control']['conflict_only']['top1'] == [1., 1., 1.]
    assert summary['absolute']['typed']['macro_top1_recall'] == 1.
