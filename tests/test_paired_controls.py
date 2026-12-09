"""Small CPU invariants for the paired evaluator, not full model evaluation."""

import numpy as np
import torch

from worldtriage.protocol.paired import ClusterBootstrap, apply_operator, digest_tensors, pinned_rng, summarize_rows


def test_bootstrap_resamples_whole_video_clusters():
    videos = ['a', 'a', 'b', 'c', 'c', 'c']
    values = np.array([1., 3., 10., 20., 30., 40.])
    boot = ClusterBootstrap(videos, replicates=37, seed=19)
    rng = np.random.default_rng(19)
    unique = np.unique(videos)
    draws = []
    for _ in range(37):
        sampled = rng.choice(unique, len(unique), replace=True)
        draws.append(np.concatenate([values[np.asarray(videos) == video] for video in sampled]).mean())
    np.testing.assert_allclose(boot.draws(values), draws)
    assert boot.interval(values)[0] == values.mean()


def test_paired_difference_not_difference_of_marginal_intervals():
    rows = [{'video_id': str(i), 'scores': {'identity': {'risk': 10. + i, 'video_r1': 0.2},
             'typed': {'risk': 8. + i, 'video_r1': 0.5},
             'noise_neighbor_conflict_delete': {'risk': 9. + i, 'video_r1': 0.4}}} for i in range(5)]
    result = summarize_rows(rows, list(rows[0]['scores']), 100, 0)
    np.testing.assert_allclose(result['typed_minus_control']['noise_neighbor_conflict_delete']['risk'], [1., 1., 1.])
    np.testing.assert_allclose(result['typed_minus_control']['noise_neighbor_conflict_delete']['video_r1'], [0.1, 0.1, 0.1])


def test_operators_preserve_input_and_shared_masks():
    batch = {'mask': torch.ones(1, 4, dtype=torch.bool), 'mod': torch.zeros(1, 4, dtype=torch.long),
             'emb_video': torch.tensor([[[1.], [2.], [9.], [9.]]]),
             'emb_audio': torch.zeros(1, 4, 1), 'emb_text': torch.zeros(1, 4, 1)}
    noise = torch.tensor([[False, True, False, False]])
    conflict = torch.tensor([[False, False, True, True]])
    policy = {'noise_blend': 0.25, 'conflict_blend': 0.75}
    before = digest_tensors(batch)
    route = digest_tensors({'noise': noise, 'conflict': conflict})
    for operator in ('identity', 'typed', 'noise_neighbor_conflict_delete', 'conflict_only', 'noise_only', 'swapped', 'delete'):
        result = apply_operator(operator, batch, noise, conflict, policy)
        assert result['mask'].shape == batch['mask'].shape
        assert digest_tensors(batch) == before
        assert digest_tensors({'noise': noise, 'conflict': conflict}) == route
    repaired = apply_operator('typed', batch, noise, conflict, policy)
    assert not torch.equal(repaired['emb_video'], batch['emb_video'])
    hybrid = apply_operator('noise_neighbor_conflict_delete', batch, noise, conflict, policy)
    assert hybrid['mask'].tolist() == [[True, True, False, False]]


def test_rng_is_restored_and_replayable():
    torch.manual_seed(81)
    state = torch.get_rng_state().clone()
    with pinned_rng(12):
        a = torch.randn(10)
    assert torch.equal(state, torch.get_rng_state())
    with pinned_rng(12):
        b = torch.randn(10)
    assert torch.equal(a, b)


def test_auxiliary_rate_pools_eligible_horizons_and_orients_losses():
    rows = []
    for i, denominator in enumerate((1., 4., 3.)):
        rows.append({'video_id': str(i), 'scores': {
            'identity': {'risk': 2., 'verbs_bce': 0.8, 'verbs_top1_hit': 0., 'verbs_eligible': denominator},
            'typed': {'risk': 1., 'verbs_bce': 0.6, 'verbs_top1_hit': 1., 'verbs_eligible': denominator}}})
    summary = summarize_rows(rows, ['identity', 'typed'], 100, 0)
    assert summary['auxiliary_label_rates']['verbs_top1_hit_rate']['absolute']['typed'][0] == 3. / 8.
    np.testing.assert_allclose(summary['gain_over_identity']['typed']['verbs_bce'], [0.2, 0.2, 0.2])
    assert 'verbs_eligible' not in summary['gain_over_identity']['typed']
