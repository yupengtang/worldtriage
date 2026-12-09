import torch

from worldtriage.train.train import within_window_rank_loss


def test_iv_ranking_ignores_cross_window_offsets():
    target = torch.tensor([2.0, 1.0, 102.0, 101.0])
    window = torch.tensor([0, 0, 1, 1])
    good = torch.tensor([1.0, -1.0, 11.0, 9.0], requires_grad=True)
    shifted = torch.tensor([101.0, 99.0, -9.0, -11.0], requires_grad=True)
    # Both rank each window correctly despite opposite cross-window offsets.
    assert torch.allclose(within_window_rank_loss(good, target, window),
                          within_window_rank_loss(shifted, target, window),
                          atol=1e-6)


def test_iv_ranking_penalizes_reversed_within_window_order():
    target = torch.tensor([2.0, 1.0, 4.0, 3.0])
    window = torch.tensor([0, 0, 1, 1])
    good = torch.tensor([1.0, -1.0, 1.0, -1.0])
    bad = -good
    assert within_window_rank_loss(good, target, window) < \
        within_window_rank_loss(bad, target, window)
