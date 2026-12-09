import torch

from worldtriage.eval.temporal_repair import (
    conservative_repair,
    contextual_logits,
    select_top_budget,
    shrink_to_last_trusted,
    shrink_to_neighbors,
)


def test_top_budget_selects_highest_valid_scores():
    scores = torch.tensor([[1.0, 4.0, 3.0, 9.0]])
    mask = torch.tensor([[True, True, True, False]])
    selected = select_top_budget(scores, mask, 1 / 3)
    assert selected.tolist() == [[False, True, False, False]]


def test_shrink_uses_last_unselected_same_modality():
    batch = {
        "t": torch.tensor([[0.0, 1.0, 2.0, 3.0]]),
        "mask": torch.tensor([[True, True, True, True]]),
        "mod": torch.tensor([[0, 1, 0, 0]]),
        "emb_video": torch.tensor([[[1.0], [0.0], [9.0], [7.0]]]),
        "emb_audio": torch.tensor([[[0.0], [2.0], [0.0], [0.0]]]),
        "emb_text": torch.zeros(1, 4, 1),
    }
    selected = torch.tensor([[False, False, True, True]])
    fixed = shrink_to_last_trusted(batch, selected, blend=0.5)
    assert fixed["emb_video"][0, :, 0].tolist() == [1.0, 0.0, 5.0, 4.0]


def test_neighbor_shrink_averages_adjacent_same_modality():
    batch = {
        "t": torch.tensor([[0.0, 1.0, 2.0]]),
        "mask": torch.tensor([[True, True, True]]),
        "mod": torch.tensor([[0, 0, 0]]),
        "emb_video": torch.tensor([[[1.0], [9.0], [5.0]]]),
        "emb_audio": torch.zeros(1, 3, 1),
        "emb_text": torch.zeros(1, 3, 1),
    }
    fixed = shrink_to_neighbors(batch, torch.tensor([[False, True, False]]), 1.0)
    assert fixed["emb_video"][0, :, 0].tolist() == [1.0, 3.0, 5.0]


def test_combined_repair_propagates_last_trusted_across_selected_suffix():
    batch = {
        "t": torch.tensor([[0.0, 1.0, 2.0]]),
        "mask": torch.tensor([[True, True, True]]),
        "mod": torch.tensor([[0, 0, 0]]),
        "emb_video": torch.tensor([[[1.0], [9.0], [7.0]]]),
        "emb_audio": torch.zeros(1, 3, 1),
        "emb_text": torch.zeros(1, 3, 1),
    }
    fixed = conservative_repair(batch, torch.tensor([[False, True, True]]), 1.0)
    assert fixed["emb_video"][0, :, 0].tolist() == [1.0, 1.0, 1.0]


def test_contextual_logits_aligns_trace_with_event_axis():
    class World:
        def filter(self, batch, collect, collect_feat):
            assert collect and collect_feat
            return None, {"iv": [torch.tensor([1.0, 2.0]),
                                  torch.tensor([3.0, 4.0])]}

    batch = {"t": torch.zeros(2, 4)}
    scores = contextual_logits(World(), batch)
    assert scores[:, :2].tolist() == [[1.0, 3.0], [2.0, 4.0]]
    assert torch.isneginf(scores[:, 2:]).all()
