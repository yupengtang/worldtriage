import torch

from worldtriage.eval.typed_repair import (
    route_binary_masks,
    route_conflict_suffix,
    route_cosine_changepoint,
    route_similarity_suffix,
    route_window_conflict,
)


def test_binary_router_abstains_and_resolves_overlap():
    logits = torch.tensor([[[4., -4.], [-4., 4.], [2., 3.], [-4., -4.]]])
    noise, conflict = route_binary_masks(logits, torch.ones(1, 4, dtype=torch.bool), .5, .5)
    assert noise.tolist() == [[True, False, False, False]]
    assert conflict.tolist() == [[False, True, True, False]]


def test_conflict_suffix_rejects_isolated_spike_and_selects_coherent_tail():
    logits = torch.tensor([[-4., 4., -4., 2., 2.]])
    mod = torch.zeros(1, 5, dtype=torch.long)
    mask = torch.ones(1, 5, dtype=torch.bool)
    selected = route_conflict_suffix(logits, mod, mask, .8, min_events=2)
    assert selected.tolist() == [[False, False, False, True, True]]


def test_similarity_suffix_finds_temporal_change_and_noise_can_suppress_it():
    batch = {
        "mask": torch.ones(1, 5, dtype=torch.bool),
        "mod": torch.zeros(1, 5, dtype=torch.long),
        "emb_video": torch.tensor([[[1., 0.], [1., 0.], [1., 0.],
                                     [0., 1.], [0., -1.]]]),
        "emb_audio": torch.zeros(1, 5, 2),
        "emb_text": torch.zeros(1, 5, 2),
    }
    clean_noise = torch.zeros(1, 5, dtype=torch.bool)
    selected = route_similarity_suffix(batch, clean_noise, .8)
    assert selected.tolist() == [[False, False, False, True, True]]
    noisy = torch.tensor([[False, False, False, True, True]])
    assert not route_similarity_suffix(batch, noisy, .8).any()


def test_cosine_changepoint_selects_changed_suffix_only():
    batch = {
        "mask": torch.tensor([[True, True, True, True]]),
        "mod": torch.tensor([[0, 0, 0, 0]]),
        "emb_video": torch.tensor([[[1.0, 0.0], [1.0, 0.0],
                                     [-1.0, 0.0], [-1.0, 0.0]]]),
        "emb_audio": torch.zeros(1, 4, 2),
        "emb_text": torch.zeros(1, 4, 2),
    }
    expected = torch.tensor([[False, False, True, True]])
    assert torch.equal(route_cosine_changepoint(batch, 0.5), expected)
    batch["emb_video"] = torch.tensor([[[1.0, 0.0], [1.0, 0.0],
                                        [1.0, 0.0], [1.0, 0.0]]])
    assert not route_cosine_changepoint(batch, 0.5).any()


def test_window_conflict_route_decodes_modality_and_fraction():
    batch = {"mask": torch.ones(1, 4, dtype=torch.bool),
             "mod": torch.tensor([[0, 1, 1, 1]]),
             "t": torch.tensor([[1., 2., 9., 13.]]),
             "window_end": torch.tensor([16.])}
    outputs = (torch.tensor([5.]), torch.tensor([[0., 4., 0.]]),
               torch.tensor([[0., 0., 4., 0.]]))
    selected = route_window_conflict(outputs, batch, .8)
    assert selected.tolist() == [[False, False, True, True]]
