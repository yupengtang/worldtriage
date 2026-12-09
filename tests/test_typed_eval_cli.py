import pytest
from omegaconf import OmegaConf

import torch

from worldtriage.eval.typed_repair_eval import (apply_support_veto,
                                           attenuate_selected, delete_selected,
                                           fixed_thresholds)


def test_fixed_thresholds_accept_separate_values_without_shared_fallback():
    cli = OmegaConf.create({"noise_threshold": .7, "conflict_threshold": .9})
    assert fixed_thresholds(cli) == (.7, .9)


def test_fixed_thresholds_accept_shared_legacy_value():
    assert fixed_thresholds(OmegaConf.create({"threshold": .8})) == (.8, .8)


def test_fixed_thresholds_reject_incomplete_configuration():
    with pytest.raises(ValueError, match="requires noise_threshold"):
        fixed_thresholds(OmegaConf.create({"noise_threshold": .7}))


def test_delete_selected_changes_only_a_copied_mask():
    batch = {
        "mask": torch.tensor([[True, True, False]]),
        "emb_video": torch.tensor([[[1.0], [2.0], [3.0]]]),
    }
    selected = torch.tensor([[False, True, True]])
    deleted = delete_selected(batch, selected)

    assert deleted["mask"].tolist() == [[True, False, False]]
    assert batch["mask"].tolist() == [[True, True, False]]
    assert torch.equal(deleted["emb_video"], batch["emb_video"])


def test_attenuate_selected_uses_type_specific_weights_without_changing_mask():
    batch = {
        "mask": torch.tensor([[True, True, True]]),
        "mod": torch.tensor([[0, 0, 0]]),
        "emb_video": torch.tensor([[[2.0], [4.0], [8.0]]]),
        "emb_audio": torch.zeros(1, 3, 1),
        "emb_text": torch.zeros(1, 3, 1),
    }
    noise = torch.tensor([[True, False, False]])
    conflict = torch.tensor([[False, True, False]])
    noise_probability = torch.tensor([[.25, .0, .0]])
    conflict_probability = torch.tensor([[.0, .75, .0]])

    gated = attenuate_selected(
        batch, noise, conflict, noise_probability, conflict_probability)

    assert gated["emb_video"].squeeze(-1).tolist() == [[1.5, 1.0, 8.0]]
    assert torch.equal(gated["mask"], batch["mask"])
    assert batch["emb_video"].squeeze(-1).tolist() == [[2.0, 4.0, 8.0]]


def test_support_veto_only_removes_original_conflict_routes():
    conflict = torch.tensor([[True, False, True], [True, True, False]])
    presence = torch.tensor([3., -3.])
    out = apply_support_veto(conflict, presence, .5)
    assert torch.equal(out, torch.tensor([
        [True, False, True], [False, False, False]]))
