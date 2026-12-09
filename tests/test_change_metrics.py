"""Small deterministic checks for the evaluation diagnostics; no checkpoint needed."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from worldtriage.protocol.change_metrics import (action_change_times, classify_clean_rows,
                                           clean_batch_metadata, innovation_thresholds,
                                           prediction_metrics)


def test_action_changes_exclude_repeats_ties_and_respect_noun_changes():
    actions = (np.array([0, 1, 2, 3, 3, 4, 5.]), np.arange(7),
               np.array([1, 1, 1, 2, 3, 4, 5]), np.array([1, 1, 2, 2, 3, 4, 5]))
    np.testing.assert_array_equal(action_change_times(actions), [2, 5])


def test_clean_history_anchoring_counts_cross_change_and_invalid_anchor():
    video = SimpleNamespace(video_id="test", actions=(np.array([0., 2.]),
        np.array([2., 5.]), np.array([0, 1]), np.array([0, 0])))
    ds = SimpleNamespace(index=[(0, 0.)], videos=[video])
    batch = {"mask": torch.tensor([[True]*5]),
             "mod": torch.tensor([[0, 1, 0, 0, 1]]),
             "t": torch.tensor([[1., 1.1, 2.1, 3., 3.1]]),
             "window_end": torch.tensor([4.]),
             "corrupted": torch.zeros(1, 5, dtype=torch.bool)}
    noise = torch.zeros(1, 5, dtype=torch.bool)
    conflict = torch.tensor([[False, True, True, True, True]])
    features = torch.zeros(1, 5, 6)
    features[..., -3] = torch.tensor([[0., 0., 1., 2., 3.]])
    row = clean_batch_metadata(ds, [0], batch, features, noise, conflict)[0]
    assert row["after_changed_action"] == [False, False, True, True, True]
    # All audio was selected, so it cannot borrow from a trusted audio anchor.
    assert row["history_anchored"] == [False, False, True, True, False]
    assert row["cross_change_history_anchored"] == [False, False, True, True, False]
    fitted = {"development_video_ids": ["dev"],
              "thresholds": {"video": 1.5, "audio": 1.5}}
    classified = classify_clean_rows([row], fitted)[0]
    assert classified["change_high_innovation"]["events"] == 2
    assert classified["change_high_innovation"]["history_anchored"] == 1
    with pytest.raises(ValueError, match="overlap"):
        classify_clean_rows([row], {**fitted, "development_video_ids": ["test"]})


def test_auxiliary_metrics_do_not_count_empty_label_horizons_as_failures():
    logits = torch.tensor([[[4., -4.], [-4., 4.], [4., -4.]]])
    targets = torch.tensor([[[1., 0.], [0., 1.], [0., 0.]]])
    scores = prediction_metrics({"verbs": logits, "sounds": logits},
                                {"fut_verbs": targets, "fut_sounds": targets})
    assert scores["verbs_top1_hit"].item() == 2
    assert scores["verbs_eligible"].item() == 2
    assert scores["verbs_last_top1_hit"].item() == 0
    assert scores["verbs_last_eligible"].item() == 0
    assert torch.isfinite(scores["verbs_bce"]).all()


def test_development_thresholds_ignore_nonfinite_and_split_by_modality():
    rows = [{"video_id": "dev", "event_modality": [0, 0, 1, 1, 2],
             "innovation": [0., 4., 10., 14., 100.]}]
    fitted = innovation_thresholds(rows, quantile=0.75)
    assert fitted["thresholds"] == {"video": 3., "audio": 13.}
    assert fitted["development_event_counts"] == {"video": 2, "audio": 2}


def test_availability_offset_is_removed_for_content_transition_proximity():
    video = SimpleNamespace(video_id="test", actions=(np.array([0., 2.]),
        np.array([2., 5.]), np.array([0, 1]), np.array([0, 0])))
    ds = SimpleNamespace(index=[(0, 0.)], videos=[video],
                         content_offsets={"video": 2.})
    batch = {"mask": torch.tensor([[True, True]]),
             "mod": torch.tensor([[0, 0]]), "t": torch.tensor([[3., 4.1]]),
             "window_end": torch.tensor([5.])}
    selected = torch.tensor([[False, True]])
    row = clean_batch_metadata(ds, [0], batch, torch.zeros(1, 2, 5),
                               torch.zeros_like(selected), selected)[0]
    assert row["after_changed_action"] == [False, True]
    assert row["cross_change_history_anchored"] == [False, True]
