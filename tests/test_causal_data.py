"""Boundary tests for strict audiovisual availability in the evaluation control."""

import numpy as np
import pandas as pd
import pytest
import torch

from worldtriage.protocol.causal_data import (
    assert_causal_sample, audit_raw_timing, feature_support, make_dataset,
    nearest_center_index,
)


@pytest.fixture
def cache(tmp_path):
    rows = []
    for center in range(1, 34):
        if center >= 2:
            rows.append({"t": float(center), "modality": "video",
                         "emb": np.full(1024, center, dtype=np.float16)})
        rows.append({"t": float(center), "modality": "audio",
                     "emb": np.full(768, center, dtype=np.float16)})
    rows.append({"t": 18.0, "modality": "action_start", "t_end": 19.0,
                 "verb_class": 3, "noun_class": 2})
    pd.DataFrame(rows).sort_values("t").to_parquet(tmp_path / "clip.parquet")
    return tmp_path


def test_raw_support_matches_cache_math():
    assert feature_support(15, "video") == (13, 17)
    assert 15 + 31 / 16 == 16.9375
    assert feature_support(15, "audio") == (14, 16)
    assert nearest_center_index(np.array([16., 18.]), 17., 1.) == 1


def test_causal_context_and_future_targets_do_not_overlap(cache):
    legacy = make_dataset(cache, ["clip"], protocol="legacy")
    causal = make_dataset(cache, ["clip"], protocol="causal")
    assert causal.index == legacy.index
    original, sample = legacy[0], causal[0]
    assert original["fut_video_ok"].tolist() == [True] * 4
    assert sample["fut_video_ok"].tolist() == [False, True, True, True]
    assert sample["fut_audio_ok"].tolist() == [True] * 4
    assert sample["fut_video"][0].count_nonzero() == 0
    assert sample["fut_video"][1, 0] == 18
    assert sample["causal_fut_video_start"].tolist() == [15., 16., 18., 22.]
    assert_causal_sample(sample)
    for name, mod_id, offset in (("video", 0, 2.), ("audio", 1, 1.)):
        valid = sample["mask"] & (sample["mod"] == mod_id)
        centers = sample[f"emb_{name}"][valid, 0]
        assert torch.equal(sample["t"][valid], centers)
        assert torch.all(centers + offset <= 16.)
    assert sample["causal_latest_context_availability"] == 16.
    assert torch.equal(sample["fut_verbs"], original["fut_verbs"])
    # Constructing/reading a causal view must not rewrite the original cache.
    reread = make_dataset(cache, ["clip"], protocol="legacy")[0]
    assert torch.equal(reread["t"], original["t"])


def test_recorded_boundaries_validate_batches_and_detect_overlap(cache):
    dataset = make_dataset(cache, ["clip"], protocol="causal")
    sample = dataset[0]
    batch = {name: torch.stack([value, value]) for name, value in sample.items()}
    assert_causal_sample(batch)
    batch["fut_video_ok"][0, 0] = True
    with pytest.raises(AssertionError, match="target overlaps"):
        assert_causal_sample(batch)


def test_diagnostic_finds_original_lookahead_without_corruption_rng(cache):
    dataset = make_dataset(cache, ["clip"], protocol="causal")
    audit = audit_raw_timing(dataset, limit=1)
    assert audit["context_events_after_cutoff"]["video"] == 1
    assert audit["max_lookahead_seconds"]["video"] == 1.
    assert audit["future_targets_start_before_cutoff"]["video"] == [1, 0, 0, 0]
    assert audit["future_targets_start_before_cutoff"]["audio"] == [0, 0, 0, 0]


def test_no_invalid_future_target_is_replaced_by_farther_candidate(cache):
    dataset = make_dataset(cache, ["clip"], protocol="causal", latent_tol=2.)
    sample = dataset[0]
    # Center 18 would be fully future, but requested center 17 is the unchanged
    # original target and overlaps the cutoff.  It must remain invalid.
    assert sample["causal_fut_video_center"][0] == 17.
    assert not sample["fut_video_ok"][0]


def test_availability_gating_precedes_corruption_and_keeps_ave_prefix(cache):
    def check_then_mark(events, window, rng):
        video_times = [event[0] for event in events if event[2] == "video"]
        assert video_times == [2., 3.]
        assert all(event[0] + (2. if event[2] == "video" else 1.) <= window
                   for event in events)
        return [(*event, bool(event[2] == "video" and event[0] >= window / 2.))
                for event in events], {}

    dataset = make_dataset(cache, ["clip"], window_s=5., horizons=(1, 2),
                           protocol="causal", corruption=check_then_mark)
    sample = dataset[0]
    video = sample["mask"] & (sample["mod"] == 0)
    assert sample["t"][video].tolist() == [2., 3.]
    assert sample["corrupted"][video].tolist() == [False, True]
    assert sample["causal_context_removed_video"] == 1
    assert sample["fut_video_ok"].tolist() == [False, True]
