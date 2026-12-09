"""Regression checks for completeness, route provenance, and change counts."""
import copy
import json

import pytest
import torch

from worldtriage.protocol.paired import digest_tensors
from worldtriage.protocol.summarize_paired import (clean_diagnostics, route_sha256,
                                       result_group_key, seed_averaged_summary, verify_result)


def fixture_run(partition="test"):
    rows = []
    for i in range(2):
        video = f"{partition}_{i}"
        rows.append({"dataset_index": i, "video_id": video, "window_start": 0.,
            "window_end": 16., "valid_event_indices": [0, 1, 2],
            "noise_mask_indices": [], "conflict_mask_indices": [2],
            "corrupted_event_indices": [],
            "actual_changed_indices": {"identity": [], "typed": [2]},
            "scores": {"identity": {"risk": 1., "video_r1": 0.5},
                       "typed": {"risk": 1.1, "video_r1": 0.5}},
            "change_metadata": {"dataset_index": i, "video_id": video,
                "event_modality": [0, 1, 0], "innovation": [0., 0., 2.],
                "after_changed_action": [False, False, True],
                "noise_selected": [False, False, False],
                "conflict_selected": [False, False, True],
                "history_anchored": [False, False, True],
                "cross_change_history_anchored": [False, False, True]}})
    route = route_sha256(rows)
    return {"partition": partition, "seed": 0, "dataset": "epic", "protocol": "legacy",
        "settings": {"families": "clean", "operators": "identity,typed", "replicates": 10000,
            "batch_size": 2, "batches": 1, "change_metadata": True},
        "checkpoint_paths": ["a", "b", "c"],
        "checkpoint_sha256": {x: "0" * 64 for x in "abc"},
        "evaluator_sha256": "1" * 64, "gallery_sha256": "2" * 64,
        "frozen_policy": {"conflict_blend": 0.75},
        "families": {"clean": {"rows": rows, "summary": {"n_windows": 2},
            "batches": [{"batch": 0, "examples_sha256": "3" * 64,
                "route_sha256": route,
                "operator_route_sha256": {"identity": route, "typed": route}}]}}}


def test_reconstructed_hash_matches_evaluator_torch_serialization():
    rows = fixture_run()["families"]["clean"]["rows"]
    noise = torch.zeros(2, 96, dtype=torch.bool)
    conflict = noise.clone()
    conflict[:, 2] = True
    assert route_sha256(rows) == digest_tensors({"noise": noise, "conflict": conflict})


def test_validator_rejects_incomplete_family_and_tampered_masks(tmp_path):
    data = fixture_run()
    path = tmp_path / "result.json"
    path.write_text(json.dumps(data))
    _, audit = verify_result(path, "test", verify_checkpoints=False)
    assert audit["route_hashes_reconstructed"]
    bad = copy.deepcopy(data)
    bad["settings"]["families"] = "clean,noise"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="INCOMPLETE"):
        verify_result(path, "test", verify_checkpoints=False)
    bad = copy.deepcopy(data)
    bad["families"]["clean"]["rows"][0]["conflict_mask_indices"] = [1]
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="route hash mismatch"):
        verify_result(path, "test", verify_checkpoints=False)


def test_clean_counts_separate_actual_anchor_and_prediction_harm():
    summary = clean_diagnostics(fixture_run("test"), fixture_run("dev"), 0)
    hard = summary["strata"]["change_high_innovation"]
    assert hard["counts"]["events"] == 2
    assert hard["counts"]["actually_cross_change_history_anchored_events"] == 2
    assert hard["counts"]["windows_with_actual_cross_change_anchor_and_higher_risk"] == 2
    gain = hard["paired_prediction"]["gain_over_identity"]["typed"]["risk"]
    assert gain == pytest.approx([-0.1, -0.1, -0.1])


def test_disjoint_gallery_requires_explicit_zero_overlap_audit(tmp_path):
    data = fixture_run()
    data["gallery_protocol"] = "source_video_disjoint_development_negatives"
    path = tmp_path / "disjoint.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not certified disjoint"):
        verify_result(path, "test", verify_checkpoints=False)
    data["gallery_audit"] = {"overlap_count": 0}
    path.write_text(json.dumps(data))
    _, audit = verify_result(path, "test", verify_checkpoints=False)
    assert audit["gallery_protocol"] == data["gallery_protocol"]


def test_seed_average_aligns_windows_before_bootstrap_without_replication():
    first, second = fixture_run(), fixture_run()
    second["seed"] = 1
    second["families"]["clean"]["rows"].reverse()
    for row in second["families"]["clean"]["rows"]:
        row["scores"]["typed"]["risk"] = 0.9
    result = seed_averaged_summary([first, second], "clean", ["identity", "typed"], 0)
    assert result["n_windows"] == 2
    assert result["n_videos"] == 2
    assert result["n_trained_seeds"] == 2
    assert result["gain_over_identity"]["typed"]["risk"] == pytest.approx([0., 0., 0.])
    second["families"]["clean"]["rows"][0]["video_id"] = "other"
    with pytest.raises(ValueError, match="same source windows"):
        seed_averaged_summary([first, second], "clean", ["identity", "typed"], 0)


def test_corrected_mode_rejects_unfinalized_underlying_output(tmp_path):
    data = fixture_run()
    data["protocol"] = "causal"
    path = tmp_path / "partial_wrapper.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="has not finalized"):
        verify_result(path, "test", verify_checkpoints=False, require_corrected=True)


def test_offgrid_fractions_have_separate_groups():
    a, b = fixture_run(), fixture_run()
    a["settings"]["offgrid_suffix_fraction"] = 0.375
    b["settings"]["offgrid_suffix_fraction"] = 0.625
    assert result_group_key(a) != result_group_key(b)
    assert result_group_key(a).endswith("fraction=0.375")
    assert result_group_key(b).endswith("fraction=0.625")
