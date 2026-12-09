#!/usr/bin/env python3
"""Validate and summarize completed paired evaluations without modifying them.

Example:
  python -m worldtriage.protocol.summarize_paired \
    --results results/raw/causal_s{0,1,2}.json \
    --dev results/raw/causal_dev_s{0,1,2}.json --out summary.json

The default requires all three seeds per (dataset, protocol), every requested
family/operator/batch, matching checkpoint bytes, and reconstructed routing
mask hashes. Intervals are recomputed from per-window records using 10,000
paired video-cluster bootstrap replicates. Across-seed SD is never called a CI.
Use --expected-seeds 0 only for explicitly labeled single-seed/smoke analysis.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from worldtriage.protocol.change_metrics import classify_clean_rows, innovation_thresholds
from worldtriage.protocol.paired import summarize_rows


REPLICATES = 10000
MAX_EVENTS = 96  # EventWindowDataset default, fixed in eval_paired_controls.py.
ORIGINAL_GALLERY = "evaluation_partition_negatives"
ORIGINAL_INFERENCE = "original_event_filter"
_HASH_CACHE: dict[str, str] = {}


def file_sha256(path: Path) -> str:
    """Stream checkpoint bytes; reuse a digest only within this invocation."""
    resolved = str(path.resolve())
    if resolved not in _HASH_CACHE:
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(chunk)
        _HASH_CACHE[resolved] = h.hexdigest()
    return _HASH_CACHE[resolved]


def require(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(description)


def route_sha256(rows: list[dict[str, Any]]) -> str:
    """Reconstruct the exact bool tensor serialization used by the evaluator."""
    h = hashlib.sha256()
    for name in ("conflict", "noise"):  # sorted key order in digest_tensors
        array = np.zeros((len(rows), MAX_EVENTS), dtype=np.bool_)
        for r, row in enumerate(rows):
            indices = row[name + "_mask_indices"]
            if indices:
                array[r, indices] = True
        h.update(name.encode())
        h.update(str(("torch.bool", array.shape)).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def experiment_kind(data: dict[str, Any]) -> str:
    if "experiment_kind" in data:
        return data["experiment_kind"]
    if "offgrid_control" in data or "offgrid_suffix_fraction" in data["settings"]:
        return "offgrid_suffix_control"
    return "native_paired_controls"


def result_group_key(data: dict[str, Any]) -> str:
    kind = experiment_kind(data)
    key = data["dataset"] + ":" + data["protocol"]
    if kind != "native_paired_controls":
        key = kind + ":" + key
    if kind == "offgrid_suffix_control":
        key += ":fraction=" + format(float(data["settings"]["offgrid_suffix_fraction"]), ".12g")
    return key


def verify_corrected_protocol(data: dict[str, Any], path: Path,
                               verify_files: bool) -> None:
    """Require finalized wrapper records and independently check gallery IDs."""
    require(data["protocol"] == "causal", f"{path}: corrected evaluation must be causal")
    require(data.get("inference_protocol") == "padding_safe_event_filter",
            f"{path}: corrected wrapper has not finalized padding-safe provenance")
    correction = data.get("inference_correction", {})
    require(correction.get("source_event_model_corrected") is True,
            f"{path}: missing source-filter correction record")
    require(correction.get("module_path") and correction.get("module_sha256"),
            f"{path}: missing correction module provenance")
    if verify_files:
        require(file_sha256(Path(correction["module_path"])) == correction["module_sha256"],
                f"{path}: padding-safe correction source changed")
    wrapper_key = "gallery_wrapper" if data["partition"] == "test" else "padding_wrapper"
    wrapper = data.get(wrapper_key, {})
    require(wrapper.get("evaluation_completed") is True,
            f"{path}: {wrapper_key} has not marked evaluation complete")
    if verify_files:
        require(file_sha256(Path(wrapper["path"])) == wrapper["sha256"],
                f"{path}: wrapper source changed")
    if data["partition"] == "dev":
        return
    require(data.get("gallery_protocol") == "source_video_disjoint_development_negatives",
            f"{path}: corrected test needs the source-disjoint development gallery")
    audit = data["gallery_audit"]
    capacity = int(data["settings"]["gallery"])
    require(audit["capacity_per_modality"] == capacity, f"{path}: gallery capacity mismatch")
    require(audit["raw_features_sha256"] == data["gallery_sha256"],
            f"{path}: scored gallery differs from audited gallery")
    provenance = audit["entry_provenance"]
    digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    require(digest == audit["entry_provenance_sha256"], f"{path}: gallery entry provenance hash mismatch")
    full_test_ids = set(audit["full_test_source_video_ids"])
    evaluated_ids = set(audit["evaluation_source_video_ids"])
    candidates = set(audit["gallery_candidate_source_video_ids"])
    require(not full_test_ids & candidates and evaluated_ids <= full_test_ids,
            f"{path}: development/test gallery source split overlaps or differs")
    observed_ids = {r["video_id"] for family in data["families"].values() for r in family["rows"]}
    require(observed_ids <= evaluated_ids, f"{path}: recorded examples fall outside audited evaluation videos")
    first = next(iter(data["families"].values()))["rows"][0]
    window_seconds = float(first["window_end"] - first["window_start"])
    for modality in ("video", "audio"):
        entries = provenance[modality]
        used = {entry["video_id"] for entry in entries}
        require(len(entries) == capacity and used <= candidates and not used & full_test_ids,
                f"{path}: invalid {modality} gallery sources/count")
        require(used == set(audit["gallery_used_source_video_ids"][modality]),
                f"{path}: {modality} gallery ID list differs from actual entries")
        require(all(entry["target_support_start"] >= entry["window_start"] + window_seconds
                    for entry in entries), f"{path}: gallery target overlaps its observation window")


def verify_result(path: Path, partition: str, verify_checkpoints: bool = True,
                  allow_short: bool = False,
                  require_corrected: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    data = json.loads(path.read_text())
    settings = data["settings"]
    require(data["partition"] == partition, f"{path}: expected {partition} partition")
    families = settings["families"].split(",")
    operators = settings["operators"].split(",")
    require(len(families) == len(set(families)), f"{path}: duplicate family")
    require(len(operators) == len(set(operators)), f"{path}: duplicate operator")
    require(set(data["families"]) == set(families),
            f"{path}: INCOMPLETE family coverage; expected {families}, got {list(data['families'])}")
    require({"identity", "typed"} <= set(operators), f"{path}: missing identity or WorldTriage")
    if require_corrected:
        verify_corrected_protocol(data, path, verify_checkpoints)
    if experiment_kind(data) == "offgrid_suffix_control":
        fraction = float(settings["offgrid_suffix_fraction"])
        require("offgrid_control" in data, f"{path}: offgrid wrapper has not finalized")
        require(data["offgrid_control"]["suffix_fraction"] == fraction,
                f"{path}: offgrid fraction differs between settings and final control record")
        require(fraction not in data["offgrid_control"]["training_and_decoder_fraction_grid"],
                f"{path}: tested fraction is not off-grid")
        require(data["offgrid_control"]["router_retrained"] is False
                and data["offgrid_control"]["policy_recalibrated"] is False,
                f"{path}: offgrid frozen-policy protocol changed")
    require(int(settings["replicates"]) == REPLICATES, f"{path}: expected 10000 bootstrap draws")
    for key in ("evaluator_sha256", "gallery_sha256"):
        require(re.fullmatch(r"[0-9a-f]{64}", data[key]) is not None, f"{path}: invalid {key}")
    paths = data["checkpoint_paths"]
    cross_encoder = data.get("experiment_kind") == "cross_encoder_payload_transfer"
    require(len(paths) == (4 if cross_encoder else 3) and set(paths) == set(data["checkpoint_sha256"]),
            f"{path}: incomplete checkpoint provenance")
    if cross_encoder:
        require(data.get("target_model_used_for_routing") is False,
                f"{path}: cross-encoder experiment must disclose source-model routing")
    if data.get("gallery_protocol") == "source_video_disjoint_development_negatives":
        require(data.get("gallery_audit", {}).get("overlap_count") == 0,
                f"{path}: gallery/evaluation source videos are not certified disjoint")
    for checkpoint, expected in data["checkpoint_sha256"].items():
        require(re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
                f"{path}: invalid checkpoint hash")
        if verify_checkpoints:
            require(file_sha256(Path(checkpoint)) == expected,
                    f"{path}: checkpoint changed: {checkpoint}")
    n_requested = int(settings["batch_size"]) * int(settings["batches"])
    batch_size = int(settings["batch_size"])
    reference_ids = None
    checked_batches = 0
    for family, item in data["families"].items():
        rows = item["rows"]
        require(bool(rows), f"{path}/{family}: empty results")
        require(len(rows) == n_requested or (allow_short and len(rows) < n_requested),
                f"{path}/{family}: expected {n_requested} windows, got {len(rows)}")
        require(item["summary"]["n_windows"] == len(rows), f"{path}/{family}: summary count mismatch")
        ids = [(r["dataset_index"], r["video_id"], r["window_start"]) for r in rows]
        require(len(ids) == len(set(ids)), f"{path}/{family}: repeated window")
        if reference_ids is None:
            reference_ids = ids
        require(reference_ids == ids, f"{path}/{family}: different examples/order across families")
        for row in rows:
            valid = set(row["valid_event_indices"])
            require(valid and min(valid) >= 0 and max(valid) < MAX_EVENTS,
                    f"{path}/{family}: invalid observation indices")
            noise, conflict = set(row["noise_mask_indices"]), set(row["conflict_mask_indices"])
            require(noise <= valid and conflict <= valid and not noise & conflict,
                    f"{path}/{family}: invalid or overlapping routes")
            require(set(row["scores"]) == set(operators), f"{path}/{family}: missing operator score")
            require(set(row["actual_changed_indices"]) == set(operators),
                    f"{path}/{family}: missing actual-change mask")
            require(not row["actual_changed_indices"]["identity"],
                    f"{path}/{family}: identity altered evidence")
            metrics = set(row["scores"]["identity"])
            for operator in operators:
                require(set(row["scores"][operator]) == metrics,
                        f"{path}/{family}: inconsistent metric coverage")
                require(all(np.isfinite(v) for v in row["scores"][operator].values()),
                        f"{path}/{family}: nonfinite metric")
                require(set(row["actual_changed_indices"][operator]) <= valid,
                        f"{path}/{family}: changed padding")
                for metric in metrics:
                    if metric.endswith("_eligible"):
                        require(row["scores"][operator][metric] == row["scores"]["identity"][metric],
                                f"{path}/{family}: operator changed target eligibility")
            if family == "clean":
                require(not row["corrupted_event_indices"], f"{path}: clean sample is corrupted")
                if settings.get("change_metadata"):
                    require("change_metadata" in row, f"{path}: missing requested clean metadata")
        records = item["batches"]
        require(len(records) == (len(rows) + batch_size - 1) // batch_size,
                f"{path}/{family}: incomplete batch records")
        for bi, record in enumerate(records):
            require(record["batch"] == bi, f"{path}/{family}: misordered batches")
            require(re.fullmatch(r"[0-9a-f]{64}", record["examples_sha256"]) is not None,
                    f"{path}/{family}: invalid batch hash")
            require(set(record["operator_route_sha256"]) == set(operators),
                    f"{path}/{family}: missing operator route hash")
            route = route_sha256(rows[bi * batch_size:(bi + 1) * batch_size])
            require(record["route_sha256"] == route, f"{path}/{family}: reconstructed route hash mismatch")
            require(set(record["operator_route_sha256"].values()) == {route},
                    f"{path}/{family}: operator route hashes differ")
            checked_batches += 1
    audit = {"source": str(path), "source_sha256": file_sha256(path),
             "complete_requested_families": families, "operators": operators,
             "windows_per_family": len(reference_ids), "checked_route_batches": checked_batches,
             "checkpoint_bytes_verified": verify_checkpoints,
             "gallery_protocol": data.get("gallery_protocol", ORIGINAL_GALLERY),
             "inference_protocol": data.get("inference_protocol", ORIGINAL_INFERENCE),
             "corrected_protocol_verified": require_corrected,
             "experiment_kind": experiment_kind(data),
             "examples_hash_limit": "Batch hashes were recorded at runtime; raw batches are not re-materialized here.",
             "route_hashes_reconstructed": True}
    return data, audit


def signed_effect(row: dict[str, Any], left: str, right: str, metric: str) -> float:
    values = row["scores"]
    if metric == "risk" or metric.endswith(("_bce", "_brier")):
        return values[right][metric] - values[left][metric]
    return values[left][metric] - values[right][metric]


def clean_diagnostics(test: dict[str, Any], dev: dict[str, Any],
                      bootstrap_seed: int) -> dict[str, Any]:
    require(test["checkpoint_sha256"] == dev["checkpoint_sha256"],
            "test/development clean diagnostics use different checkpoints")
    require(test["frozen_policy"] == dev["frozen_policy"],
            "test/development clean diagnostics use different policies")
    require(test["evaluator_sha256"] == dev["evaluator_sha256"],
            "test/development evaluator versions differ")
    require(test.get("inference_protocol", ORIGINAL_INFERENCE) == dev.get("inference_protocol", ORIGINAL_INFERENCE),
            "test/development clean features use different inference protocols")
    rows, dev_rows = test["families"]["clean"]["rows"], dev["families"]["clean"]["rows"]
    require(all("change_metadata" in r for r in rows + dev_rows), "missing clean change metadata")
    fitted = innovation_thresholds([r["change_metadata"] for r in dev_rows])
    classified = classify_clean_rows([r["change_metadata"] for r in rows], fitted)
    operators = test["settings"]["operators"].split(",")
    output: dict[str, Any] = {"innovation_calibration": fitted, "strata": {},
        "definition": "Changed annotated verb/noun onsets; AV events in [0,2) seconds after change; harder subset above dev-clean modality q75.",
        "interpretation": "Annotation proxy for genuine activity changes, not exhaustive state-change ground truth. Prediction harm is paired window risk, not causal attribution to one event."}
    for stratum in ("all_av", "change", "change_high_innovation"):
        kept = [i for i, r in enumerate(classified) if r[stratum]["window_eligible"]]
        subset = [rows[i] for i in kept]
        counts: dict[str, int] = {"windows": len(subset),
            "videos": len({r["video_id"] for r in subset})}
        for key in ("events", "noise_selected", "conflict_selected", "history_anchored",
                    "cross_change_history_anchored", "window_any_repair", "window_history_anchored",
                    "window_cross_change_history_anchored"):
            counts[key] = sum(int(classified[i][stratum][key]) for i in kept)
        actual_counts = {"actually_changed_events": 0, "actually_history_anchored_events": 0,
                         "actually_cross_change_history_anchored_events": 0,
                         "windows_with_actual_cross_change_anchor": 0,
                         "windows_with_actual_cross_change_anchor_and_higher_risk": 0,
                         "windows_with_any_actual_change": 0,
                         "windows_with_any_actual_change_and_higher_risk": 0}
        for i in kept:
            row, metadata = rows[i], rows[i]["change_metadata"]
            mods = np.asarray(metadata["event_modality"])
            select = mods < 2
            if stratum != "all_av":
                select &= np.asarray(metadata["after_changed_action"], dtype=bool)
            if stratum == "change_high_innovation":
                innovation = np.asarray(metadata["innovation"])
                high = np.zeros(len(mods), dtype=bool)
                for mid, name in enumerate(("video", "audio")):
                    high |= (mods == mid) & (innovation >= fitted["thresholds"][name])
                select &= high
            require(len(mods) == len(row["valid_event_indices"]),
                    "metadata and original valid observation indices do not align")
            changed_set = set(row["actual_changed_indices"]["typed"])
            actual = np.asarray([j in changed_set for j in row["valid_event_indices"]]) & select
            anchored = actual & np.asarray(metadata["history_anchored"], dtype=bool)
            cross = actual & np.asarray(metadata["cross_change_history_anchored"], dtype=bool)
            harmed = signed_effect(row, "typed", "identity", "risk") < -1e-12
            actual_counts["actually_changed_events"] += int(actual.sum())
            actual_counts["actually_history_anchored_events"] += int(anchored.sum())
            actual_counts["actually_cross_change_history_anchored_events"] += int(cross.sum())
            actual_counts["windows_with_actual_cross_change_anchor"] += int(cross.any())
            actual_counts["windows_with_actual_cross_change_anchor_and_higher_risk"] += int(cross.any() and harmed)
            actual_counts["windows_with_any_actual_change"] += int(actual.any())
            actual_counts["windows_with_any_actual_change_and_higher_risk"] += int(actual.any() and harmed)
        counts.update(actual_counts)
        fractions = {}
        for numerator, denominator in (
            ("conflict_selected", "events"), ("history_anchored", "events"),
            ("cross_change_history_anchored", "events"),
            ("actually_changed_events", "events"),
            ("actually_cross_change_history_anchored_events", "events"),
            ("windows_with_actual_cross_change_anchor", "windows"),
            ("windows_with_actual_cross_change_anchor_and_higher_risk", "windows")):
            fractions[numerator + "_per_" + denominator] = (
                counts[numerator] / counts[denominator] if counts[denominator] else None)
        result: dict[str, Any] = {"counts": counts, "fractions": fractions,
            "window_indices": [r["dataset_index"] for r in subset]}
        if subset:
            result["paired_prediction"] = summarize_rows(subset, operators, REPLICATES, bootstrap_seed)
            result["paired_prediction"]["n_windows_with_higher_WorldTriage_risk"] = sum(
                signed_effect(r, "typed", "identity", "risk") < -1e-12 for r in subset)
        else:
            result["not_reportable"] = "No eligible windows; no claim can be made for this stratum."
        output["strata"][stratum] = result
    return output


def interval_leaves(value: Any, prefix: str = "") -> dict[str, list[float]]:
    """Extract point/CI triples; never aggregate an SD or scalar as an interval."""
    if isinstance(value, list) and len(value) == 3 and all(isinstance(x, (float, int)) for x in value):
        return {prefix: value}
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            result.update(interval_leaves(child, prefix + ("." if prefix else "") + key))
    return result


def across_seed(intervals: dict[int, list[float]]) -> dict[str, Any]:
    points = np.asarray([triple[0] for triple in intervals.values()], dtype=float)
    return {"seed_mean": float(points.mean()),
            "seed_sd": float(points.std(ddof=1)) if len(points) > 1 else None,
            "n_seeds": len(points),
            "positive_lower_bounds": sum(triple[1] > 0.0 for triple in intervals.values()),
            "per_seed_point_and_95ci": {str(seed): value for seed, value in intervals.items()},
            "dispersion_definition": "Sample SD of seed point estimates, not a confidence interval."}


def seed_averaged_summary(tests: list[dict[str, Any]], family: str,
                          operators: list[str], bootstrap_seed: int) -> dict[str, Any]:
    """Conditional test-video inference for the average of fixed trained seeds.

The same source windows are observed by each seed. Average each window's
scores across seeds before bootstrapping videos, rather than pretend the
seed/window pairs are independent. For label hit rates, average MC-expected
hit numerators per window; eligibility must be identical across seeds.
    """
    def key(row):
        return row["video_id"], int(row["dataset_index"]), float(row["window_start"])
    seed_rows = [{key(row): row for row in test["families"][family]["rows"]} for test in tests]
    common = set(seed_rows[0])
    require(all(set(rows) == common for rows in seed_rows),
            f"{family}: seed-averaged intervals require exactly the same source windows")
    averaged = []
    for identity in sorted(common):
        examples = [rows[identity] for rows in seed_rows]
        averaged_scores = {}
        for operator in operators:
            metric_names = set(examples[0]["scores"][operator])
            require(all(set(row["scores"][operator]) == metric_names for row in examples),
                    f"{family}: inconsistent per-seed metrics")
            scores = {}
            for metric in metric_names:
                values = [row["scores"][operator][metric] for row in examples]
                if metric.endswith("_eligible"):
                    require(len(set(values)) == 1, f"{family}: auxiliary eligibility differs by seed")
                scores[metric] = float(np.mean(values))
            averaged_scores[operator] = scores
        averaged.append({"video_id": identity[0], "dataset_index": identity[1],
                         "window_start": identity[2], "scores": averaged_scores})
    summary = summarize_rows(averaged, operators, REPLICATES, bootstrap_seed)
    summary["n_trained_seeds"] = len(tests)
    summary["conditional_inference"] = (
        "Mean prediction effect of these fixed trained models on new source videos; "
        "average aligned per-window scores across seeds first, then resample videos. "
        "Does not include training-seed population uncertainty; see seed SD/per-seed CIs.")
    summary["auxiliary_ratio_definition"] = (
        "Average per-window hit numerators over frozen seeds before cluster resampling; "
        "divide by shared eligible-target counts, never count replicated seed/windows independently.")
    return summary


def summarize_group(tests: list[dict[str, Any]], devs: dict[int, dict[str, Any]],
                    bootstrap_seed: int) -> dict[str, Any]:
    reference = tests[0]
    families = reference["settings"]["families"].split(",")
    operators = reference["settings"]["operators"].split(",")
    per_seed = {}
    for test in sorted(tests, key=lambda x: x["seed"]):
        seed = int(test["seed"])
        require(test.get("gallery_protocol", ORIGINAL_GALLERY) == reference.get("gallery_protocol", ORIGINAL_GALLERY),
                "Cannot aggregate different gallery protocols across seeds")
        require(test.get("inference_protocol", ORIGINAL_INFERENCE) == reference.get("inference_protocol", ORIGINAL_INFERENCE),
                "Cannot aggregate different inference protocols across seeds")
        for key in ("families", "operators", "batch_size", "batches", "gallery", "mc", "route_seed"):
            require(test["settings"][key] == reference["settings"][key],
                    f"Cannot aggregate unequal evaluation settings: {key}")
        summaries = {family: summarize_rows(test["families"][family]["rows"], operators,
                                           REPLICATES, bootstrap_seed) for family in families}
        for family in families:
            summaries[family]["routing"] = test["families"][family]["summary"]["routing"]
        result = {"families": summaries, "frozen_policy": test["frozen_policy"]}
        if seed in devs:
            require("clean" in families, "development files supplied but test lacks clean family")
            result["clean_change_diagnostics"] = clean_diagnostics(test, devs[seed], bootstrap_seed)
        else:
            result["clean_change_diagnostics"] = {"not_computed": "No matching development result supplied."}
        per_seed[str(seed)] = result
    aggregate = {}
    for family in families:
        leaves = {int(seed): interval_leaves(result["families"][family]) for seed, result in per_seed.items()}
        common = set.intersection(*(set(values) for values in leaves.values()))
        aggregate[family] = {key: across_seed({seed: values[key] for seed, values in leaves.items()})
                             for key in sorted(common)}
    changes = {}
    if devs:
        for stratum in ("all_av", "change", "change_high_innovation"):
            leaves = {int(seed): interval_leaves(result["clean_change_diagnostics"]["strata"][stratum].get("paired_prediction", {}))
                      for seed, result in per_seed.items()}
            common = set.intersection(*(set(values) for values in leaves.values()))
            changes[stratum] = {"prediction_seed_aggregates": {
                key: across_seed({seed: values[key] for seed, values in leaves.items()}) for key in sorted(common)},
                "counts_by_seed": {seed: result["clean_change_diagnostics"]["strata"][stratum]["counts"]
                                   for seed, result in per_seed.items()},
                "count_caution": "Seeds can reuse the same videos/windows; do not sum these as independent examples."}
    return {"seeds": sorted(int(s) for s in per_seed),
            "experiment_kind": experiment_kind(reference),
            "offgrid_suffix_fraction": reference["settings"].get("offgrid_suffix_fraction"),
            "gallery_protocol": reference.get("gallery_protocol", ORIGINAL_GALLERY),
            "inference_protocol": reference.get("inference_protocol", ORIGINAL_INFERENCE),
            "gallery_scope": ("Original same-partition gallery sensitivity; may contain evaluation positives."
                              if reference.get("gallery_protocol", ORIGINAL_GALLERY) == ORIGINAL_GALLERY
                              else "Source-video-disjoint development negatives; see per-file gallery audit."),
            "family_seed_aggregates": aggregate,
            "seed_averaged_video_bootstrap": {
                family: seed_averaged_summary(tests, family, operators, bootstrap_seed)
                for family in families},
            "clean_change_seed_aggregates": changes, "per_seed": per_seed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--dev", nargs="*", type=Path, default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-seeds", default="0,1,2")
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--skip-checkpoint-files", action="store_true",
                        help="For offline validation only; recorded checkpoint hashes still compared.")
    parser.add_argument("--allow-short-run", action="store_true")
    parser.add_argument("--require-corrected", action="store_true",
                        help="Require finalized padding-safe/disjoint-gallery provenance and verify source IDs.")
    args = parser.parse_args()
    expected = {int(s) for s in args.expected_seeds.split(",")}
    groups, dev_groups, audits = {}, {}, []
    for paths, partition, collection in ((args.results, "test", groups), (args.dev, "dev", dev_groups)):
        for path in paths:
            data, audit = verify_result(path, partition, not args.skip_checkpoint_files,
                                        args.allow_short_run, args.require_corrected)
            key = result_group_key(data)
            collection.setdefault(key, {})
            require(data["seed"] not in collection[key], f"duplicate {partition} seed for {key}")
            collection[key][data["seed"]] = data
            audits.append(audit)
    require(set(dev_groups) <= set(groups), "development result has no matching dataset/protocol test")
    for key, seeds in groups.items():
        require(set(seeds) == expected, f"{key}: expected seeds {expected}, got {set(seeds)}")
        if key in dev_groups:
            require(set(dev_groups[key]) == expected, f"{key}: incomplete development seeds")
    output = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "summarizer_sha256": file_sha256(Path(__file__)),
              "bootstrap_replicates": REPLICATES, "bootstrap_seed": args.bootstrap_seed,
              "validation": {"all_requested_runs_complete": True, "files": audits},
              "groups": {key: summarize_group(list(values.values()), dev_groups.get(key, {}), args.bootstrap_seed)
                         for key, values in groups.items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"VALIDATED {len(audits)} completed files; WROTE {args.out}")
    for group, data in output["groups"].items():
        for family, metrics in data["family_seed_aggregates"].items():
            for metric in ("gain_over_identity.typed.risk", "typed_minus_control.noise_neighbor_conflict_delete.risk"):
                if metric in metrics:
                    item = metrics[metric]
                    print(f"{group}/{family} {metric}: mean={item['seed_mean']:+.6f} "
                          f"SD={item['seed_sd']} positive_CIs={item['positive_lower_bounds']}/{item['n_seeds']}")


if __name__ == "__main__":
    main()
