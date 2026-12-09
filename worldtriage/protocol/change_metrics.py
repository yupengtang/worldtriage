"""Prespecified clean-change and auxiliary-task diagnostics for the evaluation.

This module never changes a route or fits a prediction head. A changed action
means a change in the annotated (verb, noun) pair at consecutive, distinct action
start times. Such changes are an observable proxy for real activity changes,
not exhaustive ground truth for all visual state changes. Overlapping actions
are allowed by EPIC annotations, so we do not describe these as isolated states.

Primary clean stratum: video/audio evidence within [0, 2) seconds after an
annotated change. Harder stratum: these events with normalized prior innovation
above their modality's 75th percentile on separate clean development videos.
These choices are fixed before reading test repair effects. All window effects
are paired on the same examples; video-cluster bootstrap must be used upstream.

Auxiliary verb targets are future verb-onset multilabels in this codebase, not
the standard EPIC single-next-action anticipation benchmark. Sound targets
include intervals overlapping the forecast interval and may be ongoing sounds.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F


TRANSITION_RADIUS_SECONDS = 2.0
INNOVATION_QUANTILE = 0.75
MODALITIES = ("video", "audio", "text")


@torch.no_grad()
def prediction_metrics(preds: Mapping[str, torch.Tensor],
                       batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return per-window metrics from an already computed rollout.

``*_top1_hit`` is the number of horizons whose top-scored class is positive;
``*_eligible`` counts horizons with at least one positive. Aggregate the sums
and divide by eligible horizons. Do not average per-window hit fractions, which
would overweight windows with fewer positive horizons. The last-horizon pair
is also exported and can be reported without choosing a horizon post hoc.

BCE is unweighted at evaluation, unlike pos_weight=20 used for training/risk.
These prediction metrics do not cause another model forward pass.
    """
    result: dict[str, torch.Tensor] = {}
    for name in ("verbs", "sounds"):
        logits = preds[name].float()
        target = batch[f"fut_{name}"].float()
        if logits.shape != target.shape or logits.ndim != 3:
            raise ValueError(f"{name}: expected matching [batch,horizon,class] tensors")
        eligible = target.gt(0).any(-1)
        hit = target.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1).gt(0)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        brier = (logits.sigmoid() - target).square()
        result[f"{name}_bce"] = bce.mean((1, 2))
        result[f"{name}_brier"] = brier.mean((1, 2))
        result[f"{name}_top1_hit"] = (hit & eligible).float().sum(1)
        result[f"{name}_eligible"] = eligible.float().sum(1)
        result[f"{name}_last_top1_hit"] = (hit[:, -1] & eligible[:, -1]).float()
        result[f"{name}_last_eligible"] = eligible[:, -1].float()
    return result


def action_change_times(actions: Sequence[np.ndarray]) -> np.ndarray:
    """Changed verb/noun pairs at strictly later annotated action starts.

Simultaneous onsets are ambiguous orderings and cannot establish a transition;
we omit all comparisons across tied starts, rather than choose arbitrary rows.
    """
    starts, _, verbs, nouns = [np.asarray(x) for x in actions]
    if not (len(starts) == len(verbs) == len(nouns)):
        raise ValueError("annotation columns have different lengths")
    if len(starts) < 2:
        return np.empty(0, dtype=float)
    order = np.argsort(starts, kind="stable")
    starts, verbs, nouns = starts[order], verbs[order], nouns[order]
    unique, counts = np.unique(starts, return_counts=True)
    tied = set(unique[counts > 1].tolist())
    changed = (verbs[1:] != verbs[:-1]) | (nouns[1:] != nouns[:-1])
    later = starts[1:] > starts[:-1]
    unambiguous = np.asarray([
        a not in tied and b not in tied for a, b in zip(starts[:-1], starts[1:])
    ], dtype=bool)
    return starts[1:][changed & later & unambiguous].astype(float)


def _content_offsets(dataset: Any) -> dict[int, float]:
    """Use declared center-to-availability shifts only when provided by loader."""
    source = getattr(dataset, "content_offsets", {})
    return {mid: float(source.get(mid, source.get(name, 0.0)))
            for mid, name in enumerate(MODALITIES)}


@torch.no_grad()
def clean_batch_metadata(dataset: Any, indices: Sequence[int],
                         batch: Mapping[str, torch.Tensor],
                         world_features: torch.Tensor,
                         noise_mask: torch.Tensor,
                         conflict_mask: torch.Tensor) -> list[dict[str, Any]]:
    """Describe clean windows using annotations and already-computed routes.

Expected ``world_features`` are contextual_features() output; index -3 is the
normalized innovation ((expert_mu-prior_mu)/prior_std)^2 averaged over latent
dimensions (worldtriage/models/core.py:_alpha). All saved event arrays use the valid
observation axis; padded slots and action-conditioning tokens are excluded.

``history_anchored`` counts actually anchor-eligible conflict-selected events.
``cross_change_history_anchored`` further requires a post-change observation
whose same-modality last-unselected anchor precedes the change. These are clean
false interventions by construction; report denominator explicitly. This tests
the anchoring mechanism, not just whether the router raised a flag.
    """
    if len(indices) != batch["mask"].shape[0]:
        raise ValueError("indices must identify exactly the rows of this batch")
    if world_features.shape[:2] != batch["mask"].shape or world_features.shape[-1] < 3:
        raise ValueError("world_features must align with observation event axis")
    if noise_mask.shape != batch["mask"].shape or conflict_mask.shape != batch["mask"].shape:
        raise ValueError("routing masks must align with observation event axis")
    if (batch.get("corrupted", torch.zeros_like(batch["mask"])) & batch["mask"]).any():
        raise ValueError("clean-change diagnostics require uncorrupted observations")

    offsets = _content_offsets(dataset)
    out = []
    for row, dataset_index in enumerate(indices):
        vi, t0 = dataset.index[int(dataset_index)]
        video = dataset.videos[vi]
        changes = action_change_times(video.actions) - float(t0)
        cutoff = float(batch["window_end"][row])
        changes = changes[(changes >= 0.0) & (changes < cutoff)]
        valid = torch.where(batch["mask"][row] & (batch["mod"][row] >= 0)
                            & (batch["mod"][row] < 3))[0]
        mods = batch["mod"][row, valid].cpu().numpy()
        available_t = batch["t"][row, valid].double().cpu().numpy()
        times = available_t - np.asarray([offsets[int(m)] for m in mods])
        innov = world_features[row, valid, -3].double().cpu().numpy()
        noise = noise_mask[row, valid].cpu().numpy().astype(bool)
        conflict = conflict_mask[row, valid].cpu().numpy().astype(bool)
        onset = np.full(len(valid), np.nan)
        if len(changes):
            preceding = np.searchsorted(changes, times, side="right") - 1
            ok = preceding >= 0
            onset[ok] = changes[preceding[ok]]
        after_change = np.isfinite(onset) & ((times - onset) < TRANSITION_RADIUS_SECONDS)
        # Video/audio only for the real-change diagnostic: narration labels are
        # semantically tied to action annotations and would not be independent.
        after_change &= mods < 2
        anchor_eligible = np.zeros(len(valid), dtype=bool)
        cross_change = np.zeros(len(valid), dtype=bool)
        last: dict[int, int] = {}
        for j, mid in enumerate(mods):
            mid = int(mid)
            if conflict[j]:
                if mid in last:
                    anchor_eligible[j] = True
                    cross_change[j] = bool(after_change[j] and times[last[mid]] < onset[j])
            else:
                last[mid] = j
        out.append({
            "dataset_index": int(dataset_index), "video_id": video.video_id,
            "window_start": float(t0), "window_end": float(t0) + cutoff,
            "changed_action_onsets": changes.tolist(),
            "content_offset_by_modality": {MODALITIES[m]: offsets[m] for m in offsets},
            "event_modality": mods.tolist(), "event_content_time": times.tolist(),
            "event_availability_time": available_t.tolist(),
            "innovation": innov.tolist(), "after_changed_action": after_change.tolist(),
            "noise_selected": noise.tolist(), "conflict_selected": conflict.tolist(),
            "history_anchored": anchor_eligible.tolist(),
            "cross_change_history_anchored": cross_change.tolist(),
        })
    return out


def innovation_thresholds(dev_rows: Sequence[Mapping[str, Any]],
                          quantile: float = INNOVATION_QUANTILE) -> dict[str, Any]:
    """Fit descriptive stratification thresholds on clean development events."""
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must lie between zero and one")
    thresholds, counts = {}, {}
    for mid, name in enumerate(MODALITIES[:2]):
        pools = [np.asarray(r["innovation"], dtype=float)[
            np.asarray(r["event_modality"], dtype=int) == mid] for r in dev_rows]
        values = np.concatenate(pools) if pools else np.empty(0)
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError(f"no finite {name} clean-development innovations")
        thresholds[name] = float(np.quantile(values, quantile))
        counts[name] = int(len(values))
    return {"quantile": float(quantile), "thresholds": thresholds,
            "development_event_counts": counts,
            "development_video_ids": sorted({str(r["video_id"]) for r in dev_rows})}


def classify_clean_rows(rows: Sequence[Mapping[str, Any]],
                        fitted: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Derive row membership/counts without looking at any repair risk effect."""
    dev_ids = set(fitted["development_video_ids"])
    if dev_ids.intersection(str(r["video_id"]) for r in rows):
        raise ValueError("clean stratification development and test videos overlap")
    out = []
    for r in rows:
        mods = np.asarray(r["event_modality"], dtype=int)
        innovation = np.asarray(r["innovation"], dtype=float)
        after = np.asarray(r["after_changed_action"], dtype=bool)
        high = np.zeros(len(mods), dtype=bool)
        for mid, name in enumerate(MODALITIES[:2]):
            high |= (mods == mid) & (innovation >= fitted["thresholds"][name])
        anchored = np.asarray(r["history_anchored"], dtype=bool)
        cross = np.asarray(r["cross_change_history_anchored"], dtype=bool)
        noise = np.asarray(r["noise_selected"], dtype=bool)
        conflict = np.asarray(r["conflict_selected"], dtype=bool)
        item: dict[str, Any] = {"dataset_index": r["dataset_index"],
                                "video_id": r["video_id"]}
        for name, selection in (("all_av", mods < 2), ("change", after),
                                ("change_high_innovation", after & high)):
            item[name] = {
                "window_eligible": bool(selection.any()),
                "events": int(selection.sum()),
                "noise_selected": int((noise & selection).sum()),
                "conflict_selected": int((conflict & selection).sum()),
                "history_anchored": int((anchored & selection).sum()),
                "cross_change_history_anchored": int((cross & selection).sum()),
                "window_any_repair": bool(((noise | conflict) & selection).any()),
                "window_history_anchored": bool((anchored & selection).any()),
                "window_cross_change_history_anchored": bool((cross & selection).any()),
            }
        out.append(item)
    return out
