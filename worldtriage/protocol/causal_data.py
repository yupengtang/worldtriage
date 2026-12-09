"""Strict feature-availability control for the cached WorldTriage experiments.

This isolated paired module never rewrites a cache or a checkpoint.  The
published cache records clip centers, not observation availability.  Video uses
64 decoded frames at 16 fps: center c means frame times c-2,...,c+31/16.
Audio uses a two-second raw waveform crop [c-1,c+1).  We conservatively declare
availability at c+2 and c+1, respectively (excluding encoder compute latency).

The causal dataset retains centers as measurement timestamps, separately gates
raw-support availability <= cutoff, and keeps the base loader's half-open
measurement-time context [window_start, cutoff). Future targets retain their
original center-based horizons and nearest-neighbor selection, but are valid
only when their *entire* raw support starts at or after cutoff.  In particular,
the one-second video target is masked, not silently moved to a later horizon.
This is a frozen-checkpoint protocol-shift control, not causal retraining.

IMPORTANT: FixedGalleryRisk.fit ignores target-validity masks.  A caller using
this dataset must collect gallery features through fut_{mod}[fut_{mod}_ok]
instead of using that unmodified fit method.
"""

import argparse
import copy
import json

import numpy as np
import torch

from worldtriage.data.events import EventWindowDataset


HALF_SUPPORT_SECONDS = {"video": 2.0, "audio": 1.0, "text": 0.0}
VIDEO_LAST_FRAME_OFFSET_SECONDS = 31.0 / 16.0


def feature_support(centers, modality):
    """Return conservative raw-support start/end for cached feature centers."""
    half = HALF_SUPPORT_SECONDS[modality]
    center = np.asarray(centers, dtype=np.float64)
    return center - half, center + half


def nearest_center_index(centers, requested_center, tolerance):
    """Match VideoEvents.nearest_emb, including its later-event tie break."""
    insertion = int(np.searchsorted(centers, requested_center, side="left"))
    best, distance = None, float(tolerance)
    for index in (insertion - 1, insertion):
        if 0 <= index < len(centers):
            candidate_distance = abs(float(centers[index]) - requested_center)
            if candidate_distance <= distance:
                best, distance = index, candidate_distance
    return best


class CausalEventWindowDataset(EventWindowDataset):
    """Drop-in dataset with availability-gated inputs and disjoint targets.

    Original video IDs and window indices are retained, so video-balanced
    sampling matches the original dataset.  Embedding arrays are shared without
    mutation; only per-window observation views are filtered. Text annotations and
    action conditioning retain the original recorded-time convention; this
    control corrects the audiovisual feature supports specifically.
    """

    protocol = "causal"

    def __getitem__(self, index):
        video_index, start = self.index[index]
        video = self.videos[video_index]
        cutoff = float(start + self.window_s)
        # Filter BEFORE corruption and routing. A shallow per-sample view avoids
        # changing shared VideoEvents or banks and is safe for worker processes.
        # Keep center timestamps: they denote measurement time, while the whole
        # window's decision is issued only after every accepted feature is ready.
        window_video = copy.copy(video)
        window_video.obs = {}
        latest = float(start)
        removed_counts = {}
        for name, (centers, embeddings) in video.obs.items():
            lo, hi = np.searchsorted(centers, [start, cutoff])
            accepted_centers = centers[lo:hi]
            _, availability = feature_support(accepted_centers, name)
            allowed = availability <= cutoff
            window_video.obs[name] = (accepted_centers[allowed], embeddings[lo:hi][allowed])
            removed_counts[name] = int((~allowed).sum())
            if allowed.any():
                latest = max(latest, float(availability[allowed].max()))
        window_dataset = copy.copy(self)
        window_dataset.videos = list(self.videos)
        window_dataset.videos[video_index] = window_video
        # Ordinary corruption/packing/auxiliary-label logic sees only available
        # observations. Its temporary future fields are replaced before return.
        sample = EventWindowDataset.__getitem__(window_dataset, index)
        sample["causal_cutoff"] = torch.tensor(cutoff, dtype=torch.float64)
        sample["causal_window_start"] = torch.tensor(start, dtype=torch.float64)
        for name in ("video", "audio"):
            sample[f"causal_context_removed_{name}"] = torch.tensor(
                removed_counts.get(name, 0), dtype=torch.int64)
        if latest > cutoff:
            raise AssertionError("context raw support extends beyond cutoff")
        sample["causal_latest_context_availability"] = torch.tensor(
            latest, dtype=torch.float64)

        for name in ("video", "audio"):
            sample[f"fut_{name}"].zero_()
            sample[f"fut_{name}_ok"].zero_()
            for field in ("center", "start", "end"):
                sample[f"causal_fut_{name}_{field}"] = torch.full(
                    (len(self.horizons),), float("nan"), dtype=torch.float64)
            if name not in video.obs:
                continue
            centers, embeddings = video.obs[name]
            for horizon_index, horizon in enumerate(self.horizons):
                nearest = nearest_center_index(
                    centers, cutoff + horizon, self.latent_tol)
                if nearest is None:
                    continue
                center = float(centers[nearest])
                support_start, support_end = feature_support(center, name)
                for field, value in (("center", center),
                                     ("start", support_start),
                                     ("end", support_end)):
                    sample[f"causal_fut_{name}_{field}"][horizon_index] = float(value)
                if support_start < cutoff:
                    continue
                sample[f"fut_{name}"][horizon_index] = torch.from_numpy(
                    embeddings[nearest].astype(np.float32))
                sample[f"fut_{name}_ok"][horizon_index] = True
        assert_causal_sample(sample)
        return sample


def assert_causal_sample(sample):
    """Validate an unbatched or batched causal sample's recorded boundaries."""
    cutoff = sample["causal_cutoff"]
    latest = sample["causal_latest_context_availability"]
    if not torch.all(latest <= cutoff):
        raise AssertionError("context availability exceeds prediction cutoff")
    for name in ("video", "audio"):
        starts = sample[f"causal_fut_{name}_start"]
        valid = sample[f"fut_{name}_ok"]
        boundary = cutoff.unsqueeze(-1).expand_as(starts)
        if not torch.all(starts[valid] >= boundary[valid]):
            raise AssertionError(f"{name} target overlaps observed raw time")


def make_dataset(cache, ids, window_s=16.0, horizons=(1, 2, 4, 8),
                 stride_s=8.0, seed=41, corruption=None, protocol="legacy",
                 **kwargs):
    """Factory shared with the paired-mask paired evaluator."""
    if protocol not in {"legacy", "causal"}:
        raise ValueError(f"unknown feature protocol: {protocol}")
    dataset_class = (CausalEventWindowDataset if protocol == "causal"
                     else EventWindowDataset)
    return dataset_class(cache, ids, window_s=window_s, horizons=horizons,
                         stride_s=stride_s, seed=seed, corruption=corruption,
                         **kwargs)


def audit_raw_timing(dataset, limit=None):
    """Measure published center-timing exposure on fixed raw-cache windows.

    This reads timestamp arrays directly and does not consume corruption RNG.
    It accepts either dataset class and reports identical original-cache facts.
    """
    indices = dataset.index if limit is None else dataset.index[:limit]
    result = {"windows": len(indices), "context_events": {},
              "context_events_after_cutoff": {}, "max_lookahead_seconds": {},
              "future_targets": {}, "future_targets_start_before_cutoff": {}}
    for name in ("video", "audio"):
        count, late, max_late = 0, 0, 0.0
        target_count = [0] * len(dataset.horizons)
        overlap_count = [0] * len(dataset.horizons)
        for video_index, start in indices:
            video = dataset.videos[video_index]
            observations = getattr(video, "causal_center_obs", video.obs)
            if name not in observations:
                continue
            centers, _ = observations[name]
            cutoff = float(start + dataset.window_s)
            lo, hi = np.searchsorted(centers, [start, cutoff])
            _, ends = feature_support(centers[lo:hi], name)
            count += len(ends)
            late += int(np.count_nonzero(ends > cutoff))
            if len(ends):
                max_late = max(max_late, float((ends - cutoff).max()))
            for horizon_index, horizon in enumerate(dataset.horizons):
                nearest = nearest_center_index(
                    centers, cutoff + horizon, dataset.latent_tol)
                if nearest is not None:
                    target_count[horizon_index] += 1
                    target_start, _ = feature_support(centers[nearest], name)
                    overlap_count[horizon_index] += int(target_start < cutoff)
        result["context_events"][name] = count
        result["context_events_after_cutoff"][name] = late
        result["max_lookahead_seconds"][name] = max_late
        result["future_targets"][name] = target_count
        result["future_targets_start_before_cutoff"][name] = overlap_count
    result["horizons"] = list(dataset.horizons)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--ids", required=True, help="comma-separated source IDs")
    parser.add_argument("--window", type=float, default=16.0)
    parser.add_argument("--horizons", default="1,2,4,8")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    dataset = make_dataset(args.cache, args.ids.split(","), window_s=args.window,
                           horizons=tuple(float(x) for x in args.horizons.split(",")),
                           protocol="causal")
    diagnostic = audit_raw_timing(dataset, args.limit)
    diagnostic["causal_windows_checked"] = min(len(dataset), args.limit)
    diagnostic["causal_valid_targets"] = {"video": 0, "audio": 0}
    for index in range(diagnostic["causal_windows_checked"]):
        sample = dataset[index]
        assert_causal_sample(sample)
        for name in ("video", "audio"):
            diagnostic["causal_valid_targets"][name] += int(
                sample[f"fut_{name}_ok"].sum())
    print(json.dumps(diagnostic, indent=2))


if __name__ == "__main__":
    main()
