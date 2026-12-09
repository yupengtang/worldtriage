"""Deterministic video-balanced sampling for overlapping-window evaluation."""
from collections import defaultdict

import numpy as np


def split_video_ids(video_ids, partition="all", dev_fraction=0.5, seed=0):
    """Make a deterministic, disjoint development/test split by video."""
    videos = sorted(set(video_ids))
    if partition == "all":
        return videos
    if partition not in ("dev", "test"):
        raise ValueError(f"unknown partition: {partition}")
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError("dev_fraction must lie strictly between zero and one")
    rng = np.random.default_rng(seed)
    rng.shuffle(videos)
    cut = max(1, min(len(videos) - 1, int(round(dev_fraction * len(videos)))))
    chosen = videos[:cut] if partition == "dev" else videos[cut:]
    return sorted(chosen)


def video_balanced_indices(dataset, n, seed=0):
    """Round-robin windows across videos instead of taking one long video first."""
    groups = defaultdict(list)
    for index, (video_index, _) in enumerate(dataset.index):
        groups[dataset.videos[video_index].video_id].append(index)
    rng = np.random.default_rng(seed)
    videos = sorted(groups)
    rng.shuffle(videos)
    for video in videos:
        rng.shuffle(groups[video])
    selected, round_index = [], 0
    while len(selected) < min(n, len(dataset)):
        added = False
        for video in videos:
            if round_index < len(groups[video]):
                selected.append(groups[video][round_index])
                added = True
                if len(selected) >= n:
                    break
        if not added:
            break
        round_index += 1
    return selected


def video_ids_for_indices(dataset, indices):
    return [dataset.videos[dataset.index[index][0]].video_id for index in indices]
