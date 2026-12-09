#!/usr/bin/env python3
"""Write cache-local split manifests for successfully encoded AVE clips."""
import argparse
import os

try:
    from scripts.cache_ave_features import manifest_ids
except ModuleNotFoundError:  # direct execution from scripts/
    from cache_ave_features import manifest_ids


def disjoint_ids(metadata, cache):
    """Return unique, clip-disjoint splits, preserving held-out splits first.

    The public AVE metadata contains repeated YouTube IDs, sometimes assigned to
    different categories or splits.  Embeddings are cached by YouTube ID, so a
    repeated ID denotes the same cached observation and must never cross a split.
    Test takes precedence over validation, then training.
    """
    source_names = {"train": "trainSet.txt", "validation": "valSet.txt",
                    "test": "testSet.txt"}
    raw = {}
    for split, source in source_names.items():
        raw[split] = [video_id for video_id in manifest_ids(
            os.path.join(metadata, source))
            if os.path.exists(os.path.join(cache, f"{video_id}.parquet"))]

    claimed = set()
    result = {}
    for split in ("test", "validation", "train"):
        # dict preserves official file order while removing within-file repeats.
        unique = list(dict.fromkeys(raw[split]))
        result[split] = [video_id for video_id in unique
                         if video_id not in claimed]
        claimed.update(result[split])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--cache", required=True)
    args = parser.parse_args()
    splits = disjoint_ids(args.metadata, args.cache)
    for split in ("train", "validation", "test"):
        target = f"{split}.txt"
        ids = splits[split]
        with open(os.path.join(args.cache, target), "w") as handle:
            handle.write("\n".join(ids) + "\n")
        print(target, len(ids))

    sets = {split: set(ids) for split, ids in splits.items()}
    assert not (sets["train"] & sets["validation"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["validation"] & sets["test"])


if __name__ == "__main__":
    main()
