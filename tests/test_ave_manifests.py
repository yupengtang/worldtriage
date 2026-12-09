from scripts.finalize_ave_cache import disjoint_ids


def _write(path, rows):
    path.write_text("".join(f"label&{video_id}&good&0&10\n"
                            for video_id in rows))


def test_ave_manifests_are_unique_and_disjoint(tmp_path):
    metadata = tmp_path / "metadata"
    cache = tmp_path / "cache"
    metadata.mkdir()
    cache.mkdir()
    _write(metadata / "trainSet.txt", ["a", "a", "b", "shared_test"])
    _write(metadata / "valSet.txt", ["c", "shared_val", "b"])
    _write(metadata / "testSet.txt", ["d", "shared_test", "shared_val"])
    for video_id in ("a", "b", "c", "d", "shared_test", "shared_val"):
        (cache / f"{video_id}.parquet").touch()

    splits = disjoint_ids(metadata, cache)

    assert splits["test"] == ["d", "shared_test", "shared_val"]
    assert splits["validation"] == ["c", "b"]
    assert splits["train"] == ["a"]
    assert len(set().union(*(set(ids) for ids in splits.values()))) == 6
