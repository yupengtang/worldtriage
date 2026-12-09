from types import SimpleNamespace

from worldtriage.data.events import source_video_ids
from worldtriage.eval.sampling import (
    split_video_ids,
    video_balanced_indices,
    video_ids_for_indices,
)


def test_source_video_ids_reads_cache_manifest(tmp_path):
    (tmp_path / "test.txt").write_text("clip_a\nclip_b\n")
    assert source_video_ids(str(tmp_path), "ave", "test") == [
        "clip_a", "clip_b"]


def test_balanced_indices_cover_videos_before_repeating():
    class Dataset:
        videos = [SimpleNamespace(video_id="a"), SimpleNamespace(video_id="b")]
        index = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

        def __len__(self):
            return len(self.index)

    dataset = Dataset()
    indices = video_balanced_indices(dataset, 4, seed=0)
    ids = video_ids_for_indices(dataset, indices)
    assert set(ids[:2]) == {"a", "b"}
    assert ids.count("a") == 2 and ids.count("b") == 2


def test_video_partition_is_disjoint_and_exhaustive():
    videos = [f"v{i}" for i in range(11)]
    dev = split_video_ids(videos, "dev", seed=17)
    test = split_video_ids(videos, "test", seed=17)
    assert set(dev).isdisjoint(test)
    assert set(dev) | set(test) == set(videos)
    assert split_video_ids(videos, "dev", seed=17) == dev
