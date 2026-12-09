import numpy as np
import torch

from worldtriage.data.corruptions import CorruptionPipeline
from worldtriage.eval.restoration import restore_batch


def _event(t=1.0, mod="video", dim=4):
    mid = {"video": 0, "audio": 1, "text": 2}[mod]
    return (t, mid, mod, np.arange(dim, dtype=np.float16))


def test_corruption_retains_clean_payload():
    events = [_event(t=float(i)) for i in range(5)]
    pipe = CorruptionPipeline(["noise"], p_apply=1.0, severity=(3, 3),
                              mods=("video",), preserve_clean=True)
    damaged, _ = pipe(events, 16.0, np.random.default_rng(0))
    assert all(len(event) == 7 for event in damaged)
    for original, event in zip(events, damaged):
        assert event[5] == original[0]
        np.testing.assert_array_equal(event[6], original[3])


def test_restore_batch_restores_timestamp_and_content():
    batch = {
        "t": torch.tensor([[2.0, 4.0]]),
        "mod": torch.tensor([[0, 1]]),
        "mask": torch.tensor([[True, True]]),
        "corrupted": torch.tensor([[True, False]]),
        "clean_t": torch.tensor([[1.0, 4.0]]),
        "emb_video": torch.tensor([[[9.0, 9.0], [0.0, 0.0]]]),
        "emb_audio": torch.tensor([[[0.0, 0.0], [3.0, 4.0]]]),
        "emb_text": torch.zeros(1, 2, 2),
        "clean_emb_video": torch.tensor([[[1.0, 2.0], [0.0, 0.0]]]),
        "clean_emb_audio": torch.tensor([[[0.0, 0.0], [3.0, 4.0]]]),
        "clean_emb_text": torch.zeros(1, 2, 2),
    }
    restored = restore_batch(batch)
    assert restored["t"].tolist() == [[1.0, 4.0]]
    assert restored["emb_video"][0, 0].tolist() == [1.0, 2.0]
    assert batch["emb_video"][0, 0].tolist() == [9.0, 9.0]


def test_restore_batch_resorts_delayed_events():
    batch = {
        "t": torch.tensor([[1.0, 3.0, 4.0]]),
        "mod": torch.tensor([[1, 0, 1]]),
        "mask": torch.tensor([[True, True, True]]),
        "corrupted": torch.tensor([[False, True, False]]),
        "clean_t": torch.tensor([[1.0, 2.0, 4.0]]),
    }
    for name in ("video", "audio", "text"):
        batch[f"emb_{name}"] = torch.zeros(1, 3, 2)
        batch[f"clean_emb_{name}"] = torch.zeros(1, 3, 2)
    batch["emb_video"][0, 1] = torch.tensor([9.0, 9.0])
    batch["clean_emb_video"][0, 1] = torch.tensor([2.0, 2.0])
    # Put the delayed event after a clean event in arrival order.
    batch["t"] = torch.tensor([[1.0, 4.0, 3.0]])
    batch["clean_t"] = torch.tensor([[1.0, 2.0, 3.0]])
    restored = restore_batch(batch)
    assert restored["t"].tolist() == [[1.0, 2.0, 3.0]]
    assert restored["emb_video"][0, 1].tolist() == [2.0, 2.0]
