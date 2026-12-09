import numpy as np
import pandas as pd

from worldtriage.data.events import EventWindowDataset, observed_modalities


def test_short_clip_uses_requested_horizons(tmp_path):
    rows = []
    for t in range(1, 10):
        rows.append({"t": float(t), "modality": "video",
                     "emb": np.zeros(1024, dtype=np.float16)})
        rows.append({"t": float(t), "modality": "audio",
                     "emb": np.zeros(768, dtype=np.float16)})
    pd.DataFrame(rows).to_parquet(tmp_path / "clip.parquet")

    short = EventWindowDataset(tmp_path, ["clip"], window_s=4,
                               horizons=(1, 2), stride_s=8)
    default = EventWindowDataset(tmp_path, ["clip"], window_s=4,
                                 stride_s=8)

    assert len(short) == 1
    assert len(default) == 0
    sample = short[0]
    assert sample["fut_video_ok"].tolist() == [True, True]
    assert sample["fut_audio_ok"].tolist() == [True, True]
    assert observed_modalities(short) == ("video", "audio")
