"""Generate a tiny synthetic cache shaped like the real one for smoke tests."""
import os
import sys

import numpy as np
import pandas as pd

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
DIM = {"video": 1024, "audio": 768, "text": 384}

for vid in ["P01_01", "P01_02", "P02_101", "P04_01", "P22_07", "P01_11", "P01_12"]:
    rows = []
    T = 120.0
    phase = rng.uniform(0, 6.28, 8)
    for t in np.arange(2.0, T, 1.0):
        base = np.sin(0.05 * t + phase[:8]).repeat(128)
        for mod in ("video", "audio"):
            emb = (base[: DIM[mod]] + 0.1 * rng.normal(size=DIM[mod])).astype(np.float16)
            rows.append(dict(t=float(t + rng.uniform(-0.2, 0.2)), modality=mod,
                             emb=emb.tolist()))
    for t in np.arange(5.0, T, 7.0):
        emb = rng.normal(size=DIM["text"]).astype(np.float16)
        rows.append(dict(t=float(t), modality="text", emb=emb.tolist(), text="stir pan"))
    for t in np.arange(3.0, T - 5, 4.0):
        rows.append(dict(t=float(t), modality="action_start", t_end=float(t + 2.5),
                         verb_class=int(rng.integers(97)), noun_class=int(rng.integers(300)),
                         split="train"))
        rows.append(dict(t=float(t + 0.5), modality="sound_event", t_end=float(t + 1.5),
                         sound_class=int(rng.integers(44))))
    pd.DataFrame(rows).sort_values("t").to_parquet(os.path.join(out, f"{vid}.parquet"),
                                                   index=False)
print("fake cache written to", out)
