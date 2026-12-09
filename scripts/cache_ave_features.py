#!/usr/bin/env python3
"""Cache AVE clips with the same frozen V-JEPA2 and AST encoders as EPIC."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from scripts.cache_embeddings import (AUD_HOP, AUD_SR, AUD_WIN, DECODE_FPS,
                                          VIS_HOP, VIS_WIN, Encoders,
                                          decode_video_frames, extract_audio)
except ModuleNotFoundError:  # direct execution from scripts/
    from cache_embeddings import (AUD_HOP, AUD_SR, AUD_WIN, DECODE_FPS,
                                  VIS_HOP, VIS_WIN, Encoders,
                                  decode_video_frames, extract_audio)


def manifest_ids(path):
    ids = []
    with open(path) as handle:
        for line in handle:
            if not line.strip() or line.startswith("Category&"):
                continue
            fields = line.rstrip().split("&")
            if len(fields) >= 2:
                ids.append(fields[1])
    return ids


def encode_clip(path, video_id, enc, out_dir, tmpdir):
    rows, clips, times = [], [], []
    for t0, frames in decode_video_frames(str(path)):
        for start in range(0, max(0, len(frames) - VIS_WIN + 1), VIS_HOP):
            clips.append(frames[start:start + VIS_WIN])
            times.append(t0 + (start + VIS_WIN / 2) / DECODE_FPS)
    for start in range(0, len(clips), 16):
        embeddings = enc.video(np.stack(clips[start:start + 16]))
        for t, embedding in zip(times[start:start + 16], embeddings):
            rows.append({"t": float(t), "modality": "video",
                         "emb": embedding.half().numpy().tolist()})

    wav = extract_audio(str(path), tmpdir)
    length, hop = int(AUD_WIN * AUD_SR), int(AUD_HOP * AUD_SR)
    starts = list(range(0, max(len(wav) - length, 1), hop))
    segments = [wav[start:start + length] for start in starts]
    for start in range(0, len(segments), 32):
        embeddings = enc.audio(segments[start:start + 32])
        for sample, embedding in zip(starts[start:start + 32], embeddings):
            rows.append({"t": (sample + length / 2) / AUD_SR,
                         "modality": "audio",
                         "emb": embedding.half().numpy().tolist()})
    if not rows:
        raise RuntimeError(f"no decodable events: {path}")
    frame = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    os.makedirs(out_dir, exist_ok=True)
    temporary = os.path.join(out_dir, f".{video_id}.parquet.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, os.path.join(out_dir, f"{video_id}.parquet"))
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--video-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--tmpdir", default=os.environ.get("TMPDIR", "/tmp"))
    args = parser.parse_args()

    wanted = manifest_ids(args.manifest)[args.shard::args.num_shards]
    paths = {path.stem: path for path in Path(args.video_root).rglob("*")
             if path.suffix.lower() in (".mp4", ".avi", ".mkv", ".webm")}
    encoder = Encoders("cuda" if torch.cuda.is_available() else "cpu")
    for index, video_id in enumerate(wanted, 1):
        destination = os.path.join(args.out, f"{video_id}.parquet")
        if os.path.exists(destination):
            continue
        path = paths.get(video_id)
        if path is None:
            print(f"{video_id} missing", flush=True)
            continue
        try:
            count = encode_clip(path, video_id, encoder, args.out, args.tmpdir)
            print(f"{index}/{len(wanted)} {video_id} {count} events", flush=True)
        except Exception as error:
            print(f"{index}/{len(wanted)} {video_id} ERROR {error}", flush=True)


if __name__ == "__main__":
    main()
