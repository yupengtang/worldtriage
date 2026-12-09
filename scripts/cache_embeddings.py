#!/usr/bin/env python3
"""Encode EPIC videos into per-video parquet event tables with frozen encoders.

Per video we emit one row per event:
  t (float, seconds), modality (str), emb (fp16 list), plus label columns.

Visual : V-JEPA2 ViT-L, 64-frame windows decoded at 16 fps (4.0 s span),
         hop 1.0 s, mean-pooled patch tokens (1024-d).
Audio  : AST (AudioSet), 2 s windows, hop 1 s, CLS token (768-d).
Text   : MiniLM sentence embedding of each narration at its timestamp (384-d).

Labels (no embedding): EPIC-100 action segments (verb/noun class) and
Epic-Sounds segments (44 classes) are stored as separate event rows so the
dataloader can build supervision without touching raw video again.

Usage (one task of a job array):
  python cache_embeddings.py --videos P01_02,P01_03 --out CACHE_DIR
"""
import argparse
import csv
import os
import shutil
import subprocess

import numpy as np
import torch
from worldtriage.paths import ANNO as EPIC_ANNOTATIONS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNO = str(EPIC_ANNOTATIONS)
SOUND = os.path.join(REPO, "third_party", "epic-sounds-annotations")

VJEPA = "facebook/vjepa2-vitl-fpc64-256"
AST = "MIT/ast-finetuned-audioset-10-10-0.4593"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"

DECODE_FPS = 16
VIS_WIN = 64          # frames per V-JEPA2 clip
VIS_HOP = 16          # frames between clip starts (1.0 s)
AUD_SR = 16000
AUD_WIN = 2.0
AUD_HOP = 1.0


def ffmpeg_executable():
    """Use the system binary or the environment's portable fallback."""
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def ts2sec(ts):
    parts = str(ts).split(":")
    if len(parts) != 3:
        return None  # EPIC has narrations with missing timestamps
    h, m, s = parts
    return int(h) * 3600 + int(m) * 60 + float(s)


def load_annotations(video_id):
    """Return (narrations, actions, sounds) event lists for one video."""
    narr, act = [], []
    for split in ("train", "validation"):
        path = os.path.join(ANNO, f"EPIC_100_{split}.csv")
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["video_id"] != video_id:
                    continue
                nt = ts2sec(row["narration_timestamp"])
                st, et = ts2sec(row["start_timestamp"]), ts2sec(row["stop_timestamp"])
                if nt is not None:
                    narr.append((nt, row["narration"]))
                if st is not None and et is not None:
                    act.append((st, et, int(row["verb_class"]),
                                int(row["noun_class"]), split))
    snd = []
    for split in ("train", "validation"):
        path = os.path.join(SOUND, f"EPIC_Sounds_{split}.csv")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["video_id"] != video_id:
                    continue
                st, et = ts2sec(row["start_timestamp"]), ts2sec(row["stop_timestamp"])
                if st is not None and et is not None:
                    snd.append((st, et, int(row["class_id"])))
    return narr, act, snd


def decode_video_frames(path, fps=DECODE_FPS, size=256):
    """Yield (t_start_sec, frames uint8 [T,H,W,3]) in ~30 s chunks via ffmpeg."""
    cmd = [ffmpeg_executable(), "-nostdin", "-v", "error", "-i", path,
           "-vf", f"fps={fps},scale={size}:{size}",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    frame_bytes = size * size * 3
    chunk_frames = fps * 30
    idx = 0
    while True:
        buf = proc.stdout.read(frame_bytes * chunk_frames)
        if not buf:
            break
        n = len(buf) // frame_bytes
        arr = np.frombuffer(buf[: n * frame_bytes], dtype=np.uint8)
        arr = arr.reshape(n, size, size, 3)
        yield idx / fps, arr
        idx += n
    proc.wait()


def extract_audio(path, tmpdir):
    wav = os.path.join(tmpdir, os.path.basename(path) + ".wav")
    subprocess.run([ffmpeg_executable(), "-nostdin", "-v", "error", "-y", "-i", path,
                    "-ac", "1", "-ar", str(AUD_SR), wav], check=True)
    import soundfile as sf
    data, sr = sf.read(wav, dtype="float32")
    os.remove(wav)
    return data


class Encoders:
    def __init__(self, device):
        from transformers import (AutoModel, AutoVideoProcessor,
                                  ASTFeatureExtractor, ASTModel,
                                  AutoTokenizer)
        self.device = device
        self.vjepa = AutoModel.from_pretrained(VJEPA, dtype=torch.bfloat16).to(device).eval()
        self.vproc = AutoVideoProcessor.from_pretrained(VJEPA)
        self.ast = ASTModel.from_pretrained(AST, dtype=torch.bfloat16).to(device).eval()
        self.astfe = ASTFeatureExtractor.from_pretrained(AST)
        self.minilm = AutoModel.from_pretrained(MINILM).to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(MINILM)

    @torch.no_grad()
    def video(self, clips_uint8):
        """clips_uint8: [B, T, H, W, 3] -> [B, 1024]"""
        inp = self.vproc([list(c) for c in clips_uint8], return_tensors="pt")
        pix = inp["pixel_values_videos"].to(self.device, torch.bfloat16)
        out = self.vjepa(pixel_values_videos=pix)
        return out.last_hidden_state.mean(1).float().cpu()

    @torch.no_grad()
    def audio(self, wav_segments):
        """list of 1-D float32 arrays -> [B, 768]"""
        inp = self.astfe(wav_segments, sampling_rate=AUD_SR, return_tensors="pt")
        iv = inp["input_values"].to(self.device, torch.bfloat16)
        out = self.ast(input_values=iv)
        return out.last_hidden_state[:, 0].float().cpu()

    @torch.no_grad()
    def text(self, sentences):
        inp = self.tok(sentences, padding=True, truncation=True,
                       return_tensors="pt").to(self.device)
        out = self.minilm(**inp).last_hidden_state
        mask = inp["attention_mask"].unsqueeze(-1)
        emb = (out * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(emb, dim=-1).float().cpu()


def encode_video(video_path, video_id, enc, out_dir, tmpdir, vis_bs=16):
    rows = []  # dicts: t, modality, emb (list or None), label fields

    # ---- visual ----
    tail = None       # leftover frames from previous chunk
    tail_t0 = 0.0
    pend_clips, pend_t = [], []

    def flush(force=False):
        while len(pend_clips) >= vis_bs or (force and pend_clips):
            batch = pend_clips[:vis_bs]
            ts = pend_t[:vis_bs]
            del pend_clips[:vis_bs], pend_t[:vis_bs]
            embs = enc.video(np.stack(batch))
            for t, e in zip(ts, embs):
                rows.append(dict(t=float(t), modality="video",
                                 emb=e.half().numpy().tolist()))

    for t0, frames in decode_video_frames(video_path):
        if tail is not None:
            frames = np.concatenate([tail, frames], 0)
            t0 = tail_t0
        i = 0
        while i + VIS_WIN <= len(frames):
            pend_clips.append(frames[i:i + VIS_WIN])
            pend_t.append(t0 + (i + VIS_WIN / 2) / DECODE_FPS)
            i += VIS_HOP
        tail = frames[i:]
        tail_t0 = t0 + i / DECODE_FPS
        flush()
    flush(force=True)

    # ---- audio ----
    wav = extract_audio(video_path, tmpdir)
    seg_len = int(AUD_WIN * AUD_SR)
    hop = int(AUD_HOP * AUD_SR)
    segs, ts = [], []
    for s in range(0, max(len(wav) - seg_len, 1), hop):
        segs.append(wav[s:s + seg_len])
        ts.append((s + seg_len / 2) / AUD_SR)
    for i in range(0, len(segs), 32):
        embs = enc.audio(segs[i:i + 32])
        for t, e in zip(ts[i:i + 32], embs):
            rows.append(dict(t=float(t), modality="audio",
                             emb=e.half().numpy().tolist()))

    # ---- text + labels ----
    narr, act, snd = load_annotations(video_id)
    if narr:
        embs = enc.text([n for _, n in narr])
        for (t, txt), e in zip(narr, embs):
            rows.append(dict(t=float(t), modality="text",
                             emb=e.half().numpy().tolist(), text=txt))
    for t0, t1, vc, nc, split in act:
        rows.append(dict(t=float(t0), modality="action_start", t_end=float(t1),
                         verb_class=vc, noun_class=nc, split=split))
    for t0, t1, cid in snd:
        rows.append(dict(t=float(t0), modality="sound_event", t_end=float(t1),
                         sound_class=cid))

    import pandas as pd
    df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, f".{video_id}.parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, os.path.join(out_dir, f"{video_id}.parquet"))
    return len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True,
                    help="comma-separated video ids, e.g. P01_02,P01_03")
    ap.add_argument("--video-root", default="data/raw/videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmpdir", default=os.environ.get("TMPDIR", "/tmp"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = Encoders(device)
    for vid in args.videos.split(","):
        dest = os.path.join(args.out, f"{vid}.parquet")
        if os.path.exists(dest):
            print(f"{vid} cached-already", flush=True)
            continue
        pid = vid.split("_")[0]
        path = os.path.join(args.video_root, pid, f"{vid}.MP4")
        if not os.path.exists(path) or os.path.exists(path + ".progress"):
            print(f"{vid} SKIP-not-downloaded", flush=True)
            continue
        import time
        t0 = time.time()
        n = encode_video(path, vid, enc, args.out, args.tmpdir)
        print(f"{vid} ok {n} events {time.time()-t0:.0f}s", flush=True)
    print("TASK_DONE", flush=True)


if __name__ == "__main__":
    main()
