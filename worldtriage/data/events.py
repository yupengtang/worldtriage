"""Event-stream dataset over cached per-video parquet tables.

A sample is a window of `window_s` seconds from one video:
  observation events (video/audio/text embeddings) inside the window, plus
  action-segment events, and future targets for each horizon:
    - future video/audio latents at t_end + h (nearest cached event)
    - sound-event multilabels and verb multilabels in (t_end, t_end + h]
Corruptions are applied on-the-fly by `worldtriage.data.corruptions`.
"""
import bisect
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MODS = {"video": 0, "audio": 1, "text": 2}
EMB_DIM = {"video": 1024, "audio": 768, "text": 384}
N_VERBS = 97
N_SOUNDS = 44


class VideoEvents:
    """In-memory view of one video's parquet: per-modality time-sorted arrays."""

    def __init__(self, path):
        df = pd.read_parquet(path)
        self.video_id = os.path.basename(path).split(".")[0]
        self.t_max = float(df["t"].max()) if len(df) else 0.0
        self.obs = {}
        for mod in MODS:
            sub = df[df["modality"] == mod]
            if len(sub):
                self.obs[mod] = (
                    sub["t"].to_numpy(np.float64),
                    np.stack(sub["emb"].to_numpy()).astype(np.float16),
                )
        acts = df[df["modality"] == "action_start"]
        self.actions = (
            acts["t"].to_numpy(np.float64),
            acts["t_end"].to_numpy(np.float64),
            acts["verb_class"].to_numpy(np.int64),
            acts["noun_class"].to_numpy(np.int64),
        ) if len(acts) else (np.zeros(0), np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int64))
        rew = df[df["modality"] == "reward"] if "reward" in df.columns else df[:0]
        self.rewards = (rew["t"].to_numpy(np.float64),
                        rew["reward"].to_numpy(np.float32)) if len(rew) else \
            (np.zeros(0), np.zeros(0, np.float32))
        snd = df[df["modality"] == "sound_event"]
        self.sounds = (
            snd["t"].to_numpy(np.float64),
            snd["t_end"].to_numpy(np.float64),
            snd["sound_class"].to_numpy(np.int64),
        ) if len(snd) else (np.zeros(0), np.zeros(0), np.zeros(0, np.int64))

    def nearest_emb(self, mod, t, tol):
        if mod not in self.obs:
            return None
        ts, embs = self.obs[mod]
        i = bisect.bisect_left(ts, t)
        best, bd = None, tol
        for j in (i - 1, i):
            if 0 <= j < len(ts) and abs(ts[j] - t) <= bd:
                best, bd = j, abs(ts[j] - t)
        return None if best is None else embs[best]

    def labels_in(self, t0, t1):
        verbs = np.zeros(N_VERBS, np.float32)
        a_ts, _, a_verb, _ = self.actions
        for i in range(len(a_ts)):
            if t0 < a_ts[i] <= t1:
                verbs[a_verb[i]] = 1.0
        sounds = np.zeros(N_SOUNDS, np.float32)
        s_ts, s_te, s_cls = self.sounds
        for i in range(len(s_ts)):
            if s_ts[i] <= t1 and s_te[i] > t0:  # overlaps window
                sounds[s_cls[i]] = 1.0
        return verbs, sounds


class EventWindowDataset(Dataset):
    def __init__(self, cache_dir, video_ids, window_s=16.0, horizons=(1, 2, 4, 8),
                 max_events=96, stride_s=8.0, corruption=None, seed=0,
                 latent_tol=1.0, keep_every=1, return_clean=False):
        self.window_s, self.horizons = window_s, tuple(horizons)
        self.keep_every = int(keep_every)   # thin the stream: evidence density
        self.max_events, self.latent_tol = max_events, latent_tol
        self.corruption = corruption
        self.return_clean = bool(return_clean)
        self.videos, self.index = [], []
        for vid in video_ids:
            p = os.path.join(cache_dir, f"{vid}.parquet")
            if not os.path.exists(p):
                continue
            v = VideoEvents(p)
            usable = v.t_max - window_s - max(self.horizons) - 1.0
            if usable <= 0:
                continue
            k = len(self.videos)
            self.videos.append(v)
            n = max(1, int(usable // stride_s))
            self.index += [(k, i * stride_s) for i in range(n)]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        vi, t0 = self.index[idx]
        v = self.videos[vi]
        t1 = t0 + self.window_s

        events = []  # (t, mod_id, emb)
        for mod, (ts, embs) in v.obs.items():
            lo, hi = np.searchsorted(ts, [t0, t1])
            for j in range(lo, hi):
                events.append((float(ts[j] - t0), MODS[mod], mod, embs[j]))
        # action events as conditioning: verb/noun ids at their start times
        a_ts, a_te, a_verb, a_noun = v.actions
        lo, hi = np.searchsorted(a_ts, [t0, t1])
        actions = [(float(a_ts[j] - t0), int(a_verb[j]), int(a_noun[j]))
                   for j in range(lo, hi)]

        if self.keep_every > 1:
            per_mod, kept = {}, []
            for e in sorted(events, key=lambda x: x[0]):
                i = per_mod.get(e[2], 0)
                per_mod[e[2]] = i + 1
                if i % self.keep_every == 0:
                    kept.append(e)
            events = kept or events[:1]
        if self.corruption is not None:
            events, corr_meta = self.corruption(events, self.window_s, self.rng)
        else:
            corr_meta = {}
        events.sort(key=lambda e: e[0])
        if len(events) > self.max_events:
            keep = sorted(self.rng.choice(len(events), self.max_events, replace=False))
            events = [events[i] for i in keep]

        n = len(events)
        out = {
            "t": torch.zeros(self.max_events),
            "mod": torch.full((self.max_events,), -1, dtype=torch.long),
            "mask": torch.zeros(self.max_events, dtype=torch.bool),
            "corrupted": torch.zeros(self.max_events, dtype=torch.bool),
        }
        for m, d in EMB_DIM.items():
            out[f"emb_{m}"] = torch.zeros(self.max_events, d)
            if self.return_clean:
                out[f"clean_emb_{m}"] = torch.zeros(self.max_events, d)
        if self.return_clean:
            out["clean_t"] = torch.zeros(self.max_events)
        for i, ev in enumerate(events):
            t, mid, mod, emb = ev[0], ev[1], ev[2], ev[3]
            out["t"][i] = t
            out["mod"][i] = mid
            out["mask"][i] = True
            out["corrupted"][i] = bool(ev[4]) if len(ev) > 4 else False
            out[f"emb_{mod}"][i] = torch.from_numpy(emb.astype(np.float32))
            if self.return_clean:
                clean_t = ev[5] if len(ev) > 5 else t
                clean_emb = ev[6] if len(ev) > 6 else emb
                out["clean_t"][i] = clean_t
                out[f"clean_emb_{mod}"][i] = torch.from_numpy(
                    clean_emb.astype(np.float32))

        # actions (conditioning)
        max_act = 24
        out["act_t"] = torch.zeros(max_act)
        out["act_verb"] = torch.full((max_act,), -1, dtype=torch.long)
        out["act_noun"] = torch.full((max_act,), -1, dtype=torch.long)
        out["act_mask"] = torch.zeros(max_act, dtype=torch.bool)
        for i, (t, vb, nn_) in enumerate(actions[:max_act]):
            out["act_t"][i], out["act_verb"][i], out["act_noun"][i] = t, vb, nn_
            out["act_mask"][i] = True

        # future targets, anchored at window end (absolute video time t1)
        H = len(self.horizons)
        out["fut_video"] = torch.zeros(H, EMB_DIM["video"])
        out["fut_video_ok"] = torch.zeros(H, dtype=torch.bool)
        out["fut_audio"] = torch.zeros(H, EMB_DIM["audio"])
        out["fut_audio_ok"] = torch.zeros(H, dtype=torch.bool)
        out["fut_verbs"] = torch.zeros(H, N_VERBS)
        out["fut_sounds"] = torch.zeros(H, N_SOUNDS)
        for hi_, h in enumerate(self.horizons):
            ev = v.nearest_emb("video", t1 + h, self.latent_tol)
            if ev is not None:
                out["fut_video"][hi_] = torch.from_numpy(ev.astype(np.float32))
                out["fut_video_ok"][hi_] = True
            ea = v.nearest_emb("audio", t1 + h, self.latent_tol)
            if ea is not None:
                out["fut_audio"][hi_] = torch.from_numpy(ea.astype(np.float32))
                out["fut_audio_ok"][hi_] = True
            vb, sd = v.labels_in(t1, t1 + h)
            out["fut_verbs"][hi_] = torch.from_numpy(vb)
            out["fut_sounds"][hi_] = torch.from_numpy(sd)

        # per-step future actions + rewards for action-conditioned imagination
        T_im = 3
        out["fut_act_seq"] = torch.full((T_im,), -1, dtype=torch.long)
        out["fut_step_reward"] = torch.zeros(T_im)
        out["fut_step_ok"] = torch.zeros(T_im, dtype=torch.bool)
        a_ts2, _, a_verb2, _ = v.actions
        r_ts0, r_vals0 = v.rewards
        if len(r_ts0):
            for k in range(T_im):
                lo_a, hi_a = t1 + k, t1 + k + 1
                am = (a_ts2 >= lo_a) & (a_ts2 < hi_a)
                rm = (r_ts0 >= lo_a) & (r_ts0 < hi_a)
                if am.any() and rm.any():
                    out["fut_act_seq"][k] = int(a_verb2[am.argmax()])
                    out["fut_step_reward"][k] = float(r_vals0[rm].sum())
                    out["fut_step_ok"][k] = True
        r_ts, r_vals = v.rewards
        out["fut_reward"] = torch.zeros(H)
        out["fut_reward_ok"] = torch.zeros(H, dtype=torch.bool)
        if len(r_ts):
            for hi_, h in enumerate(self.horizons):
                m = (r_ts > t1) & (r_ts <= t1 + h)
                out["fut_reward"][hi_] = float(r_vals[m].sum())
                out["fut_reward_ok"][hi_] = True
        out["window_end"] = torch.tensor(float(self.window_s))
        out["n_events"] = torch.tensor(n)
        for k_, v_ in corr_meta.items():
            out[f"corr_{k_}"] = torch.tensor(v_)
        return out


def split_videos(anno_dir, split):
    """video ids that appear in EPIC-100 train/validation annotation csv."""
    import csv
    vids = set()
    with open(os.path.join(anno_dir, f"EPIC_100_{split}.csv")) as f:
        for row in csv.DictReader(f):
            vids.add(row["video_id"])
    return sorted(vids)


def source_video_ids(cache_dir, source, split, anno_dir=None):
    """Resolve EPIC annotations or a cache-local split manifest."""
    if str(source) == "epic":
        if anno_dir is None:
            raise ValueError("anno_dir is required for EPIC splits")
        return split_videos(anno_dir, split)
    path = os.path.join(cache_dir, f"{split}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing split manifest: {path}")
    with open(path) as handle:
        return [line.strip() for line in handle if line.strip()]


def observed_modalities(dataset):
    """Modalities that actually occur, in the protocol's canonical order."""
    present = {modality for video in dataset.videos for modality in video.obs}
    return tuple(modality for modality in MODS if modality in present)
