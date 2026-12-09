"""Oracle gate for value-preserving evidence repair.

Deletion throws away both corruption and signal.  Before investing in a learned
repair operator, this diagnostic asks a stricter question: if the corrupted
events could be restored to their pre-corruption timestamp and embedding, would
the frozen world model's downstream risk improve?  A non-positive answer kills
the repair direction; a positive answer measures the headroom available to a
deployable contextual restorer.

The clean payload is diagnostic-only and never enters the model unless selected
by ``restore_batch``.  Risk uses the same fixed gallery and paired stochastic
draws as the intervention evaluation.
"""
import json
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from ..data import corruptions as corr
from ..data.events import (EMB_DIM, EventWindowDataset, observed_modalities,
                           source_video_ids, split_videos)
from ..models.core import Config, EventWorldModel
from ..utils import seed_all
from .intervention import drop_in_place, video_bootstrap
from .risk import FixedGalleryRisk
from .sampling import split_video_ids, video_balanced_indices, video_ids_for_indices
from worldtriage.paths import ANNO as EPIC_ANNOTATIONS

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANNO = str(EPIC_ANNOTATIONS)
FAMILIES = ("delay", "stale", "noise", "conflict")


def restore_batch(batch):
    """Restore every marked observation using diagnostic clean payload."""
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    marked = out["corrupted"] & out["mask"]
    out["t"][marked] = out["clean_t"][marked]
    for name in EMB_DIM:
        x = out[f"emb_{name}"]
        clean = out[f"clean_emb_{name}"]
        mm = marked & (out["mod"] == {"video": 0, "audio": 1, "text": 2}[name])
        x[mm] = clean[mm]
    # Delay corruption changes arrival order.  Restoring timestamps without
    # restoring event order can make the filter process time backwards and
    # turns an oracle into an artifact.  Reorder every event-aligned tensor;
    # action and future-target axes have different lengths and are untouched.
    batch_size, event_slots = out["mask"].shape
    event_keys = [key for key, value in out.items()
                  if torch.is_tensor(value) and value.ndim >= 2
                  and tuple(value.shape[:2]) == (batch_size, event_slots)]
    for row in range(batch_size):
        valid = torch.where(out["mask"][row])[0]
        padded = torch.where(~out["mask"][row])[0]
        # EventWindowDataset constructs modalities in video/audio/text order and
        # uses a stable time sort.  Recreate that canonical tie break after a
        # timestamp restoration; an arbitrary equal-time permutation changes a
        # recurrent filter even when no timestamp was corrupted.
        key = out["t"][row, valid] + out["mod"][row, valid].float() * 1e-5
        order = torch.cat((valid[key.argsort()], padded))
        for key in event_keys:
            out[key][row] = out[key][row, order]
    return out


def delete_marked(batch):
    drops = {b: torch.where(batch["corrupted"][b] & batch["mask"][b])[0].tolist()
             for b in range(batch["mask"].shape[0])}
    return drop_in_place(batch, drops)


def build_bank(base, n=256, seed=0):
    rng = np.random.default_rng(seed)
    bank = []
    for _ in range(n):
        video = base.videos[rng.integers(len(base.videos))]
        for name, (_, embeddings) in video.obs.items():
            if len(embeddings):
                bank.append((name, embeddings[rng.integers(len(embeddings))]))
    return bank


def build_sequence_bank(base):
    """Collect ordered single-video streams for coherent conflict stress tests."""
    bank = []
    for video in base.videos:
        for name, (_, embeddings) in video.obs.items():
            if len(embeddings):
                bank.append((name, embeddings))
    return bank


@torch.no_grad()
def main():
    cli = OmegaConf.from_cli(sys.argv[1:])
    seed_all(int(cli.get("seed", 2027)))
    checkpoint = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(checkpoint["cfg"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cfg = OmegaConf.to_container(cfg.model)
    model_cfg.pop("arch", None)
    model = EventWorldModel(Config(**model_cfg)).to(device).eval()
    model.load_state_dict(checkpoint["model"])

    cache = cli.get("cache", cfg.data.cache)
    partition = str(cli.get("partition", "dev"))
    source = str(cfg.data.get("source", "epic"))
    if source == "epic":
        val_ids = split_video_ids(
            split_videos(ANNO, "validation"), partition,
            float(cli.get("dev_fraction", .5)), int(cli.get("split_seed", 2027)))
    else:
        split_name = "validation" if partition == "dev" else partition
        val_ids = source_video_ids(cache, source, split_name, ANNO)
    horizons = tuple(cfg.model.horizons)
    clean_ds = EventWindowDataset(cache, val_ids, window_s=cfg.data.window_s,
                                  horizons=horizons, stride_s=8.0, seed=41)
    gallery = DataLoader(clean_ds, batch_size=32, num_workers=0)
    risk = FixedGalleryRisk(model, gallery, device,
                            gallery_size=int(cli.get("gallery", 512)),
                            n_mc=int(cli.get("mc", 8)))
    bank = build_bank(clean_ds)
    modalities = observed_modalities(clean_ds)
    severity = int(cli.get("severity", 3))
    bs = int(cli.get("bs", 24))
    n_batches = int(cli.get("batches", 8))

    result = {"checkpoint": str(cli.ckpt), "partition": partition,
              "n_partition_videos": len(val_ids), "severity": severity,
              "n_mc": risk.n_mc, "families": {}}
    for family in FAMILIES:
        pipe = corr.CorruptionPipeline([family], p_apply=1.0,
                                       severity=(severity, severity),
                                       mods=modalities, conflict_bank=bank,
                                       preserve_clean=True)
        dataset = EventWindowDataset(cache, val_ids, window_s=cfg.data.window_s,
                                     horizons=horizons, corruption=pipe,
                                     stride_s=8.0, seed=41,
                                     return_clean=True)
        eval_indices = video_balanced_indices(dataset, bs * n_batches, seed=83)
        eval_vids = video_ids_for_indices(dataset, eval_indices)
        gains_restore, gains_delete, vids, fractions = [], [], [], []
        for bi, batch in enumerate(DataLoader(Subset(dataset, eval_indices), batch_size=bs,
                                               num_workers=0)):
            if bi >= n_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            base_risk = risk(batch, crn_block=0)
            restored_risk = risk(restore_batch(batch), crn_block=0)
            deleted_risk = risk(delete_marked(batch), crn_block=0)
            gains_restore.extend((base_risk - restored_risk).cpu().tolist())
            gains_delete.extend((base_risk - deleted_risk).cpu().tolist())
            fractions.extend(((batch["corrupted"] & batch["mask"]).sum(1) /
                              batch["mask"].sum(1).clamp(min=1)).cpu().tolist())
            offset = bi * bs
            vids.extend(eval_vids[offset:offset + batch["mask"].shape[0]])
            print(f"{family}: batch {bi + 1}/{n_batches}", flush=True)

        r_mean, r_lo, r_hi = video_bootstrap(gains_restore, vids)
        d_mean, d_lo, d_hi = video_bootstrap(gains_delete, vids)
        result["families"][family] = {
            "n_windows": len(gains_restore),
            "fraction_marked": float(np.mean(fractions)),
            "oracle_restore": [r_mean, r_lo, r_hi],
            "label_delete": [d_mean, d_lo, d_hi],
            "restore_raw": gains_restore,
            "delete_raw": gains_delete,
            "video_ids": vids,
        }
        print(f"{family}: restore {r_mean:+.4f} [{r_lo:+.4f},{r_hi:+.4f}], "
              f"delete {d_mean:+.4f} [{d_lo:+.4f},{d_hi:+.4f}]", flush=True)

    out = cli.get("out", "restoration.json")
    with open(out, "w") as handle:
        json.dump(result, handle, indent=1)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
