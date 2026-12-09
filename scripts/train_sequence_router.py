"""Train a full-window Transformer router for noise and conflict repair."""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from worldtriage.data import corruptions as corr
from worldtriage.data.events import (EventWindowDataset, observed_modalities,
                                split_videos)
from worldtriage.eval.restoration import build_bank
from worldtriage.eval.typed_repair import SequenceRepairRouter, contextual_features
from worldtriage.models.core import Config, EventWorldModel
from worldtriage.utils import seed_all
from worldtriage.paths import ANNO as EPIC_ANNOTATIONS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNO = str(EPIC_ANNOTATIONS)


def main():
    cli = OmegaConf.from_cli(sys.argv[1:])
    seed = int(cli.get("seed", 0)); seed_all(seed)
    checkpoint = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(checkpoint["cfg"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cfg = OmegaConf.to_container(cfg.model); model_cfg.pop("arch", None)
    world = EventWorldModel(Config(**model_cfg)).to(device).eval()
    world.load_state_dict(checkpoint["model"])
    for parameter in world.parameters(): parameter.requires_grad_(False)
    input_dim, hidden = world.iv_head[0].in_features, int(cli.get("hidden", 128))
    layers = int(cli.get("layers", 2))
    router = SequenceRepairRouter(input_dim, hidden, layers).to(device)
    cache = cli.get("cache", cfg.data.cache)
    train_ids = split_videos(ANNO, "train")
    horizons = tuple(cfg.model.horizons)
    base = EventWindowDataset(cache, train_ids, window_s=cfg.data.window_s,
                              horizons=horizons, stride_s=16., seed=seed)
    bank = build_bank(base, seed=seed)
    pipeline = corr.CorruptionPipeline(["delay", "stale", "noise", "conflict"],
                                       p_apply=.9, severity=(1, 4),
                                       mods=observed_modalities(base),
                                       conflict_bank=bank)
    dataset = EventWindowDataset(cache, train_ids, window_s=cfg.data.window_s,
                                 horizons=horizons, corruption=pipeline,
                                 stride_s=8., seed=seed)
    loader = DataLoader(dataset, batch_size=int(cli.get("bs", 64)), shuffle=True,
                        drop_last=True, num_workers=int(cli.get("workers", 0)))
    optimizer = torch.optim.AdamW(router.parameters(), lr=float(cli.get("lr", 2e-4)),
                                  weight_decay=1e-4)
    steps, iterator, start = int(cli.get("steps", 2000)), iter(loader), time.time()
    for step in range(1, steps + 1):
        try: batch = next(iterator)
        except StopIteration: iterator = iter(loader); batch = next(iterator)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.no_grad(): features = contextual_features(world, batch)
        valid = batch["mask"] & (batch["mod"] < 3)
        family = batch["corr_kind"].long()
        labels = torch.stack([
            batch["corrupted"] & (family[:, None] == 2),
            batch["corrupted"] & (family[:, None] == 3)], -1).float()
        logits = router(features, batch["mod"], batch["mask"])[valid]
        target = labels[valid]
        positive = target.sum(0); negative = target.shape[0] - positive
        pos_weight = (negative / positive.clamp(min=1)).clamp(1., 20.)
        loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 5.); optimizer.step()
        if step == 1 or step % 100 == 0:
            pred = logits.sigmoid() >= .5
            precision = ((pred & target.bool()).sum(0) /
                         pred.sum(0).clamp(min=1)).detach().cpu().tolist()
            recall = ((pred & target.bool()).sum(0) /
                      target.sum(0).clamp(min=1)).detach().cpu().tolist()
            print(json.dumps({"step": step, "loss": float(loss.detach()),
                              "precision": precision, "recall": recall,
                              "steps_per_s": step / (time.time() - start)}), flush=True)
    out = str(cli.out); os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"router": router.state_dict(), "router_type": "sequence",
                "input_dim": input_dim, "hidden_dim": hidden, "layers": layers,
                "base_checkpoint": str(cli.ckpt), "seed": seed}, out)
    print("WROTE", out, flush=True)


if __name__ == "__main__": main()
