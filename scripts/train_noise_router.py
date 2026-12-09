"""Train specialized noise and semantic-conflict repair gates."""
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
                                source_video_ids)
from worldtriage.eval.restoration import build_bank
from worldtriage.eval.typed_repair import BinaryRepairRouter, contextual_features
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
    input_dim = world.iv_head[0].in_features
    hidden = int(cli.get("hidden", 256))
    router = BinaryRepairRouter(input_dim, hidden).to(device)

    cache = cli.get("cache", cfg.data.cache)
    source = str(cfg.data.get("source", "epic"))
    train_ids = source_video_ids(cache, source, "train", ANNO)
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
    loader = DataLoader(dataset, batch_size=int(cli.get("bs", 96)), shuffle=True,
                        drop_last=True, num_workers=int(cli.get("workers", 0)))
    optimizer = torch.optim.AdamW(router.parameters(), lr=float(cli.get("lr", 3e-4)),
                                  weight_decay=1e-4)
    steps, iterator, start = int(cli.get("steps", 2000)), iter(loader), time.time()
    for step in range(1, steps + 1):
        try: batch = next(iterator)
        except StopIteration: iterator = iter(loader); batch = next(iterator)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.no_grad(): features = contextual_features(world, batch)
        valid = batch["mask"] & (batch["mod"] < 3)
        family = batch["corr_kind"].long()
        target = torch.stack([
            batch["corrupted"] & (family[:, None] == 2),
            batch["corrupted"] & (family[:, None] == 3)], -1).float()
        logits = router(features)[valid]
        labels = target[valid]
        positive = labels.sum(0); negative = labels.shape[0] - positive
        pos_weight = (negative / positive.clamp(min=1)).clamp(1., 20.)
        loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if step == 1 or step % 100 == 0:
            prediction = logits.sigmoid() >= .5
            recall = ((prediction & labels.bool()).sum(0) /
                      labels.sum(0).clamp(min=1)).detach().cpu().tolist()
            print(json.dumps({"step": step, "loss": float(loss.detach()),
                              "recall": recall,
                              "steps_per_s": step / (time.time() - start)}), flush=True)
    out = str(cli.out); os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"router": router.state_dict(), "router_type": "binary",
                "input_dim": input_dim, "hidden_dim": hidden,
                "base_checkpoint": str(cli.ckpt), "seed": seed}, out)
    print("WROTE", out, flush=True)


if __name__ == "__main__": main()
