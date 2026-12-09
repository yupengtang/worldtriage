"""Train a set-level conflict presence/modality/change-point router."""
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
from worldtriage.eval.typed_repair import (WindowConflictRouter, contextual_features,
                                      payload_features)
from worldtriage.models.core import Config, EventWorldModel
from worldtriage.utils import seed_all
from worldtriage.paths import ANNO as EPIC_ANNOTATIONS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNO = str(EPIC_ANNOTATIONS)


def main():
    cli = OmegaConf.from_cli(sys.argv[1:])
    seed = int(cli.get("seed", 0))
    seed_all(seed)
    checkpoint = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(checkpoint["cfg"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cfg = OmegaConf.to_container(cfg.model)
    model_cfg.pop("arch", None)
    world = EventWorldModel(Config(**model_cfg)).to(device).eval()
    world.load_state_dict(checkpoint["model"])
    for parameter in world.parameters():
        parameter.requires_grad_(False)
    feature_mode = str(cli.get("feature_mode", "world"))
    if feature_mode not in ("world", "payload"):
        raise ValueError(f"unknown feature_mode: {feature_mode}")
    input_dim = (world.iv_head[0].in_features if feature_mode == "world"
                 else world.cfg.D)
    hidden, layers = int(cli.get("hidden", 128)), int(cli.get("layers", 2))
    router = WindowConflictRouter(input_dim, hidden, layers).to(device)
    cache = cli.get("cache", cfg.data.cache)
    source = str(cfg.data.get("source", "epic"))
    train_ids = source_video_ids(cache, source, "train", ANNO)
    horizons = tuple(cfg.model.horizons)
    base = EventWindowDataset(cache, train_ids, window_s=cfg.data.window_s,
                              horizons=horizons, stride_s=16., seed=seed)
    bank = build_bank(base, seed=seed)
    kinds = ["delay", "stale", "noise", "conflict"]
    if bool(cli.get("unsupported_negatives", False)):
        # These corruptions are semantically inconsistent but violate the
        # declared clean-prefix + suffix support contract.  They are negatives
        # for the *repairable suffix* decision, teaching exact abstention rather
        # than asking the last-trusted operator to edit an invalid support.
        # Repeat the supported suffix class before appending topology negatives.
        # Without this balancing, it occupies only 1/7 of applied windows and a
        # high-confidence identity classifier can minimize the presence loss.
        positive_repeats = int(cli.get("support_positive_repeats", 1))
        if positive_repeats < 1:
            raise ValueError("support_positive_repeats must be at least one")
        kinds += ["conflict"] * (positive_repeats - 1)
        kinds += ["conflict_interval", "conflict_disjoint", "conflict_prefix"]
    pipeline = corr.CorruptionPipeline(kinds,
                                       p_apply=.9, severity=(1, 4),
                                       mods=observed_modalities(base),
                                       conflict_bank=bank)
    dataset = EventWindowDataset(cache, train_ids, window_s=cfg.data.window_s,
                                 horizons=horizons, corruption=pipeline,
                                 stride_s=8., seed=seed)
    loader = DataLoader(dataset, batch_size=int(cli.get("bs", 64)),
                        shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(
        router.parameters(), lr=float(cli.get("lr", 2e-4)), weight_decay=1e-4)
    steps = int(cli.get("steps", 1500))
    iterator = iter(loader)
    start = time.time()
    for step in range(1, steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            features = (contextual_features(world, batch)
                        if feature_mode == "world" else payload_features(world, batch))
        presence, mod_logits, fraction_logits = router(features, batch["mod"], batch["mask"])
        # The repairable suffix remains index 3 because unsupported topology
        # negatives are appended after the original four training families.
        is_conflict = (batch["corr_kind"].long() == 3) & batch["corrupted"].any(1)
        loss = F.binary_cross_entropy_with_logits(
            presence, is_conflict.float(),
            pos_weight=presence.new_tensor(float(cli.get("pos_weight", 3.))))
        if is_conflict.any():
            rows = torch.where(is_conflict)[0]
            mod_target = torch.stack([
                torch.bincount(
                    batch["mod"][row][
                        batch["corrupted"][row] & batch["mask"][row]],
                    minlength=3,
                ).argmax()
                for row in rows
            ])
            fraction_target = batch["corr_severity"][rows].long() - 1
            loss = loss + F.cross_entropy(mod_logits[rows], mod_target)
            loss = loss + F.cross_entropy(fraction_logits[rows], fraction_target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 5.)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            pred = presence.sigmoid() >= .5
            precision = ((pred & is_conflict).sum() / pred.sum().clamp(min=1)).float()
            recall = ((pred & is_conflict).sum() / is_conflict.sum().clamp(min=1)).float()
            print(json.dumps({
                "step": step, "loss": float(loss.detach()),
                "precision": float(precision), "recall": float(recall),
                "steps_per_s": step / (time.time() - start),
            }), flush=True)
    out = str(cli.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({
        "router": router.state_dict(), "router_type": "window_conflict",
        "input_dim": input_dim, "hidden_dim": hidden, "layers": layers,
        "feature_mode": feature_mode,
        "unsupported_negatives": bool(cli.get("unsupported_negatives", False)),
        "support_positive_repeats": int(cli.get("support_positive_repeats", 1)),
        "pos_weight": float(cli.get("pos_weight", 3.)),
        "base_checkpoint": str(cli.ckpt), "seed": seed,
    }, out)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
