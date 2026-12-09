#!/usr/bin/env python3
"""Measure WorldTriage end-to-end inference overhead on a fixed corrupted batch."""
import argparse
import json
import os
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader


from worldtriage.data import corruptions as corr
from worldtriage.data.events import EventWindowDataset, source_video_ids, split_videos
from worldtriage.eval.restoration import build_bank
from worldtriage.eval.sampling import split_video_ids
from worldtriage.eval.typed_repair import (BinaryRepairRouter, WindowConflictRouter,
                                      contextual_features, route_binary_masks,
                                      route_window_conflict,
                                      typed_conservative_repair)
from worldtriage.models.core import Config, EventWorldModel
from worldtriage.paths import ANNO as EPIC_ANNOTATIONS


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNO = str(EPIC_ANNOTATIONS)


def elapsed_ms(function, repeats=30, warmup=5):
    for _ in range(warmup):
        function()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        values.append(1000 * (time.perf_counter() - start))
    return {"mean": float(np.mean(values)), "sd": float(np.std(values)),
            "p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--router", required=True)
    parser.add_argument("--noise-router", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--noise-threshold", type=float, default=.7)
    parser.add_argument("--conflict-threshold", type=float, default=.9)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(checkpoint["cfg"])
    model_cfg = OmegaConf.to_container(cfg.model); model_cfg.pop("arch", None)
    world = EventWorldModel(Config(**model_cfg)).to(device).eval()
    world.load_state_dict(checkpoint["model"])
    wc = torch.load(args.router, map_location="cpu", weights_only=False)
    router = WindowConflictRouter(
        wc["input_dim"], wc["hidden_dim"], wc["layers"]).to(device).eval()
    router.load_state_dict(wc["router"])
    nc = torch.load(args.noise_router, map_location="cpu", weights_only=False)
    noise = BinaryRepairRouter(nc["input_dim"], nc["hidden_dim"]).to(device).eval()
    noise.load_state_dict(nc["router"])

    source, cache = str(cfg.data.get("source", "epic")), cfg.data.cache
    if source == "epic":
        ids = split_video_ids(split_videos(ANNO, "validation"), "test", seed=2027)
    else:
        ids = source_video_ids(cache, source, "test", ANNO)
    clean = EventWindowDataset(cache, ids, window_s=cfg.data.window_s,
                               stride_s=8., seed=41)
    bank = build_bank(clean)
    pipe = corr.CorruptionPipeline(["conflict"], p_apply=1., severity=(3, 3),
                                   conflict_bank=bank)
    dataset = EventWindowDataset(cache, ids, window_s=cfg.data.window_s,
                                 corruption=pipe, stride_s=8., seed=41)
    batch = next(iter(DataLoader(dataset, batch_size=args.batch_size)))
    batch = {key: value.to(device) for key, value in batch.items()}

    def baseline():
        belief, _ = world.filter(batch)
        world.rollout_predict(belief, batch)

    def repaired():
        features = contextual_features(world, batch)
        window = router(features, batch["mod"], batch["mask"])
        noise_logits = noise(features)
        noise_mask, _ = route_binary_masks(
            noise_logits, batch["mask"], args.noise_threshold, 2.)
        conflict_mask = route_window_conflict(
            window, batch, args.conflict_threshold)
        repaired = typed_conservative_repair(
            batch, noise_mask & ~conflict_mask, conflict_mask, .25, .75)
        belief, _ = world.filter(repaired)
        world.rollout_predict(belief, repaired)

    result = {"device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
              "batch_size": args.batch_size,
              "predictor_parameters": sum(p.numel() for p in world.parameters()),
              "router_parameters": (sum(p.numel() for p in router.parameters()) +
                                    sum(p.numel() for p in noise.parameters())),
              "baseline_ms": elapsed_ms(baseline),
              "worldtriage_ms": elapsed_ms(repaired)}
    result["overhead_ratio"] = (result["worldtriage_ms"]["mean"] /
                                result["baseline_ms"]["mean"])
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
