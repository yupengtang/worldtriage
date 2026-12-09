"""Leakage-free evaluation of typed conservative contextual repair."""
import json
import os
import sys

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from ..data import corruptions as corr
from ..data.events import (EventWindowDataset, observed_modalities,
                           source_video_ids, split_videos)
from ..models.core import Config, EventWorldModel
from ..utils import seed_all
from .intervention import video_bootstrap
from .restoration import build_bank, build_sequence_bank
from .risk import FixedGalleryRisk
from .sampling import split_video_ids, video_balanced_indices, video_ids_for_indices
from .temporal_repair import shrink_to_last_trusted, shrink_to_neighbors
from .typed_repair import (BinaryRepairRouter, RepairRouter, SequenceRepairRouter,
                           WindowConflictRouter,
                           contextual_features, features_for_router,
                           route_binary_masks, route_conflict_suffix,
                           route_cosine_changepoint, route_masks,
                           route_similarity_suffix,
                           route_window_conflict,
                           typed_conservative_repair)
from worldtriage.paths import ANNO as EPIC_ANNOTATIONS

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANNO = str(EPIC_ANNOTATIONS)


def fixed_thresholds(cli):
    """Resolve separate thresholds without eagerly accessing a missing fallback."""
    shared = cli.get("threshold", None)
    noise = cli.get("noise_threshold", shared)
    conflict = cli.get("conflict_threshold", shared)
    if noise is None or conflict is None:
        raise ValueError(
            "fixed mode requires noise_threshold and conflict_threshold "
            "(or a shared threshold)")
    return float(noise), float(conflict)


def delete_selected(batch, selected):
    """Deletion baseline using exactly the same predicted routes as WorldTriage."""
    out = {key: (value.clone() if torch.is_tensor(value) else value)
           for key, value in batch.items()}
    out["mask"][selected & batch["mask"]] = False
    return out


def attenuate_selected(batch, noise_mask, conflict_mask,
                       noise_weight, conflict_weight):
    """Soft payload gate on the same frozen predicted supports.

    This is the input-interface analogue of a scalar reliability gate: it
    retains the event and timestamp but attenuates its payload toward zero.
    Weights may be scalars or per-event posterior corruption probabilities.
    """
    out = {key: (value.clone() if torch.is_tensor(value) else value)
           for key, value in batch.items()}
    for mid, name in enumerate(("video", "audio", "text")):
        for selected, weight in ((noise_mask, noise_weight),
                                 (conflict_mask, conflict_weight)):
            active = selected & batch["mask"] & (batch["mod"] == mid)
            if not active.any():
                continue
            if torch.is_tensor(weight):
                scale = (1. - weight).clamp(0., 1.)
                out[f"emb_{name}"][active] *= scale[active].unsqueeze(-1)
            else:
                out[f"emb_{name}"][active] *= 1. - float(weight)
    return out


def apply_support_veto(conflict_mask, support_presence, threshold):
    """Keep an original structured route only when a second head supports it."""
    accepted = support_presence.sigmoid() >= float(threshold)
    return conflict_mask & accepted[:, None]


@torch.no_grad()
def main():
    cli = OmegaConf.from_cli(sys.argv[1:])
    seed_all(int(cli.get("seed", 2027)))
    checkpoint = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    router_checkpoint = torch.load(cli.router, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(checkpoint["cfg"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cfg = OmegaConf.to_container(cfg.model)
    model_cfg.pop("arch", None)
    world = EventWorldModel(Config(**model_cfg)).to(device).eval()
    world.load_state_dict(checkpoint["model"])
    router_type = router_checkpoint.get("router_type")
    if router_type == "sequence":
        router = SequenceRepairRouter(router_checkpoint["input_dim"],
                                      router_checkpoint["hidden_dim"],
                                      router_checkpoint["layers"]).to(device).eval()
    elif router_type == "window_conflict":
        router = WindowConflictRouter(router_checkpoint["input_dim"],
                                      router_checkpoint["hidden_dim"],
                                      router_checkpoint["layers"]).to(device).eval()
    else:
        router_class = BinaryRepairRouter if router_type == "binary" else RepairRouter
        router = router_class(router_checkpoint["input_dim"],
                              router_checkpoint["hidden_dim"]).to(device).eval()
    router.load_state_dict(router_checkpoint["router"])
    noise_router = None
    if cli.get("noise_router"):
        noise_checkpoint = torch.load(cli.noise_router, map_location="cpu",
                                      weights_only=False)
        noise_router = BinaryRepairRouter(noise_checkpoint["input_dim"],
                                          noise_checkpoint["hidden_dim"]).to(device).eval()
        noise_router.load_state_dict(noise_checkpoint["router"])
    support_router = None
    support_checkpoint = None
    if cli.get("support_router"):
        support_checkpoint = torch.load(
            cli.support_router, map_location="cpu", weights_only=False)
        if support_checkpoint.get("router_type") != "window_conflict":
            raise ValueError("support_router must be a window_conflict checkpoint")
        support_router = WindowConflictRouter(
            support_checkpoint["input_dim"], support_checkpoint["hidden_dim"],
            support_checkpoint["layers"]).to(device).eval()
        support_router.load_state_dict(support_checkpoint["router"])
        if cli.get("support_threshold") is None:
            raise ValueError("support_router requires support_threshold")

    cache = cli.get("cache", cfg.data.cache)
    partition = str(cli.get("partition", "dev"))
    source = str(cfg.data.get("source", "epic"))
    if source == "epic":
        val_ids = split_video_ids(split_videos(ANNO, "validation"), partition,
                                  float(cli.get("dev_fraction", .5)),
                                  int(cli.get("split_seed", 2027)))
    else:
        split_name = "validation" if partition == "dev" else partition
        val_ids = source_video_ids(cache, source, split_name, ANNO)
    horizons = tuple(cfg.model.horizons)
    clean = EventWindowDataset(cache, val_ids, window_s=cfg.data.window_s,
                               horizons=horizons, stride_s=8., seed=41)
    risk = FixedGalleryRisk(world, DataLoader(clean, batch_size=32), device,
                            gallery_size=int(cli.get("gallery", 512)),
                            n_mc=int(cli.get("mc", 8)))
    bank = build_bank(clean)
    modalities = observed_modalities(clean)
    severity = int(cli.get("severity", 3))
    if str(cli.get("mode", "grid")) == "fixed":
        noise_threshold, conflict_threshold = fixed_thresholds(cli)
        noise_thresholds = [noise_threshold]
        conflict_thresholds = [conflict_threshold]
        noise_blends = [float(cli.noise_blend)]
        conflict_blends = [float(cli.conflict_blend)]
    else:
        # The two heads need separate development calibration: their probability
        # scales need not agree, and they can drift independently across seeds.
        fallback = str(cli.get("thresholds", ".3,.5,.7"))
        noise_thresholds = [float(x) for x in str(
            cli.get("noise_thresholds", fallback)).split(",")]
        conflict_thresholds = [float(x) for x in str(
            cli.get("conflict_thresholds", fallback)).split(",")]
        noise_blends = [float(x) for x in str(cli.get("noise_blends", ".25,.5,.75")).split(",")]
        conflict_blends = [float(x) for x in str(cli.get("conflict_blends", ".25,.5,.75")).split(",")]
    bs, n_batches = int(cli.get("bs", 24)), int(cli.get("batches", 8))
    keys = [(nt, ct, nb, cb)
            for nt in noise_thresholds for ct in conflict_thresholds
            for nb in noise_blends for cb in conflict_blends]
    output = {"partition": partition, "severity": severity,
              "n_partition_videos": len(val_ids), "families": {},
              "repair_fraction": {}, "predictive_metrics": {},
              "routing_metrics": {}, "baseline_risk": {},
              "baseline_predictive_metrics": {},
              "support_threshold": (float(cli.support_threshold)
                                    if support_router is not None else None)}
    families = tuple(name.strip() for name in str(cli.get(
        "families", "delay,stale,noise,conflict")).split(",") if name.strip())
    supported_families = {
        "clean", "delay", "stale", "noise", "conflict", "joint",
        "noise_laplace", "noise_student", "noise_impulse",
        "noise_quantize", "noise_block",
        "conflict_interval", "conflict_disjoint", "conflict_prefix",
        "conflict_random_interval", "conflict_gradual", "conflict_coherent",
        "joint_overlap",
    }
    if not families or not set(families) <= supported_families:
        raise ValueError(f"families must be a nonempty subset of {supported_families}")
    sequence_bank = None
    coherent_donor_ids = []
    if "conflict_coherent" in families:
        if source == "epic":
            train_ids = split_videos(ANNO, "train")
        else:
            train_ids = source_video_ids(cache, source, "train", ANNO)
        donor_limit = int(cli.get("coherent_donor_videos", 64))
        coherent_donor_ids = sorted(set(train_ids))[:donor_limit]
        overlap = set(coherent_donor_ids) & set(val_ids)
        if overlap:
            raise ValueError(
                "coherent donor and evaluation source IDs overlap: "
                f"{sorted(overlap)[:3]}")
        donor_data = EventWindowDataset(
            cache, coherent_donor_ids, window_s=cfg.data.window_s,
            horizons=horizons, stride_s=8., seed=97)
        sequence_bank = build_sequence_bank(donor_data)
        output["coherent_donor_split"] = "train"
        output["n_coherent_donor_videos"] = len(coherent_donor_ids)
        output["coherent_donor_overlap"] = 0
    for family in families:
        # A genuinely clean-stream safety check must not call a nominal
        # corruption with p_apply=0: constructing no pipeline also audits the
        # dataset's default corruption metadata path.
        pipe = None if family == "clean" else corr.CorruptionPipeline(
            [family], p_apply=1., severity=(severity, severity),
            mods=modalities, conflict_bank=bank,
            conflict_sequences=sequence_bank)
        dataset = EventWindowDataset(cache, val_ids, window_s=cfg.data.window_s,
                                     horizons=horizons, corruption=pipe,
                                     stride_s=8., seed=41)
        indices = video_balanced_indices(dataset, bs * n_batches, seed=83)
        eval_vids = video_ids_for_indices(dataset, indices)
        values = {key: [] for key in keys}
        counts = {key: [0, 0] for key in keys}
        metric_values = {key: {} for key in keys}
        route_counts = {key: {"selected": 0, "true": 0, "correct": 0}
                        for key in keys}
        baseline_values = []
        baseline_metric_values = {}
        vids = []
        for bi, batch in enumerate(DataLoader(Subset(dataset, indices), batch_size=bs,
                                              num_workers=0)):
            batch = {k: v.to(device) for k, v in batch.items()}
            baseline = risk(batch, crn_block=0)
            baseline_metrics = (risk.metrics(batch, crn_block=0)
                                if str(cli.get("mode", "grid")) == "fixed" else None)
            baseline_values.extend(baseline.cpu().tolist())
            if baseline_metrics is not None:
                for metric, metric_value in baseline_metrics.items():
                    baseline_metric_values.setdefault(metric, []).extend(
                        metric_value.cpu().tolist())
            world_features = contextual_features(world, batch)
            features = (world_features if router_checkpoint.get(
                "feature_mode", "world") == "world"
                        else features_for_router(world, batch, router_checkpoint))
            if router_type == "window_conflict":
                window_outputs = router(features, batch["mod"], batch["mask"])
                logits = (noise_router(world_features) if noise_router is not None
                          else features.new_zeros(*batch["t"].shape, 2))
            else:
                logits = (router(features, batch["mod"], batch["mask"])
                          if router_type == "sequence" else router(features))
            if noise_router is not None:
                logits = logits.clone()
                logits[..., 0] = noise_router(world_features)[..., 0]
            support_outputs = None
            if support_router is not None:
                support_features = (
                    world_features if support_checkpoint.get(
                        "feature_mode", "world") == "world"
                    else features_for_router(world, batch, support_checkpoint))
                support_outputs = support_router(
                    support_features, batch["mod"], batch["mask"])
            for key in keys:
                noise_threshold, conflict_threshold, noise_blend, conflict_blend = key
                if str(cli.get("routing", "predicted")) == "oracle":
                    noise_mask = (batch["corrupted"] & batch["mask"]
                                  if family == "noise" else torch.zeros_like(batch["mask"]))
                    conflict_mask = (batch["corrupted"] & batch["mask"]
                                     if family == "conflict" else torch.zeros_like(batch["mask"]))
                else:
                    if router_type == "window_conflict":
                        noise_mask, _ = route_binary_masks(
                            logits, batch["mask"],
                            noise_threshold, 2.)
                        conflict_mask = route_window_conflict(
                            window_outputs, batch, conflict_threshold)
                        if support_outputs is not None:
                            conflict_mask = apply_support_veto(
                                conflict_mask, support_outputs[0],
                                cli.support_threshold)
                        noise_mask = noise_mask & ~conflict_mask
                    elif router_type in ("binary", "sequence"):
                        noise_mask, conflict_mask = route_binary_masks(
                            logits, batch["mask"],
                            noise_threshold, conflict_threshold)
                        routing = str(cli.get("routing", "predicted"))
                        if routing == "structured":
                            conflict_mask = route_conflict_suffix(
                                logits[..., 1], batch["mod"], batch["mask"],
                                conflict_threshold,
                                int(cli.get("min_suffix_events", 2)))
                            noise_mask = noise_mask & ~conflict_mask
                        elif routing == "similarity":
                            conflict_mask = route_similarity_suffix(
                                batch, noise_mask,
                                conflict_threshold,
                                int(cli.get("min_suffix_events", 2)),
                                float(cli.get("noise_fraction", .15)))
                            noise_mask = noise_mask & ~conflict_mask
                        elif routing == "cosine_changepoint":
                            conflict_mask = route_cosine_changepoint(
                                batch, conflict_threshold,
                                int(cli.get("min_segment_events", 2)))
                            noise_mask = noise_mask & ~conflict_mask
                    else:
                        if noise_threshold != conflict_threshold:
                            raise ValueError(
                                "the multiclass router requires a shared threshold")
                        noise_mask, conflict_mask = route_masks(
                            logits, batch["mask"], noise_threshold)
                noise_probability = logits[..., 0].sigmoid()
                if router_type == "window_conflict":
                    conflict_probability = window_outputs[0].sigmoid()[:, None].expand_as(
                        batch["t"])
                else:
                    conflict_probability = logits[..., 1].sigmoid()
                operator = str(cli.get("operator", "typed"))
                if operator == "typed":
                    repaired = typed_conservative_repair(
                        batch, noise_mask, conflict_mask,
                        noise_blend, conflict_blend)
                elif operator == "noise_only":
                    repaired = shrink_to_neighbors(batch, noise_mask, noise_blend)
                elif operator == "conflict_only":
                    repaired = shrink_to_last_trusted(
                        batch, conflict_mask, conflict_blend)
                elif operator == "swapped":
                    # Control for the corruption-to-operator assignment: use the
                    # same frozen routes and strengths, but exchange the two
                    # contextual estimators.
                    repaired = shrink_to_last_trusted(
                        batch, noise_mask, noise_blend)
                    repaired = shrink_to_neighbors(
                        repaired, conflict_mask, conflict_blend)
                elif operator == "delete":
                    repaired = delete_selected(
                        batch, noise_mask | conflict_mask)
                elif operator == "noise_neighbor_conflict_delete":
                    repaired = delete_selected(batch, conflict_mask)
                    repaired = shrink_to_neighbors(
                        repaired, noise_mask, noise_blend)
                elif operator == "conflict_delete_only":
                    repaired = delete_selected(batch, conflict_mask)
                elif operator == "neighbors_all":
                    repaired = shrink_to_neighbors(
                        batch, noise_mask | conflict_mask, noise_blend)
                elif operator == "last_all":
                    repaired = shrink_to_last_trusted(
                        batch, noise_mask | conflict_mask, conflict_blend)
                elif operator == "soft_gate":
                    repaired = attenuate_selected(
                        batch, noise_mask, conflict_mask,
                        noise_probability, conflict_probability)
                elif operator == "identity":
                    repaired = batch
                else:
                    raise ValueError(
                        "operator must be typed, noise_only, conflict_only, "
                        "swapped, delete, noise_neighbor_conflict_delete, "
                        "conflict_delete_only, neighbors_all, last_all, or "
                        "soft_gate, or identity")
                values[key].extend((baseline - risk(repaired, crn_block=0)).cpu().tolist())
                if baseline_metrics is not None:
                    repaired_metrics = risk.metrics(repaired, crn_block=0)
                    for metric in baseline_metrics:
                        metric_values[key].setdefault(metric, []).extend(
                            (repaired_metrics[metric] - baseline_metrics[metric]).cpu().tolist())
                counts[key][0] += int((noise_mask | conflict_mask).sum())
                counts[key][1] += int(batch["mask"].sum())
                selected = noise_mask | conflict_mask
                route_counts[key]["selected"] += int(selected.sum())
                route_counts[key]["true"] += int((batch["corrupted"] & batch["mask"]).sum())
                route_counts[key]["correct"] += int(
                    (selected & batch["corrupted"] & batch["mask"]).sum())
            offset = bi * bs
            vids.extend(eval_vids[offset:offset + len(baseline)])
            print(f"{family}: {bi + 1}/{n_batches}", flush=True)
        output["families"][family], output["repair_fraction"][family] = {}, {}
        output["predictive_metrics"][family] = {}
        output["routing_metrics"][family] = {}
        output["baseline_risk"][family] = list(
            video_bootstrap(baseline_values, vids))
        output["baseline_predictive_metrics"][family] = {
            metric: list(video_bootstrap(metric_values_, vids))
            for metric, metric_values_ in baseline_metric_values.items()
        }
        for key, vals in values.items():
            mean, lo, hi = video_bootstrap(vals, vids)
            name = (f"typed_noise_threshold_{key[0]:g}"
                    f"_conflict_threshold_{key[1]:g}"
                    f"_noise_blend_{key[2]:g}_conflict_blend_{key[3]:g}")
            output["families"][family][name] = [mean, lo, hi]
            output["repair_fraction"][family][name] = counts[key][0] / max(1, counts[key][1])
            route = route_counts[key]
            output["routing_metrics"][family][name] = {
                "precision": route["correct"] / max(1, route["selected"]),
                "recall": route["correct"] / max(1, route["true"]),
            }
            if metric_values[key]:
                output["predictive_metrics"][family][name] = {
                    metric: list(video_bootstrap(metric_vals, vids))
                    for metric, metric_vals in metric_values[key].items()}
            print(f"{family} {name}: {mean:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)
    with open(str(cli.out), "w") as handle:
        json.dump(output, handle, indent=1)
    print("WROTE", cli.out, flush=True)


if __name__ == "__main__":
    main()
