"""Conservative temporal repair: shrink suspicious events toward last trust.

Unlike deletion or full imputation, this operator preserves a fraction of the
arriving payload and borrows only from the same modality's most recent trusted
state.  Selection can use oracle corruption labels (operator diagnostic) or a
fixed top-budget of the trained quality score (deployable policy).
"""
import json
import os
import sys

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from ..data import corruptions as corr
from ..data.events import EventWindowDataset, split_videos
from ..models.core import Config, EventWorldModel
from ..utils import seed_all
from .intervention import video_bootstrap
from .restoration import build_bank
from .risk import FixedGalleryRisk
from .sampling import split_video_ids, video_balanced_indices, video_ids_for_indices
from worldtriage.paths import ANNO as EPIC_ANNOTATIONS

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANNO = str(EPIC_ANNOTATIONS)
NAMES = ("video", "audio", "text")


def quality_logits(world, batch):
    scores = torch.full_like(batch["t"], -torch.inf)
    for mid, name in enumerate(NAMES):
        selected = batch["mask"] & (batch["mod"] == mid)
        if selected.any():
            u = world.embed.proj[name](batch[f"emb_{name}"])
            u = u + world.embed.mod_emb.weight[mid]
            q = world.quality(u).squeeze(-1)
            scores[selected] = q[selected]
    return scores


def contextual_logits(world, batch):
    """Per-event detector logits from event, time, innovation, and prior belief."""
    _, traces = world.filter(batch, collect=True, collect_feat=True)
    scores = torch.full_like(batch["t"], -torch.inf)
    if traces["iv"]:
        values = torch.stack(traces["iv"], dim=1)
        scores[:, :values.shape[1]] = values
    return scores


def select_top_budget(scores, mask, budget):
    selected = torch.zeros_like(mask)
    for row in range(mask.shape[0]):
        index = torch.where(mask[row])[0]
        if len(index):
            count = max(1, int(round(float(budget) * len(index))))
            order = scores[row, index].argsort(descending=True)
            selected[row, index[order[:count]]] = True
    return selected


def shrink_to_last_trusted(batch, selected, blend):
    """Causal same-modality repair in original event order."""
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    batch_size, n_events = batch["mask"].shape
    for row in range(batch_size):
        last = {}
        for index in range(n_events):
            if not bool(batch["mask"][row, index]):
                continue
            mid = int(batch["mod"][row, index])
            if mid not in range(3):
                continue
            name = NAMES[mid]
            current = batch[f"emb_{name}"][row, index]
            if bool(selected[row, index]) and mid in last:
                out[f"emb_{name}"][row, index] = (
                    (1.0 - blend) * current + blend * last[mid])
            else:
                # A selected event is not allowed to become the trusted anchor.
                if not bool(selected[row, index]):
                    last[mid] = current
    return out


def shrink_to_neighbors(batch, selected, blend):
    """Blend selected events toward adjacent same-modality observations."""
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    batch_size, _ = batch["mask"].shape
    for row in range(batch_size):
        for mid, name in enumerate(NAMES):
            indices = torch.where(batch["mask"][row] & (batch["mod"][row] == mid))[0]
            for position, index in enumerate(indices.tolist()):
                if not bool(selected[row, index]):
                    continue
                neighbors = []
                if position > 0:
                    neighbors.append(batch[f"emb_{name}"][row, indices[position - 1]])
                if position + 1 < len(indices):
                    neighbors.append(batch[f"emb_{name}"][row, indices[position + 1]])
                if neighbors:
                    context = torch.stack(neighbors).mean(0)
                    current = batch[f"emb_{name}"][row, index]
                    out[f"emb_{name}"][row, index] = (
                        (1.0 - blend) * current + blend * context)
    return out


def conservative_repair(batch, selected, blend):
    """Last-trust handles conflict suffixes; neighbor averaging handles noise."""
    trusted = shrink_to_last_trusted(batch, selected, blend)
    return shrink_to_neighbors(trusted, selected, blend)


@torch.no_grad()
def main():
    cli = OmegaConf.from_cli(sys.argv[1:])
    seed_all(int(cli.get("seed", 2027)))
    checkpoint = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(checkpoint["cfg"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cfg = OmegaConf.to_container(cfg.model)
    model_cfg.pop("arch", None)
    world = EventWorldModel(Config(**model_cfg)).to(device).eval()
    world.load_state_dict(checkpoint["model"])

    cache = cli.get("cache", cfg.data.cache)
    val_ids = split_videos(ANNO, "validation")
    partition = str(cli.get("partition", "all"))
    val_ids = split_video_ids(
        val_ids, partition=partition,
        dev_fraction=float(cli.get("dev_fraction", 0.5)),
        seed=int(cli.get("split_seed", 2027)))
    clean = EventWindowDataset(cache, val_ids, window_s=cfg.data.window_s,
                               stride_s=8.0, seed=41)
    risk = FixedGalleryRisk(world, DataLoader(clean, batch_size=32), device,
                            gallery_size=int(cli.get("gallery", 512)),
                            n_mc=int(cli.get("mc", 8)))
    bank = build_bank(clean)
    severity = int(cli.get("severity", 3))
    n_batches = int(cli.get("batches", 8))
    bs = int(cli.get("bs", 24))
    blends = [float(x) for x in str(cli.get("blends", "0.25,0.5,0.75")).split(",")]
    budgets = [float(x) for x in str(cli.get("budgets", "0.1,0.2,0.3")).split(",")]
    thresholds = [float(x) for x in str(cli.get("thresholds", "0,0.5,1")).split(",")]
    score_name = str(cli.get("score", "quality"))
    if score_name not in ("quality", "context"):
        raise ValueError("score must be quality or context")
    output = {"severity": severity, "partition": partition,
              "n_partition_videos": len(val_ids), "families": {},
              "repair_fraction": {}}

    for family in ("delay", "stale", "noise", "conflict"):
        pipe = corr.CorruptionPipeline([family], p_apply=1.0,
                                       severity=(severity, severity),
                                       conflict_bank=bank)
        dataset = EventWindowDataset(cache, val_ids, window_s=cfg.data.window_s,
                                     corruption=pipe, stride_s=8.0, seed=41)
        eval_indices = video_balanced_indices(dataset, bs * n_batches, seed=83)
        eval_vids = video_ids_for_indices(dataset, eval_indices)
        if str(cli.get("mode", "grid")) == "fixed":
            operator = str(cli.get("operator", "combined"))
            selection = str(cli.get("selection", "threshold"))
            gate = score_name if selection == "top" else "threshold"
            value = float(cli.get("value", 1.0))
            fixed_blend = float(cli.get("blend", 0.25))
            keys = [(operator, gate, value, fixed_blend)]
        else:
            keys = [(operator, "oracle", 1.0, blend)
                    for operator in ("last", "neighbors") for blend in blends]
            keys += [(operator, score_name, budget, blend)
                     for operator in ("last", "neighbors")
                     for budget in budgets for blend in blends]
            keys += [("combined", "threshold", threshold, blend)
                     for threshold in thresholds for blend in blends]
        values = {key: [] for key in keys}
        selected_counts = {key: 0 for key in keys}
        valid_counts = {key: 0 for key in keys}
        vids = []
        for bi, batch in enumerate(DataLoader(Subset(dataset, eval_indices), batch_size=bs,
                                              num_workers=0)):
            if bi >= n_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            baseline = risk(batch, crn_block=0)
            scores = (quality_logits(world, batch) if score_name == "quality"
                      else contextual_logits(world, batch))
            for key in keys:
                operator, gate, budget, blend = key
                if gate == "oracle":
                    selected = batch["corrupted"] & batch["mask"]
                elif gate == score_name:
                    selected = select_top_budget(scores, batch["mask"], budget)
                else:
                    selected = batch["mask"] & (scores > budget)
                selected_counts[key] += int(selected.sum())
                valid_counts[key] += int(batch["mask"].sum())
                if operator == "last":
                    fixed = shrink_to_last_trusted(batch, selected, blend)
                elif operator == "neighbors":
                    fixed = shrink_to_neighbors(batch, selected, blend)
                else:
                    fixed = conservative_repair(batch, selected, blend)
                values[key].extend((baseline - risk(fixed, crn_block=0)).cpu().tolist())
            offset = bi * bs
            vids.extend(eval_vids[offset:offset + batch["mask"].shape[0]])
            print(f"{family}: {bi + 1}/{n_batches}", flush=True)

        output["families"][family] = {}
        output["repair_fraction"][family] = {}
        for (operator, gate, budget, blend), vals in values.items():
            mean, lo, hi = video_bootstrap(vals, vids)
            key = f"{operator}_{gate}_budget_{budget:g}_blend_{blend:g}"
            output["families"][family][key] = [mean, lo, hi]
            output["repair_fraction"][family][key] = (
                selected_counts[(operator, gate, budget, blend)] /
                max(1, valid_counts[(operator, gate, budget, blend)]))
            print(f"{family} {key}: {mean:+.4f} [{lo:+.4f},{hi:+.4f}]",
                  flush=True)

    out = str(cli.get("out", "temporal_repair.json"))
    with open(out, "w") as handle:
        json.dump(output, handle, indent=1)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
