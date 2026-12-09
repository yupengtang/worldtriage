"""Load released WorldTriage checkpoints from a local folder or the Hugging Face Hub.

    from worldtriage.hub import load_pretrained
    world, noise_router, conflict_router, policy = load_pretrained("epic", seed=0)

Folders: "epic" and "ave" (stochastic world models with their routers and
frozen policies), "epic_meanprop" (posterior-mean world models with their own
routers and policies).  World models alone are also released in
"epic_clean_only" and "epic_receivers"; load those with load_world.
"""
import json
from pathlib import Path

import torch

from worldtriage.eval.typed_repair import BinaryRepairRouter, SequenceRepairRouter, WindowConflictRouter
from worldtriage.models.core import Config
from worldtriage.models.sync_baseline import SyncBaseline
from worldtriage.protocol.padding_safe_world import PaddingSafeWorld

REPO_ID = "yupengtang/worldtriage"


def checkpoint_root(root=None, revision=None):
    """Return a local folder holding the released checkpoints, downloading it if needed."""
    if root is not None:
        return Path(root)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO_ID, revision=revision))


def load_world(path, device="cpu"):
    """Build the frozen world model stored at path (padding-safe filter, eval mode)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_cfg = dict(checkpoint["cfg"]["model"])
    arch = model_cfg.pop("arch", "event")
    model_class = SyncBaseline if arch == "sync" else PaddingSafeWorld
    world = model_class(Config(**model_cfg)).to(device).eval()
    if arch == "sync":
        # Receiver checkpoints have no trained diagnostic iv_head; load them as the paper's evaluator does.
        from worldtriage.protocol.cross_encoder import load_target_checkpoint
        load_target_checkpoint(world, checkpoint["model"])
    else:
        world.load_state_dict(checkpoint["model"])
    return world


def load_router(path, device="cpu"):
    """Build a noise router (event-level) or conflict router (window-level)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    kind = checkpoint.get("router_type")
    if kind == "window_conflict":
        router = WindowConflictRouter(checkpoint["input_dim"], checkpoint["hidden_dim"], checkpoint["layers"])
    elif kind == "sequence":
        router = SequenceRepairRouter(checkpoint["input_dim"], checkpoint["hidden_dim"], checkpoint["layers"])
    elif kind == "binary":
        router = BinaryRepairRouter(checkpoint["input_dim"], checkpoint["hidden_dim"])
    else:
        raise ValueError(f"Unsupported router type {kind!r} in {path}")
    router.load_state_dict(checkpoint["router"])
    return router.to(device).eval(), checkpoint


def load_pretrained(dataset="epic", seed=0, root=None, device="cpu", revision=None):
    """Return (world, noise_router, conflict_router, policy) for one released instance."""
    base = checkpoint_root(root, revision) / dataset
    world = load_world(base / f"world_s{seed}.pt", device)
    noise_router, _ = load_router(base / f"noise_router_s{seed}.pt", device)
    conflict_router, _ = load_router(base / f"conflict_router_s{seed}.pt", device)
    policy = json.loads((base / f"policy_s{seed}.json").read_text())
    return world, noise_router, conflict_router, policy
