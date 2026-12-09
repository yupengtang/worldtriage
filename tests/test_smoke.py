"""CPU smoke test: one corrupted window through the world model, both routers and repair.

Runs in seconds without data or checkpoints:

    python -m pytest tests/test_smoke.py -q
"""
import torch

from worldtriage.data import corruptions as corr
from worldtriage.eval.typed_repair import (BinaryRepairRouter, WindowConflictRouter,
                                           contextual_features, route_binary_masks,
                                           route_window_conflict, typed_conservative_repair)
from worldtriage.models.core import Config
from worldtriage.protocol.padding_safe_world import PaddingSafeWorld

from test_padding_safe_world import batch


def window():
    data = batch([8, 6])
    data["mod"][:, 1::2] = 1
    data["t"] = data["t"] * 1.5
    data["window_end"] = data["t"].max(1).values + 1.0
    return data


def small_world():
    torch.manual_seed(0)
    return PaddingSafeWorld(Config(D=8, H=12, Z=4, tdim=8, horizons=(1,), stochastic=True)).eval()


def routers(dim):
    torch.manual_seed(1)
    return BinaryRepairRouter(dim).eval(), WindowConflictRouter(dim, hidden_dim=16).eval()


@torch.no_grad()
def test_unrouted_window_is_returned_exactly():
    world, data = small_world(), window()
    features = contextual_features(world, data)
    noise_router, _ = routers(features.shape[-1])
    noise, conflict = route_binary_masks(noise_router(features), data["mask"], 1.01, 1.01)
    assert not noise.any() and not conflict.any()
    repaired = typed_conservative_repair(data, noise, conflict, .25, .75)
    for key, value in data.items():
        assert torch.equal(repaired[key], value), key


@torch.no_grad()
def test_routed_suffix_changes_only_routed_events_and_rollout_is_finite():
    world, data = small_world(), window()
    features = contextual_features(world, data)
    noise_router, conflict_router = routers(features.shape[-1])
    conflict = route_window_conflict(conflict_router(features, data["mod"], data["mask"]), data, 0.0)
    noise, _ = route_binary_masks(noise_router(features), data["mask"], 0.5, 1.01)
    noise &= ~conflict
    assert conflict.any()
    repaired = typed_conservative_repair(data, noise, conflict, .25, .75)
    untouched = data["mask"] & ~noise & ~conflict
    for name in ("video", "audio", "text"):
        key = "emb_" + name
        assert torch.equal(repaired[key][untouched], data[key][untouched])
    belief, _ = world.filter(repaired)
    for name in ("h", "mu", "std"):
        assert torch.isfinite(getattr(belief, name)).all()


def test_world_model_augmentation_never_sees_conflict():
    assert {"delay", "stale", "noise"} <= set(corr.TRAIN_KINDS)
    assert "conflict" not in corr.TRAIN_KINDS and "conflict" in corr.TEST_UNSEEN
