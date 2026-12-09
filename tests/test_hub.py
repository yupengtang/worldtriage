"""The checkpoint loader rebuilds models from the released file layout (CPU, no network)."""
import json

import pytest
import torch

from worldtriage.eval.typed_repair import BinaryRepairRouter, WindowConflictRouter
from worldtriage.hub import load_pretrained, load_world
from worldtriage.models.core import Config, EventWorldModel
from worldtriage.models.sync_baseline import SyncBaseline


def test_load_pretrained_from_local_folder(tmp_path):
    torch.manual_seed(0)
    model_cfg = dict(D=8, H=12, Z=4, tdim=8, horizons=[1], stochastic=True, arch="event")
    world = EventWorldModel(Config(**{k: v for k, v in model_cfg.items() if k != "arch"}))
    base = tmp_path / "epic"
    base.mkdir()
    torch.save({"model": world.state_dict(), "cfg": {"model": model_cfg}, "step": 1}, base / "world_s0.pt")
    noise = BinaryRepairRouter(20, 16)
    torch.save({"router": noise.state_dict(), "router_type": "binary", "input_dim": 20,
                "hidden_dim": 16, "seed": 0}, base / "noise_router_s0.pt")
    conflict = WindowConflictRouter(20, 16, 1)
    torch.save({"router": conflict.state_dict(), "router_type": "window_conflict", "input_dim": 20,
                "hidden_dim": 16, "layers": 1, "seed": 0}, base / "conflict_router_s0.pt")
    (base / "policy_s0.json").write_text(json.dumps({"noise_threshold": 0.7}))
    loaded_world, loaded_noise, loaded_conflict, policy = load_pretrained("epic", 0, root=tmp_path)
    for name, tensor in world.state_dict().items():
        assert torch.equal(loaded_world.state_dict()[name], tensor)
    assert not loaded_world.training and not loaded_noise.training and not loaded_conflict.training
    assert policy["noise_threshold"] == 0.7


def test_load_world_receiver_without_diagnostic_head(tmp_path):
    torch.manual_seed(0)
    model_cfg = dict(D=8, H=12, Z=4, tdim=8, horizons=[1], stochastic=True)
    receiver = SyncBaseline(Config(**model_cfg))
    state = {k: v for k, v in receiver.state_dict().items() if not k.startswith("iv_head.")}
    torch.save({"model": state, "cfg": {"model": dict(model_cfg, arch="sync")}}, tmp_path / "world_s0.pt")
    loaded = load_world(tmp_path / "world_s0.pt")
    assert isinstance(loaded, SyncBaseline) and not loaded.training
    for name, tensor in state.items():
        assert torch.equal(loaded.state_dict()[name], tensor)
    with pytest.raises(RuntimeError):
        loaded.iv_head(torch.zeros(1, 20))
