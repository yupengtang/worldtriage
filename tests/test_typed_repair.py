import torch
from torch import nn
from types import SimpleNamespace

from worldtriage.eval.typed_repair import (contextual_features, payload_features, route_masks,
                                     typed_conservative_repair)
from worldtriage.eval.temporal_repair import shrink_to_last_trusted


def test_route_masks_abstains_and_routes_types():
    logits = torch.tensor([[[0., 0., 0., 4., 0.],
                            [0., 0., 0., 0., 4.],
                            [1., 0., 0., 0., 0.]]])
    noise, conflict = route_masks(logits, torch.ones(1, 3, dtype=torch.bool), .7)
    assert noise.tolist() == [[True, False, False]]
    assert conflict.tolist() == [[False, True, False]]


def test_typed_repair_uses_distinct_operators():
    batch = {
        "t": torch.tensor([[0., 1., 2., 3.]]),
        "mask": torch.ones(1, 4, dtype=torch.bool),
        "mod": torch.zeros(1, 4, dtype=torch.long),
        "emb_video": torch.tensor([[[1.], [9.], [5.], [7.]]]),
        "emb_audio": torch.zeros(1, 4, 1),
        "emb_text": torch.zeros(1, 4, 1),
    }
    noise = torch.tensor([[False, True, False, False]])
    conflict = torch.tensor([[False, False, False, True]])
    fixed = typed_conservative_repair(batch, noise, conflict, 1., 1.)
    assert fixed["emb_video"][0, :, 0].tolist() == [1., 3., 5., 5.]


def test_conflict_repair_abstains_without_a_trusted_prefix():
    batch = {
        "mask": torch.ones(1, 3, dtype=torch.bool),
        "mod": torch.zeros(1, 3, dtype=torch.long),
        "emb_video": torch.tensor([[[1.], [2.], [3.]]]),
        "emb_audio": torch.zeros(1, 3, 1),
        "emb_text": torch.zeros(1, 3, 1),
    }
    selected = torch.ones(1, 3, dtype=torch.bool)

    repaired = shrink_to_last_trusted(batch, selected, blend=.75)

    assert torch.equal(repaired["emb_video"], batch["emb_video"])


def test_contextual_features_remove_inserted_action_tokens():
    class FakeWorld:
        def __init__(self):
            self.iv_head = nn.Sequential(nn.Linear(2, 1))

        def filter(self, batch, collect, collect_feat):
            traces = {
                "feat": [torch.tensor([[1., 10.]]),
                         torch.tensor([[99., 99.]]),
                         torch.tensor([[2., 20.]])],
                "mod": [torch.tensor([0]), torch.tensor([3]), torch.tensor([1])],
                "mask": [torch.tensor([True]), torch.tensor([True]),
                         torch.tensor([True])],
            }
            return None, traces

    batch = {"t": torch.zeros(1, 4),
             "mask": torch.tensor([[True, True, False, False]])}
    features = contextual_features(FakeWorld(), batch)

    assert features[0, :2].tolist() == [[1., 10.], [2., 20.]]
    assert not features[0, 2:].any()


def test_payload_control_excludes_belief_state():
    embed = SimpleNamespace(
        proj=nn.ModuleDict({name: nn.Identity()
                            for name in ("video", "audio", "text")}),
        mod_emb=nn.Embedding(3, 2),
    )
    with torch.no_grad():
        embed.mod_emb.weight.copy_(torch.tensor([[1., 0.], [0., 2.], [3., 3.]]))
    world = SimpleNamespace(cfg=SimpleNamespace(D=2), embed=embed)
    batch = {
        "t": torch.zeros(1, 3),
        "mask": torch.tensor([[True, True, False]]),
        "mod": torch.tensor([[0, 1, -1]]),
        "emb_video": torch.tensor([[[4., 5.], [0., 0.], [0., 0.]]]),
        "emb_audio": torch.tensor([[[0., 0.], [6., 7.], [0., 0.]]]),
        "emb_text": torch.zeros(1, 3, 2),
    }

    features = payload_features(world, batch)

    assert features.tolist() == [[[5., 5.], [6., 9.], [0., 0.]]]
