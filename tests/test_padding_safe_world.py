"""Behavioral equivalence and padding isolation for the inference-only fix."""

import pytest
import torch

from worldtriage.models.core import Config, EventWorldModel
from worldtriage.protocol.padding_safe_world import PaddingSafeWorld


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def batch(lengths):
    count, slots = len(lengths), max(1, max(lengths))
    result = {"t": torch.arange(1, slots + 1).float().repeat(count, 1),
              "mod": torch.zeros(count, slots, dtype=torch.long),
              "mask": torch.arange(slots)[None, :] < torch.tensor(lengths)[:, None],
              "corrupted": torch.zeros(count, slots, dtype=torch.bool),
              "window_end": torch.full((count,), float(slots + 1)),
              "act_t": torch.zeros(count, 1),
              "act_mask": torch.zeros(count, 1, dtype=torch.bool),
              "act_verb": torch.full((count, 1), -1, dtype=torch.long),
              "act_noun": torch.full((count, 1), -1, dtype=torch.long)}
    for name, width in (("video", 1024), ("audio", 768), ("text", 384)):
        result["emb_" + name] = torch.randn(count, slots, width)
    return result


def models(K=1, stochastic=False, gate=False):
    torch.manual_seed(7)
    cfg = Config(D=8, H=12, Z=4, tdim=8, horizons=(1,), K=K,
                 stochastic=stochastic, gate=gate, branch_symkl=0.0)
    original, fixed = EventWorldModel(cfg).eval(), PaddingSafeWorld(cfg).eval()
    fixed.load_state_dict(original.state_dict(), strict=True)
    assert list(original.state_dict()) == list(fixed.state_dict())
    return original, fixed


def assert_beliefs_equal(left, right, first_only=False, exact=False):
    for name in ("h", "mu", "std", "logw"):
        a, b = getattr(left, name), getattr(right, name)
        if first_only:
            a, b = a[:1], b[:1]
        torch.testing.assert_close(a, b, rtol=0.0 if exact else 1e-5,
                                   atol=0.0 if exact else 1e-6)


@pytest.mark.parametrize("K", [1, 2])
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("collect", [False, True])
def test_no_padding_exactly_matches_original_states_and_all_traces(K, stochastic, collect):
    original, fixed = models(K, stochastic)
    inputs = batch([3, 3])
    torch.manual_seed(123)
    first, first_trace = original.filter(inputs, collect=collect, collect_feat=True)
    torch.manual_seed(123)
    second, second_trace = fixed.filter(inputs, collect=collect, collect_feat=True)
    assert_beliefs_equal(first, second, exact=True)
    assert first_trace.keys() == second_trace.keys()
    for name in first_trace:
        assert len(first_trace[name]) == len(second_trace[name])
        for a, b in zip(first_trace[name], second_trace[name]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("K", [1, 2])
@pytest.mark.parametrize("short_length", [0, 1, 2])
def test_other_row_length_and_deletion_do_not_change_deterministic_prediction(K, short_length):
    _, fixed = models(K)
    inputs = batch([short_length, 3])
    solo = {key: value[:1].clone() for key, value in inputs.items()}
    solo_belief, _ = fixed.filter(solo)
    batched_belief, _ = fixed.filter(inputs)
    assert_beliefs_equal(solo_belief, batched_belief, first_only=True)
    deleted = {key: value.clone() for key, value in inputs.items()}
    deleted["mask"][1, 1:] = False
    deleted_belief, _ = fixed.filter(deleted)
    assert_beliefs_equal(solo_belief, deleted_belief, first_only=True)


@pytest.mark.parametrize("K", [1, 2])
def test_real_event_rejected_by_gate_keeps_original_prior_transition(K):
    original, fixed = models(K, gate=True)
    for model in (original, fixed):
        for parameter in model.gate_net.parameters():
            parameter.data.zero_()
        model.gate_net[-1].bias.data.fill_(-100.)
    inputs = batch([2, 2])
    first, trace = original.filter(inputs, collect=True)
    second, _ = fixed.filter(inputs, collect=True)
    assert not torch.stack(trace["mask"]).any()
    assert_beliefs_equal(first, second, exact=True)


@pytest.mark.parametrize("K", [1, 2])
def test_dropped_modality_is_absent_not_an_extra_prior_update(K):
    _, fixed = models(K)
    inputs = batch([3])
    inputs["mod"][0, 1] = 1
    dropped, _ = fixed.filter(inputs, drop_mod=1)
    explicit = {key: value.clone() for key, value in inputs.items()}
    explicit["mask"][0, 1] = False
    removed, _ = fixed.filter(explicit)
    assert_beliefs_equal(dropped, removed)


def test_future_labels_and_corruption_truth_do_not_condition_predictions():
    _, fixed = models()
    inputs = batch([2, 2])
    inputs["fut_verbs"] = torch.zeros(2, 1, 97)
    inputs["fut_sounds"] = torch.zeros(2, 1, 44)
    first_belief, _ = fixed.filter(inputs)
    first = fixed.rollout_predict(first_belief, inputs)
    inputs["fut_verbs"].fill_(1.)
    inputs["fut_sounds"].fill_(1.)
    inputs["corrupted"].fill_(True)
    second_belief, _ = fixed.filter(inputs)
    second = fixed.rollout_predict(second_belief, inputs)
    for name in first:
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
