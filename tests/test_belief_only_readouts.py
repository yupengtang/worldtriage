"""Check that persistence anchors cannot directly improve reported endpoints.

The belief is deliberately held fixed. This isolates the readout shortcut only:
actual evidence edits can and should affect a belief when filtering is rerun.
No checkpoint, model implementation, or evaluation implementation is modified.
"""


import pytest
import torch

from worldtriage.models.core import Beliefs, Config, EventWorldModel

from worldtriage.protocol.paired import CombinedScores, pinned_rng


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def example(K, stochastic):
    torch.manual_seed(29)
    cfg = Config(D=8, H=12, Z=4, tdim=8, horizons=(1, 2), K=K,
                 stochastic=stochastic, branch_symkl=0.0)
    model = EventWorldModel(cfg).eval()
    size, slots = 2, 4
    belief = Beliefs(torch.randn(size, K, cfg.H),
                     torch.randn(size, K, cfg.Z),
                     torch.rand(size, K, cfg.Z) + 0.2,
                     torch.randn(size, K).log_softmax(-1))
    batch = {"mod": torch.tensor([[0, 1, 0, 1]]).repeat(size, 1),
             "mask": torch.ones(size, slots, dtype=torch.bool)}
    for name, width, last in (("video", 1024, 2), ("audio", 768, 3)):
        batch["emb_" + name] = torch.randn(size, slots, width)
        batch["fut_" + name] = batch["emb_" + name][:, last:last + 1].repeat(1, 2, 1)
        batch["fut_" + name + "_ok"] = torch.ones(size, 2, dtype=torch.bool)
    batch["fut_verbs"] = torch.randint(0, 2, (size, 2, 97)).float()
    batch["fut_sounds"] = torch.randint(0, 2, (size, 2, 44)).float()
    changed = {key: value.clone() for key, value in batch.items()}
    changed["emb_video"][:, 2].neg_()
    changed["emb_audio"][:, 3].neg_()
    return model, belief, batch, changed


@pytest.mark.parametrize("K", [1, 2])
@pytest.mark.parametrize("stochastic", [False, True])
def test_fixed_belief_anchor_change_preserves_latent_and_label_readouts(K, stochastic):
    model, belief, batch, changed = example(K, stochastic)
    with pinned_rng(931):
        original = model.rollout_predict(belief, batch)
    with pinned_rng(931):
        edited = model.rollout_predict(belief, changed)
    with pinned_rng(931):
        unanchored = model.rollout_predict(belief, None)

    assert original.keys() == edited.keys() == unanchored.keys()
    for key in original:
        if key not in ("video", "audio"):
            torch.testing.assert_close(original[key], edited[key], rtol=0, atol=0)
            torch.testing.assert_close(original[key], unanchored[key], rtol=0, atol=0)
    for name, modality in (("video", 0), ("audio", 1)):
        anchor = model._last_obs(batch, modality, "emb_" + name).unsqueeze(1)
        torch.testing.assert_close(original[name], unanchored[name] + anchor,
                                   rtol=0, atol=0)
        assert not torch.equal(original[name], edited[name])

    # Prevent a vacuous invariant based on constant imagined-latent readouts.
    other_belief = Beliefs(belief.h + 1.0, belief.mu, belief.std, belief.logw)
    with pinned_rng(931):
        other = model.rollout_predict(other_belief, batch)
    for key in ("cproj_video", "cproj_audio", "verbs", "sounds"):
        assert not torch.equal(original[key], other[key])


@pytest.mark.parametrize("K", [1, 2])
@pytest.mark.parametrize("stochastic", [False, True])
def test_actual_scores_ignore_anchor_shortcut_but_cosine_detects_it(K, stochastic, monkeypatch):
    model, belief, batch, changed = example(K, stochastic)
    # Hold filtering fixed only for this diagnostic. Real filtering is not claimed
    # to be invariant to changes in the observed stream.
    monkeypatch.setattr(model, "filter", lambda inputs, **kwargs: (belief, {}))
    score = CombinedScores(model, None, "cpu", gallery_size=7, n_mc=2)
    score.raw_v = torch.randn(7, 1024)
    score.raw_a = torch.randn(7, 768)
    score.refresh()

    original = score.scores(batch)
    edited = score.scores(changed)
    assert original.keys() == edited.keys()
    for key in original:
        if key not in ("video_cosine", "audio_cosine"):
            torch.testing.assert_close(original[key], edited[key], rtol=0, atol=0)
    for name in ("video", "audio"):
        assert torch.all(original[name + "_cosine"] > 0.99)
        assert torch.all(edited[name + "_cosine"] < -0.99)

    # Check the original FixedGalleryRisk implementation as well as the new
    # combined scorer: its audiovisual InfoNCE plus label BCE is anchor-invariant.
    with pinned_rng(931):
        original_risk = score._one_draw(batch, model)
    with pinned_rng(931):
        edited_risk = score._one_draw(changed, model)
    torch.testing.assert_close(original_risk, edited_risk, rtol=0, atol=0)
    assert torch.all(original_risk > 0)
