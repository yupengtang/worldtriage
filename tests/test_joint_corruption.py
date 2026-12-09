import numpy as np

from worldtriage.data.corruptions import CorruptionPipeline


def _events():
    events = []
    for mod_id, mod in enumerate(("video", "audio")):
        for t in (1.0, 3.0, 6.0, 9.0):
            events.append((t, mod_id, mod,
                           np.full(8, 1 + mod_id, dtype=np.float16)))
    return events


def test_joint_corruption_marks_two_distinct_modalities():
    bank = [(mod, np.full(8, 9, dtype=np.float16))
            for mod in ("video", "audio")]
    pipe = CorruptionPipeline(["joint"], p_apply=1.0, severity=(3, 3),
                              mods=("video", "audio"), conflict_bank=bank,
                              preserve_clean=True)
    out, meta = pipe(_events(), 10.0, np.random.default_rng(7))

    marked_mods = {event[2] for event in out if event[4]}
    assert meta == {"applied": 1.0, "kind": 0.0, "severity": 3.0}
    assert marked_mods == {"video", "audio"}
    assert all(len(event) == 7 for event in out)


def test_joint_corruption_preserves_a_clean_conflict_prefix():
    bank = [(mod, np.full(8, 9, dtype=np.float16))
            for mod in ("video", "audio")]
    pipe = CorruptionPipeline(["joint"], p_apply=1.0, severity=(3, 3),
                              mods=("video", "audio"), conflict_bank=bank,
                              preserve_clean=True)
    out, _ = pipe(_events(), 10.0, np.random.default_rng(7))

    # Exactly one modality is corrupted throughout by noise; the other has a
    # clean event before the severity-3 conflict suffix begins at t=2.5.
    marked_by_mod = {
        mod: [event[4] for event in out if event[2] == mod]
        for mod in ("video", "audio")
    }
    assert sorted(sum(flags) for flags in marked_by_mod.values()) == [3, 4]


def test_unseen_noise_laws_change_only_one_modality():
    for family in ("noise_laplace", "noise_student", "noise_impulse",
                   "noise_quantize", "noise_block"):
        pipe = CorruptionPipeline([family], p_apply=1.0, severity=(3, 3),
                                  mods=("video", "audio"), preserve_clean=True)
        out, _ = pipe(_events(), 10.0, np.random.default_rng(11))
        marked = {event[2] for event in out if event[4]}
        assert len(marked) == 1


def test_interval_and_prefix_conflicts_violate_suffix_training_shape():
    bank = [(mod, np.full(8, 9, dtype=np.float16))
            for mod in ("video", "audio")]
    for family in ("conflict_interval", "conflict_disjoint", "conflict_prefix"):
        pipe = CorruptionPipeline([family], p_apply=1.0, severity=(2, 2),
                                  mods=("video", "audio"), conflict_bank=bank,
                                  preserve_clean=True)
        out, _ = pipe(_events(), 10.0, np.random.default_rng(3))
        affected = [event for event in out if event[4]]
        assert affected
        assert len({event[2] for event in affected}) == 1


def test_random_interval_keeps_clean_events_on_both_sides():
    bank = [(mod, np.full(8, 9, dtype=np.float16))
            for mod in ("video", "audio")]
    pipe = CorruptionPipeline(["conflict_random_interval"], p_apply=1.0,
                              severity=(3, 3), mods=("video", "audio"),
                              conflict_bank=bank, preserve_clean=True)
    out, _ = pipe(_events(), 10.0, np.random.default_rng(17))
    affected = [event for event in out if event[4]]
    assert affected
    mod = affected[0][2]
    same_modality = sorted((event for event in out if event[2] == mod),
                           key=lambda event: event[0])
    flags = [event[4] for event in same_modality]
    assert any(flags) and not flags[0] and not flags[-1]


def test_gradual_conflict_preserves_prefix_and_mixes_payloads():
    bank = [(mod, np.full(8, 9, dtype=np.float16))
            for mod in ("video", "audio")]
    pipe = CorruptionPipeline(["conflict_gradual"], p_apply=1.0,
                              severity=(3, 3), mods=("video", "audio"),
                              conflict_bank=bank, preserve_clean=True)
    out, _ = pipe(_events(), 10.0, np.random.default_rng(13))
    affected = [event for event in out if event[4]]
    assert affected
    mod = affected[0][2]
    assert any(not event[4] for event in out if event[2] == mod)
    assert any(np.all(event[3] < 9.) for event in affected)


def test_coherent_conflict_uses_one_ordered_donor_segment():
    events = [(float(index), 0, "video",
               np.full(4, index, dtype=np.float16))
              for index in range(8)]
    sequence = np.stack([np.full(4, 20 + index, dtype=np.float16)
                         for index in range(8)])
    pipe = CorruptionPipeline(
        ["conflict_coherent"], p_apply=1., severity=(3, 3), mods=("video",),
        conflict_sequences=[("video", sequence)], preserve_clean=True)
    changed, _ = pipe(events, 8., np.random.default_rng(4))
    suffix = [event for event in changed if event[4]]
    values = [float(event[3][0]) for event in suffix]
    assert len(suffix) == 6
    assert values == list(np.arange(values[0], values[0] + 6))


def test_joint_overlap_marks_exactly_one_modality():
    bank = [(mod, np.full(8, 9, dtype=np.float16))
            for mod in ("video", "audio")]
    pipe = CorruptionPipeline(["joint_overlap"], p_apply=1.0,
                              severity=(3, 3), mods=("video", "audio"),
                              conflict_bank=bank, preserve_clean=True)
    out, _ = pipe(_events(), 10.0, np.random.default_rng(5))
    assert len({event[2] for event in out if event[4]}) == 1


def test_duplicate_supported_kind_keeps_canonical_label():
    pipeline = CorruptionPipeline(
        ["delay", "stale", "noise", "conflict", "conflict",
         "conflict_interval"],
        p_apply=1., severity=(3, 3), mods=("video",),
        conflict_bank=[("video", np.ones(8, dtype=np.float16) * 9)],
    )

    class DuplicateChoiceRng:
        """Force the duplicated conflict entry while delegating other draws."""

        def __init__(self):
            self.base = np.random.default_rng(4)

        def random(self, *args, **kwargs):
            return self.base.random(*args, **kwargs)

        def integers(self, high, *args, **kwargs):
            if high == len(pipeline.kinds):
                return 4
            return self.base.integers(high, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.base, name)

    _, meta = pipeline(_events(), 10., DuplicateChoiceRng())
    assert meta["kind"] == 3.
