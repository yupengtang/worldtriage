"""Test off-grid generation and process-local evaluator isolation."""

from types import SimpleNamespace

import numpy as np
import pytest

from worldtriage.data.corruptions import CorruptionPipeline
from worldtriage.protocol.offgrid import OffgridSuffixPipeline, isolated_override


def material():
    events = [(float(t), 0, "video", np.full(3, t, dtype=np.float16))
              for t in range(2, 16)]
    bank = [("video", np.full(3, 100 + t, dtype=np.float16)) for t in range(5)]
    return events, bank


@pytest.mark.parametrize("fraction,start", [(0.375, 10.), (0.625, 6.)])
def test_exact_offgrid_support_and_preserved_prefix(fraction, start):
    events, bank = material()
    pipeline = OffgridSuffixPipeline(["conflict"], p_apply=1., severity=(3, 3),
                                    mods=("video",), conflict_bank=bank,
                                    suffix_fraction=fraction, preserve_clean=True)
    changed, metadata = pipeline(events, 16., np.random.default_rng(41))
    assert metadata["suffix_fraction"] == fraction
    assert metadata["suffix_start"] == start
    for original, edited in zip(events, changed):
        assert edited[0] == original[0]
        assert edited[4] == (edited[0] >= start)
        assert np.array_equal(edited[6], original[3])
        if edited[4]:
            assert edited[3][0] >= 100
        else:
            assert np.array_equal(edited[3], original[3])


def test_grid_equivalence_proves_only_extent_rule_changes():
    events, bank = material()
    kwargs = dict(p_apply=1., severity=(2, 2), mods=("video",), conflict_bank=bank)
    original = CorruptionPipeline(["conflict"], **kwargs)
    control = OffgridSuffixPipeline(["conflict"], suffix_fraction=0.5, **kwargs)
    first, _ = original(events, 16., np.random.default_rng(17))
    second, _ = control(events, 16., np.random.default_rng(17))
    for a, b in zip(first, second):
        assert a[:3] == b[:3]
        assert a[4] == b[4]
        assert np.array_equal(a[3], b[3])


def test_override_restores_bindings_even_after_failure():
    original_arguments = lambda: "original"
    original_corr = SimpleNamespace(CorruptionPipeline=CorruptionPipeline)
    module = SimpleNamespace(arguments=original_arguments, corr=original_corr)
    args = SimpleNamespace(seed=0)
    with pytest.raises(RuntimeError, match="injected"):
        with isolated_override(module, args, 0.375):
            assert module.arguments() is args
            assert module.corr is not original_corr
            assert original_corr.CorruptionPipeline is CorruptionPipeline
            raise RuntimeError("injected")
    assert module.arguments is original_arguments
    assert module.corr is original_corr
