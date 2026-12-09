#!/usr/bin/env python3
"""Frozen-policy off-grid conflict control using the paired evaluator unchanged.

Only the synthetic suffix fraction changes.  The original donor bank, modality
sampling, independent per-event donor draws, source windows, frozen checkpoints,
calibration policy, shared route masks and paired rollout draws are retained.
The router still predicts its original four-bin extent, without retraining.

Example (on a CUDA device):
  python -m worldtriage.protocol.gallery --evaluator offgrid --fraction 0.375 --seed 0 \
    --dataset epic --protocol causal --operators identity,typed,noise_neighbor_conflict_delete \
    --batches 12 --mc 8 --replicates 10000 --out NEW_RESULT.json
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


from worldtriage.data.corruptions import CorruptionPipeline
from worldtriage.protocol import paired as paired


TRAINING_FRACTIONS = (0.25, 0.5, 0.75, 1.0)


class OffgridSuffixPipeline(CorruptionPipeline):
    """Original independent-donor generator with an explicit suffix fraction."""

    def __init__(self, *args, suffix_fraction, **kwargs):
        super().__init__(*args, **kwargs)
        self.suffix_fraction = float(suffix_fraction)
        if not 0.0 < self.suffix_fraction < 1.0:
            raise ValueError("suffix_fraction must lie strictly between zero and one")
        if self.kinds != ["conflict"]:
            raise ValueError("off-grid control supports only the conflict family")

    def c_conflict(self, events, window_s, severity, rng):
        if not self.conflict_bank:
            raise ValueError("off-grid conflict requires the original donor bank")
        start = window_s * (1.0 - self.suffix_fraction)
        return self._foreign_where(events, lambda time: time >= start, rng)

    def __call__(self, events, window_s, rng):
        changed, metadata = super().__call__(events, window_s, rng)
        metadata["suffix_fraction"] = self.suffix_fraction
        metadata["suffix_start"] = float(window_s * (1.0 - self.suffix_fraction))
        return changed, metadata


@contextmanager
def isolated_override(evaluator, args, fraction):
    """Replace only this imported evaluator's bindings for one invocation.

    No library source or global worldtriage.data.corruptions class is modified.
    Other processes and already-running evaluation jobs are unaffected.
    """
    previous_arguments, previous_corr = evaluator.arguments, evaluator.corr

    def pipeline(*positional, **keywords):
        return OffgridSuffixPipeline(*positional, suffix_fraction=fraction, **keywords)

    evaluator.arguments = lambda: args
    evaluator.corr = SimpleNamespace(CorruptionPipeline=pipeline)
    try:
        yield
    finally:
        evaluator.arguments, evaluator.corr = previous_arguments, previous_corr


def parse_args(argv=None):
    wrapper = argparse.ArgumentParser(add_help=False)
    wrapper.add_argument("--fraction", required=True, type=float)
    own, remaining = wrapper.parse_known_args(argv)
    if not 0.0 < own.fraction < 1.0 or own.fraction in TRAINING_FRACTIONS:
        wrapper.error("--fraction must be in (0,1) and outside 0.25/0.5/0.75/1.0")
    previous = sys.argv
    try:
        sys.argv = [previous[0], *remaining]
        args = paired.arguments()
    finally:
        sys.argv = previous
    args.families = "conflict"
    # Base evaluator writes settings after each family; retaining the explicit
    # fraction there also identifies any partial artifact from an interrupted job.
    args.offgrid_suffix_fraction = own.fraction
    return own.fraction, args


def main(argv=None):
    fraction, args = parse_args(argv)
    destination = Path(args.out)
    # Base main enforces non-overwriting output and a real GPU allocation.
    with isolated_override(paired, args, fraction):
        paired.main()
    result = json.loads(destination.read_text())
    result["offgrid_control"] = {
        "suffix_fraction": fraction,
        "start_fraction": 1.0 - fraction,
        "training_and_decoder_fraction_grid": list(TRAINING_FRACTIONS),
        "router_retrained": False,
        "policy_recalibrated": False,
        "generator_change": "Only suffix start; independent donor sampling and modality selection unchanged",
        "timestamp_definition": "Relative measurement-center time inside the window",
        "severity_field": "Original integer retained for RNG/protocol compatibility; explicit suffix_fraction determines extent",
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    destination.write_text(json.dumps(result, indent=1))
    print(f"OFFGRID fraction={fraction} saved to {destination}", flush=True)


if __name__ == "__main__":
    main()
