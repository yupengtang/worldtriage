#!/usr/bin/env python3
"""Run worldtriage.eval.repair_latency with the strict causal dataset and the
padding-safe filter (same checkpoints, routers, thresholds and batch size)."""

from worldtriage.protocol.causal_data import make_dataset
from worldtriage.protocol.padding_safe_world import PaddingSafeWorld
from worldtriage.eval import repair_latency as latency


def causal_dataset(cache, ids, **kwargs):
    return make_dataset(cache, ids, protocol='causal', **kwargs)


latency.EventWorldModel = PaddingSafeWorld
latency.EventWindowDataset = causal_dataset
if __name__ == '__main__':
    latency.main()
