"""Locations of cached features, EPIC annotations and checkpoints.

Set WORLDTRIAGE_DATA to the directory that holds cache/epic and cache/ave,
WORLDTRIAGE_CHECKPOINTS to the downloaded checkpoint directory, and
EPIC_ANNOTATIONS to a clone of the official epic-kitchens-100-annotations.
"""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get('WORLDTRIAGE_DATA', 'data'))
CHECKPOINTS = Path(os.environ.get('WORLDTRIAGE_CHECKPOINTS', 'checkpoints'))
ANNO = Path(os.environ.get('EPIC_ANNOTATIONS', 'third_party/epic-kitchens-100-annotations'))
