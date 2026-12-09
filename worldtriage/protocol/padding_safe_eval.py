#!/usr/bin/env python3
"""Run paired evaluation with only the masked-step inference correction.

Intended for independent clean-development innovation strata: these outputs
do not supply final test-gallery performance claims. All checkpoint weights
and frozen routing thresholds are retained. Original source files are untouched.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from worldtriage.protocol import paired as paired
from worldtriage.protocol.gallery import option_value, override_model


def main():
    from worldtriage.protocol import padding_safe_world as padding_safe_world
    destination = option_value(sys.argv[1:], '--out')
    if not destination:
        raise ValueError('--out is required')
    if Path(destination).exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    complete = False
    try:
        with override_model(paired, padding_safe_world.PaddingSafeWorld):
            paired.main()
            complete = True
    finally:
        path = Path(destination)
        if path.exists():
            result = json.loads(path.read_text())
            result['inference_protocol'] = 'padding_safe_event_filter'
            result['gallery_protocol'] = 'evaluation_partition_negatives'
            result['inference_correction'] = {
                'name': 'masked_event_steps_are_exact_state_noops',
                'description': 'Masked or padded event steps preserve belief and latent state; checkpoint weights and frozen policy unchanged',
                'module_path': str(Path(padding_safe_world.__file__).resolve()),
                'module_sha256': hashlib.sha256(Path(padding_safe_world.__file__).read_bytes()).hexdigest(),
                'source_event_model_corrected': True}
            result['padding_wrapper'] = {
                'path': str(Path(__file__).resolve()),
                'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'command': shlex.join([sys.executable, *sys.argv]), 'evaluation_completed': complete}
            path.write_text(json.dumps(result, indent=1))
    print(f'PADDING_SAFE_RESULT {destination}', flush=True)


if __name__ == '__main__':
    main()
