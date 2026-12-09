#!/usr/bin/env python3
"""Summarize strict-protocol camera-ready runs.

For every label group (e.g. ops_s0/ops_s1/ops_s2 -> ops) and family, report
per-seed paired 95% video-cluster intervals and the seed-averaged interval
(aligned per-window scores averaged over the fixed trained models first, then
10,000 video-cluster bootstrap replicates, bootstrap seed 0), exactly as in the
paired summarizer.  Usage: summarize_strict.py OUT.json RESULT.json [...]
"""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from worldtriage.protocol.paired import summarize_rows

REPLICATES, BOOTSTRAP_SEED = 10000, 0


def seed_averaged(files, family, operators):
    tables = []
    for data in files:
        rows = data['families'][family]['rows']
        tables.append({(r['video_id'], int(r['dataset_index'])): r for r in rows})
    common = set(tables[0])
    if not all(set(t) == common for t in tables):
        raise ValueError(f'{family}: seeds do not share the same test windows')
    averaged = []
    for key in sorted(common):
        examples = [t[key] for t in tables]
        scores = {op: {m: float(np.mean([e['scores'][op][m] for e in examples]))
                       for m in examples[0]['scores'][op]} for op in operators}
        averaged.append({'video_id': key[0], 'dataset_index': key[1], 'scores': scores})
    return summarize_rows(averaged, operators, REPLICATES, BOOTSTRAP_SEED)


def main():
    if len(sys.argv) < 3 or any(a.startswith('-') for a in sys.argv[1:]):
        sys.exit('usage: python -m worldtriage.protocol.summarize_strict OUT.json RESULT.json [RESULT.json ...]')
    out, paths = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    groups = {}
    for path in paths:
        data = json.loads(path.read_text())
        group = re.sub(r'_s[0-2]$', '', data['label'])
        groups.setdefault(group, {})[int(data['seed'])] = (path, data)
    result = {'bootstrap_replicates': REPLICATES, 'bootstrap_seed': BOOTSTRAP_SEED,
              'summarizer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'groups': {}}
    for group, seeds in sorted(groups.items()):
        ordered = [seeds[s][1] for s in sorted(seeds)]
        operators = ordered[0]['settings']['operators'].split(',')
        families = list(ordered[0]['families'])
        entry = {'seeds': sorted(seeds),
                 'files': {s: {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                           for s, (p, _) in sorted(seeds.items())},
                 'operators': operators, 'families': {}}
        for family in families:
            per_seed = {}
            for s in sorted(seeds):
                fam = seeds[s][1]['families'][family]
                summary = summarize_rows(fam['rows'], operators, REPLICATES, BOOTSTRAP_SEED)
                per_seed[s] = {'gain_over_identity': summary['gain_over_identity'],
                               'typed_minus_control': summary['typed_minus_control'],
                               'absolute': summary['absolute'],
                               'routing': fam['summary']['routing']}
            fam_entry = {'per_seed': per_seed}
            if len(seeds) > 1:
                avg = seed_averaged(ordered, family, operators)
                fam_entry['seed_averaged'] = {k: avg[k] for k in ('gain_over_identity', 'typed_minus_control',
                                                                  'absolute', 'n_videos', 'n_windows')}
            entry['families'][family] = fam_entry
        result['groups'][group] = entry
        print('summarized', group, sorted(seeds), families, flush=True)
    out.write_text(json.dumps(result, indent=1))
    print('WROTE', out)


if __name__ == '__main__':
    main()
