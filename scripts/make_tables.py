#!/usr/bin/env python3
"""Generate every camera-ready table and in-text number from result JSON.

Inputs: the paired summaries in results/ and the strict summary written by
worldtriage.protocol.summarize_strict.  Outputs: LaTeX table files in
tables/ plus numbers.json, a flat record of every value quoted
in the main text.  Usage: make_tables.py STRICT_SUMMARY.json [LATENCY.json]
"""
import json
import os
from pathlib import Path
import sys

RB = Path(os.environ.get('WORLDTRIAGE_RESULTS', 'results'))
OUT = Path(os.environ.get('TABLES_OUT', 'tables'))
FAMS = ['clean', 'delay', 'stale', 'noise', 'conflict', 'joint']
FAMNAME = {'clean': 'Clean', 'delay': 'Delay', 'stale': 'Stale', 'noise': 'Noise',
           'conflict': 'Conflict', 'joint': 'Joint'}
NUMBERS = {}


def load(path):
    return json.loads(Path(path).read_text())


def num(x, d=3):
    s = f'{x:.{d}f}'
    if s.startswith('-'):
        if float(s) == 0:
            s = s[1:]
        else:
            return '$-$' + s[1:]
    return s


def ci(t, d=3, scale=1.0):
    m, lo, hi = (v * scale for v in t)
    return f'{num(m, d)} [{num(lo, d)}, {num(hi, d)}]'


def record(key, value):
    NUMBERS[key] = value
    return value


class PairedSummary:
    def __init__(self, name, group):
        self.g = load(RB / name)['groups'][group]

    def mean(self, family, op='typed', metric='risk'):
        return self.g['seed_averaged_video_bootstrap'][family]['gain_over_identity'][op][metric]

    def diff(self, family, op, metric='risk'):
        return self.g['seed_averaged_video_bootstrap'][family]['typed_minus_control'][op][metric]

    def absolute(self, family, op, metric):
        return self.g['seed_averaged_video_bootstrap'][family]['absolute'][op][metric]

    def seed(self, family, s, op='typed', metric='risk'):
        agg = self.g['family_seed_aggregates'][family][f'gain_over_identity.{op}.{metric}']
        return agg['per_seed_point_and_95ci'][str(s)]

    def has(self, family):
        return family in self.g['seed_averaged_video_bootstrap']


class Strict:
    def __init__(self, path):
        self.groups = load(path)['groups']

    def has(self, group, family=None):
        return group in self.groups and (family is None or family in self.groups[group]['families'])

    def mean(self, group, family, op='typed', metric='risk'):
        return self.groups[group]['families'][family]['seed_averaged']['gain_over_identity'][op][metric]

    def diff(self, group, family, op, metric='risk'):
        return self.groups[group]['families'][family]['seed_averaged']['typed_minus_control'][op][metric]

    def absolute(self, group, family, op, metric):
        return self.groups[group]['families'][family]['seed_averaged']['absolute'][op][metric]

    def seed(self, group, family, s=0, op='typed', metric='risk'):
        return self.groups[group]['families'][family]['per_seed'][str(s)]['gain_over_identity'][op][metric]

    def routing(self, group, family, s):
        return self.groups[group]['families'][family]['per_seed'][str(s)]['routing']

    def seeds(self, group):
        return [int(s) for s in self.groups[group]['seeds']]


def write(name, text):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(text.strip() + '\n')
    print('wrote', OUT / name)


def main_table(epic, strict):
    rows = [('WorldTriage', 'rb', 'typed'),
            ('Conflict branch only', 'rb', 'conflict_only'),
            ('Shrink noise, delete conflict', 'rb', 'noise_neighbor_conflict_delete'),
            ('Delete every routed event', 'st', 'delete'),
            ('Soft payload gate', 'st', 'soft_gate'),
            ('Swapped estimators', 'rb', 'swapped')]
    body = []
    for label, src, op in rows:
        cells = []
        for fam in FAMS:
            v = epic.mean(fam, op) if src == 'rb' else strict.mean('ops', fam, op)
            cells.append(num(record(f'main.{op}.{fam}.risk', v)[0]))
        for metric in ('video_r1', 'audio_r1'):
            v = epic.mean('conflict', op, metric) if src == 'rb' else strict.mean('ops', 'conflict', op, metric)
            cells.append(num(100 * record(f'main.{op}.conflict.{metric}', v)[0], 2))
        body.append(label + ' & ' + ' & '.join(cells) + r' \\')
    write('tab_main_rows.tex', '\n'.join(body))


def per_seed_table(epic, strict):
    lines = []
    for s in (0, 1, 2):
        cells = [ci(epic.seed(f, s)) for f in FAMS]
        lines.append(f'{s} & Risk gain & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\midrule')
    for s in (0, 1, 2):
        cells = [f"{strict.routing('ops', f, s)['selected_fraction']:.3f}" for f in FAMS]
        lines.append(f'{s} & Edited fraction & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\midrule')
    for s in (0, 1, 2):
        cells = []
        for f in ('noise', 'conflict', 'joint'):
            r = strict.routing('ops', f, s)
            cells.append(f"{r['precision']:.3f} / {r['recall']:.3f}")
        lines.append(f'{s} & Precision / recall & \\multicolumn{{3}}{{c}}{{n/a}} & ' + ' & '.join(cells) + r' \\')
    write('tab_s_perseed.tex', '\n'.join(lines))
    for f in ('conflict',):
        fr = [strict.routing('ops', f, s) for s in (0, 1, 2)]
        record('route.conflict.fraction', [r['selected_fraction'] for r in fr])
        record('route.conflict.precision', [r['precision'] for r in fr])
        record('route.conflict.recall', [r['recall'] for r in fr])


def operator_table(epic, strict):
    rows = [('WorldTriage', 'rb', 'typed'), ('Noise branch only', 'rb', 'noise_only'),
            ('Conflict branch only', 'rb', 'conflict_only'),
            ('Shrink noise, delete conflict', 'rb', 'noise_neighbor_conflict_delete'),
            ('Delete every routed event', 'st', 'delete'), ('Soft payload gate', 'st', 'soft_gate'),
            ('Neighbor shrink on both routes', 'st', 'neighbors_all'),
            ('Last-trusted shrink on both routes', 'st', 'last_all'),
            ('Swapped estimators', 'rb', 'swapped')]
    lines = []
    for label, src, op in rows:
        cells = [ci(epic.mean(f, op) if src == 'rb' else strict.mean('ops', f, op)) for f in FAMS]
        lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
    write('tab_s_operators.tex', '\n'.join(lines))
    lines = []
    for op, label in (('noise_neighbor_conflict_delete', 'Shrink noise, delete conflict'),
                      ('conflict_only', 'Conflict branch only'), ('noise_only', 'Noise branch only'),
                      ('swapped', 'Swapped estimators')):
        cells = [ci(epic.diff(f, op)) for f in FAMS]
        lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
        for f in FAMS:
            record(f'diff.{op}.{f}.risk', epic.diff(f, op))
    for op in ('delete', 'soft_gate', 'neighbors_all', 'last_all'):
        for f in FAMS:
            record(f'diff.{op}.{f}.risk', strict.diff('ops', f, op))
    write('tab_s_paired.tex', '\n'.join(lines))
    # reproduction check: strict ops WorldTriage must match the corrected paired runs
    check = {f: [epic.mean(f, 'typed')[0], strict.mean('ops', f, 'typed')[0]] for f in FAMS}
    record('check.ops_typed_vs_corrected', check)


def predictive_table(epic):
    lines = []
    for metric, label, scale, d in (('video_r1', 'Video R@1 (points)', 100, 2),
                                    ('audio_r1', 'Audio R@1 (points)', 100, 2),
                                    ('video_cosine', 'Video cosine', 1, 4),
                                    ('audio_cosine', 'Audio cosine', 1, 4)):
        cells = [ci(epic.mean(f, 'typed', metric), d, scale) for f in FAMS]
        lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\midrule')
    for metric, label, scale, d in (('risk', 'Risk (nats)', 1, 3), ('video_r1', 'Video R@1 (\\%)', 100, 2),
                                    ('audio_r1', 'Audio R@1 (\\%)', 100, 2)):
        for op, name in (('identity', 'corrupted'), ('typed', 'WorldTriage')):
            cells = [num(scale * record(f'abs.{op}.{f}.{metric}', epic.absolute(f, op, metric))[0], d)
                     for f in FAMS]
            lines.append(f'{label}, {name} & ' + ' & '.join(cells) + r' \\')
    write('tab_s_predictive.tex', '\n'.join(lines))


def ood_table(strict):
    names = {'noise_laplace': 'Laplace noise', 'noise_student': 'Student-$t$ noise',
             'noise_impulse': 'Sparse impulse noise', 'noise_quantize': 'Quantization',
             'noise_block': 'Contiguous channel dropout', 'joint_overlap': 'Same-modality noise + suffix',
             'conflict_coherent': 'Ordered donor segment', 'conflict_gradual': 'Gradual foreign mixture',
             'conflict_interval': 'Interior interval', 'conflict_disjoint': 'Disjoint intervals',
             'conflict_prefix': 'Prefix'}
    lines = []
    for group, fams in (('ood1', ['noise_laplace', 'noise_student', 'noise_impulse', 'noise_quantize',
                                  'noise_block', 'joint_overlap']),
                        ('ood2', ['conflict_coherent', 'conflict_gradual', 'conflict_interval',
                                  'conflict_disjoint', 'conflict_prefix'])):
        if not strict.has(group):
            lines.append(r'\PENDING')
            continue
        for f in fams:
            vals = [ci(strict.mean(group, f, 'typed', m), d, sc)
                    for m, d, sc in (('risk', 3, 1), ('video_r1', 2, 100), ('audio_r1', 2, 100))]
            vals.append(ci(strict.diff(group, f, 'noise_neighbor_conflict_delete')))
            pos = sum(strict.seed(group, f, s)[1] > 0 for s in strict.seeds(group))
            record(f'ood.{f}.risk', strict.mean(group, f))
            record(f'ood.{f}.positive_seed_intervals', pos)
            lines.append(names[f] + ' & ' + ' & '.join(vals) + f' & {pos}/3' + r' \\')
        if group == 'ood1':
            lines.append(r'\midrule')
    write('tab_s_ood.tex', '\n'.join(lines))


def extent_table(epic, strict):
    lines = []
    sources = []
    for group, label in (('sev1', '25\\% suffix'), ('sev2', '50\\% suffix')):
        if strict.has(group, 'conflict'):
            sources.append((label, lambda m, g=group: strict.mean(g, 'conflict', 'typed', m),
                            lambda s, g=group: strict.seed(g, 'conflict', s)))
    sources.append(('75\\% suffix (primary)', lambda m: epic.mean('conflict', 'typed', m),
                    lambda s: epic.seed('conflict', s)))
    for frac, name in (('0.375', 'summary_offgrid0375.json'), ('0.625', 'summary_offgrid0625.json')):
        rb = PairedSummary(name, f'offgrid_suffix_control:epic:causal:fraction={frac}')
        sources.append((f'{frac} suffix (off grid)', lambda m, r=rb: r.mean('conflict', 'typed', m),
                        lambda s, r=rb: r.seed('conflict', s)))
    for label, mean, seed in sources:
        vals = [ci(mean(m), d, sc) for m, d, sc in (('risk', 3, 1), ('video_r1', 2, 100), ('audio_r1', 2, 100))]
        pos = sum(seed(s)[1] > 0 for s in (0, 1, 2))
        record(f'extent.{label}', {'risk': mean('risk'), 'positive': pos})
        lines.append(label + ' & ' + ' & '.join(vals) + f' & {pos}/3' + r' \\')
    write('tab_s_extent.tex', '\n'.join(lines))


def joint_table(epic):
    lines = []
    for op, label in (('typed', 'WorldTriage'), ('conflict_only', 'Conflict branch only'),
                      ('noise_only', 'Noise branch only'),
                      ('noise_neighbor_conflict_delete', 'Shrink noise, delete conflict'),
                      ('swapped', 'Swapped estimators')):
        vals = [ci(epic.mean('joint', op, m), d, sc) for m, d, sc in (('risk', 3, 1), ('video_r1', 2, 100),
                                                                       ('audio_r1', 2, 100))]
        lines.append(label + ' & ' + ' & '.join(vals) + r' \\')
    write('tab_s_joint.tex', '\n'.join(lines))


def seed_rows(fams, mean, seed, label_of):
    lines = []
    for f in fams:
        cells = [ci(mean(f))] + [ci(seed(f, s)) for s in (0, 1, 2)]
        lines.append(label_of(f) + ' & ' + ' & '.join(cells) + r' \\')
    return lines


def transfer_tables(strict):
    ave = PairedSummary('summary_ave.json', 'ave:causal')
    lines = seed_rows(FAMS, lambda f: ave.mean(f), lambda f, s: ave.seed(f, s), FAMNAME.get)
    if strict.has('avecoh', 'conflict_coherent'):
        lines += [r'\midrule'] + seed_rows(['conflict_coherent'], lambda f: strict.mean('avecoh', f),
                                           lambda f, s: strict.seed('avecoh', f, s),
                                           lambda f: 'Ordered donor')
    for f in ('conflict', 'joint'):
        record(f'ave.{f}', ave.mean(f))
        for m in ('video_r1', 'audio_r1'):
            record(f'ave.{f}.{m}', ave.mean(f, 'typed', m))
    write('tab_s_ave.tex', '\n'.join(lines))
    sync = PairedSummary('summary_receivers.json', 'cross_encoder_payload_transfer:epic:causal')
    fams = [f for f in FAMS if sync.has(f)]
    write('tab_s_receivers.tex', '\n'.join(seed_rows(fams, lambda f: sync.mean(f), lambda f, s: sync.seed(f, s),
                                                     FAMNAME.get)))
    for f in fams:
        record(f'receivers.{f}', sync.mean(f))
    for m in ('video_r1', 'audio_r1'):
        record(f'receivers.conflict.{m}', sync.mean('conflict', 'typed', m))
    for group, name, fams in (('meanprop', 'tab_s_meanprop.tex', FAMS),
                              ('lambda', 'tab_s_lambda.tex', ['clean', 'delay', 'stale', 'noise', 'conflict'])):
        if strict.has(group):
            fams = [f for f in fams if strict.has(group, f)]
            write(name, '\n'.join(seed_rows(fams, lambda f, g=group: strict.mean(g, f),
                                            lambda f, s, g=group: strict.seed(g, f, s), FAMNAME.get)))
            for f in fams:
                record(f'{group}.{f}', strict.mean(group, f))


def training_control(strict):
    if not (strict.has('cleantrain') and strict.has('ops')):
        write('tab_s_cleantrain.tex', r'\PENDING')
        return
    fams = [f for f in ['clean', 'delay', 'stale', 'noise', 'conflict'] if strict.has('cleantrain', f)]
    lines = []
    for metric, target in (('video_r1', 'Video'), ('audio_r1', 'Audio')):
        for group, name in (('ops', 'Augmented'), ('cleantrain', 'Clean-only')):
            cells = [num(100 * record(f'train.{group}.{f}.{metric}',
                                      strict.absolute(group, f, 'identity', metric))[0], 2) for f in fams]
            lines.append(f'{name} & {target} & ' + ' & '.join(cells) + r' \\')
    write('tab_s_cleantrain.tex', '\n'.join(lines))
    write('tab_s_cleantrain_perseed.tex', '\n'.join(seed_rows(fams, lambda f: strict.mean('cleantrain', f),
                                                            lambda f, s: strict.seed('cleantrain', f, s),
                                                            FAMNAME.get)))


def oracle_table(strict):
    if not strict.has('oracle'):
        write('tab_s_oracle.tex', r'\PENDING')
        return
    lines = []
    for f in ('delay', 'stale', 'noise', 'conflict'):
        cells = [ci(strict.mean('oracle', f, op)) for op in ('typed', 'clean_restore', 'label_delete')]
        record(f'oracle.{f}', {op: strict.mean('oracle', f, op) for op in ('typed', 'clean_restore', 'label_delete')})
        lines.append(FAMNAME[f] + ' & ' + ' & '.join(cells) + r' \\')
    write('tab_s_oracle.tex', '\n'.join(lines))


def router_table(epic, strict):
    lines = []
    for group, label in (('pointwise', 'Pointwise event head'), ('structured', 'Mean-score suffix decoder'),
                         ('payload', 'Payload-only window router'), ('sequence', 'Per-event Transformer')):
        if not strict.has(group, 'conflict'):
            lines.append(label + r' & \PENDING \\')
            continue
        r = strict.routing(group, 'conflict', 0)
        cells = [ci(strict.seed(group, 'conflict', 0)), ci(strict.seed(group, 'noise', 0)),
                 f"{r['selected_fraction']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}"]
        record(f'router.{group}', strict.seed(group, 'conflict', 0))
        lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
    r = strict.routing('ops', 'conflict', 0)
    cells = [ci(epic.seed('conflict', 0)), ci(epic.seed('noise', 0)), f"{r['selected_fraction']:.3f}",
             f"{r['precision']:.3f}", f"{r['recall']:.3f}"]
    lines.append('WorldTriage window router & ' + ' & '.join(cells) + r' \\')
    write('tab_s_routers.tex', '\n'.join(lines))
    if strict.has('changepoint'):
        rows = seed_rows([f for f in ('conflict', 'conflict_coherent') if strict.has('changepoint', f)],
                         lambda f: strict.mean('changepoint', f), lambda f, s: strict.seed('changepoint', f, s),
                         {'conflict': 'Suffix conflict', 'conflict_coherent': 'Ordered donor'}.get)
        write('tab_s_changepoint.tex', '\n'.join(rows))
        record('changepoint.conflict', strict.mean('changepoint', 'conflict'))


def anticipation_numbers():
    a = load(RB / 'summary_anticipation.json')
    out = {}
    for fam, entry in a['families'].items():
        out[fam] = {'identity_top1': entry['absolute']['identity']['top1'],
                    'typed_top1': entry['absolute']['typed']['top1'],
                    'gain_top1': entry['gain_over_identity']['typed']['top1']}
    record('anticipation', out)
    record('anticipation.prior_top1', a['clean_dev_prior_baseline']['0']['top1'])
    lines = []
    for fam in ('clean', 'delay', 'stale', 'noise', 'conflict', 'joint'):
        if fam not in out:
            continue
        o = out[fam]
        lines.append(f"{FAMNAME[fam]} & {num(100 * o['identity_top1'][0], 2)} & {num(100 * o['typed_top1'][0], 2)}"
                     f" & {ci(o['gain_top1'], 2, 100)}" + r' \\')
    write('tab_s_anticipation.tex', '\n'.join(lines))


def valid_change_numbers(epic):
    d = epic.g['clean_change_seed_aggregates']
    rec = {}
    for stratum in ('change', 'change_high_innovation'):
        counts = d[stratum]['counts_by_seed']
        agg = d[stratum]['prediction_seed_aggregates']['gain_over_identity.typed.risk']['per_seed_point_and_95ci']
        rec[stratum] = {s: {'events': counts[s]['events'], 'anchored': counts[s]['history_anchored'],
                            'unedited_fraction': 1 - counts[s]['actually_changed_events'] / counts[s]['events'],
                            'risk_gain': agg[s]} for s in counts}
    record('valid_change', rec)


def main():
    strict = Strict(sys.argv[1])
    epic = PairedSummary('summary_epic.json', 'epic:causal')
    main_table(epic, strict)
    per_seed_table(epic, strict)
    operator_table(epic, strict)
    predictive_table(epic)
    ood_table(strict)
    extent_table(epic, strict)
    joint_table(epic)
    transfer_tables(strict)
    training_control(strict)
    oracle_table(strict)
    router_table(epic, strict)
    anticipation_numbers()
    valid_change_numbers(epic)
    for f in FAMS:
        record(f'epic.{f}', epic.mean(f))
        record(f'epic.{f}.seeds', [epic.seed(f, s) for s in (0, 1, 2)])
        for m in ('video_r1', 'audio_r1'):
            record(f'epic.{f}.{m}', epic.mean(f, 'typed', m))
    if len(sys.argv) > 2:
        record('latency', load(sys.argv[2]))
    (OUT / 'numbers.json').write_text(json.dumps(NUMBERS, indent=1))
    print('wrote', OUT / 'numbers.json')


if __name__ == '__main__':
    main()
