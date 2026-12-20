"""Paired HMP2 AUROC contrasts for the two run summaries and two case scores.

Run directly for the Nielsen-ESP L2 example. Pass --registry for all models.
No participant identifiers or individual probabilities are written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_group_decomposition import (
    HERE, MODELS, SOURCES, concordance, evaluate_pairs, mean_score, require,
    sha256_file, validate_inputs,
)
from estiscore import exact_mean_matrix_rows

LABELS = ['Nielsen-ESP', 'PRISM', 'Nielsen-full']
PAIR = 'L2_minus_MLP'
TABLES = ['S12s_conditional_control', 'S12t_repeat_contrasts',
          'S12u_run_diagnostics', 'S12v_control_scores']
REGISTRY_SHA256 = '44165c82ea889d743182942edf563b47450668dd3fcd6763c79cf24c45ca835f'
ATOL = 1e-12


def one_run(x, n, y):
    """Case-by-control kernels for one probability vector, including exact ties."""
    blocks = np.split(x, np.cumsum(n)[:-1])
    first = np.array([v[0] for v in blocks])
    means = np.array([mean_score(v) for v in blocks])
    c, t = y == 1, y == 0
    cf, cm = first[c], means[c]
    tf, tm = first[t], means[t]
    visits = [v for v, is_control in zip(blocks, t) if is_control]
    metrics = {}
    for label, cases in (('first', cf), ('mean', cm)):
        baseline = concordance(cases, tf)
        specimen = np.stack([concordance(cases, v).mean(1) for v in visits], axis=1)
        endpoint = concordance(cases, tm)
        metrics[label + '_window'] = specimen - baseline
        metrics[label + '_averaging'] = endpoint - specimen
        metrics[label + '_total'] = endpoint - baseline
    metrics['joint'] = concordance(cm, tm) - concordance(cf, tf)
    metrics['case_only'] = concordance(cm, tf) - concordance(cf, tf)
    metrics['interaction'] = metrics['mean_total'] - metrics['first_total']
    return metrics, cf, visits, tm


def score_diagnostics(case, visits, control_means):
    """Descriptive score summaries on the control side, with cases at first score."""
    median = np.array([np.median(v) for v in visits])
    upper = np.array([np.quantile(v, .90) for v in visits])
    # Per pair, count strict reversals of the ordering against a majority of visits.
    # Exact ties are excluded from each strict majority, not broken at random.
    below = np.stack([(case[:, None] > v).mean(1) for v in visits], axis=1)
    above = np.stack([(case[:, None] < v).mean(1) for v in visits], axis=1)
    loses = (below > .5) & (case[:, None] < control_means)
    gains = (above > .5) & (case[:, None] > control_means)
    return {
        'median_first_case': np.median(case),
        'median_control_mean': np.median(control_means),
        'median_control_median': np.median(median),
        'median_control_q90': np.median(upper),
        'mean_above_median_controls': int((control_means > median).sum()),
        'pairs': loses.size, 'majority_loss_pairs': int(loses.sum()),
        'majority_gain_pairs': int(gains.sum()),
        'controls_with_majority_loss': int(loses.any(0).sum()),
        'controls_with_majority_gain': int(gains.any(0).sum()),
        'mean_minus_median_pp': 100 * (
            concordance(case, control_means) - concordance(case, median)).mean(),
    }


def run_summary(d):
    row = {}
    for term in ('first_window', 'first_averaging', 'first_total',
                 'mean_total', 'joint', 'interaction'):
        mat = d[term]
        row[term + '_pp'] = mat.mean() * 100
        if term.startswith('first'):
            net = mat.mean(axis=0)
            for name, mask in [('negative', net < -ATOL), ('positive', net > ATOL),
                               ('zero', np.abs(net) <= ATOL)]:
                row[term + '_' + name] = int(mask.sum())
    return row


def mean_dict(rows):
    return {k: np.mean([row[k] for row in rows], axis=0) for k in rows[0]}


def subtract(d1, d2):
    return {k: d1[k] - d2[k] for k in d1}


def paths(x, n, y):
    """One C kernel averages run-specific kernels. D uses the probability ensemble."""
    profiles, summaries = [], []
    complete, two = [], []
    use_two = np.concatenate([np.arange(m) < 2 for m in n])
    for i, v in enumerate([*x, exact_mean_matrix_rows(x)]):
        label = f'run_{i+1:02}' if i < len(x) else 'D'
        metrics, cf, ctrl, cm = one_run(v, n, y)
        profiles.append(dict(path=label, **score_diagnostics(cf, ctrl, cm)))
        summaries.append(dict(path=label, **run_summary(metrics)))
        complete.append(metrics)
        short = one_run(v[use_two], np.minimum(n, 2), y)[0]
        two.append(short)
    full = {'C': mean_dict(complete[:-1]), 'D': complete[-1]}
    early = {'C': mean_dict(two[:-1]), 'D': two[-1]}
    summaries.append(dict(path='C', **run_summary(full['C'])))
    repeat = n[y == 1] >= 2
    require(np.all(n[y == 0] >= 2), 'A control has only one visit')
    repeats = {}
    for path in ('C', 'D'):
        def subset(d):
            return {k: d[k][repeat] for k in ('first_window', 'first_averaging', 'first_total')}
        a, b = subset(full[path]), subset(early[path])
        repeats[path] = {'two_vs_first': b, 'all_vs_first': a, 'all_vs_two': subtract(a, b)}
    return full, repeats, summaries, profiles


def checkpoint(d, a, b):
    """Check identities at every draw, then compute paired percentile intervals."""
    for prefix in ['first_', 'mean_']:
        if prefix + 'total' in d:
            np.testing.assert_allclose(d[prefix+'total'], d[prefix+'window'] + d[prefix+'averaging'],
                                       rtol=0, atol=2e-14)
    checks = dict(d)
    # evaluate_pairs checks component sums on the observed sample and every draw.
    checks.update(control=d['first_total'], control_window=d['first_window'],
                  control_averaging=d['first_averaging'])
    if 'joint' in d:
        checks.update(case=d['case_only'])
        np.testing.assert_allclose(d['mean_total'], d['joint'] - d['case_only'],
                                   rtol=0, atol=2e-14)
    out = evaluate_pairs(checks, a, b, bca=False)
    require(all(row['valid'] == len(a) for row in out), 'Invalid two-class draw')
    return [row for row in out if row['term'] in d]


def emit(tables, metadata, full, repeats, n, y, weights):
    pos, neg = weights[:, y == 1], weights[:, y == 0]
    repeat = n[y == 1] >= 2
    for path in ['C', 'D']:
        for row in checkpoint(full[path], pos, neg):
            tables[0].append(dict(**metadata, path=path, cases=pos.shape[1], controls=neg.shape[1], **row))
        for comparison, d in repeats[path].items():
            for row in checkpoint(d, pos[:, repeat], neg):
                tables[1].append(dict(**metadata, path=path, cases=repeat.sum(), controls=neg.shape[1],
                                      comparison=comparison, **row))


def run(demo, archive=None):
    for f, h in json.loads((demo / 'demo_checksums.json').read_text())['files'].items():
        require(sha256_file(demo / f) == h, 'Input digest mismatch: ' + f)
    order = pd.read_csv(demo / 'order_hmp2_full.csv').sort_values(['participant_id', 'retained_order'])
    people = order.participant_id.unique()
    n = order.groupby('participant_id', sort=False).size().to_numpy()
    draws = pd.read_csv(demo / 'weights_hmp2_full_2000.csv.gz')
    weights = draws.pivot(index='replicate', columns='bootstrap_cluster', values='weight')
    w = weights.loc[:, people].to_numpy(dtype=float)
    if archive:
        require(sha256_file(archive) == REGISTRY_SHA256, 'Unexpected registry digest')
    preds = pd.read_csv(archive or demo / 'predictions_nielsen_esp_to_hmp2_full_l2.csv.gz',
                        float_precision='round_trip')
    require(len(preds) == (638000 if archive else 15840), 'Unexpected registry size')
    tables = [[] for _ in TABLES]
    roster = None
    for src, label in zip(SOURCES if archive else SOURCES[:1], LABELS):
        paired = {}
        for model in MODELS if archive else MODELS[:1]:
            df = preds.loc[(preds.direction == src) & (preds.model == model)].copy()
            for window in ['all', 'earliest']:
                decl = json.loads((demo / f'declaration_{window}.json').read_text())
                decl.update(direction=src, model=model)
                result = validate_inputs(decl, df, draws.assign(direction=src), order=order)
                require(result['status'] == 'PASS', 'Invalid input panel')
            x = df.pivot(index='split', columns='sample_id', values='probability')
            x = x.loc[decl['expected_runs'], order.sample_id].to_numpy()
            y = df.groupby('bootstrap_cluster').outcome_ibd.first().loc[people].to_numpy()
            require(x.shape == (10, 1584) and len(y) == 130 and y.sum() == 103, 'Unexpected panel')
            require((n[y == 1] > 1).sum() == 84, 'Unexpected repeat count')
            if roster is None:
                roster = y
            require(np.array_equal(roster, y), 'Conflicting outcomes across panels')
            full, repeats, summaries, profiles = paths(x, n, y)
            meta = dict(source=label, model=model)
            emit(tables, meta, full, repeats, n, y, w)
            for dest, rows in zip(tables[2:], (summaries, profiles)):
                dest.extend(dict(**meta, **row) for row in rows)
            if model in (MODELS[0], MODELS[-1]):
                paired[model] = (full, repeats)
        if archive:
            (a, ar), (b, br) = paired[MODELS[0]], paired[MODELS[-1]]
            full = {k: subtract(a[k], b[k]) for k in a}
            repeats = {k: {c: subtract(ar[k][c], br[k][c]) for c in ar[k]} for k in ar}
            emit(tables, dict(source=label, model=PAIR), full, repeats, n, roster, w)
    return [pd.DataFrame(t) for t in tables]


def verify(items, directory, panel):
    """Verify every exported field including signs, model labels and row order."""
    for name, output in zip(TABLES, items):
        ref = pd.read_csv(directory / f'Supplementary_Table_{name}.csv', float_precision='round_trip')
        if not panel:
            ref = ref.loc[ref.source.eq(LABELS[0]) & ref.model.eq(MODELS[0])].reset_index(drop=True)
        pd.testing.assert_frame_equal(output, ref, rtol=0., atol=1e-10, check_dtype=False)
        print('Verified', name, len(output))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--registry', type=Path, help='Master prediction registry (.csv.gz)')
    ap.add_argument('--demo', type=Path, default=HERE)
    ap.add_argument('--output', type=Path, default=Path('results/paired'))
    ap.add_argument('--verify', type=Path, metavar='TABLE_DIR',
                    help='Check all results against deposited CSV files before writing')
    args = ap.parse_args()
    items = run(args.demo, args.registry)
    if args.verify:
        require(args.output.resolve() != args.verify.resolve(), 'Use a separate output directory')
        verify(items, args.verify, bool(args.registry))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, df in zip(TABLES, items):
        target = args.output / f'Supplementary_Table_{name}.csv'
        df.to_csv(target, index=False, float_format='%.14g')
        print(target, len(df))


if __name__ == '__main__':
    main()
