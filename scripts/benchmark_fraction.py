"""Reproduce Table S15a on the two-model, two-run synthetic tied-score fixture.

The reference uses rational pair enumeration and threshold-by-threshold precision.
The evaluator is the EstiScore scoring kernel, with a unit multiplicity per person.
Absolute errors are measured against the nearest binary64 reference value.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
from io import StringIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estiscore import ALL_METRICS, _score_single_model_arrays

FIXTURE = """sample_id,participant_id,outcome_ibd,m1_r1,m1_r2,m2_r1,m2_r2
u0_s1,u0,1,15/16,15/16,14/16,4/16
u0_s2,u0,1,15/16,15/16,4/16,14/16
u0_s3,u0,1,14/16,14/16,12/16,4/16
u1_s1,u1,1,6/16,6/16,14/16,6/16
u2_s1,u2,1,4/16,6/16,6/16,14/16
u3_s1,u3,0,5/16,5/16,10/16,4/16
u4_s1,u4,0,7/16,7/16,4/16,10/16
u4_s2,u4,0,7/16,7/16,8/16,8/16
u5_s1,u5,0,10/16,4/16,2/16,8/16
u5_s2,u5,0,4/16,10/16,8/16,2/16
"""
OBJECTS = ('A', 'E', 'C', 'B', 'E_B', 'D')
MODELS = ('M1_cluster_favored', 'M2_ensemble_participant')
OUTFILE = 'Supplementary_Table_S15a_exact_rational_tie_benchmark.csv'


def mean(v):
    return sum(v, F(0)) / len(v)


def exact_scores(y, p, w):
    """Independent, scalar calculation on exact fractions with grouped ties."""
    pos = [i for i, value in enumerate(y) if value]
    neg = [i for i, value in enumerate(y) if not value]
    wp, wn = sum(w[i] for i in pos), sum(w[i] for i in neg)
    prevalence = wp / (wp + wn)
    auc = sum(w[i] * w[j] * (int(p[i] > p[j]) + F(int(p[i] == p[j]), 2))
              for i in pos for j in neg) / (wp * wn)
    ap, std = F(0), F(0)
    for i in pos:
        tp = sum((w[j] for j in pos if p[j] >= p[i]), F(0))
        fp = sum((w[j] for j in neg if p[j] >= p[i]), F(0))
        ap += (w[i] / wp) * tp / (tp + fp)
        std += (w[i] / wp) * (tp * wn) / (tp * wn + fp * wp)
    brier = sum(wi * (pi - yi)**2 for wi, pi, yi in zip(w, p, y)) / (wp + wn)
    return dict(roc_auc=auc, average_precision=ap, ap_minus_prevalence=ap-prevalence,
                ap_skill_normalized=(ap-prevalence)/(1-prevalence), ap_std_05=std,
                brier=brier, brier_skill_score=1-brier/(prevalence*(1-prevalence)))


def references(samples, runs):
    groups = list(samples.groupby('bootstrap_cluster', sort=False).indices.values())
    y = samples.outcome_ibd.tolist()
    py = [y[g[0]] for g in groups]
    sizes = samples.groupby('bootstrap_cluster').sample_id.transform('size').tolist()
    w = [F(1, m) for m in sizes]
    ensemble = [mean(col) for col in zip(*runs)]

    def path(p):
        personal = [mean([p[i] for i in g]) for g in groups]
        return (exact_scores(y, p, [F(1)] * len(p)),
                exact_scores(y, p, w),
                exact_scores(py, personal, [F(1)] * len(py)))

    def within(p):
        return mean([mean([(p[i] - mean([p[j] for j in g]))**2 for i in g]) for g in groups])

    pooled = [path(r) for r in runs]
    ref = {obj: {k: mean([a[i][k] for a in pooled]) for k in ALL_METRICS}
           for i, obj in enumerate(OBJECTS[:3])}
    ref.update(zip(OBJECTS[3:], path(ensemble)))
    if (ref['E']['brier'] - ref['C']['brier'] != mean([within(r) for r in runs])
            or ref['E_B']['brier'] - ref['D']['brier'] != within(ensemble)):
        raise ArithmeticError('Brier variance identity failed')
    return ref


def benchmark(fixture=None):
    data = pd.read_csv(fixture or StringIO(FIXTURE))
    pd.testing.assert_frame_equal(data, pd.read_csv(StringIO(FIXTURE)))
    samples = data[['sample_id', 'participant_id', 'outcome_ibd']].rename(
        columns={'participant_id': 'bootstrap_cluster'})
    people = samples[['bootstrap_cluster', 'outcome_ibd']].drop_duplicates()
    decl = dict(expected_runs=[1, 2], metrics=list(ALL_METRICS), interval='percentile_95',
                rules=[{'object': obj} for obj in OBJECTS])
    rows = []
    for i, label in enumerate(MODELS, 1):
        runs = [list(map(F, data[f'm{i}_r{r}'])) for r in (1, 2)]
        frame = pd.concat([samples.assign(split=j, probability=list(map(float, p)))
                           for j, p in enumerate(runs, 1)], ignore_index=True)
        ref = references(samples, runs)
        scores, _ = _score_single_model_arrays(decl, frame, np.ones((1, len(people))),
                                               samples, people)
        for obj in OBJECTS:
            for metric in ALL_METRICS:
                exact = ref[obj][metric]
                fp = float(scores[obj][metric][0])
                err = abs(float(exact) - fp)
                rows.append(dict(model=label, object=obj, metric=metric, exact_fraction=str(exact),
                                 exact_float=float(exact), evaluator_value=fp, abs_error=err,
                                 reference_hex=float(exact).hex(), evaluator_hex=fp.hex()))
    result = pd.DataFrame(rows)
    if len(rows) != 84 or not (result.abs_error < 1e-14).all():
        raise ArithmeticError('Unexpected benchmark size or precision')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, help='Optional copy of the bundled fixture')
    parser.add_argument('--output', type=Path, default=Path('results/numeric'))
    args = parser.parse_args()
    result = benchmark(args.fixture)
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / OUTFILE, float_format='%.17g', index=False)
    print(result.groupby('metric').abs_error.agg(['size', 'max']).to_string())
    print(f'Overall maximum discrepancy from rounded reference: {result.abs_error.max():.17g}')
