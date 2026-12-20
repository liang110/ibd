"""Audit S12s and S12t independently using sorted first and mean case scores.

This audit uses the project prediction, multiplicity and order archives directly.
No paired kernel functions or EstiScore scoring functions are imported.
"""
import argparse
from fractions import Fraction
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


DIGESTS = {
    'master_prediction_registry.csv.gz':
        '44165c82ea889d743182942edf563b47450668dd3fcd6763c79cf24c45ca835f',
    'master_shared_weights_2000.csv.gz':
        '096c09436bfb952893442545ac8a6632ebaf7259bec3067f1fb3809ae41227d5',
    'master_specimen_order.csv':
        'b437c77c5ff904e2c4c26a4d6d596bd2406bb2e1c18943c981e92f2cd354a7d5',
}
SOURCES = {
    'NielsenESP_to_HMP2_full': 'Nielsen-ESP',
    'NielsenHB_2014_to_HMP2_full': 'Nielsen-full',
    'PRISM_to_HMP2_full': 'PRISM',
}
MODELS = ['logistic_l2', 'elastic_net', 'linear_svm', 'random_forest', 'xgboost',
          'shallow_mlp_es_off']


def mean(x):
    return float(sum(map(Fraction.from_float, map(float, x))) / len(x))


def aurocs(cases, controls, wc, wt):
    """Weighted survival of the case scores at each control score, with half ties."""
    order = np.argsort(cases)
    cumulative = np.pad(np.cumsum(wc[:, order], axis=1), ((0, 0), (1, 0)))

    def survival(x):
        j = np.searchsorted(cases[order], x, side='left')
        k = np.searchsorted(cases[order], x, side='right')
        return 1 - (cumulative[:, j] + cumulative[:, k]) / (2 * cumulative[:, [-1]])

    def pool(z):
        return (wt * z).sum(1) / wt.sum(1)

    n = np.array([len(v) for v in controls])
    win = survival(np.concatenate(controls))
    per_person = np.add.reduceat(win, np.r_[0, n.cumsum()[:-1]], axis=1) / n
    return (pool(survival([v[0] for v in controls])), pool(per_person),
            pool(survival([mean(v) for v in controls])))


def audit(x, n, y, w):
    cases = np.where(y == 1)[0]
    controls = np.where(y == 0)[0]
    repeat = n[cases] >= 2
    wc, wt = w[:, cases], w[:, controls]
    cells = np.split(x, n.cumsum()[:-1])
    ctrl = [cells[j] for j in controls]
    first = np.array([cells[j][0] for j in cases])
    means = np.array([mean(cells[j]) for j in cases])
    a, b, c = aurocs(first, ctrl, wc, wt)
    d, e, g = aurocs(means, ctrl, wc, wt)
    v1, v2, v3 = aurocs(first[repeat], ctrl, wc[:, repeat], wt)
    h1, h2, h3 = aurocs(first[repeat], [v[:2] for v in ctrl], wc[:, repeat], wt)
    np.testing.assert_array_equal(v1, h1)
    return dict(first_window=b-a, first_averaging=c-b, first_total=c-a,
                mean_window=e-d, mean_averaging=g-e, mean_total=g-d,
                joint=g-a, case_only=d-a, interaction=(g-a)-(d-a)-(c-a),
                two_vs_first__first_window=h2-h1, two_vs_first__first_averaging=h3-h2,
                two_vs_first__first_total=h3-h1, all_vs_first__first_window=v2-v1,
                all_vs_first__first_averaging=v3-v2, all_vs_first__first_total=v3-v1,
                all_vs_two__first_window=v2-h2, all_vs_two__first_averaging=(v3-v2)-(h3-h2),
                all_vs_two__first_total=v3-h3)


def compare(calc, source, model, tables):
    errors = []
    for table in tables:
        rows = table[table.model.eq(model) & table.source.eq(source)]
        keys = ['path', 'term'] + (['comparison'] if 'comparison' in rows else [])
        if len(rows) != 18 or rows.duplicated(keys).any():
            raise ValueError('Unexpected contrast rows')
        for r in rows.itertuples():
            term = r.comparison + '__' + r.term if hasattr(r, 'comparison') else r.term
            val = calc[r.path][term]
            estimates = 100 * np.r_[val[0], np.quantile(val[1:], [.025, .975])]
            reported = np.array([r.point_pp, r.lo_pp, r.hi_pp])
            np.testing.assert_allclose(estimates, reported, atol=1e-10, rtol=0)
            signs = [np.sum(val[1:] < -1e-12), np.sum(val[1:] > 1e-12),
                     np.sum(np.abs(val[1:]) <= 1e-12), len(val)-1]
            np.testing.assert_array_equal(signs, [r.negative, r.positive, r.zero, r.valid])
            errors.append(np.max(np.abs(estimates - reported)))
    return errors


def verify(archive, directory):
    for name, digest in DIGESTS.items():
        if hashlib.sha256((archive / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected data archive digest for {name}')
    reg = pd.read_csv(archive / 'master_prediction_registry.csv.gz', float_precision='round_trip')
    orders = pd.read_csv(archive / 'master_specimen_order.csv')
    orders = orders[orders.target == 'HMP2_full']
    weights = pd.read_csv(archive / 'master_shared_weights_2000.csv.gz')
    weights = weights[weights.direction.isin(SOURCES)]
    tables = [pd.read_csv(directory / f'Supplementary_Table_{name}.csv') for name in
              ('S12s_conditional_control', 'S12t_repeat_contrasts')]
    if any(len(t) != 378 for t in tables):
        raise ValueError('Expected 378 rows in each input table')
    errors = []
    for key, source in SOURCES.items():
        # The archive records positive multiplicities only.
        wp = weights[weights.direction == key].pivot(
            index='replicate', columns='bootstrap_cluster', values='weight').fillna(0)
        models = {}
        for model in MODELS:
            rows = reg[(reg.direction == key) & (reg.model == model)]
            base = rows.merge(orders, on='sample_id', validate='many_to_one').sort_values(
                ['bootstrap_cluster', 'retained_order', 'split'])
            info = base.drop_duplicates('sample_id').groupby('bootstrap_cluster').agg(
                y=('outcome_ibd', 'first'), n=('sample_id', 'size'))
            w = np.vstack([np.ones(len(info)), wp[info.index].values])
            probs = base.probability.to_numpy().reshape(-1, 10)
            n, y = info.n.values, info.y.values
            called = [audit(run, n, y, w) for run in probs.T]
            models[model] = {
                'C': {k: np.mean([v[k] for v in called], axis=0) for k in called[0]},
                'D': audit(np.array([mean(v) for v in probs]), n, y, w),
            }
        left, right = models['logistic_l2'], models['shallow_mlp_es_off']
        models['L2_minus_MLP'] = {p: {k: left[p][k]-right[p][k] for k in left[p]}
                                  for p in ('C', 'D')}
        for model, calc in models.items():
            errors.extend(compare(calc, source, model, tables))
    print(f'{len(errors)} rows verified. Maximum discrepancy {max(errors):.4g} pp.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--tables', type=Path, default=Path('supplementary_tables'))
    args = parser.parse_args()
    verify(args.archive, args.tables)
