"""Check the paired response to case scoring, run summaries and score ties."""
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'examples' / 'cross_window_demo'))
sys.path.insert(0, str(ROOT / 'scripts'))

import run_paired_paths as paired
from benchmark_fraction import benchmark


def test_conditional_change_is_auroc_difference_on_expanded_draws():
    x = np.array([.25, .75, .25, .125, .5, .25, .625, .375, .75, .5])
    n = np.array([2, 3, 3, 2])
    y = np.array([1, 0, 1, 0])
    metrics, *_ = paired.one_run(x, n, y)
    blocks = np.split(x, np.cumsum(n)[:-1])
    means = np.array([a.mean() for a in blocks])
    first = np.array([a[0] for a in blocks])
    weights = np.array([[1, 1, 1, 1], [2, 1, 0, 1], [0, 1, 1, 2], [1, 0, 2, 1]])
    for w in weights:
        c = y == 1
        is_case = np.repeat(c, w)

        def auc(v):
            ranks = rankdata(np.repeat(v, w))
            m = is_case.sum()
            return (ranks[is_case].sum()-m*(m+1)/2) / (m*(~is_case).sum())

        def value(term):
            return (w[c] @ metrics[term] @ w[~c]) / (w[c].sum() * w[~c].sum())

        a = auc(np.where(c, first, means)) - auc(first)
        b = auc(means) - auc(np.where(c, means, first))
        np.testing.assert_allclose([value('first_total'), value('mean_total'), value('interaction')],
                                   [a, b, b-a], rtol=0, atol=1e-14)


def test_model_difference_uses_common_draws():
    n = np.array([3, 2, 3, 2])
    y = np.array([1, 1, 0, 0])
    x = np.array([[.30, .35, .40, .40, .45, .25, .25, .70, .5, .2],
                  [.75, .85, .90, .40, .45, .85, .95, .80, .3, .3]])
    a, ar, rows, profiles = paired.paths(x, n, y)
    b, br, *_ = paired.paths(x[::-1], n, y)
    assert len(rows) == 4 and len(profiles) == 3
    assert not np.array_equal(a['C']['first_total'], a['D']['first_total'])
    for key in ('C', 'D'):
        diff = paired.subtract(ar[key]['all_vs_two'], br[key]['all_vs_two'])
        draws = np.array([[1, 1], [0, 2], [2, 0]])
        for row in paired.checkpoint(diff, draws, draws[::-1]):
            assert row['point_pp'] == row['lo_pp'] == row['hi_pp'] == 0
        np.testing.assert_allclose(a[key]['joint'], b[key]['joint'])


def test_majorities_are_strict():
    case = np.array([.5])
    visits = [np.array([.4, .4, .95]), np.array([.6, .6, .01]),
              np.array([.5, .4, .9]), np.array([.1, .1, .9, .9])]
    d = paired.score_diagnostics(case, visits, np.array([v.mean() for v in visits]))
    assert d['majority_loss_pairs'] == d['majority_gain_pairs'] == 1
    assert d['pairs'] == 4


def test_rational_parity_all_seven_metrics():
    df = benchmark()
    assert df.shape[0] == 84 and df.abs_error.max() < 1e-14
    for row in df.itertuples():
        assert abs(float.fromhex(row.reference_hex)-float.fromhex(row.evaluator_hex)) == row.abs_error
    auc = df.loc[df.metric.eq('roc_auc')].pivot(index='object', columns='model', values='exact_float')
    assert auc.loc['A'].iloc[0] > auc.loc['A'].iloc[1]
    assert auc.loc['D'].iloc[0] < auc.loc['D'].iloc[1]
