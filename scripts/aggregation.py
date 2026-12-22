"""Control aggregation rules and paired training-source comparisons in HMP2."""

from decimal import Decimal, localcontext
from itertools import product

import numpy as np
import pandas as pd

from estiscore import exact_mean_float

SOURCES = {
    "Nielsen-ESP": "NielsenESP_to_HMP2_full",
    "PRISM": "PRISM_to_HMP2_full",
    "Nielsen-full": "NielsenHB_2014_to_HMP2_full",
}
SOURCE_PAIRS = [("Nielsen-full", "Nielsen-ESP"), ("PRISM", "Nielsen-ESP"), ("Nielsen-full", "PRISM")]
L2, MLP, PAIR = "logistic_l2", "shallow_mlp_es_off", "L2_minus_MLP"
GRID = tuple(product((-2, -1, 0, 1, 2), (0.5, 1, 2)))
VISITS = (1, 2, 3, 4, 5, "all")
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def transform(x, intercept, slope):
    """Compute logistic(intercept + slope * logit(p)) at high precision to preserve ranks near one."""
    require(slope in (0.5, 1, 2), "Slope outside the analysis grid")
    if (intercept, slope) == (0, 1):
        return x
    with localcontext() as ctx:
        ctx.prec = 50
        factor = Decimal(intercept).exp()

        def apply(v):
            p = Decimal.from_float(float(v))
            if p == 0 or p == 1:
                return p
            r = p / (1 - p)
            odds = factor * (r.sqrt() if slope == 0.5 else r ** int(slope))
            return odds / (1 + odds)

        unique, indices = np.unique(x, return_inverse=True)
        scores = np.array([apply(v) for v in unique])
        require((scores[1:] > scores[:-1]).all(), "Monotonicity lost on this score scale")
        return scores[indices.ravel()].reshape(x.shape)


def mean_score(v):
    if isinstance(v[0], Decimal):
        with localcontext() as ctx:
            ctx.prec = 50
            return sum(v) / len(v)
    return exact_mean_float(v)


def median_score(v):
    m = len(v) // 2
    ordered = sorted(v)
    return ordered[m] if len(v) % 2 else mean_score(ordered[m - 1 : m + 1])


def compare(cases, controls):
    a, b = cases[:, None], controls[None, :]
    return (a > b).astype(float) + 0.5 * (a == b)


def window_terms(first, visits, mean, median):
    return dict(
        first=first,
        control_specimens=visits,
        control_mean=mean,
        control_median=median,
        window=visits - first,
        mean_step=mean - visits,
        median_step=median - visits,
        mean_total=mean - first,
        median_total=median - first,
        mean_minus_median=mean - median,
    )


def control_run(cases, controls, limit, scale=(0, 1)):
    """One case-by-control matrix per score rule. Cases always use first specimens."""
    groups = [v if limit == "all" else v[:limit] for v in controls]
    first = compare(cases, np.array([v[0] for v in groups]))
    n = np.array([len(v) for v in groups])
    starts = np.r_[0, n.cumsum()[:-1]]
    # Strictly increasing maps preserve all pair ranks before aggregation.
    visits = np.add.reduceat(compare(cases, np.concatenate(groups)), starts, axis=1) / n
    scores = transform(np.concatenate([cases, *groups]), *scale)
    c, *groups = np.split(scores, len(cases) + starts)
    means = compare(c, np.array([mean_score(v) for v in groups]))
    medians = compare(c, np.array([median_score(v) for v in groups]))
    return window_terms(first, visits, means, medians)


def evaluate(runs, a, b):
    """Score each paired weight row across runs, then append full-sample scores for each run."""
    den = a.sum(1) * b.sum(1)
    require((den > 0).all(), "One-class participant draw")
    out = {}
    for key in runs[0]:
        matrices = np.stack([d[key] for d in runs])
        pooled = matrices.mean(0)
        c = ((a @ pooled) * b).sum(1) / den
        out[key] = np.r_[c, matrices.mean((1, 2))]
    return out


def difference(left, right):
    require(left.keys() == right.keys(), "Unpaired analysis terms")
    return {k: left[k] - right[k] for k in left}


def one_panel(x, n, y, a, b):
    grids, visits = {g: [] for g in GRID}, {v: [] for v in VISITS if v != "all"}
    for run in x:
        blocks = np.split(run, n.cumsum()[:-1])
        cases = [v for v, outcome in zip(blocks, y) if outcome == 1]
        controls = [v for v, outcome in zip(blocks, y) if outcome == 0]
        cf = np.array([v[0] for v in cases])
        for g in GRID:
            grids[g].append(control_run(cf, controls, "all", g))
        for k in visits:
            visits[k].append(control_run(cf, controls, k))
    xgrid = {g: evaluate(rows, a, b) for g, rows in grids.items()}
    yvisits = {v: evaluate(rows, a, b) for v, rows in visits.items()}
    yvisits["all"] = {k: values.copy() for k, values in xgrid[0, 1].items()}
    yvisits["all_minus_two"] = difference(yvisits["all"], yvisits[2])
    for d in [*xgrid.values(), *yvisits.values()]:
        for k in ("mean", "median"):
            np.testing.assert_allclose(d[k + "_total"], d["window"] + d[k + "_step"], atol=2e-14, rtol=0)
        np.testing.assert_allclose(
            d["mean_minus_median"], d["mean_total"] - d["median_total"], atol=2e-14, rtol=0
        )
    return xgrid, yvisits


def summarize(values, family=False):
    draws, runs = values[1:-10], values[-10:]
    np.testing.assert_allclose(values[0], runs.mean(), atol=2e-14, rtol=0)
    lo, hi = np.quantile(draws, (0.025, 0.975), method="linear")
    row = dict(
        point_pp=100 * values[0],
        lo_pp=100 * lo,
        hi_pp=100 * hi,
        valid=len(draws),
        negative=int((draws < -TOL).sum()),
        zero=int((abs(draws) <= TOL).sum()),
        positive=int((draws > TOL).sum()),
        run_min_pp=100 * runs.min(),
        run_max_pp=100 * runs.max(),
    )
    if family:
        q = 0.025 / len(SOURCES)
        left, right = np.quantile(draws, (q, 1 - q), method="linear")
        row.update(bonf_lo_pp=100 * left, bonf_hi_pp=100 * right)
    return row


def max_shares(values):
    """One vote per draw split equally among tied maxima."""
    best = values.max(0) - values <= TOL
    return (best / best.sum(0)).sum(1)


def paired_resampling(source, kernels_by_path, cohort, ensemble):
    """Keep participants paired across models, control rules and scoring paths."""
    cases, controls = kernels_by_path.shape[-2:]
    size = cohort.shape[1] - 1
    rng = np.random.default_rng(20261221)
    a, b = (rng.multinomial(n, np.ones(n) / n, size) for n in (cases, controls))
    within = np.array([[np.r_[m.mean(), ((a @ m) * b).sum(1) / (cases * controls)]
                        for m in pair] for pair in kernels_by_path])
    np.testing.assert_allclose(within[:, :, 0], np.stack([cohort, ensemble])[:, :, 0],
                               atol=2e-14, rtol=0)

    def terms(mean, median):
        return np.array([mean, median, mean - median, abs(mean) - abs(median)])

    rows = []
    for design, (c, d) in (("cohort", (cohort, ensemble)), ("stratified", within)):
        u, v = terms(*c), terms(*d)
        for path, values in (("C", u), ("D", v), ("C_minus_D", u - v)):
            for term, vec in zip(("mean_signed", "median_signed", "signed_reduction",
                                  "absolute_reduction"), values, strict=True):
                lo, hi = np.quantile(vec[1:], (0.025, 0.975), method="linear")
                rows.append(dict(source=source, model=PAIR, path=path, cases=cases, controls=controls,
                                 design=design, term=term, point_pp=100 * vec[0], lo_pp=100 * lo,
                                 hi_pp=100 * hi, valid=size))
    return pd.DataFrame(rows)


def source_table(results):
    raw = np.stack([results[s, PAIR]["control"][1:-10] for s in SOURCES])
    signed, absolute = max_shares(raw), max_shares(abs(raw))
    rows = []
    for model in (PAIR, L2, MLP):
        for i, (src, sub) in enumerate([*((s, None) for s in SOURCES), *SOURCE_PAIRS]):
            terms = results[src, model]
            if sub:
                terms = difference(terms, results[sub, model])
            for term, values in terms.items():
                selected = sub is None and model == PAIR and term == "control"
                rows.append(
                    dict(
                        source=src,
                        minus_source=sub or "none",
                        model=model,
                        path="C",
                        cases=103,
                        controls=27,
                        term=term,
                        **summarize(values, True),
                        signed_max_draws=signed[i] if selected else np.nan,
                        absolute_max_draws=absolute[i] if selected else np.nan,
                    )
                )
    return pd.DataFrame(rows)


def sensitivity_tables(panels, n, y, a, b, sources):
    agg, scales, visits = [], [], []
    medians = {}
    for src in SOURCES:
        gx, vy = {}, {}
        for model in (L2, MLP):
            gx[model], vy[model] = one_panel(panels[src, model], n, y, a, b)
            # Keep the observed score and the shared draws, excluding per-run diagnostics.
            medians[src, model] = gx[model][0, 1]["control_median"][:len(a)]
        for rule, key in [
            ("mean_total", "control"),
            ("window", "control_window"),
            ("mean_step", "control_averaging"),
        ]:
            for model in (L2, MLP):
                np.testing.assert_allclose(
                    gx[model][0, 1][rule], sources[src, model][key], atol=2e-14, rtol=0
                )
        for obj in (gx, vy):
            obj[PAIR] = {k: difference(v, obj[MLP][k]) for k, v in obj[L2].items()}
        sources[src, PAIR] = difference(sources[src, L2], sources[src, MLP])
        for model in (L2, MLP, PAIR):
            meta = dict(source=src, model=model, path="C", cases=103, controls=27)
            for (intercept, slope), terms in gx[model].items():
                for term, values in terms.items():
                    row = dict(term=term, **summarize(values))
                    scales.append(dict(**meta, intercept=intercept, slope=slope, **row))
                    if (intercept, slope) == (0, 1):
                        agg.append(dict(**meta, **row))
            for k, terms in vy[model].items():
                for term, values in terms.items():
                    visits.append(dict(**meta, visits=str(k), term=term, **summarize(values)))
    return pd.DataFrame(agg), pd.DataFrame(scales), pd.DataFrame(visits), source_table(sources), medians
