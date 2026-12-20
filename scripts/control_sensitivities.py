"""Recompute HMP2 control aggregation, probability scale, visit and source comparisons.

Each probability is read from the prediction archive. Only group summaries are exported.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


DEMO = Path(__file__).resolve().parents[1] / "examples" / "cross_window_demo"
REGISTRY_SHA = "44165c82ea889d743182942edf563b47450668dd3fcd6763c79cf24c45ca835f"
ORDER_SHA = "4b0e8536ad2d6fb451442a0ff120e15ffd8cd20fd9a84a9cb9702057d9b62150"
WEIGHT_SHA = "c50a60811c80148f1a7140b315da735f6b7be225f801717d7f5d11ccc2f3b2f9"
SOURCES = {"Nielsen-ESP": "NielsenESP_to_HMP2_full", "PRISM": "PRISM_to_HMP2_full",
           "Nielsen-full": "NielsenHB_2014_to_HMP2_full"}
SOURCE_PAIRS = [("Nielsen-full", "Nielsen-ESP"), ("PRISM", "Nielsen-ESP"),
                ("Nielsen-full", "PRISM")]
L2, MLP, PAIR = "logistic_l2", "shallow_mlp_es_off", "L2_minus_MLP"
GRID = tuple(product((-2, -1, 0, 1, 2), (0.5, 1, 2)))
VISITS = (1, 2, 3, 4, 5, "all")
TABLES = ["S12w_control_aggregation", "S12x_probability_scale",
          "S12y_control_visits", "S12z_source_comparisons"]
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path, digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            "Data digest mismatch for " + path.name)
    return pd.read_csv(path, float_precision="round_trip")


def read_panels(registry, demo):
    order = read_csv(demo / "order_hmp2_full.csv", ORDER_SHA)
    order = order.sort_values(["participant_id", "retained_order"])
    roster = order.groupby("participant_id", sort=False).size()
    n = roster.to_numpy()
    require(order.target.eq("HMP2_full").all() and order.sample_id.is_unique and
            order.retained_order.eq(order.groupby("participant_id").cumcount() + 1).all(),
            "Unexpected visit order")
    raw = read_csv(demo / "weights_hmp2_full_2000.csv.gz", WEIGHT_SHA)
    w = raw.pivot(index="replicate", columns="bootstrap_cluster", values="weight")
    w = w.loc[:, roster.index].to_numpy(dtype=float)
    require(w.shape == (2000, 130) and (w >= 0).all() and (w == np.floor(w)).all() and
            (w.sum(1) == 130).all(), "Expected 2,000 complete participant draws")
    reg = read_csv(registry, REGISTRY_SHA)
    require(len(reg) == 638000, "Unexpected registry size")
    panels, y = {}, None
    for name, key in SOURCES.items():
        for model in (L2, MLP):
            df = reg.loc[reg.direction.eq(key) & reg.model.eq(model)]
            people = df.sample_id.map(order.set_index("sample_id").participant_id)
            require(people.eq(df.bootstrap_cluster).all(), "Specimen roster mismatch")
            labels = df.groupby("bootstrap_cluster").outcome_ibd
            require(df.outcome_ibd.isin((0, 1)).all() and labels.nunique().eq(1).all(),
                    "Unexpected participant labels")
            current = labels.first().loc[roster.index].to_numpy()
            require(y is None or np.array_equal(current, y), "Labels differ across panels")
            y = current
            x = df.pivot(index="split", columns="sample_id", values="probability")
            x = x.loc[range(1, 11), order.sample_id].to_numpy(dtype=float)
            require(x.shape == (10, 1584) and x.size == len(df) and
                    ((x >= 0) & (x <= 1)).all(), "Incomplete run panel")
            panels[name, model] = x
    require(y.sum() == 103 and min(n[y == 0]) >= 5, "Unexpected visit eligibility")
    w = np.vstack((np.ones(len(y)), w))
    return panels, n, y, w[:, y == 1], w[:, y == 0]


def transform(x, intercept, slope):
    """Apply expit(a + b logit(p)) including its limits at zero and one.

    Some probabilities near one collapse to one under binary64 exponentiation.
    Use decimal odds for the 14 nonidentity scales and retain binary64 at identity.
    """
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
    if len(v) == 1 or min(v) == max(v):
        return v[0]
    if isinstance(v[0], Decimal):
        with localcontext() as ctx:
            ctx.prec = 50
            return sum(v) / len(v)
    return float(sum(Fraction.from_float(float(t)) for t in v) / len(v))


def median_score(v):
    m = len(v) // 2
    ordered = sorted(v)
    return ordered[m] if len(v) % 2 else mean_score(ordered[m-1:m+1])


def compare(cases, controls):
    a, b = cases[:, None], controls[None, :]
    return (a > b).astype(float) + 0.5 * (a == b)


def window_terms(first, visits, mean, median):
    return dict(first=first, control_specimens=visits, control_mean=mean, control_median=median,
                window=visits-first, mean_step=mean-visits, median_step=median-visits,
                mean_total=mean-first, median_total=median-first, mean_minus_median=mean-median)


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


def source_run(cases, controls, d):
    """Source contrasts with first or mean case scores on the original probability scale."""
    case_mean = np.array([mean_score(v) for v in cases])
    first = np.array([v[0] for v in controls])
    means = np.array([mean_score(v) for v in controls])
    mf, mm = compare(case_mean, first), compare(case_mean, means)
    ef = np.stack([compare(v, first).mean(0) for v in cases])
    me = np.column_stack([compare(case_mean, v).mean(1) for v in controls])
    ff, fm = d["first"], d["control_mean"]
    return dict(control=d["mean_total"], control_window=d["window"],
                control_averaging=d["mean_step"], case=mf-ff, case_window=ef-ff,
                case_averaging=mf-ef, control_minus_case=fm-mf, joint=mm-ff,
                interaction=mm-mf-fm+ff, mean_total=mm-mf, mean_window=me-mf,
                mean_averaging=mm-me)


def evaluate(runs, a, b):
    """Return the observed C path, every paired draw, then each run on the full sample."""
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
    grids, visits = {g: [] for g in GRID}, {v: [] for v in VISITS}
    sources = []
    for run in x:
        blocks = np.split(run, n.cumsum()[:-1])
        cases = [v for v, outcome in zip(blocks, y) if outcome == 1]
        controls = [v for v, outcome in zip(blocks, y) if outcome == 0]
        cf = np.array([v[0] for v in cases])
        for g in GRID:
            grids[g].append(control_run(cf, controls, "all", g))
        full = grids[0, 1][-1]
        for k in VISITS:
            visits[k].append(full if k == "all" else control_run(cf, controls, k))
        sources.append(source_run(cases, controls, full))
    xgrid = {g: evaluate(rows, a, b) for g, rows in grids.items()}
    yvisits = {v: evaluate(rows, a, b) for v, rows in visits.items()}
    yvisits["all_minus_two"] = difference(yvisits["all"], yvisits[2])
    for d in [*xgrid.values(), *yvisits.values()]:
        for k in ("mean", "median"):
            np.testing.assert_allclose(d[k+"_total"], d["window"] + d[k+"_step"],
                                       atol=2e-14, rtol=0)
        np.testing.assert_allclose(d["mean_minus_median"], d["mean_total"] - d["median_total"],
                                   atol=2e-14, rtol=0)
    return xgrid, yvisits, evaluate(sources, a, b)


def summarize(values, family=False):
    draws, runs = values[1:-10], values[-10:]
    np.testing.assert_allclose(values[0], runs.mean(), atol=2e-14, rtol=0)
    lo, hi = np.quantile(draws, (0.025, 0.975), method="linear")
    row = dict(point_pp=100*values[0], lo_pp=100*lo, hi_pp=100*hi, valid=len(draws),
               negative=int((draws < -TOL).sum()), zero=int((abs(draws) <= TOL).sum()),
               positive=int((draws > TOL).sum()), run_min_pp=100*runs.min(), run_max_pp=100*runs.max())
    if family:
        q = 0.025 / len(SOURCES)
        left, right = np.quantile(draws, (q, 1-q), method="linear")
        row.update(bonf_lo_pp=100*left, bonf_hi_pp=100*right)
    return row


def max_shares(values):
    """One vote per column split equally among any tied source maxima."""
    best = values.max(0) - values <= TOL
    return (best / best.sum(0)).sum(1)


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
                rows.append(dict(source=src, minus_source=sub or "none", model=model, path="C",
                                 cases=103, controls=27, term=term, **summarize(values, True),
                                 signed_max_draws=signed[i] if selected else np.nan,
                                 absolute_max_draws=absolute[i] if selected else np.nan))
    return pd.DataFrame(rows)


def run(registry, demo=DEMO):
    panels, n, y, a, b = read_panels(registry, demo)
    agg, scales, visits, sources = [], [], [], {}
    for src in SOURCES:
        gx, vy = {}, {}
        for model in (L2, MLP):
            gx[model], vy[model], sources[src, model] = one_panel(panels[src, model], n, y, a, b)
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
    return [pd.DataFrame(agg), pd.DataFrame(scales), pd.DataFrame(visits), source_table(sources)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--demo", type=Path, default=DEMO)
    parser.add_argument("--output", type=Path, default=Path("results/control_sensitivities"))
    parser.add_argument("--verify", type=Path, help="Directory of reference tables")
    args = parser.parse_args()
    files = [f"Supplementary_Table_{name}.csv" for name in TABLES]
    data = run(args.registry, args.demo)
    if args.verify:
        require(args.verify.resolve() != args.output.resolve(), "Use a separate output directory")
        for name, table in zip(files, data):
            ref = pd.read_csv(args.verify / name, float_precision="round_trip")
            pd.testing.assert_frame_equal(table, ref, check_dtype=False, atol=1e-10, rtol=0)
            print("Verified", name, len(table))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in zip(files, data):
        table.to_csv(args.output / name, index=False, float_format="%.14g")
        print(name, len(table))


if __name__ == "__main__":
    main()
