"""Audit S12w–z directly from three archive files using weighted case ranks.

This check uses sorted empirical distributions and a log-domain transformation.
It imports no code from the table generator or the scoring package.
"""
import argparse
import hashlib
from itertools import product
from pathlib import Path
from statistics import mean, median

import numpy as np
import pandas as pd
from scipy.special import log_expit, logit, logsumexp


FILES = {"master_prediction_registry.csv.gz":
         "44165c82ea889d743182942edf563b47450668dd3fcd6763c79cf24c45ca835f",
         "master_specimen_order.csv":
         "b437c77c5ff904e2c4c26a4d6d596bd2406bb2e1c18943c981e92f2cd354a7d5",
         "master_shared_weights_2000.csv.gz":
         "096c09436bfb952893442545ac8a6632ebaf7259bec3067f1fb3809ae41227d5"}
SOURCES = {"Nielsen-full": "NielsenHB_2014_to_HMP2_full", "PRISM": "PRISM_to_HMP2_full",
           "Nielsen-ESP": "NielsenESP_to_HMP2_full"}
L2, MLP, PAIR = "logistic_l2", "shallow_mlp_es_off", "L2_minus_MLP"


def auc(cases, controls, wc, wt):
    """Weighted survival of each control score in the empirical case distribution."""
    idx = cases.argsort()
    cum = np.pad(wc[:, idx].cumsum(1), ((0, 0), (1, 0)))
    lo = cases[idx].searchsorted(controls, "left")
    hi = cases[idx].searchsorted(controls, "right")
    surviving = 1 - (cum[:, lo] + cum[:, hi]) / (2 * cum[:, [-1]])
    return (surviving * wt).sum(1) / wt.sum(1)


def transformed_endpoints(cases, groups, a, b, wc, wt):
    """Log odds of the mean of transformed probabilities, including central pairs."""
    z = a + b * logit(np.concatenate(groups))
    counts = np.array(list(map(len, groups)))
    starts = np.r_[0, counts.cumsum()[:-1]]
    pos = np.add.reduceat(np.exp(log_expit(z)), starts)
    neg = np.add.reduceat(np.exp(log_expit(-z)), starts)
    means = np.log(pos) - np.log(neg)
    mid = np.array([np.sort(v)[[(len(v)-1)//2, len(v)//2]] for v in np.split(z, starts[1:])])
    medians = logsumexp(log_expit(mid), 1) - logsumexp(log_expit(-mid), 1)
    cf = a + b * logit(cases)
    return auc(cf, means, wc, wt), auc(cf, medians, wc, wt)


def run_scores(probs, counts, y, wc, wt):
    groups = np.split(probs, counts.cumsum()[:-1])
    cases = [v for v, label in zip(groups, y) if label == 1]
    controls = [v for v, label in zip(groups, y) if label == 0]
    cf = np.array([v[0] for v in cases])
    tf = np.array([v[0] for v in controls])
    first = auc(cf, tf, wc, wt)
    out = {}

    def record(key, visits, avg, med):
        for k, val in dict(first=first, control_specimens=visits, control_mean=avg,
                           control_median=med, window=visits-first, mean_step=avg-visits,
                           median_step=med-visits, mean_total=avg-first,
                           median_total=med-first, mean_minus_median=avg-med).items():
            out[key, k] = val

    for limit in (1, 2, 3, 4, 5, None):
        ctrl = [v[:limit] for v in controls]
        n = np.array(list(map(len, ctrl)))
        weights = np.repeat(wt / n, n, axis=1)
        visits = auc(cf, np.concatenate(ctrl), wc, weights)
        tm = np.array(list(map(mean, ctrl)))
        avg = auc(cf, tm, wc, wt)
        med = auc(cf, np.array(list(map(median, ctrl))), wc, wt)
        record("all" if limit is None else str(limit), visits, avg, med)
    for scale in product(range(-2, 3), (0.5, 1, 2)):
        endpoints = ((avg, med) if scale == (0, 1) else
                     transformed_endpoints(cf, controls, *scale, wc, wt))
        record(scale, visits, *endpoints)

    cm = np.array(list(map(mean, cases)))
    both, one = auc(cm, tm, wc, wt), auc(cm, tf, wc, wt)
    nc = counts[y == 1]
    ef = auc(np.concatenate(cases), tf, np.repeat(wc / nc, nc, axis=1), wt)
    me = auc(cm, np.concatenate(controls), wc, weights)
    for term, value in dict(control=avg-first, control_window=visits-first,
                            control_averaging=avg-visits, joint=both-first,
                            case=one-first, case_window=ef-first, case_averaging=one-ef,
                            interaction=(both-one)-(avg-first), control_minus_case=avg-one,
                            mean_window=me-one, mean_total=both-one, mean_averaging=both-me).items():
        out["source", term] = value
    return out


def calculate(archive):
    for name, digest in FILES.items():
        if hashlib.sha256((archive / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected digest for " + name)
    reg = pd.read_csv(archive / "master_prediction_registry.csv.gz", float_precision="round_trip")
    order = pd.read_csv(archive / "master_specimen_order.csv")
    order = order.loc[order.target.eq("HMP2_full")]
    chunks = pd.read_csv(archive / "master_shared_weights_2000.csv.gz", chunksize=100000)
    raw = pd.concat([d[d.direction.isin(SOURCES.values())] for d in chunks])
    results, ref = {}, None
    for source, key in SOURCES.items():
        w = raw[raw.direction.eq(key)].pivot(index="replicate", columns="bootstrap_cluster",
                                             values="weight").fillna(0)
        if ref is not None:
            pd.testing.assert_frame_equal(w, ref)
        ref = w
        for model in (L2, MLP):
            df = reg.loc[reg.direction.eq(key) & reg.model.eq(model)]
            df = df.merge(order, on="sample_id", validate="many_to_one").sort_values(
                ["bootstrap_cluster", "retained_order", "split"])
            groups = df.groupby("bootstrap_cluster")
            n = groups.sample_id.nunique().to_numpy()
            labels = groups.outcome_ibd.first()
            y = labels.to_numpy()
            weights = np.vstack((np.ones(len(y)), w[labels.index].to_numpy()))
            runs = [run_scores(x, n, y, weights[:, y == 1], weights[:, y == 0])
                    for x in df.probability.to_numpy().reshape(-1, 10).T]
            results[source, model] = {k: np.stack([d[k] for d in runs]) for k in runs[0]}
        results[source, PAIR] = {k: v - results[source, MLP][k]
                                 for k, v in results[source, L2].items()}
    return results


def verify(archive, directory):
    results = calculate(archive)
    draws = np.stack([results[src, PAIR]["source", "control"].mean(0)[1:] for src in SOURCES])
    choices = []
    for d in (draws, np.abs(draws)):
        best = np.isclose(d, d.max(0), rtol=0, atol=1e-12)
        choices.append(dict(zip(SOURCES, (best / best.sum(0)).sum(1))))
    errors = []
    for letter, size in zip("wxyz", [90, 1350, 630, 216]):
        path, = directory.glob("Supplementary_Table_S12" + letter + "_*.csv")
        table = pd.read_csv(path)
        seen = set()
        for r in table.itertuples():
            data = results[r.source, r.model]
            key = {"w": "all", "x": (getattr(r, "intercept", 0), getattr(r, "slope", 1)),
                   "y": getattr(r, "visits", None), "z": "source"}[letter]
            other = getattr(r, "minus_source", "none")
            seen.add((r.source, other, r.model, key, r.term))
            mat = (data["all", r.term] - data["2", r.term] if key == "all_minus_two"
                   else data[key, r.term])
            if other != "none":
                mat = mat - results[other, r.model][key, r.term]
            values = mat.mean(0)
            v = values[1:]
            lo, hi = np.percentile(v, [2.5, 97.5])
            calc = [values[0], lo, hi, mat[:, 0].min(), mat[:, 0].max()]
            reported = [r.point_pp, r.lo_pp, r.hi_pp, r.run_min_pp, r.run_max_pp]
            if letter == "z":
                calc.extend(np.percentile(v, [2.5/3, 100-2.5/3]))
                reported.extend([r.bonf_lo_pp, r.bonf_hi_pp])
                selected = other == "none" and r.model == PAIR and r.term == "control"
                counts = [c[r.source] if selected else np.nan for c in choices]
                np.testing.assert_equal(counts, [r.signed_max_draws, r.absolute_max_draws])
            np.testing.assert_equal([r.path, r.cases, r.controls, r.valid], ["C", 103, 27, 2000])
            np.testing.assert_equal([r.negative, r.zero, r.positive],
                                    [(v < -1e-12).sum(), (abs(v) <= 1e-12).sum(), (v > 1e-12).sum()])
            err = 100 * np.asarray(calc) - np.asarray(reported)
            np.testing.assert_allclose(err, 0, atol=1e-10, err_msg=f"S12{letter} row {r.Index+2}")
            errors.append(max(abs(err)))
        if len(table) != size or len(seen) != size:
            raise ValueError("Unexpected or duplicate rows in S12" + letter)
        print(f"Verified S12{letter}, {size} rows")
    print(f"Maximum absolute discrepancy across {len(errors)} rows = {max(errors):.4g} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--tables", type=Path, default=Path("supplementary_tables"))
    args = parser.parse_args()
    verify(args.archive, args.tables)
