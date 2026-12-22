"""Recompute Tables S15c and S12l from the three archived S10a files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aggregation import require
from analysis import MODELS, verify_files
from estiscore import exact_group_means, exact_mean_matrix_rows, score_vectorized_draws

METRICS = ("roc_auc", "average_precision", "ap_std_05", "brier")
SEED, DRAWS = 20261218, 1000
# The order of these five scopes is part of the random sampling protocol.
SAMPLE = {
    "PRISM_to_HMP2_full": "PRISM -> HMP2-full",
    "NielsenESP_to_HMP2_full": "Nielsen-ESP -> HMP2-full",
    "PRISM_to_HMP2": "PRISM -> HMP2-matched",
    "HMP2_full_to_NielsenHB_2014__ESP": "HMP2-full -> Nielsen-ESP",
    "HMP2_full_to_NielsenHB_2014": "HMP2-full -> Nielsen-full",
}
SCOPES = {**SAMPLE, "NielsenHB_2014_to_HMP2_full": "Nielsen-full -> HMP2-full"}
DECOMPOSE = ["NielsenESP_to_HMP2_full", "PRISM_to_HMP2_full", "NielsenHB_2014_to_HMP2_full", "PRISM_to_HMP2"]


def inputs(archive):
    verify_files(archive)
    reg = pd.read_csv(archive / "master_prediction_registry.csv.gz", float_precision="round_trip")
    order = pd.read_csv(archive / "master_specimen_order.csv")
    chunks = pd.read_csv(archive / "master_shared_weights_2000.csv.gz", chunksize=100000)
    weights = pd.concat([f.loc[f.direction.isin(DECOMPOSE)] for f in chunks])
    return reg, order, weights


def sample_weights(groups, rng):
    """One specimen per person per draw, shared across models and runs."""
    w = np.zeros((DRAWS, sum(map(len, groups))))
    for g in groups:
        chosen = g[0] if len(g) == 1 else rng.choice(g, size=DRAWS, replace=True)
        w[np.arange(DRAWS), chosen] = 1
    return w


def bootstrap_weights(weights, direction, people, y):
    # Sparse weight files omit zero counts. Row zero in the returned array is the point estimate.
    table = weights.loc[weights.direction == direction].pivot(
        index="replicate", columns="bootstrap_cluster", values="weight"
    ).fillna(0)
    require(table.index.tolist() == list(range(2000)) and table.columns.equals(people), "Unmatched weights")
    w = table.to_numpy(float)
    cases = w[:, y == 1].sum(axis=1)
    require((w.sum(axis=1) == len(y)).all() and ((cases > 0) & (cases < len(y))).all(),
            "Invalid participant draws")
    return np.vstack((np.ones(len(y)), w))


def metrics(y, predictions, weights):
    """Average metrics over the supplied runs or score a single ensemble, preserving draw order."""
    values = []
    for p in predictions:
        scores = score_vectorized_draws(y, p, weights, chunk_size=64)
        values.append(np.column_stack([scores[m] for m in METRICS]))
    return np.mean(values, axis=0)


def selections(scope, model, n, a, e, c, random):
    mean, sd = random.mean(axis=0), random.std(axis=0, ddof=1)
    lo, hi = np.quantile(random, [0.025, 0.975], axis=0)
    for i, metric in enumerate(METRICS):
        yield dict(scope=SCOPES[scope], model=model, metric=metric, n_specimens=n.sum(),
                   n_participants=len(n), M_draws=DRAWS, Object_A=a[0, i], Object_E=e[0, i],
                   Object_C=c[0, i], Rand1Spec_mean=mean[i], Rand1Spec_sd=sd[i],
                   Rand1Spec_q025=lo[i], Rand1Spec_q975=hi[i], Rand1Spec_minus_E=mean[i] - e[0, i],
                   Rand1Spec_95_span=hi[i] - lo[i])


def decomposition(scope, model, a, e, c, cvis, b, d, dvis):
    """AUROC contrasts. Use the same bootstrap row for both terms of each difference."""
    record = dict(direction=scope, label=SCOPES[scope], model=model, net_C_minus_A_pp=100 * (c - a)[0])
    steps = [
        ("fwd_reweight", "E_minus_A", e - a),
        ("fwd_avg", "C_minus_E", c - e),
        ("rev_avg_first", "Cvis_minus_A", cvis - a),
        ("rev_reweight_second", "C_minus_Cvis", c - cvis),
    ]
    for key, contrast, diff in steps:
        lo, hi = np.quantile(diff[1:], [0.025, 0.975])
        record[f"{key}_{contrast}_pp"] = 100 * diff[0]
        record[f"{key}_ci_lo_pp"] = 100 * lo
        record[f"{key}_ci_hi_pp"] = 100 * hi
        if key.startswith("rev"):
            record[f"{key}_excl_0"] = bool(lo > 1e-12 or hi < -1e-12)
    record["rev_ensemble_avg_first_Dvis_minus_B_pp"] = 100 * (dvis - b)[0]
    record["rev_ensemble_reweight_second_D_minus_Dvis_pp"] = 100 * (d - dvis)[0]
    record["sign_agreement_reweight"] = np.sign((e - a)[0]) == np.sign((c - cvis)[0])
    record["sign_agreement_avg"] = np.sign((c - e)[0]) == np.sign((cvis - a)[0])
    record["max_identity_err"] = max(
        np.max(np.abs((end - start) - ((mid - start) + (end - mid))))
        for start, mid, end in [(a, e, c), (a, cvis, c), (b, dvis, d)]
    )
    require(record["max_identity_err"] < 1e-14, "Decomposition residual too large")
    return record


def run(archive):
    reg, order, weights = inputs(archive)
    rng = np.random.default_rng(SEED)
    s15c, s12l = [], {}
    for scope in SCOPES:
        direction, _, origin = scope.partition("__")
        target = direction.split("_to_")[1]
        sub = reg.loc[(reg.direction == direction) & reg.model.isin(MODELS)]
        if origin:
            sub = sub.loc[sub.origin == origin]
        roster = sub[["sample_id", "bootstrap_cluster", "outcome_ibd"]].drop_duplicates()
        roster = roster.merge(order.loc[order.target == target], on="sample_id", validate="one_to_one")
        roster = roster.sort_values(["bootstrap_cluster", "sample_id"])
        people = pd.Index(roster.bootstrap_cluster.unique()).sort_values()
        index = people.get_indexer(roster.bootstrap_cluster)
        n = np.bincount(index)
        groups = np.split(np.arange(len(index)), n.cumsum()[:-1])
        y = roster.outcome_ibd.to_numpy()
        py = y[np.r_[0, n.cumsum()[:-1]]]
        require(np.array_equal(y, py[index]), "Inconsistent labels within participant")
        paired = scope in DECOMPOSE
        pw = bootstrap_weights(weights, scope, people, py) if paired else np.ones((1, len(n)))
        sw = pw[:, index]
        ew = sw / n[index]
        random = sample_weights(groups, rng) if scope in SAMPLE else None
        for model in MODELS:
            panel = sub.loc[sub.model == model]
            p = panel.pivot(index="split", columns="sample_id", values="probability")
            p = p.loc[range(1, 11), roster.sample_id].to_numpy(float)
            require(p.size == len(panel) and ((p >= 0) & (p <= 1)).all(), "Incomplete prediction panel")
            q = np.stack([exact_group_means(row, groups) for row in p])
            a = metrics(y, p, sw)
            e = metrics(y, p, ew)
            c = metrics(py, q, pw)
            if random is not None:
                s15c.extend(selections(scope, model, n, a, e, c, metrics(y, p, random)))
            if paired:
                # Round the exact run mean once per specimen before computing personal means.
                pbar = exact_mean_matrix_rows(p)
                qbar = exact_group_means(pbar, groups)
                cvis = metrics(py, q, pw * n)
                b = metrics(y, [pbar], sw)
                d = metrics(py, [qbar], pw)
                dvis = metrics(py, [qbar], pw * n)
                s12l[scope, model] = decomposition(
                    scope, model, *(v[:, 0] for v in (a, e, c, cvis, b, d, dvis))
                )
    return pd.DataFrame(s15c), pd.DataFrame([s12l[s, m] for s in DECOMPOSE for m in MODELS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workbook", type=Path, help="Check the two output tables against the workbook")
    args = parser.parse_args()
    s15c, s12l = run(args.archive)
    if args.workbook:
        from openpyxl import load_workbook
        from reproduce_figure4 import table

        book = load_workbook(args.workbook, read_only=True, data_only=True)
        try:
            for name, result in (("S15c", s15c), ("S12l", s12l)):
                pd.testing.assert_frame_equal(result, table(book, name), check_dtype=False,
                                              check_exact=False, atol=1e-10, rtol=0, obj=name)
                print(f"Matched all {len(result)} rows of {name}.")
        finally:
            book.close()
    args.output.mkdir(parents=True, exist_ok=True)
    s15c.to_csv(args.output / "S15c.csv", index=False)
    s12l.to_csv(args.output / "S12l.csv", index=False)


if __name__ == "__main__":
    main()
