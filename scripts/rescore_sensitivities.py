"""Score model-ranking and metric sensitivities directly from prediction exports.

Run from the EstiScore source tree. Inputs are specimen probabilities and the
shared participant resampling weights. No published result table is an input.
"""

from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estiscore import (
    exact_group_means,
    exact_mean_matrix_rows,
    read_table,
    score_vectorized_draws,
    NEAR_ZERO_TOL as TOL,
)

GRID = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
EXAMPLES = (
    "HMP2_full_to_NielsenHB_2014",
    "HMP2_to_NielsenHB_2014__ESP",
    "PRISM_to_HMP2_full",
    "PRISM_to_HMP2",
)
COMMON = ("logistic_l2", "elastic_net", "linear_svm", "random_forest", "xgboost")
PANELS = {
    "six_models_es_off": COMMON + ("shallow_mlp_es_off",),
    "six_models_es_on": COMMON + ("shallow_mlp_es_on",),
    "without_MLP": COMMON,
}
OBJECTS = ("A", "E", "C", "B", "E_B", "D")
SHARED = ("B_vs_A", "E_vs_A", "C_vs_A", "D_vs_A", "D_vs_B")
EXTRA = ("C_vs_E", "E_B_vs_B", "D_vs_E_B", "D_vs_C")


def require(test, detail):
    if not test:
        raise ValueError(detail)


def export(frame, path, name):
    out = path / ("Supplementary_Table_" + name + ".csv")
    frame.to_csv(out, index=False, float_format="%.17g")
    print(out.name, frame.shape, flush=True)


def registry(d):
    """Standardize the sample, run, and participant axes."""
    require(d.outcome_ibd.isin([0, 1]).all(), "Binary diagnosis required")
    require(d.probability.between(0, 1).all(), "Probability outside [0, 1]")
    require(d[["sample_id", "bootstrap_cluster"]].ne("").all().all(), "Missing identifiers")
    r = d[["sample_id", "bootstrap_cluster", "outcome_ibd"]].drop_duplicates()
    require(r.sample_id.is_unique, "Inconsistent specimen identity")
    r = r.sort_values(["bootstrap_cluster", "sample_id"]).reset_index(drop=True)
    require(r.groupby("bootstrap_cluster").outcome_ibd.nunique().eq(1).all(), "Inconsistent labels")
    return r


def arrays(d, roster):
    require(registry(d).equals(roster), "Specimen roster or outcome mismatch")
    table = d.pivot(index="split", columns="sample_id", values="probability")
    require(table.index.tolist() == list(range(1, 11)), "Ten ordered runs required")
    p = table[roster.sample_id].to_numpy(float)
    require(np.isfinite(p).all(), "Incomplete run")
    return p


def prepare(roster, weights):
    ids = roster.bootstrap_cluster.unique()
    sizes = roster.groupby("bootstrap_cluster", sort=False).size().to_numpy()
    start = np.r_[0, sizes.cumsum()[:-1]]
    groups = [np.arange(i, i + n) for i, n in zip(start, sizes)]
    y = roster.outcome_ibd.to_numpy(int)
    py = y[start]
    require(set(ids) == set(weights.bootstrap_cluster), "Weight roster mismatch")
    require(
        weights.weight.notna().all() and weights.weight.ge(0).all() and (weights.weight % 1 == 0).all(),
        "Invalid multiplicity",
    )
    wt = weights.pivot(index="replicate", columns="bootstrap_cluster", values="weight")
    w = wt[ids].fillna(0).to_numpy(float)
    require(w.shape == (2000, len(ids)) and np.all(w.sum(axis=1) == len(ids)), "Invalid draw size")
    w = np.vstack((np.ones(len(ids)), w))
    require((w @ py > 0).all() and (w @ (1 - py) > 0).all(), "Draw lacks one class")
    return y, py, w, sizes, start, groups


def auc_kernel(p, py, start):
    """Mean pairwise concordance over runs, summed within participant pairs."""
    kernel = sum(np.sign(x[:, None] - x[None, :]) for x in p) / (2 * len(p)) + 0.5
    kernel = np.add.reduceat(np.add.reduceat(kernel, start, axis=0), start, axis=1)
    return kernel[py == 1][:, py == 0]


def scores(p, setup):
    """Apply identical multiplicities to pooled, equal and averaged scores."""
    y, py, w, n, start, groups = setup
    z = np.arange(len(n))
    p1 = exact_mean_matrix_rows(p)[None, :]
    idx = py == 1

    def auc(k, mult, div):
        left = mult[:, idx]
        right = mult[:, ~idx]
        return ((left @ k) * right).sum(axis=1) / (
            (left * div[idx]).sum(axis=1) * (right * div[~idx]).sum(axis=1)
        )

    out = {}
    for models, m in ((("A", "E", "C"), p), (("B", "E_B", "D"), p1)):
        if np.all(m == m[0]):
            m = m[:1]
        ks = auc_kernel(m, py, start)
        kp = auc_kernel([exact_group_means(x, groups) for x in m], py, z)
        out[models[0]] = auc(ks, w, n)
        out[models[1]] = auc(ks, w / n, n)
        out[models[2]] = auc(kp, w, np.ones_like(n))
        # Independent rank-sum check on pooled AUROC at the observed target.
        check = np.mean([rank_auc(y, x) for x in m])
        np.testing.assert_allclose(out[models[0]][0], check, atol=1e-13, rtol=0)
    return out


def rank_auc(y, p):
    a = y.sum()
    return (rankdata(p)[y == 1].sum() - a * (a + 1) / 2) / (a * (len(y) - a))


def summary(v, prefix):
    lo, hi = np.quantile(v[1:], [0.025, 0.975])
    return {
        prefix: v[0],
        prefix + "_ci_low": lo,
        prefix + "_ci_high": hi,
        prefix + "_excludes_zero": bool(lo > TOL or hi < -TOL),
    }


def ranking(scope, all_scores):
    rows = []
    for panel, models in PANELS.items():
        names = sorted(models)
        X = {o: np.stack([all_scores[m][o] for m in names], axis=0) for o in OBJECTS}
        leaders = {o: (v.max(axis=0) - v <= TOL) for o, v in X.items()}
        positions = {o: np.argsort(-v[:, 0], kind="stable") for o, v in X.items()}
        # This tabular summary uses individual leaders; tied draw leaders remain sets.
        for a in X.values():
            top = np.sort(a[:, 0])[-3:]
            require(np.diff(top).min() > TOL, "Observed top-two tie needs a set label")
        for key in OBJECTS + SHARED + (EXTRA if panel == "six_models_es_off" else ()):
            tgt, _, ref = key.partition("_vs_")
            t = X[tgt]
            i, j = positions[tgt][:2]
            ts = leaders[tgt]
            dbl = ts.sum(axis=0) > 1
            row = dict(
                scope=scope,
                panel=panel,
                analysis_type="cross_object_leader_turnover"
                if ref
                else "within_object_instability_baseline",
                object_or_contrast=key,
                target_object=tgt,
                target_leader=names[i],
                target_runner_up=names[j],
                target_leader_auroc=t[i, 0],
                target_runner_up_auroc=t[j, 0],
                **summary(t[i] - t[j], "target_top2_margin"),
                target_top2_positive_fraction=np.mean(t[i, 1:] - t[j, 1:] > TOL),
                accepted_draws=t.shape[1] - 1,
            )
            if ref:
                r = X[ref]
                k, runner = positions[ref][:2]
                os = leaders[ref]
                dbl |= os.sum(axis=0) > 1
                row.update(
                    reference_object=ref,
                    reference_leader=names[k],
                    reference_runner_up=names[runner],
                    plugin_leader_flipped=bool(i != k),
                    did_top2_pair=names[k] + "_minus_" + names[runner],
                    **summary((t[k] - t[runner]) - (r[k] - r[runner]), "did_top2"),
                )
                if i != k:
                    row.update(
                        reference_leader_auroc_on_target=t[k, 0],
                        **summary(t[i] - t[k], "target_vs_reference_leader_margin"),
                        leader_gap_positive_fraction=np.mean(t[i, 1:] - t[k, 1:] > TOL),
                    )
                change = (ts[:, 1:] != os[:, 1:]).any(axis=0)
            else:
                change = (ts[:, 1:] != ts[:, [0]]).any(axis=0)
            row.update(rate=np.mean(change), boot_tie_rate=np.mean(dbl[1:]))
            rows.append(row)
    return rows


def ap_ref(y, p, w, pi):
    """Step AP with a specified case fraction in each participant draw."""
    order = np.argsort(-p, kind="stable")
    start = np.r_[0, np.flatnonzero(np.diff(p[order]) != 0) + 1]
    y = y[order]
    out = []
    for a in range(0, len(w), 256):
        wt = w[a : a + 256][:, order]
        tp = np.add.reduceat(wt * y, start, axis=1)
        fp = np.add.reduceat(wt * (1 - y), start, axis=1)
        dR = tp / tp.sum(axis=1, keepdims=True)
        t = pi * np.cumsum(dR, axis=1)
        f = (1 - pi) * np.cumsum(fp / fp.sum(axis=1, keepdims=True), axis=1)
        precision = np.divide(t, t + f, out=np.zeros_like(t), where=t + f > 0)
        out.append((dR * precision).sum(axis=1))
    return np.concatenate(out)


def sensitivity(scope, p, setup):
    y, py, w, n, start, groups = setup
    wa = np.repeat(w, n, axis=1)
    q = np.stack([exact_group_means(x, groups) for x in p])
    rows = []

    def score_runs(matrix, y0, w0, pi):
        if np.all(matrix == matrix[0]):
            return ap_ref(y0, matrix[0], w0, pi)
        return np.mean([ap_ref(y0, x, w0, pi) for x in matrix], axis=0)

    for pi in GRID:
        a = score_runs(p, y, wa, pi)
        c = score_runs(q, py, w, pi)
        rows.append(
            dict(
                scope=scope,
                model="logistic_l2",
                reference_case_fraction=pi,
                n_specimens=len(y),
                n_participants=len(py),
                accepted_draws=len(w) - 1,
                A=a[0],
                C=c[0],
                **summary(c - a, "C_minus_A"),
            )
        )
    return rows


def main_panels(master, weights, out):
    rank, sens = [], []
    for scope, wg in weights.groupby("direction"):
        base = scope.removesuffix("__ESP")
        g = master[master.direction == base]
        if scope != base:
            g = g[g.origin == "ESP"]
        roster = registry(g)
        setup = prepare(roster, wg)
        panel = {}
        for model, d in g.groupby("model"):
            if model == "prevalence_baseline":
                continue
            p = arrays(d, roster)
            panel[model] = scores(p, setup)
            if model == "logistic_l2" and scope in EXAMPLES:
                sens.extend(sensitivity(scope, p, setup))
        rank.extend(ranking(scope, panel))
        print(scope, "done", flush=True)
    s = pd.DataFrame(rank).rename(
        columns={"did_top2": "did_top2_point", "did_top2_excludes_zero": "did_top2_ci_excludes_zero"}
    )
    require(len(s) == 592 and len(sens) == 24, "Incomplete ranking or reference results")
    export(s, out, "S13a_all16_scopes_leader_changes_2000")
    export(pd.DataFrame(sens), out, "S16c_reference_case_fractions")


def continuous_pr(y, x):
    """Integrate precision along straight segments in (TP, FP) counts."""
    ix = np.argsort(-x, kind="stable")
    begin = np.r_[0, np.flatnonzero(np.diff(x[ix]) != 0) + 1]
    pos = np.add.reduceat(y[ix], begin)
    length = np.diff(np.r_[begin, len(y)])
    success, total, area = 0, 0, 0.0
    for count, width in zip(pos, length):
        slope = count / width
        area += slope * count
        if total:
            area += slope * (success - slope * total) * np.log1p(width / total)
        success += count
        total += width
    return area / success


def bridge(siam, out):
    """Paired comparison of continuous interpolation with step-integral AP."""
    d = siam[siam.direction == "PRISM_to_HMP2"]
    roster = registry(d)
    p = arrays(d, roster)
    y = roster.outcome_ibd.values
    rows = []
    for key, mat in [("A", p), ("B", exact_mean_matrix_rows(p)[None, :])]:
        a = np.mean([continuous_pr(y, x) for x in mat])
        b = np.mean([score_vectorized_draws(y, x, np.ones(len(y)))["average_precision"][0] for x in mat])
        rows.append(
            dict(
                direction="PRISM_to_HMP2",
                model="siamcat_lasso",
                object=key,
                specimens=len(y),
                participants=roster.bootstrap_cluster.nunique(),
                runs=len(p),
                auroc=np.mean([rank_auc(y, x) for x in mat]),
                continuous_pr_auc=a,
                step_ap=b,
                continuous_minus_step_pp=100 * (a - b),
            )
        )
    export(pd.DataFrame(rows), out, "S8a_siamcat_precision_recall")


def orientation(master, platt, out):
    rows = []
    raw = master[master.model == "linear_svm"]
    for dr, group in platt[platt.branch == "grouped_platt_svm"].groupby("direction"):
        base = raw[raw.direction == dr]
        roster = registry(base)
        p, q = arrays(base, roster), arrays(group, roster)
        y = roster.outcome_ibd.to_numpy()
        for run, (x, z) in enumerate(zip(p, q), 1):
            rho = np.corrcoef(rankdata(x), rankdata(z))[0, 1]
            a, b = rank_auc(y, x), rank_auc(y, z)
            rows.append(
                dict(
                    direction=dr,
                    run=run,
                    specimens=len(y),
                    benchmark_auroc=a,
                    grouped_auroc=b,
                    spearman=rho,
                    ibd_specimens=y.sum(),
                    non_ibd_specimens=len(y) - y.sum(),
                    positive_label=1,
                    grouped_below_chance=(b < 0.5),
                    negative_rank_correlation=(rho < 0),
                )
            )
    require(len(rows) == 60, "Incomplete SVM predictions")
    export(pd.DataFrame(rows), out, "S21d_svm_rank_orientation")


def ac_results(p, setup, metrics):
    y, py, w, n, start, groups = setup
    q = np.stack([exact_group_means(x, groups) for x in p])
    wa = np.repeat(w, n, axis=1)
    result = {}
    for obj, yy, x, wt in [("A", y, p, wa), ("C", py, q, w)]:
        if np.all(x == x[0]):
            x = x[:1]
        runs = [score_vectorized_draws(yy, pr, wt) for pr in x]
        for m in metrics:
            result[obj, m] = np.mean([r[m] for r in runs], axis=0)
    return result


def bounds(key, v):
    lo, hi = np.quantile(v[1:], [0.025, 0.975])
    return {key + "_lo": lo, key + "_hi": hi, key + "_excl0": bool(lo > TOL or hi < -TOL)}


def perturbations(master, weights, alt, table, out):
    """Compare separately fitted classifiers using paired target resampling."""
    spec = {
        "S19c": ("other127", "other_taxa_127_closure_sensitivity_2000", 192),
        "S19d": ("other127", "other_taxa_127_HMP2full_NielsenESP_2000", 96),
        "S21b": ("balanced_xgb", "balanced_xgboost_scale_pos_weight_2000", 32),
    }
    label, suffix, expected = spec[table]
    matched = table == "S19c"
    key = "mode" if matched else "experiment"
    measures = (
        "roc_auc",
        "average_precision",
        "ap_skill_normalized" if matched else "ap_std_05",
        "brier",
    )
    if matched:
        require(
            alt[key].nunique() == 2
            and "other127_halfmin" in set(alt[key])
            and alt[key].str.endswith("1e6").any(),
            "Expected half-minimum and constant zero treatments",
        )
        alt[key] = alt[key].map(lambda v: "other127_const1e6" if v.endswith("1e6") else v)
    rows = []
    wsets = {dr: g for dr, g in weights.groupby("direction")}
    base = {(dr, mo): g for (dr, mo), g in master.groupby(["direction", "model"])}
    for (dr, mo), g in alt.groupby(["direction", "model"]):
        reg = registry(base[dr, mo])
        setup = prepare(reg, wsets[dr])
        b = ac_results(arrays(base[dr, mo], reg), setup, measures)
        for mode, d in g.groupby(key):
            a = ac_results(arrays(d, reg), setup, measures)
            for m in measures:
                row = {
                    key: mode,
                    "direction": dr,
                    "model": mo,
                    "metric": m,
                    "n_draws": len(a["A", m]) - 1,
                }
                for o in ["A", "C"]:
                    u, v = a[o, m], b[o, m]
                    if matched:
                        row.update(
                            {
                                f"{label}_{o}_pt": u[0],
                                f"{label}_{o}_lo": np.quantile(u[1:], 0.025),
                                f"{label}_{o}_hi": np.quantile(u[1:], 0.975),
                                f"base126_{o}_pt": v[0],
                                f"diff_{o}_pt": (u - v)[0],
                            }
                        )
                    else:
                        row.update(
                            {f"baseline_{o}": v[0], f"{label}_{o}": u[0], f"diff_{o}": (u - v)[0]}
                        )
                    row.update(bounds(f"diff_{o}", u - v))
                for prefix, method in (
                    [(label, a), ("base126", b)] if matched else [("baseline", b), (label, a)]
                ):
                    val = method["C", m] - method["A", m]
                    name = prefix + "_C_minus_A"
                    if matched:
                        row.update({name + "_pt": val[0]}, **bounds(name, val))
                    else:
                        row[name] = val[0]
                rows.append(row)
        print(table, dr, mo, flush=True)
    require(len(rows) == expected, "Incomplete sensitivity predictions")
    tab = pd.DataFrame(rows).sort_values([key, "direction", "model"], kind="stable")
    export(tab, out, f"{table}_{suffix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("registry", "weights", "siamcat", "platt", "closure", "extended", "balanced"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/sensitivity_scores"))
    parser.add_argument("--rankings", action="store_true", help="Generate S13a and S16c")
    args = parser.parse_args()
    require(
        args.rankings or any((args.siamcat, args.platt, args.closure, args.extended, args.balanced)),
        "Specify --rankings or auxiliary prediction inputs",
    )
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    manifest = {}

    def load(k):
        path = vars(args)[k]
        require(path is not None, "Missing --" + k)
        d = read_table(path)
        manifest[k] = {
            "filename": path.name,
            "rows": len(d),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        return d

    if args.siamcat:
        bridge(load("siamcat"), out)
    if any((args.rankings, args.platt, args.closure, args.extended, args.balanced)):
        master = load("registry")
        if args.platt:
            orientation(master, load("platt"), out)
    if any((args.rankings, args.closure, args.extended, args.balanced)):
        weights = load("weights")
        if args.rankings:
            main_panels(master, weights, out)
        for side, table in [("balanced", "S21b"), ("closure", "S19c"), ("extended", "S19d")]:
            if vars(args)[side]:
                perturbations(master, weights, load(side), table, out)
    (out / "sensitivity_inputs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
