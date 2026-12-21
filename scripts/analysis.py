"""Reproduce HMP2 visit-window and aggregation results from S10a inputs."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from estiscore import exact_mean_float, exact_mean_matrix_rows, sha256_file, summarize_interval
from aggregation import (L2, MLP, PAIR, SOURCES, TOL, compare, evaluate, max_shares,
                         median_score, paired_resampling, require, sensitivity_tables)

FILES = {
    "master_prediction_registry.csv.gz": "44165c82ea889d743182942edf563b47450668dd3fcd6763c79cf24c45ca835f",
    "master_shared_weights_2000.csv.gz": "096c09436bfb952893442545ac8a6632ebaf7259bec3067f1fb3809ae41227d5",
    "master_specimen_order.csv": "b437c77c5ff904e2c4c26a4d6d596bd2406bb2e1c18943c981e92f2cd354a7d5",
}
MODELS = [L2, "elastic_net", "linear_svm", "random_forest", "xgboost", MLP]
SHORT = dict(zip(MODELS, ("L2", "EN", "SVM", "RF", "XGB", "MLP")))
PANELS = {("Nielsen-ESP", L2): "ESP_L2", ("Nielsen-full", L2): "full_L2", ("Nielsen-full", MLP): "full_MLP"}
TABLES = [
    "S10d_joint_AUROC_draws",
    "S12k_calendar_windows",
    "S12m_group_decomposition",
    "S12n_paired_windows",
    "S12o_control_contributions",
    "S12s_conditional_control",
    "S12t_repeat_contrasts",
    "S12u_run_diagnostics",
    "S12v_control_scores",
    "S12w_control_aggregation",
    "S12x_probability_scale",
    "S12y_control_visits",
    "S12z_source_comparisons",
    "S12aa_repeat_sampling",
    "S12ab_paired_calendar_AUROCs",
    "S19f_probability_diagnostics",
    "S19g_aggregation_pairs",
    "S19h_paired_resampling",
    "S19i_ensemble_pairs",
    "S19j_paired_maxima",
    "S19l_candidate_panels",
]


def verify_files(archive):
    for name, digest in FILES.items():
        if not (archive / name).is_file():
            missing = ", ".join(f for f in FILES if not (archive / f).is_file())
            raise FileNotFoundError(f"Missing S10a inputs in {archive}: {missing}")
        require(sha256_file(archive / name) == digest, "Check file digest in S10a for " + name)


def inputs(archive, *, with_ids=False):
    verify_files(archive)
    reg = pd.read_csv(archive / "master_prediction_registry.csv.gz", float_precision="round_trip")
    order = pd.read_csv(archive / "master_specimen_order.csv")
    order = order.loc[order.target == "HMP2_full"].copy()
    roster = reg.loc[
        reg.direction.isin(SOURCES.values()), ["sample_id", "bootstrap_cluster"]
    ].drop_duplicates()
    order = order.merge(roster, on="sample_id", validate="one_to_one").sort_values(
        ["bootstrap_cluster", "retained_order"]
    )
    groups = order.groupby("bootstrap_cluster", sort=False)
    require(order.retained_order.eq(groups.cumcount() + 1).all(), "Nonconsecutive visits")
    counts = groups.size()
    n = counts.to_numpy()
    days = 7 * order.week_num.to_numpy()
    require(np.isfinite(days).all(), "Missing visit week")
    require(not groups.week_num.diff().lt(0).any(), "Visit week decreases with rank")
    chunks = pd.read_csv(archive / "master_shared_weights_2000.csv.gz", chunksize=100000)
    raw = pd.concat([f.loc[f.direction.isin(SOURCES.values())] for f in chunks])
    weights = None
    for source in SOURCES.values():
        # Omitted participant multiplicities are zeros. Every panel uses the same draws.
        table = (
            raw.loc[raw.direction == source]
            .pivot(index="replicate", columns="bootstrap_cluster", values="weight")
            .fillna(0)
        )
        table = table.loc[:, counts.index]
        require(table.shape == (2000, 130) and table.sum(axis=1).eq(130).all(), "Unexpected draws")
        require(weights is None or table.equals(weights), "Unpaired source draws")
        weights = table
    panels, y = {}, None
    for label, source in SOURCES.items():
        subset = reg.loc[reg.direction == source]
        for model in MODELS:
            df = subset.loc[subset.model == model]
            labels = df.groupby("bootstrap_cluster").outcome_ibd
            require(labels.nunique().eq(1).all(), "Inconsistent labels")
            current = labels.first().loc[counts.index].to_numpy()
            require(y is None or np.array_equal(current, y), "Different participant labels")
            y = current
            x = df.pivot(index="split", columns="sample_id", values="probability")
            x = x.loc[range(1, 11), order.sample_id].to_numpy(dtype=float)
            require(
                x.shape == (10, 1584) and x.size == len(df) and ((x >= 0) & (x <= 1)).all(),
                "Incomplete run panel",
            )
            panels[label, model] = x
    require(y.sum() == 103 and (n[y == 1] > 1).sum() == 84 and min(n[y == 0]) >= 5, "Unexpected visit counts")
    data = panels, n, y, days, weights.to_numpy(float)
    return (*data, counts.index) if with_ids else data


def kernels(v, n, y):
    """Paired concordance matrices ordered by case and control, with half credit for ties."""
    case, ctrl = y == 1, y == 0
    blocks = np.split(v, n.cumsum()[:-1])
    first = v[np.r_[0, n.cumsum()[:-1]]]
    means = np.array([exact_mean_float(z) for z in blocks])
    cf, cm, tf, tm = first[case], means[case], first[ctrl], means[ctrl]
    controls = [z for z, use in zip(blocks, ctrl) if use]
    a, b = v[np.repeat(case, n)], v[np.repeat(ctrl, n)]
    ia, ib = np.r_[0, n[case].cumsum()[:-1]], np.r_[0, n[ctrl].cumsum()[:-1]]

    def reduce_cases(mat):
        return np.add.reduceat(mat, ia, axis=0) / n[case, None]

    def reduce_controls(mat):
        return np.add.reduceat(mat, ib, axis=1) / n[ctrl]

    # The matrix labels use first (f), mean (m) or equal-weighted visits (e), case first.
    scores = np.stack(
        [
            compare(cf, tf),
            compare(cf, tm),
            compare(cm, tf),
            compare(cm, tm),
            reduce_controls(reduce_cases(compare(a, b))),
            reduce_controls(compare(cf, b)),
            reduce_cases(compare(a, tf)),
            reduce_controls(compare(cm, b)),
        ]
    )
    return scores, cf, controls, tm, means.mean()


def as_metrics(k):
    ff, fm, mf, mm, ee, fe, ef = k[:7]
    return dict(
        first=ff,
        control_mean=fm,
        case_mean=mf,
        both_mean=mm,
        both_specimens=ee,
        control_specimens=fe,
        case_specimens=ef,
        joint=mm - ff,
        window=ee - ff,
        averaging=mm - ee,
        control=fm - ff,
        control_window=fe - ff,
        control_averaging=fm - fe,
        case=mf - ff,
        case_window=ef - ff,
        case_averaging=mf - ef,
        control_minus_case=fm - mf,
        interaction=mm - mf - fm + ff,
        twice_control_minus_joint=2 * fm - ff - mm,
    )


def evaluate_pairs(metrics, pos, neg, bca=True):
    p, q = pos.shape[1], neg.shape[1]
    tot = pos.sum(1) * neg.sum(1)
    ok = tot > 0
    a = np.vstack([np.ones(p), pos[ok]])
    b = np.vstack([np.ones(q), neg[ok]])
    den = a.sum(1) * b.sum(1)
    out, values = [], {}
    for term, mat in metrics.items():
        v = ((a @ mat) * b).sum(1) / den
        values[term] = v
        point, _, lo, hi, _ = summarize_interval(v, "percentile_95")
        row = dict(
            term=term,
            point_pp=point * 100,
            lo_pp=lo * 100,
            hi_pp=hi * 100,
            valid=int(ok.sum()),
            negative=int((v[1:] < -TOL).sum()),
            zero=int((np.abs(v[1:]) <= TOL).sum()),
            positive=int((v[1:] > TOL).sum()),
        )
        if bca:
            jk = np.r_[(mat.sum() - mat.sum(1)) / ((p - 1) * q), (mat.sum() - mat.sum(0)) / (p * (q - 1))]
            _, _, bl, bh, _ = summarize_interval(v, "bca_95", jk)
            row.update(bca_lo_pp=bl * 100, bca_hi_pp=bh * 100)
        out.append(row)
    for total, parts in [
        ("joint", ["window", "averaging"]),
        ("joint", ["control", "case", "interaction"]),
        ("control", ["control_window", "control_averaging"]),
        ("case", ["case_window", "case_averaging"]),
    ]:
        if all(t in metrics for t in [total] + parts):
            np.testing.assert_allclose(values[total], sum(values[j] for j in parts), atol=2e-14, rtol=0)
    return out


def score_diagnostics(case, visits, control_means, median):
    """Descriptive score summaries on the control side, with cases at first score."""
    upper = np.array([np.quantile(v, 0.90) for v in visits])
    # Ties count toward neither strict majority.
    below = np.stack([(case[:, None] > v).mean(1) for v in visits], axis=1)
    above = np.stack([(case[:, None] < v).mean(1) for v in visits], axis=1)
    loses = (below > 0.5) & (case[:, None] < control_means)
    gains = (above > 0.5) & (case[:, None] > control_means)
    return {
        "median_first_case": np.median(case),
        "median_control_mean": np.median(control_means),
        "median_control_median": np.median(median),
        "median_control_q90": np.median(upper),
        "mean_above_median_controls": int((control_means > median).sum()),
        "pairs": loses.size,
        "majority_loss_pairs": int(loses.sum()),
        "majority_gain_pairs": int(gains.sum()),
        "controls_with_majority_loss": int(loses.any(0).sum()),
        "controls_with_majority_gain": int(gains.any(0).sum()),
        "mean_minus_median_pp": 100 * (compare(case, control_means) - compare(case, median)).mean(),
    }


def run_summary(d):
    row = {}
    for term in ("first_window", "first_averaging", "first_total", "mean_total", "joint", "interaction"):
        mat = d[term]
        row[term + "_pp"] = mat.mean() * 100
        if term.startswith("first"):
            net = mat.mean(axis=0)
            for name, mask in [
                ("negative", net < -TOL),
                ("positive", net > TOL),
                ("zero", np.abs(net) <= TOL),
            ]:
                row[term + "_" + name] = int(mask.sum())
    return row


def controls(k):
    ff, fm, mf, mm, _, fe, _, me = k
    return dict(
        first_window=fe - ff,
        first_averaging=fm - fe,
        first_total=fm - ff,
        mean_window=me - mf,
        mean_averaging=mm - me,
        mean_total=mm - mf,
        joint=mm - ff,
        case_only=mf - ff,
        interaction=mm - mf - fm + ff,
    )


def source_metrics(k):
    m, c = as_metrics(k), controls(k)
    keep = (
        "control",
        "control_window",
        "control_averaging",
        "case",
        "case_window",
        "case_averaging",
        "control_minus_case",
        "joint",
        "interaction",
    )
    return {key: m[key] for key in keep} | {
        key: c[key] for key in ("mean_total", "mean_window", "mean_averaging")
    }


def conditional(meta, full, early, a, b, repeat, out):
    for path, f, e in zip(("C", "D"), full, early):
        d = controls(f)
        for group in ("first", "mean"):
            np.testing.assert_allclose(
                d[group + "_total"], d[group + "_window"] + d[group + "_averaging"], atol=2e-14, rtol=0
            )
        info = dict(**meta, path=path, cases=a.shape[1], controls=b.shape[1])
        for row in evaluate_pairs(d, a, b, bca=False):
            term = row["term"]
            reference = term.split("_")[0] if term.startswith(("first_", "mean_")) else "first_and_mean"
            out["S12s"].append(dict(**info, **row, case_reference=reference))
        info["cases"] = repeat.sum()
        for name, k in [("two_vs_first", e), ("all_vs_first", f), ("all_vs_two", f - e)]:
            short = {t: v[repeat] for t, v in controls(k).items() if t.startswith("first_")}
            for row in evaluate_pairs(short, a[:, repeat], b, bca=False):
                out["S12t"].append(dict(**info, comparison=name, **row))


def repeat_sampling(n, y, days):
    """Count additional specimens on (14, 90] for each person eligible by day 14."""
    starts = np.r_[0, n.cumsum()[:-1]]
    baseline = np.add.reduceat((days <= 14).astype(int), starts)
    extra = np.add.reduceat(((days > 14) & (days <= 90)).astype(int), starts)
    rows = []
    for group, use in (("IBD", y == 1), ("Control", y == 0), ("All", np.ones(len(y), bool))):
        take = use & (baseline > 0)
        counts = extra[take]
        initial = baseline[take].sum()
        rows.append(dict(group=group, people=take.sum(), specimens_14d=initial,
                         specimens_90d=initial + counts.sum(), added_specimens=counts.sum(),
                         people_none=(counts == 0).sum(), people_one=(counts == 1).sum(),
                         people_two_plus=(counts >= 2).sum(), people_any=(counts > 0).sum()))
    return rows


def calendar_windows(x, n, y, days, w, *, paired_rows=None):
    """Compare deadlines in the same day-14 cohort, inheriting each parent draw."""
    starts = np.r_[0, np.cumsum(n)[:-1]]
    early = days[starts] <= 14
    mask = np.repeat(early, n)
    labels = y[early]
    counts = np.vstack([np.ones(len(n)), w])[:, early]
    a, b = counts[:, labels == 1], counts[:, labels == 0]
    denom = a.sum(1) * b.sum(1)
    require((denom > 0).all(), "Missing class in day-14 subset")

    def score(mat):
        return ((a @ mat) * b).sum(1) / denom

    c, e = {}, {}
    for key, day in (("14d", 14), ("28d", 28), ("90d", 90), ("all", np.inf)):
        use = mask & (days <= day)
        sizes = np.add.reduceat(use.astype(int), starts)[early]
        mats = np.mean([kernels(row[use], sizes, labels)[0] for row in x], axis=0)
        if key == "14d":
            c["first"] = score(mats[0])
        c[key], e[key] = score(mats[3]), score(mats[4])
    if paired_rows is not None:
        scores = zip(c["14d"], e["14d"], c["90d"], e["90d"])
        observed = next(scores)
        for i, (c14, e14, c90, e90) in enumerate([observed, *sorted(scores)]):
            paired_rows.append(dict(window_row=i, C_14d=c14, E_14d=e14, C_90d=c90, E_90d=e90))
    result = {"n_participants": int(early.sum()), **{"C_" + k: v[0] for k, v in c.items()}}
    for end, start in [("28d", "14d"), ("90d", "14d"), ("90d", "first"), ("all", "14d")]:
        d = (c[end] - c[start]) * 100
        lo, hi = np.quantile(d[1:], [0.025, 0.975])
        result[f"delta_{end}_minus_{start}_pp"] = d[0]
        result[f"ci_{end}_{start}_lo_pp"] = lo
        result[f"ci_{end}_{start}_hi_pp"] = hi
        result[f"excl_0_{end}_{start}"] = bool(lo > 100 * TOL or hi < -100 * TOL)
    window = e["90d"] - e["14d"]
    averaging = (c["90d"] - e["90d"]) - (c["14d"] - e["14d"])
    np.testing.assert_allclose(window + averaging, c["90d"] - c["14d"], rtol=0, atol=2e-14)
    for name, v in (("window", window), ("averaging_change", averaging)):
        result[name + "_pp"] = 100 * v[0]
        result[name + "_lo_pp"], result[name + "_hi_pp"] = np.quantile(100 * v[1:], [0.025, 0.975])
    return dict(result, E_14d=e["14d"][0], E_90d=e["90d"][0], draws=len(w))


def window_comparisons(x, n, y, days, full, two, a, b, extra):
    metrics = as_metrics(full)
    windows = []

    def add(name, d, aa=a, bb=b):
        reference = "day14_mean" if name == "day90_vs_day14" else "first"
        for row in evaluate_pairs(d, aa, bb, False):
            term = row["term"]
            windows.append(dict(
                comparison=name, cases=aa.shape[1], controls=bb.shape[1], **row,
                case_reference=reference if term in ("control", "control_window", "control_averaging") else "varies",
                control_reference=reference if term == "case" else "varies",
            ))

    repeat = n[y == 1] > 1
    terms = (
        "joint",
        "control",
        "control_window",
        "control_averaging",
        "case",
        "control_minus_case",
        "interaction",
    )
    for name, k in [("two_vs_first", two), ("all_vs_first", full), ("all_vs_two", full - two)]:
        rows = as_metrics(k)
        add(name, {t: rows[t][repeat] for t in terms}, a[:, repeat])
    add("single_case_subset", {"control": metrics["control"][~repeat]}, a[:, ~repeat])
    # Keep the day-14 cohort and compare participant means at both cutoffs.
    early = days[np.r_[0, np.cumsum(n)[:-1]]] <= 14
    mask = np.repeat(early, n)

    def by_day(day):
        eligible = mask & (days <= day)
        sizes = np.add.reduceat(eligible.astype(int), np.r_[0, np.cumsum(n)[:-1]])[early]
        return np.array(
            [[exact_mean_float(z) for z in np.split(row, np.cumsum(sizes)[:-1])] for row in x[:, eligible]]
        )

    x14, x90 = by_day(14), by_day(90)
    case = y[early] == 1

    def calc(u, v):
        return np.mean([compare(g[case], h[~case]) for g, h in zip(u, v)], axis=0)

    base = calc(x14, x14)
    add(
        "day90_vs_day14",
        {"joint": calc(x90, x90) - base, "control": calc(x14, x90) - base, "case": calc(x90, x14) - base},
        a[:, early[y == 1]],
        b[:, early[y == 0]],
    )
    terms = (
        "control",
        "case",
        "joint",
        "interaction",
        "control_minus_case",
        "control_window",
        "control_averaging",
    )
    for name, (u, v) in extra.items():
        add(name, {k: metrics[k] for k in terms}, u, v)
    return windows


def contributions(metrics):
    d = metrics["control"]
    contrib = pd.DataFrame(
        dict(
            net_pairs=d.sum(0),
            pp=d.mean(0) * 100 / d.shape[1],
            positive_mass=np.maximum(d, 0).sum(0),
            negative_mass=-np.minimum(d, 0).sum(0),
            window_pp=metrics["control_window"].mean(0) * 100 / d.shape[1],
            averaging_pp=metrics["control_averaging"].mean(0) * 100 / d.shape[1],
        )
    )
    contrib = contrib.sort_values("net_pairs", kind="stable").reset_index(drop=True)
    contrib.insert(0, "rank", np.arange(1, 1 + d.shape[1]))
    np.testing.assert_allclose(contrib.pp.sum(), 100 * d.mean(), atol=1e-12)
    return contrib.to_dict("records")


def probability_diagnostics(meta, stats, k):
    ff, fm, mf, _, _, fe, ef = k[:7].mean((1, 2))
    prob, fd = np.mean(stats, axis=0)
    return dict(
        **meta,
        participant_mean_probability=prob,
        first_auc=ff,
        control_visit_auc=fe,
        control_mean_auc=fm,
        control_median_auc=fd,
        case_visit_auc=ef,
        case_mean_auc=mf,
        control_step_pp=100 * (fm - fe),
        case_step_pp=100 * (mf - ef),
    )


def paths(meta, x, n, y, out):
    all_runs, two_runs, stats, medians = [], [], [], []
    use_two = np.concatenate([np.arange(count) < 2 for count in n])
    for i, v in enumerate([*x, exact_mean_matrix_rows(x)]):
        path = f"run_{i + 1:02}" if i < len(x) else "D"
        k, cf, visits, tm, prob = kernels(v, n, y)
        out["S12u"].append(dict(**meta, path=path, **run_summary(controls(k))))
        median = np.array([median_score(z) for z in visits])
        out["S12v"].append(dict(**meta, path=path, **score_diagnostics(cf, visits, tm, median)))
        medians.append(compare(cf, median))
        stats.append((prob, medians[-1].mean()))
        all_runs.append(k)
        two_runs.append(kernels(v[use_two], np.minimum(n, 2), y)[0])

    def combine(rows):
        return np.stack([np.mean(rows[:-1], axis=0), rows[-1]])

    full = combine(all_runs)
    out["S12u"].append(dict(**meta, path="C", **run_summary(controls(full[0]))))
    out["S19f"].append(probability_diagnostics(meta, stats[:-1], full[0]))
    return full, combine(two_runs), all_runs[:-1], combine(medians)


def aggregation_pairs(changes, winners=None):
    """Compare absolute within-source gaps in each shared participant draw."""
    rows, gaps, signed_limits = [], [], []
    for source in SOURCES:
        for left, right in combinations(MODELS, 2):
            signed = changes[source, left] - changes[source, right]
            mean, median = np.abs(signed)
            gaps.append([mean[1:], median[1:]])
            x, y = signed[:, 0]
            reduction = mean - median
            lo, hi = np.quantile(reduction[1:], (0.025, 0.975), method="linear")
            signed_limits.append(np.quantile(signed[0, 1:] - signed[1, 1:], (0.025, 0.975)))
            rows.append(dict(source=source, model_a=left, model_b=right,
                             mean_gap_pp=100 * mean[0], median_gap_pp=100 * median[0],
                             reduction_pp=100 * reduction[0], draw_q025_pp=100 * lo,
                             draw_q975_pp=100 * hi, narrower_draws=int((reduction[1:] > TOL).sum()),
                             mean_signed_pp=100 * x, median_signed_pp=100 * y,
                             order_reversed=int(min(x, y) < -TOL and max(x, y) > TOL)))
    pairs = pd.DataFrame(rows)
    gaps = np.asarray(gaps)
    for i, rule in enumerate(("mean", "median")):
        gap = pairs[rule + "_gap_pp"].to_numpy()
        ranks = 1 + (gap[:, None] - gap > 100 * TOL).sum(axis=0)
        pairs.insert(6 + i, rule + "_rank", ranks)
        pairs[rule + "_max_share"] = max_shares(gaps[:, i, :]) / gaps.shape[2]
        if winners is not None:
            names = [f"{r.source}/{SHORT[r.model_a]}/{SHORT[r.model_b]}" for r in pairs.itertuples()]
            top = gaps[:, i, :].max(axis=0) - gaps[:, i, :] <= TOL
            winners[rule] = ["|".join(names[j] for j in np.flatnonzero(col)) for col in top.T]
    if winners is not None:
        cutoff = np.partition(gaps, -5, axis=0)[-5]
        in_top = cutoff - gaps <= TOL
        winners["top5_overlap"] = in_top.all(axis=1).sum(axis=0)
    pairs[["signed_q025_pp", "signed_q975_pp"]] = 100 * np.asarray(signed_limits)
    return pairs.sort_values("mean_rank", kind="stable").reset_index(drop=True)


SITES = ("Cedars-Sinai", "Cincinnati", "Emory", "MGH", "MGH Pediatrics")
SITE_DIGEST = "73ce6f138241181a76593389e9e6e731b1f5ccc3e32ec41042c53d283f8ff606"


def read_sites(path, participants):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    require(list(frame) == ["participant_id", "site"], "Expected participant_id and site")
    sites = frame.set_index("participant_id", verify_integrity=True).site
    require(set(sites.index) == set(participants), "Site roster differs from HMP2")
    require(set(sites) == set(SITES), "Unexpected or missing HMP2 site")
    require(sha256_file(path) == SITE_DIGEST, "Check site file digest in S10a")
    return sites.loc[participants].to_numpy()


def site_pairs(label, model, metrics, median, y, sites):
    """Score case-control pairs directly, giving each pair equal weight."""
    same = sites[y == 1, None] == sites[None, y == 0]
    for tag, take in (("same", same), ("cross", ~same)):
        first = metrics["first"][take].mean()
        avg = metrics["control_mean"][take].mean()
        med = median[take].mean()
        yield dict(source=label, model=SHORT[model], path="C", pair_type=tag, n_pairs=take.sum(),
                   first_auc=first, control_mean_auc=avg, control_median_auc=med,
                   mean_pp=100 * (avg - first), median_pp=100 * (med - first))


def candidate_panels(path, pairs):
    """Re-rank within each panel, including ties at the fifth largest gap."""
    no_mlp = (pairs.model_a != MLP) & (pairs.model_b != MLP)
    for scope, panel in (("all", pairs), ("primary", pairs[pairs.source != "Nielsen-full"]),
                         ("no_MLP", pairs[no_mlp])):
        delta = panel.reduction_pp
        row = dict(path=path, scope=scope, pairs=len(panel), smaller=(delta > 100 * TOL).sum(),
                   larger=(delta < -100 * TOL).sum(), reversals=panel.order_reversed.sum())
        sets = []
        for rule in ("mean", "median"):
            gap = panel[rule + "_gap_pp"]
            sets.append(set(gap[gap >= gap.nlargest(5).min() - 100 * TOL].index))
            leaders = panel[gap >= gap.max() - 100 * TOL]
            row[rule + "_max_pp"] = gap.max()
            row[rule + "_winner"] = "|".join(
                f"{r.source}/{SHORT[r.model_a]}/{SHORT[r.model_b]}" for r in leaders.itertuples())
        row["top5_overlap"] = len(sets[0] & sets[1])
        yield row


def site_rows(label, model, metrics, median, n, y, sites):
    """Path C on the remaining case-control pairs after omitting one site."""
    for site in SITES:
        keep = sites != site
        cases, controls = keep[y == 1], keep[y == 0]
        require(cases.any() and controls.any(), "Site omission leaves only one class")
        idx = np.ix_(cases, controls)
        first = metrics["first"][idx].mean()
        avg = metrics["control_mean"][idx].mean()
        med = median[idx].mean()
        yield dict(source=label, model=SHORT[model], subset="Omit " + site,
                   cases=cases.sum(), controls=controls.sum(), retained_specimens=n[keep].sum(),
                   first_AUROC=first, control_mean_AUROC=avg, control_only_pp=100 * (avg - first),
                   control_median_AUROC=med, control_median_pp=100 * (med - first))


def run(archive, sites_path=None):
    panels, n, y, days, w, ids = inputs(archive, with_ids=True)
    sites = read_sites(sites_path, ids) if sites_path is not None else None
    a, b = w[:, y == 1], w[:, y == 0]
    pos, neg = np.vstack([np.ones(103), a]), np.vstack([np.ones(27), b])
    repeat = n[y == 1] > 1
    rng = np.random.default_rng(20261220)
    u = rng.multinomial(130, np.ones(130) / 130, 20000)
    extra = {
        "cohort_20000": (u[:, y == 1], u[:, y == 0]),
        "stratified_20000": (
            rng.multinomial(103, np.ones(103) / 103, 20000),
            rng.multinomial(27, np.ones(27) / 27, 20000),
        ),
    }
    out = {name.split("_")[0]: [] for name in TABLES}
    out["S12aa"] = repeat_sampling(n, y, days)
    step_differences = []
    paired, sources, changes, ensemble, d_scores = {}, {}, {}, {}, {}
    den = pos.sum(1) * neg.sum(1)
    for label, direction in SOURCES.items():
        pair, control = {}, {}
        for model in MODELS:
            x = panels[label, model]
            meta = dict(source=label, model=model)
            full, two, runs, median = paths(meta, x, n, y, out)
            conditional(meta, full, two, a, b, repeat, out)
            rows = out["S12ab"] if (label, model) == ("Nielsen-ESP", L2) else None
            calendar = calendar_windows(x, n, y, days, w, paired_rows=rows)
            out["S12k"].append(dict(direction=direction, label=label + " -> HMP2-full",
                                    model=model, **calendar))
            metrics = as_metrics(full[0])
            difference = metrics["control_window"] - metrics["control_averaging"]
            row, = evaluate_pairs({"control_window_minus_averaging": difference}, a, b)
            step_differences.append(dict(direction=direction, model=model, **row))
            if sites is not None:
                out.setdefault("S19k", []).extend(site_pairs(label, model, metrics, median[0], y, sites))
                out.setdefault("S12p", []).extend(site_rows(label, model, metrics, median[0], n, y, sites))
            for j, dest in enumerate((changes, ensemble)):
                scores = as_metrics(full[j])
                dest[label, model] = np.stack([
                    ((pos @ k) * neg).sum(1) / den
                    for k in (scores["control"], median[j] - scores["first"])
                ])
            for key, rows in [
                ("S12m", evaluate_pairs(metrics, a, b)),
                ("S12n", window_comparisons(x, n, y, days, full[0], two[0], a, b, extra)),
                ("S12o", contributions(metrics)),
            ]:
                out[key].extend(dict(direction=direction, model=model, **row) for row in rows)
            if model in (L2, MLP):
                pair[model] = (full, two)
                control[model] = np.stack([full[:, 1] - full[:, 0], median - full[:, 0]], axis=1)
                sources[label, model] = evaluate([source_metrics(k) for k in runs], pos, neg)
                if label == "Nielsen-full":
                    first, mean = full[1, :2]
                    for term, k in zip(("first", "control_mean", "control_median"), (first, mean, median[1])):
                        d_scores[PANELS[label, model] + "_D_" + term] = ((pos @ k) * neg).sum(1) / den
            if (label, model) in PANELS:
                name = PANELS[label, model]
                for term in (
                    "first",
                    "control_mean",
                    "case_mean",
                    "both_mean",
                    "both_specimens",
                    "control_specimens",
                    "case_specimens",
                ):
                    paired[name + "_" + term] = ((pos @ metrics[term]) * neg).sum(1) / den
        full, two = (u - v for u, v in zip(pair[L2], pair[MLP]))
        conditional(dict(source=label, model=PAIR), full, two, a, b, repeat, out)
        if label == "Nielsen-full":
            out["S19h"] = paired_resampling(label, control[L2] - control[MLP],
                                            changes[label, L2] - changes[label, MLP],
                                            ensemble[label, L2] - ensemble[label, MLP])

    out["S12m"].extend(step_differences)
    out["S12w"], out["S12x"], out["S12y"], out["S12z"], medians = sensitivity_tables(
        panels, n, y, pos, neg, sources
    )
    out["S12w"]["case_reference"] = "first"
    winners = {}
    for table, path, data in (("S19g", "C", changes), ("S19i", "D", ensemble)):
        top = {}
        out[table] = aggregation_pairs(data, top)
        out["S19l"].extend(candidate_panels(path, out[table]))
        winners.update({path + "_" + key: names for key, names in top.items()})
    # Sort all 29 AUROCs and the paired winners together by the first 21 scores.
    sort_keys = list(paired)
    for model in (L2, MLP):
        key = ("Nielsen-full", model)
        np.testing.assert_allclose(medians[key] - paired[PANELS[key] + "_first"],
                                   changes[key][1], atol=2e-14, rtol=0)
        paired[PANELS[key] + "_control_median"] = medians[key]
    scores = pd.DataFrame(paired | d_scores)
    draws = scores.iloc[1:].sort_values(sort_keys)
    out["S10d"] = pd.concat([scores.iloc[:1], draws], ignore_index=True)
    selected = pd.DataFrame(winners, index=scores.index[1:]).loc[draws.index].reset_index(drop=True)
    selected = selected[["C_mean", "C_median", "D_mean", "D_median", "C_top5_overlap", "D_top5_overlap"]]
    selected.insert(0, "joint_row", np.arange(1, len(scores)))
    out["S19j"] = selected
    out["S10d"].insert(0, "joint_row", np.arange(len(scores)))
    stats = {(row["source"], row["model"]): row for row in out["S19f"]}
    out["S19f"] = [
        stats[label, model]
        for label in ("Nielsen-ESP", "Nielsen-full", "PRISM")
        for model in (L2, MLP, "elastic_net", "linear_svm", "xgboost", "random_forest")
    ]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/analysis"))
    parser.add_argument("--sites", type=Path, help="Optional hmp2_sites.csv from S10a for S12p and S19k")
    args = parser.parse_args()
    out = run(args.archive, args.sites)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in TABLES + (["S12p_site_omissions", "S19k_site_pairs"] if args.sites else []):
        key = name.split("_")[0]
        table = pd.DataFrame(out[key])
        table.to_csv(args.output / f"Supplementary_Table_{name}.csv", index=False)
        print(key, len(table))


if __name__ == "__main__":
    main()
