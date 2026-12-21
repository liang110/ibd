"""Check paired Figure 4 and control-median estimates against the study workbook."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

PANELS = {
    "ESP_L2": ("NielsenESP_to_HMP2_full", "logistic_l2"),
    "full_L2": ("NielsenHB_2014_to_HMP2_full", "logistic_l2"),
    "full_MLP": ("NielsenHB_2014_to_HMP2_full", "shallow_mlp_es_off"),
}
DIFFERENCE = "full_L2_minus_MLP"
SCORES = ("first", "control_mean", "case_mean", "both_mean",
          "both_specimens", "control_specimens", "case_specimens")
FORMULAS = {
    **{key: key for key in SCORES},
    "control": "control_mean - first",
    "case": "case_mean - first",
    "joint": "both_mean - first",
    "window": "both_specimens - first",
    "averaging": "both_mean - both_specimens",
    "case_window": "case_specimens - first",
    "case_averaging": "case_mean - case_specimens",
    "control_window": "control_specimens - first",
    "control_averaging": "control_mean - control_specimens",
    "interaction": "both_mean - case_mean - control_mean + first",
}
PAIR = {"control": "first_total", "control_window": "first_window",
        "control_averaging": "first_averaging", "joint": "joint",
        "interaction": "interaction", "case": "case_only"}
MEDIANS = {
    "control_median": "control_median",
    "median_step": "control_median - control_specimens",
    "median_total": "control_median - first",
    "mean_minus_median": "control_mean - control_median",
}
FULL = ("full_L2", "full_MLP")
D_COLUMNS = [f"{p}_D_{term}" for p in FULL for term in ("first", "control_mean", "control_median")]
NAMES = {"logistic_l2": "L2", "elastic_net": "EN", "linear_svm": "SVM",
         "random_forest": "RF", "xgboost": "XGB", "shallow_mlp_es_off": "MLP"}
STUDY = "S10d S12k S12m S12n S12o S12s S12t S12u S12v S12w S12x S12y S12z S12aa S12ab S19f S19g S19h S19i S19j S19l".split()
TOL_PP = 1e-10
JOINT_SHA256 = "2a7b3da92e836e25817e00e39dac44915fe2474cbff5e8bfddb9aff1101ca7e2"
TOP5_COUNTS = {"C": [906, 735, 254, 93, 12, 0], "D": [156, 520, 703, 454, 158, 9]}


def table(book, name):
    if name in book.sheetnames:
        rows = book[name].values
    else:
        entry, = (r for r in book["Index"].values if r[0] == name)
        _, sheet, start, count, width = entry[:5]
        rows = book[sheet].iter_rows(min_row=start, max_row=start + count,
                                    max_col=width, values_only=True)
    return pd.DataFrame(rows, columns=next(rows))


def check_pairs(book, path="C", summaries=None):
    """Check points independently from per-model summaries for each run convention."""
    name = {"C": "S19g", "D": "S19i"}[path]
    pairs = table(book, name)
    if path == "C":
        scores = table(book, "S19f")
        gains = pd.DataFrame({rule: 100 * (scores[f"control_{rule}_auc"] - scores.first_auc)
                              for rule in ("mean", "median")})
    else:
        totals, steps = [table(book, key).query("path == 'D'") for key in ("S12u", "S12v")]
        scores = totals.merge(steps, on=["source", "model"], validate="one_to_one")
        gains = pd.DataFrame({"mean": scores.first_total_pp,
                              "median": scores.first_total_pp - scores.mean_minus_median_pp})
    roster = pd.crosstab(scores.source, scores.model)
    if roster.shape != (3, 6) or not roster.eq(1).all().all() or len(scores) != 18:
        raise ValueError("Expected six models per source")
    a, b = pairs.model_a, pairs.model_b
    keys = pd.DataFrame(dict(source=pairs.source, a=a.where(a < b, b), b=b.where(a < b, a)))
    if len(pairs) != 45 or (a == b).any() or keys.duplicated().any():
        raise ValueError("Expected 45 distinct within-source pairs")
    scores = scores.set_index(["source", "model"])
    diffs = []
    for rule in ("mean", "median"):
        changes = pd.Series(gains[rule].to_numpy(), index=scores.index)
        diff = np.array([changes.at[r.source, r.model_a] - changes.at[r.source, r.model_b]
                         for r in pairs.itertuples()])
        diffs.append(diff)
        gap = np.abs(diff)
        ranks = [1 + np.count_nonzero(gap > value + TOL_PP) for value in gap]
        np.testing.assert_allclose(diff, pairs[rule + "_signed_pp"], rtol=0, atol=TOL_PP)
        np.testing.assert_allclose(gap, pairs[rule + "_gap_pp"], rtol=0, atol=TOL_PP)
        np.testing.assert_array_equal(ranks, pairs[rule + "_rank"])
        shares = pairs[rule + "_max_share"]
        if not shares.between(0, 1).all() or abs(shares.sum() - 1) > TOL_PP:
            raise ValueError("Invalid maximum shares")
    reversed_order = (np.min(diffs, axis=0) < -TOL_PP) & (np.max(diffs, axis=0) > TOL_PP)
    np.testing.assert_array_equal(reversed_order.astype(int), pairs.order_reversed)
    reduction = abs(diffs[0]) - abs(diffs[1])
    np.testing.assert_allclose(reduction, pairs.reduction_pp, rtol=0, atol=TOL_PP)
    overlap = [(pairs.mean_rank.le(k) & pairs.median_rank.le(k)).sum() for k in (5, 10)]
    mlp = (a == PANELS["full_MLP"][1]) | (b == PANELS["full_MLP"][1])
    print(f"Control gain order reversed in {reversed_order.sum()} pairs. "
          f"Top 5 overlap: {overlap[0]}. Top 10 overlap: {overlap[1]}.")
    for label, mask in (("all", a != b), ("no_MLP", ~mlp), ("primary", pairs.source != "Nielsen-full")):
        selected = pairs.loc[mask]
        top, leaders = [], []
        for rule in ("mean", "median"):
            gap = selected[rule + "_gap_pp"]
            top.append(set(gap.index[gap.nlargest(5).iloc[-1] - gap <= TOL_PP]))
            first = selected[gap.max() - gap <= TOL_PP]
            names = [f"{r.source}/{NAMES[r.model_a]}/{NAMES[r.model_b]}" for r in first.itertuples()]
            leaders.append(f"{rule} {'|'.join(names)} ({gap.max():.2f} pp)")
            if summaries is not None:
                row = summaries.loc[(path, label)]
                np.testing.assert_allclose(row[rule + "_max_pp"], gap.max(), rtol=0, atol=TOL_PP)
                if row[rule + "_winner"] != "|".join(names):
                    raise ValueError(f"S19l leader differs for {path}, {label}, {rule}")
        if summaries is not None:
            np.testing.assert_array_equal(
                [len(selected), (reduction[mask] > TOL_PP).sum(), (reduction[mask] < -TOL_PP).sum(),
                 reversed_order[mask].sum(), len(top[0] & top[1])],
                row[["pairs", "smaller", "larger", "reversals", "top5_overlap"]])
        print(f"{path}, {label}: {(reduction[mask] > TOL_PP).sum()} of {mask.sum()} narrowed, "
              f"{reversed_order[mask].sum()} reversals, top 5 overlap {len(top[0] & top[1])}. "
              f"Leaders: {', '.join(leaders)}.")
    return int((reduction > TOL_PP).sum()), int((reduction < -TOL_PP).sum())


def check_joint(events, joint=(26, 7, 455, 1512), cross=(1139, 996)):
    """Check joint events reported in S7.2, including non-identical sets that intersect."""
    def matches(left, right):
        return np.array([bool(a & b) for a, b in zip(events[left], events[right], strict=True)])

    c, d = matches("C_mean", "C_median"), matches("D_mean", "D_median")
    counts = np.bincount(2 * ~c + ~d, minlength=4)
    np.testing.assert_array_equal(counts, joint, err_msg="S19j joint events")
    np.testing.assert_array_equal([matches("C_" + r, "D_" + r).sum() for r in ("mean", "median")],
                                  cross, err_msg="S19j cross-path matches")
    for path, hits in (("C", c), ("D", d)):
        print(f"{path}: disjoint sets of maxima in {(~hits).sum()} of {len(hits)} draws.")
    print(f"S19j matches on both paths, C only, D only or neither: {counts.tolist()}.")


def winner_events(book, draws=None):
    """Recover selection sets and audit the split votes for each pair."""
    if draws is None:
        draws = table(book, "S19j")
    np.testing.assert_array_equal(draws.joint_row, np.arange(1, 2001))
    events, top, ties = {}, {}, []
    for path, key in (("C", "S19g"), ("D", "S19i")):
        pairs = table(book, key)
        labels = [f"{r.source}/{NAMES[r.model_a]}/{NAMES[r.model_b]}" for r in pairs.itertuples()]
        for rule in ("mean", "median"):
            name = path + "_" + rule
            totals = dict.fromkeys(labels, 0.)
            selected = []
            for row in draws[name]:
                members = row.split("|")
                if len(set(members)) != len(members) or not set(members) <= totals.keys():
                    raise ValueError("Invalid tie or pair in S19j")
                for member in members:
                    totals[member] += 1 / len(members)
                selected.append(set(members))
            events[name] = selected
            ties.append(sum(len(x) > 1 for x in selected))
            np.testing.assert_allclose(np.array(list(totals.values())) / len(draws),
                                       pairs[rule + "_max_share"], atol=TOL_PP, rtol=0)
            ranks = pairs[rule + "_rank"].to_numpy()
            top[name] = {labels[i] for i in np.flatnonzero(ranks <= 5)}
            best = max(totals, key=totals.get)
            print(f"{name}: observed {labels[ranks.argmin()]}, most votes {best} "
                  f"({totals[best] / len(draws):.3%}).")
    return events, top, ties


def check_top5(shared, mean, median, expected):
    if not pd.api.types.is_integer_dtype(shared) or not shared.between(0, 45).all():
        raise ValueError("Invalid count of common pairs in S19j")
    for row, (k, a, b) in enumerate(zip(shared, mean, median, strict=True), 1):
        if k < len(a & b):
            raise ValueError(f"S19j row {row}: top-five overlap omits a common maximum")
    np.testing.assert_array_equal(np.bincount(shared, minlength=len(expected)), expected,
                                  err_msg="S19j top-five overlap frequencies")


def joint_digest(scores, draws):
    """Bind S10d and S19j in draw order. Row zero holds only observed AUROCs."""
    if list(draws) != ["joint_row", "C_mean", "C_median", "D_mean", "D_median",
                       "C_top5_overlap", "D_top5_overlap"]:
        raise ValueError("Unexpected S19j columns")
    np.testing.assert_array_equal(scores.joint_row, np.arange(len(scores)))
    np.testing.assert_array_equal(draws.joint_row, scores.joint_row.iloc[1:])
    joined = scores.merge(draws, on="joint_row", how="left", validate="one_to_one")
    digest = sha256()
    for i, row in enumerate(joined.itertuples(index=False, name=None)):
        fields = [str(i), *(f"{v:.10f}" for v in row[1:30])]
        if i:
            fields.extend([*row[30:34], str(int(row[34])), str(int(row[35]))])
        digest.update(("\t".join(fields) + "\n").encode("ascii"))
    return digest.hexdigest()


def check_winners(book):
    draws = table(book, "S19j")
    events, top, ties = winner_events(book, draws)
    np.testing.assert_array_equal(ties, [1, 5, 10, 45], err_msg="S19j tied maxima")
    check_joint(events)
    for path in ("C", "D"):
        shared = draws[path + "_top5_overlap"]
        check_top5(shared, events[path + "_mean"], events[path + "_median"], TOP5_COUNTS[path])
        print(f"{path}: disjoint top five in {sum(shared == 0)} draws, median overlap {shared.median():g}.")
    if joint_digest(table(book, "S10d"), draws) != JOINT_SHA256:
        raise ValueError("S10d/S19j joint digest mismatch")
    print("Matched S10d/S19j paired rows from the study analysis.")
    overlap = [len(top[u] & top[v]) for u, v in (
        ("C_mean", "C_median"), ("D_mean", "D_median"), ("C_mean", "D_mean"), ("C_median", "D_median"))]
    np.testing.assert_array_equal(overlap, [0, 2, 4, 3], err_msg="Top five intersections")
    print(f"Top five overlap within C, within D, across paths for means and medians: {overlap}.")


def check_sites(book):
    """Re-rank the 45 control-only gaps after each single-site omission in S12p."""
    sites = table(book, "S12p").set_index(["subset", "source", "model"], verify_integrity=True)
    subset = table(book, "S19k").set_index(["pair_type", "source", "model"], verify_integrity=True)
    if len(subset) != 36 or not subset.path.eq("C").all():
        raise ValueError("Unexpected site pair panel")
    total = sites.loc["All"]
    for group, n in (("same", 609), ("cross", 2172)):
        rows = subset.loc[group].loc[total.index]
        np.testing.assert_array_equal(rows.n_pairs, n)
        for rule in ("mean", "median"):
            np.testing.assert_allclose(rows[rule + "_pp"], 100 * (rows["control_" + rule + "_auc"] - rows.first_auc),
                                       atol=TOL_PP, rtol=0)
    for score in ("first", "control_mean", "control_median"):
        v = subset[score + "_auc"] * subset.n_pairs
        pooled = v.groupby(level=["source", "model"]).sum().loc[total.index] / 2781
        np.testing.assert_allclose(pooled, total[score + "_AUROC"], rtol=0, atol=TOL_PP)
    for site in ("Cedars-Sinai", "Cincinnati", "Emory", "MGH", "MGH Pediatrics"):
        rows = sites.loc["Omit " + site]
        if len(rows) != 18:
            raise ValueError(f"Unexpected S12p panel after omitting {site}")
        for rule, col in (("mean", "control_only_pp"), ("median", "control_median_pp")):
            np.testing.assert_allclose(rows[col], 100 * (rows[f"control_{rule}_AUROC"] - rows.first_AUROC),
                                       rtol=0, atol=TOL_PP)
            gaps = {f"{s}/{a}/{b}": abs(rows.at[(s, a), col] - rows.at[(s, b), col])
                    for s in ("Nielsen-ESP", "Nielsen-full", "PRISM") for a, b in combinations(NAMES.values(), 2)}
            if rule == "mean":
                expected = "PRISM/RF/MLP" if site == "MGH" else "Nielsen-full/L2/MLP"
            else:
                expected = "Nielsen-ESP/L2/XGB" if site == "Emory" else "PRISM/SVM/RF"
            value = max(gaps.values())
            if [k for k, v in gaps.items() if value - v <= TOL_PP] != [expected]:
                raise ValueError(f"Unexpected S12p leader for {site}, {rule}")
            print(f"Omit {site}, {rule}: {expected} ({value:.2f} pp).")


def check_features(book):
    metrics = ["AUROC", "AP", "Brier"]
    keys = ["direction", "model"]
    comp = table(book, "S6a").set_index(keys, verify_integrity=True)
    scores = table(book, "S4")
    observed = scores[(scores.object == "A") & (scores.model != "shallow_mlp_es_on")]
    panel = observed.pivot(index=keys, columns="metric", values="point")
    if len(panel) != 42 or set(panel.index) != set(comp.index):
        raise ValueError("Unexpected S4 comparison in S6a")
    np.testing.assert_allclose(comp[["S4_" + k for k in metrics]],
                               panel.loc[comp.index, ["roc_auc", "average_precision", "brier"]],
                               atol=1e-10, rtol=0)
    summary = table(book, "S6")
    fits = summary[summary.Analysis == "Feature cap and prevalence"]
    if len(fits) != 5:
        raise ValueError("Expected five S6 settings")
    for r in fits.itertuples():
        cap, threshold = r.Setting.split(", minimum prevalence ")
        tag = f"c{cap.split()[1]}_p{threshold[2:4]}"
        np.testing.assert_allclose([comp[tag + "_" + k].mean() for k in metrics],
                                   [r.Mean_AUROC, r.Mean_AP, r.Mean_Brier], rtol=0, atol=1e-10)
    print("Matched S4 in S6a and five independently fitted settings in S6.")


def read_flag(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise ValueError("Expected a Boolean flag")


def check_bss(book):
    scores = pd.concat([table(book, key).rename(columns={"contrast_or_object": "object"})
                        for key in ("S4", "S12a", "S14a")])
    drop = ["linear_svm", "shallow_mlp_es_on", "prevalence_baseline"]
    scores = scores[(scores.metric == "brier_skill_score") & ~scores.model.isin(drop)]
    flags = table(book, "S16a")
    np.testing.assert_array_equal(flags.ci_excludes_zero.map(read_flag),
                                  (flags.ci_low > 1e-12) | (flags.ci_high < -1e-12))
    audit = table(book, "S21c").set_index("contrast_or_metric")
    for rule, name in (("B", "specimen_B_bss"), ("D", "participant_D_bss")):
        q = scores[scores.object == rule].drop_duplicates(["scope", "model"])
        if len(q) != 65 or q.scope.nunique() != 13 or (q.ci_low > q.ci_high).any():
            raise ValueError("Unexpected BSS panel or limits")
        below, above = int((q.ci_high < 0).sum()), int((q.ci_low > 0).sum())
        row = audit.loc[name]
        np.testing.assert_array_equal([len(q), (q.point < 0).sum(), (q.point > 0).sum(), below + above],
                                      [row.n_combinations, row.n_negative, row.n_positive, row.n_ci_excl_0])
        print(f"{rule} BSS intervals below, spanning and above zero: {below}, {65-below-above}, {above}.")


def check_resampling(book, path="C"):
    """Use paired S10d AUROCs to check both signed and absolute reductions."""
    frame = table(book, "S10d")
    def terms(suffix):
        def change(rule):
            a, b = (frame[f"{p}{suffix}_control_{rule}"] - frame[f"{p}{suffix}_first"] for p in FULL)
            return 100 * (a - b).to_numpy()
        x, y = change("mean"), change("median")
        return np.array([x, y, x - y, abs(x) - abs(y)])

    values = terms("") - terms("_D") if path == "C_minus_D" else terms("_D" if path == "D" else "")
    paired = table(book, "S19h").set_index(["path", "design", "term"], verify_integrity=True).loc[path]
    for term, v in zip(("mean_signed", "median_signed", "signed_reduction", "absolute_reduction"),
                       values, strict=True):
        row = paired.loc[("cohort", term), :]
        np.testing.assert_allclose([v[0], *np.percentile(v[1:], [2.5, 97.5]), len(v) - 1],
                                   row[["point_pp", "lo_pp", "hi_pp", "valid"]].to_numpy(float),
                                   atol=TOL_PP, rtol=0, err_msg="S19h " + term)
        np.testing.assert_allclose(v[0], paired.loc[("stratified", term), "point_pp"],
                                   atol=TOL_PP, rtol=0, err_msg="S19h stratified point")
    if path == "C_minus_D":
        return
    key = {"C": "S19g", "D": "S19i"}[path]
    signed, gap = values[2:]
    pairs = table(book, key).set_index(["source", "model_a", "model_b"])
    r = pairs.loc[("Nielsen-full", *(PANELS[p][1] for p in FULL)), :]
    cols = ["reduction_pp", "draw_q025_pp", "draw_q975_pp", "narrower_draws", "signed_q025_pp", "signed_q975_pp"]
    np.testing.assert_allclose([gap[0], *np.percentile(gap[1:], [2.5, 97.5]),
                                (gap[1:] > TOL_PP).sum(), *np.percentile(signed[1:], [2.5, 97.5])],
                               r[cols].to_numpy(float), atol=TOL_PP, rtol=0, err_msg=key + " Nielsen-full L2 vs MLP")
    return int((abs(signed[1:] - gap[1:]) > TOL_PP).sum())


def contrasts(frame, panel):
    """Calculate from the formulas above, without executing workbook text."""
    formulas = FORMULAS | MEDIANS if panel in FULL else FORMULAS
    values = {}
    for field, formula in formulas.items():
        first, *tail = formula.split()
        v = frame[f"{panel}_{first}"].to_numpy(float)
        for op, key in zip(tail[::2], tail[1::2]):
            v = {"+": np.add, "-": np.subtract}[op](v, frame[f"{panel}_{key}"].to_numpy(float))
        values[field] = v
    return values


def estimates(frame):
    """Build S10e from the observed row and the paired AUROC draws in S10d."""
    columns = [f"{panel}_{key}" for panel in PANELS for key in SCORES]
    columns.extend(f"{panel}_control_median" for panel in FULL)
    columns.extend(D_COLUMNS)
    if list(frame) != ["joint_row", *columns] or len(frame) != 2001:
        raise ValueError("Expected 29 AUROCs for the observation and each of 2,000 draws")
    np.testing.assert_array_equal(frame["joint_row"], np.arange(2001))
    scores = frame[columns].to_numpy(float)
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid AUROC in S10d")
    draws = frame.iloc[1:]
    if not draws.sort_values(columns[:21]).index.equals(draws.index):
        raise ValueError("Unexpected S10d draw order")
    c = [k.replace("_D_", "_") for k in D_COLUMNS[:3]]
    np.testing.assert_allclose(frame[c], frame[D_COLUMNS[:3]], rtol=0, atol=1e-12,
                               err_msg="S10d Nielsen-full L2 must agree across paths in every row")
    panels = {p: contrasts(frame, p) for p in PANELS}
    out = []

    def add(panel, formulas, source):
        paired = panel == DIFFERENCE
        for field, formula in formulas.items():
            # Subtract within each draw before taking percentile limits.
            v = panels["full_L2"][field] - panels["full_MLP"][field] if paired else panels[panel][field]
            lo, hi = np.quantile(v[1:], [0.025, 0.975], method="linear")
            out.append(dict(
                panel=panel, field=field, formula_within_panel=formula,
                operation="full_L2 minus full_MLP" if paired else "single panel",
                units="AUROC x 100" if not paired and field == formula else "pp",
                source_table=source, source_term=PAIR[field] if source == "S12s" else field,
                estimate=100 * v[0], lower=100 * lo, upper=100 * hi,
            ))

    for panel in PANELS:
        add(panel, FORMULAS, "S12m")
    add(DIFFERENCE, {key: FORMULAS[key] for key in PAIR}, "S12s")
    for panel in (*FULL, DIFFERENCE):
        add(panel, MEDIANS, "S12w")
    return pd.DataFrame(out)


def check(book):
    def indexed(name, columns):
        rows = table(book, name).set_index(columns)
        if not rows.index.is_unique:
            raise ValueError(f"Duplicate keys in {name}")
        return rows

    expected = estimates(table(book, "S10d"))
    keys = ["panel", "field"]
    spec = indexed("S10e", keys)
    calculated = expected.set_index(keys)
    pd.testing.assert_frame_equal(spec.sort_index(), calculated.sort_index(), check_dtype=False,
                                  check_exact=False, rtol=0, atol=1e-10, obj="S10e")
    m = indexed("S12m", ["direction", "model", "term"])
    refs = {name: indexed(name, ["source", "model", "path", "term"]) for name in ("S12s", "S12w")}
    for name, rows in refs.items():
        terms = rows.index.get_level_values("term")
        labels = np.where(terms.str.startswith("first_"), "first",
                          np.where(terms.str.startswith("mean_"), "mean", "first_and_mean"))
        if "case_reference" not in rows or not rows.case_reference.eq("first" if name == "S12w" else labels).all():
            raise ValueError(f"{name} case_reference disagrees with the scoring term")
    for r in expected.itertuples():
        if r.source_table == "S12m":
            row = m.loc[(*PANELS[r.panel], r.source_term), :]
        else:
            model = "L2_minus_MLP" if r.panel == DIFFERENCE else PANELS[r.panel][1]
            row = refs[r.source_table].loc[("Nielsen-full", model, "C", r.source_term), :]
        np.testing.assert_allclose([r.estimate, r.lower, r.upper],
                                   row[["point_pp", "lo_pp", "hi_pp"]].to_numpy(float),
                                   rtol=0, atol=1e-10, err_msg=f"{r.panel}/{r.field} vs {r.source_table}")
    return expected[["panel", "field", "estimate", "lower", "upper"]]


def check_calendar(calendar, rows, draws):
    """Match all day-90 vs day-14 totals and reconstruct the paired ESP L2 intervals."""
    keys = ["direction", "model"]
    directions = [PANELS["ESP_L2"][0], PANELS["full_L2"][0], "PRISM_to_HMP2_full"]
    expected = pd.MultiIndex.from_product([directions, list(NAMES)], names=keys)
    calendar = calendar.set_index(keys, verify_integrity=True)
    joint = rows[(rows.comparison == "day90_vs_day14") & (rows.term == "joint")]
    joint = joint.set_index(keys, verify_integrity=True)
    if set(calendar.index) != set(expected) or set(joint.index) != set(expected):
        raise ValueError("Expected the same 18 direction/model combinations in S12k and S12n")
    joint = joint.loc[calendar.index]
    np.testing.assert_array_equal(calendar[["n_participants", "draws"]], np.tile([118, 2000], (18, 1)))
    np.testing.assert_array_equal(joint[["cases", "controls", "valid"]], np.tile([91, 27, 2000], (18, 1)))
    total = ["delta_90d_minus_14d_pp", "ci_90d_14d_lo_pp", "ci_90d_14d_hi_pp"]
    np.testing.assert_allclose(calendar[total], joint[["point_pp", "lo_pp", "hi_pp"]],
                               atol=TOL_PP, rtol=0, equal_nan=False, err_msg="S12k vs S12n joint")
    if (joint.lo_pp > joint.hi_pp).any():
        raise ValueError("Reversed day-90 vs day-14 interval in S12n")
    np.testing.assert_array_equal(calendar.excl_0_90d_14d.map(read_flag),
                                  (joint.lo_pp > TOL_PP) | (joint.hi_pp < -TOL_PP))
    np.testing.assert_allclose(joint.point_pp, 100 * (calendar.C_90d - calendar.C_14d), atol=TOL_PP, rtol=0)
    np.testing.assert_allclose(calendar.window_pp, 100 * (calendar.E_90d - calendar.E_14d), atol=TOL_PP, rtol=0)
    np.testing.assert_allclose(calendar.window_pp + calendar.averaging_change_pp, joint.point_pp,
                               atol=TOL_PP, rtol=0, err_msg="S12k decomposition")

    # window_row is local to S12ab. Its order is independent of S10d and S19j.
    columns = ["C_14d", "E_14d", "C_90d", "E_90d"]
    if list(draws) != ["window_row", *columns] or len(draws) != 2001:
        raise ValueError("Expected four S12ab AUROCs for the observation and 2,000 draws")
    np.testing.assert_array_equal(draws.window_row, np.arange(2001))
    scores = draws[columns].to_numpy(float)
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid AUROC in S12ab")
    if not draws.iloc[1:].sort_values(columns).index.equals(draws.index[1:]):
        raise ValueError("Unexpected S12ab draw order")
    key = PANELS["ESP_L2"]
    row = calendar.loc[key]
    np.testing.assert_allclose(scores[0], row[columns].to_numpy(float), atol=TOL_PP / 100, rtol=0)
    c14, e14, c90, e90 = scores.T
    delta, window = 100 * (c90 - c14), 100 * (e90 - e14)
    for name, values, fields in (
        ("joint", delta, total),
        ("window", window, ["window_pp", "window_lo_pp", "window_hi_pp"]),
        ("averaging", delta - window, ["averaging_change_pp", "averaging_change_lo_pp", "averaging_change_hi_pp"]),
    ):
        np.testing.assert_allclose([values[0], *np.percentile(values[1:], [2.5, 97.5])],
                                   row[fields].to_numpy(float), atol=TOL_PP, rtol=0, err_msg="S12ab " + name)
    v = delta[1:]
    np.testing.assert_array_equal([(v < -TOL_PP).sum(), (abs(v) <= TOL_PP).sum(), (v > TOL_PP).sum()],
                                  joint.loc[key, ["negative", "zero", "positive"]], err_msg="S12ab vs S12n signs")
    print("Matched 18 S12k/S12n joint contrasts and three paired ESP L2 intervals from S12ab.")


def check_windows(book):
    counts = table(book, "S12aa").set_index("group", verify_integrity=True)
    parts = counts.loc[["IBD", "Control"]]
    np.testing.assert_array_equal(counts.loc["All"], parts.sum())
    np.testing.assert_array_equal(parts.people, parts.people_none + parts.people_any)
    np.testing.assert_array_equal(parts.people_any, parts.people_one + parts.people_two_plus)
    np.testing.assert_array_equal(parts.specimens_90d - parts.specimens_14d, parts.added_specimens)
    roster = table(book, "S12i").query("cohort_mode == 'constant_118_participants'")
    for day in (14, 90):
        block = roster.loc[roster.calendar_window_days == day, ["n_pos", "n_neg", "n_specimens"]]
        expected = [*parts.people, counts.loc["All", f"specimens_{day}d"]]
        np.testing.assert_array_equal(block, np.tile(expected, (3, 1)))
    rows = table(book, "S12n")
    check_calendar(table(book, "S12k"), rows, table(book, "S12ab"))
    ref = np.where(rows.comparison == "day90_vs_day14", "day14_mean", "first")
    control = rows.term.isin(["control", "control_window", "control_averaging"])
    np.testing.assert_array_equal(rows.case_reference, np.where(control, ref, "varies"))
    np.testing.assert_array_equal(rows.control_reference, np.where(rows.term == "case", ref, "varies"))
    scores = table(book, "S10d")
    terms = table(book, "S12m").set_index(["direction", "model", "term"], verify_integrity=True)
    for panel, key in PANELS.items():
        values = contrasts(scores, panel)
        paired = 100 * (values["control_window"] - values["control_averaging"])
        row = terms.loc[(*key, "control_window_minus_averaging"), ["point_pp", "lo_pp", "hi_pp"]]
        np.testing.assert_allclose(row.to_numpy(float), np.r_[paired[0], np.quantile(paired[1:], [.025, .975])],
                                   atol=TOL_PP, rtol=0)
    print("Matched repeat sampling, group references and paired control steps.")


def compare_outputs(book, folder):
    cells = 0
    site = folder / "Supplementary_Table_S12p_site_omissions.csv"
    if site.exists() != (folder / "Supplementary_Table_S19k_site_pairs.csv").exists():
        raise ValueError("Site analyses require both S12p and S19k")
    names = STUDY + (["S19k"] if site.exists() else [])
    for name in names:
        matches = list(folder.glob(f"Supplementary_Table_{name}_*.csv"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} CSV in {folder}. Run analysis.py with the S10a inputs.")
        path = matches[0]
        actual = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""])
        expected = table(book, name)
        if name == "S12y":
            expected["visits"] = expected["visits"].astype(str)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                      atol=1e-10, rtol=0, obj=name)
        cells += actual.size
    print(f"Matched {cells:,} data cells in {len(names)} tables.")
    path = folder / "Supplementary_Table_S12p_site_omissions.csv"
    if path.is_file():
        keys = ["source", "model", "subset"]
        sites = pd.read_csv(path, float_precision="round_trip").set_index(keys, verify_integrity=True)
        ref = table(book, "S12p").set_index(keys, verify_integrity=True)
        single = ref.index.get_level_values("subset")
        columns = ["cases", "controls", "retained_specimens", "first_AUROC", "control_mean_AUROC",
                   "control_only_pp", "control_median_AUROC", "control_median_pp"]
        expected = ref.loc[single.str.startswith("Omit ") & (single != "Omit both MGH sites"), columns]
        pd.testing.assert_frame_equal(sites.sort_index(), expected.sort_index(), check_dtype=False,
                                      check_exact=False, atol=TOL_PP, rtol=0, obj="S12p")
        print(f"Matched {len(sites)} single-site omission rows in S12p.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--results", type=Path, help="Directory written by analysis.py")
    args = parser.parse_args()
    wb = load_workbook(args.workbook, read_only=True, data_only=True)
    try:
        results = check(wb)
        check_windows(wb)
        print(results.to_string(index=False, float_format="{:.4f}".format))
        print(f"Matched {len(results)} estimates and {2 * len(results)} interval limits.")
        summaries = table(wb, "S19l").set_index(["path", "scope"], verify_integrity=True)
        if len(summaries) != 6:
            raise ValueError("Unexpected number of candidate panels")
        for path in ("C", "D"):
            narrowed, widened = check_pairs(wb, path, summaries)
            print(f"{path}: of 45 gaps, {narrowed} narrowed and {widened} widened with medians.")
            n = check_resampling(wb, path)
            print(f"{path}, Nielsen-full L2 vs MLP: signed and absolute reductions differed in {n} draws.")
        check_resampling(wb, "C_minus_D")
        check_winners(wb)
        check_sites(wb)
        check_bss(wb)
        check_features(wb)
        print("Deriving winners from specimen scores and regenerating stratified limits require S10a inputs.")
        if args.results:
            compare_outputs(wb, args.results)
    finally:
        wb.close()
