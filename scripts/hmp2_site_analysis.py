"""Site, disease subtype and paired HMP2 diagnostics for EstiScore.

Use --registry for the 638000-row saved predictions, --metadata for the
HMP2 metadata CSV (2018-08-20) and --demo for examples/cross_window_demo.
Only aggregate output is written. Requires NumPy and pandas.
"""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd


SOURCES = {"PRISM": "PRISM_to_HMP2_full",
           "Nielsen-ESP": "NielsenESP_to_HMP2_full",
           "Nielsen-full": "NielsenHB_2014_to_HMP2_full"}
MODELS = {"L2": "logistic_l2", "EN": "elastic_net", "SVM": "linear_svm",
          "RF": "random_forest", "XGB": "xgboost", "MLP": "shallow_mlp_es_off"}
SITE_NAMES = ["Cedars-Sinai", "Cincinnati", "Emory", "MGH", "MGH Pediatrics"]


def check(test, message):
    if not test:
        raise ValueError(message)


def read_inputs(args):
    order = pd.read_csv(args.demo / "order_hmp2_full.csv", dtype={"participant_id": str, "sample_id": str})
    check(len(order) == 1584 and order.sample_id.is_unique and order.target.eq("HMP2_full").all(), "Unexpected roster")
    cols = ["External ID", "Participant ID", "site_name", "diagnosis", "data_type",
            "visit_num", "week_num", "fecalcal", "fecalcal_ng_ml"]
    md = pd.read_csv(args.metadata, usecols=cols, dtype={"External ID": str, "Participant ID": str})
    md = md.loc[md.data_type.eq("metagenomics")]
    combined = order.merge(md, left_on="sample_id", right_on="External ID",
                           suffixes=("", "_meta"), validate="one_to_one")
    check(len(combined) == len(order) and combined.participant_id.eq(combined["Participant ID"]).all(),
          "Unmatched specimens or participants")
    for var in ["visit_num", "week_num"]:
        check(combined[var].eq(combined[var + "_meta"]).all(), "Timing mismatch: " + var)
    combined = combined.sort_values(["participant_id", "retained_order"]).reset_index(drop=True)
    gr = combined.groupby("participant_id")
    check(gr.cumcount().add(1).eq(combined.retained_order).all(), "Order must be consecutive within person")
    check((gr[["diagnosis", "site_name"]].nunique() == 1).all().all(), "Site or diagnosis changed within person")
    people = combined[combined.retained_order == 1].set_index("participant_id")
    check(people.diagnosis.value_counts().to_dict() == {"CD": 65, "UC": 38, "nonIBD": 27}, "Roster mismatch")
    check(set(people.site_name) == set(SITE_NAMES), "Unexpected site")
    w = pd.read_csv(args.demo / "weights_hmp2_full_2000.csv.gz", dtype={"bootstrap_cluster": str})
    w = w.pivot(index="replicate", columns="bootstrap_cluster", values="weight")
    check(w.shape == (2000, 130) and set(w.columns) == set(people.index), "Invalid participant weights")
    w = w.loc[:, people.index].to_numpy()
    check(np.all(w == np.floor(w)) and w.min() >= 0 and (w.sum(axis=1) == 130).all(), "Invalid bootstrap counts")
    return combined, people, w.astype(float)


def rank_kernel(x, y):
    a = x[:, None] - y[None, :]
    return (a > 0).astype(float) + 0.5 * (a == 0)


def auc_sorted(x, y):
    y = np.sort(y)
    return (np.searchsorted(y, x, "left") + np.searchsorted(y, x, "right")).mean() / (2 * len(y))


def mean_exact(a):
    return float(sum(Fraction.from_float(float(x)) for x in a) / len(a))


def pair_matrices(x, n, cases):
    """Concordance kernels for first case scores vs first, per-visit or mean control scores."""
    boundaries = np.r_[0, np.cumsum(n)]
    start = boundaries[:-1]
    bins = np.repeat(~cases, n)
    nc = n[~cases]
    starts = np.r_[0, np.cumsum(nc)[:-1]]
    arrays = []
    for row in x:
        first_case = row[start[cases]]
        ctrl = row[bins]
        first = ctrl[starts]
        mean = np.array([mean_exact(ctrl[i:i + k]) for i, k in zip(starts, nc)])
        f, c = rank_kernel(first_case, first), rank_kernel(first_case, mean)
        e = np.add.reduceat(rank_kernel(first_case, ctrl), starts, axis=1) / nc
        check(np.allclose([f.mean(), c.mean()], [auc_sorted(first_case, first), auc_sorted(first_case, mean)],
                          rtol=0, atol=1e-14), "Rank check failed")
        arrays.append([f, e, c])
    return np.mean(np.array(arrays), axis=0)


def subsets(people):
    sites = people.site_name.to_numpy()
    yield "All", np.ones(len(people), bool)
    for site in SITE_NAMES:
        yield "Omit " + site, sites != site
    yield "Omit both MGH sites", ~np.isin(sites, ["MGH", "MGH Pediatrics"])
    for d in ["CD", "UC"]:
        yield d + " vs nonIBD", people.diagnosis.isin([d, "nonIBD"]).to_numpy()


def window_rows(source, model, people, n, w, mats):
    case = people.diagnosis.ne("nonIBD").to_numpy()
    for title, keep in subsets(people):
        weights = w * keep
        wa = weights[:, case]
        wb = weights[:, ~case]
        ia = wa.sum(axis=1)
        ib = wb.sum(axis=1)
        valid = (ia * ib > 0)
        den = (ia * ib)[valid]
        draws = np.array([((wa[valid] @ h) * wb[valid]).sum(axis=1) / den for h in mats])
        observed = mats[:, keep[case]][:, :, keep[~case]].mean(axis=(1, 2))
        rec = {"source": source, "model": model, "subset": title, "cases": int((case & keep).sum()),
               "controls": int((~case & keep).sum()), "retained_specimens": int(n[keep].sum()),
               "valid_draws": int(valid.sum()), "first_AUROC": observed[0],
               "control_equal_weight_AUROC": observed[1], "control_mean_AUROC": observed[2]}
        for key, i, j in [("control_only", 2, 0), ("control_window", 1, 0), ("control_averaging", 2, 1)]:
            low, high = np.quantile(100 * (draws[i] - draws[j]), [0.025, 0.975])
            rec[key + "_pp"] = 100 * (observed[i] - observed[j])
            rec[key + "_lo"] = low
            rec[key + "_hi"] = high
        yield rec


def paired_scores(source, df, probs):
    """Baseline vs subsequent measurements, one paired contrast per person."""
    frame = df.assign(p=probs)
    for group, subset in [("nonIBD", frame.diagnosis.eq("nonIBD")), ("IBD", frame.diagnosis.ne("nonIBD"))]:
        part = frame.loc[subset]
        first = part[part.retained_order == 1].set_index("participant_id")
        later = part[part.retained_order > 1]
        p2 = later.groupby("participant_id").p.mean()
        p1 = first.p.reindex(p2.index)
        attr = "fecalcal"
        fc1 = first[attr].dropna()
        follow = later.dropna(subset=[attr])
        fc2 = follow.groupby("participant_id")[attr].median()
        paired = fc1.index.intersection(fc2.index)
        a, b = fc1.loc[paired], fc2.loc[paired]
        fc_rows = follow[follow.participant_id.isin(paired)]
        prob_follow_fc = fc_rows.groupby("participant_id").p.mean().loc[paired]
        prob_first_fc = first.p.reindex(paired)
        rho = (prob_follow_fc - prob_first_fc).rank().corr((b - a).rank())
        yield {
            "source": source, "group": group, "participants": len(first),
            "repeat_people": len(p1), "later_specimens": len(later),
            "score_paired_mean_first": p1.mean(), "score_paired_mean_later": p2.mean(),
            "score_paired_mean_change": (p2 - p1).mean(),
            "score_paired_median_change": (p2 - p1).median(), "score_paired_decreases": int((p2 < p1).sum()),
            "fc_first_available": len(fc1), "fc_later_specimens": len(follow), "fc_later_people": len(fc2),
            "fc_other_field_only": int((part.fecalcal.isna() & part.fecalcal_ng_ml.notna()).sum()),
            "fc_paired_people": len(paired), "fc_paired_later_specimens": len(fc_rows),
            "fc_paired_median_first": a.median(), "fc_paired_median_later": b.median(),
            "fc_paired_median_change": (b - a).median(), "fc_paired_decreases": int((b < a).sum()),
            "fc_matched_score_mean_first": prob_first_fc.mean(), "fc_matched_score_mean_later": prob_follow_fc.mean(),
            "fc_matched_score_fc_change_spearman": rho,
        }



def paired_model_rows(source, people, n, draws, l2, mlp, absolute_rows):
    """Compare L2 and MLP within each bootstrap sample, on the same roster."""
    # A matrix entry is the run-averaged concordance of a case-control pair.
    # Subtract paired kernels first, then use identical weights for both models.
    differences = window_rows(source, "L2 minus MLP", people, n, draws, l2 - mlp)
    for gap in differences:
        rec = {key: gap[key] for key in ["source", "model", "subset", "cases", "controls",
                                         "retained_specimens", "valid_draws"]}
        rows = {row["model"]: row for row in absolute_rows
                if row["source"] == source and row["subset"] == gap["subset"]}
        for name in ["control_only", "control_window", "control_averaging"]:
            value = name + "_pp"
            for model in ["L2", "MLP"]:
                rec[model + "_" + value] = rows[model][value]
            check(abs(gap[value] - (rows["L2"][value] - rows["MLP"][value])) < 1e-11,
                  "Paired model comparison failed")
            for suffix in ["_pp", "_lo", "_hi"]:
                rec["paired_diff_" + name + suffix] = gap[name + suffix]
        yield rec


def run(args):
    df, people, draws = read_inputs(args)
    n = df.groupby("participant_id").size().reindex(people.index).to_numpy()
    mask = people.diagnosis.ne("nonIBD").to_numpy()
    reg = pd.read_csv(args.registry, dtype={"sample_id": str, "bootstrap_cluster": str}, float_precision="round_trip")
    reg = reg[reg.direction.isin(SOURCES.values()) & reg.model.isin(MODELS.values())]
    out, paired, contrasts = [], [], []
    for source, direction in SOURCES.items():
        focus = {}
        for model, classifier in MODELS.items():
            g = reg[(reg.direction == direction) & (reg.model == classifier)]
            linked = g.merge(df[["sample_id", "participant_id", "diagnosis"]], on="sample_id", validate="many_to_one")
            check(len(g) == len(linked) == 10 * len(df), "Incomplete prediction grid")
            check(linked.bootstrap_cluster.eq(linked.participant_id).all()
                  and linked.outcome_ibd.eq(linked.diagnosis.ne("nonIBD").astype(int)).all(), "Labels or identifiers disagree")
            x = g.pivot(index="split", columns="sample_id", values="probability").loc[:, df.sample_id].to_numpy()
            check(x.shape == (10, len(df)) and ((0 <= x) & (x <= 1)).all(), "Invalid probabilities")
            if model == "L2":
                check((x == x[0]).all(), "L2 predictions differ by run")
                paired.extend(paired_scores(source, df, x[0]))
            mats = pair_matrices(x, n, mask)
            out.extend(window_rows(source, model, people, n, draws, mats))
            if model in ["L2", "MLP"]:
                focus[model] = mats
        contrasts.extend(paired_model_rows(source, people, n, draws, focus["L2"], focus["MLP"], out))
    results = pd.DataFrame(out)
    check(len(results) == 162 and len(paired) == 6, "Unexpected output size")
    check(np.allclose(results.control_only_pp, results.control_window_pp + results.control_averaging_pp,
                      atol=1e-11, rtol=0), "Window identity failed")
    check(len(contrasts) == 27, "Missing model comparison")
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(contrasts).to_csv(args.output / "hmp2_model_contrasts.csv", index=False, float_format="%.12g")
    results.to_csv(args.output / "hmp2_site_subtype.csv", index=False, float_format="%.12g")
    pd.DataFrame(paired).to_csv(args.output / "hmp2_paired_scores.csv", index=False, float_format="%.12g")
    print("Validated 3 sources, 6 models, 9 populations and 2000 shared participant draws.")
    print(results.query("model == 'L2'")[["source", "subset", "cases", "controls", "valid_draws",
                                              "control_only_pp", "control_only_lo", "control_only_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["registry", "metadata", "demo", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

