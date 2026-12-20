"""Rescore the study predictions for site omissions, Table 4 and the source comparison."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["logistic_l2", "elastic_net", "linear_svm", "random_forest", "xgboost", "shallow_mlp_es_off"]
METRICS = ["roc_auc", "average_precision", "ap_std_05", "brier", "brier_skill_score"]
OBJECTS = ["A", "E", "C", "B", "E_B", "D"]
PAIRS = [("E", "A"), ("C", "E"), ("C", "A"), ("E_B", "B"), ("D", "E_B"), ("D", "B"), ("B", "A")]
RUNS = list(range(1, 11))
NBOOT = 2000
SITE_SEED = 20261212
ID_TYPES = {"sample_id": str, "bootstrap_cluster": str}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def roster(df, models):
    panel = df[df.model.isin(models)]
    labels = ["sample_id", "bootstrap_cluster", "outcome_ibd"]
    samples = panel[labels].drop_duplicates().sort_values(labels[1::-1]).reset_index(drop=True)
    people = samples[labels[1:]].drop_duplicates().reset_index(drop=True)
    check(not panel.empty and not panel[labels].isna().any().any(), "Incomplete roster")
    check(samples.sample_id.is_unique and people.bootstrap_cluster.is_unique, "Inconsistent cluster or label")
    check(set(people.outcome_ibd) == {0, 1}, "Invalid participant labels")
    check(panel.probability.between(0, 1).all(), "Invalid score")
    check(set(panel.split) == set(RUNS), "Unexpected fitted runs")
    check(not panel.duplicated(["model", "split", "sample_id"]).any(), "Duplicate prediction")
    check(len(panel) == len(samples) * len(RUNS) * len(models), "Incomplete model by run panel")
    return samples, people


def archived_counts(weights, scope, people):
    w = weights.loc[weights.direction.eq(scope)]
    check(not w.weight.isna().any(), "Missing explicit count")
    p = w.pivot(index="replicate", columns="bootstrap_cluster", values="weight")
    check(set(p.columns) == set(people.bootstrap_cluster), "Participant mismatch")
    check(set(p.index) == set(range(NBOOT)), "Replicate mismatch")
    counts = p.loc[range(NBOOT), people.bootstrap_cluster].fillna(0).to_numpy(dtype=float)
    check((counts >= 0).all() and (counts == counts.astype(int)).all(), "Invalid participant count")
    check((counts.sum(axis=1) == len(people)).all(), "Invalid draw size")
    cases = counts @ people.outcome_ibd.to_numpy()
    check(((cases > 0) & (cases < len(people))).all(), "Single-class draw")
    return counts


def site_counts(people):
    """Restart the study generator on the sorted participants of each subset."""
    rng = np.random.default_rng(SITE_SEED)
    n = len(people)
    labels = people.outcome_ibd.to_numpy()
    p = np.full(n, 1.0 / n)
    accepted, rejected = [], 0
    while len(accepted) < NBOOT:
        counts = rng.multinomial(n, p)
        if 0 < counts @ labels < n:
            accepted.append(counts)
        else:
            rejected += 1
    return np.asarray(accepted, dtype=float), rejected


def scores(engine, df, model, counts, samples, people, objects, metrics, bca=False):
    decl = {"expected_runs": RUNS, "metrics": metrics, "rules": [{"object": obj} for obj in objects],
            "interval": "bca_95" if bca else "percentile_95"}
    all_counts = np.vstack((np.ones(len(people)), counts))
    return engine._score_single_model_arrays(decl, df.loc[df.model.eq(model)], all_counts, samples, people)


def site_table(engine, registry, metadata):
    cols = ["data_type", "Participant ID", "site_name"]
    md = pd.read_csv(metadata, usecols=cols, dtype=str)
    md = md[md.data_type.eq("metagenomics")][cols[1:]].drop_duplicates()
    check(md["Participant ID"].is_unique, "A participant maps to multiple sites")
    site_map = md.set_index("Participant ID").site_name
    rows = []
    for direction, target in [("PRISM_to_HMP2", "HMP2-matched"), ("PRISM_to_HMP2_full", "HMP2-full")]:
        panel = registry.loc[registry.direction.eq(direction)]
        sites = panel.bootstrap_cluster.map(site_map)
        check(set(sites) == {"MGH", "MGH Pediatrics", "Emory", "Cedars-Sinai", "Cincinnati"},
              "Missing or unexpected site")
        for omitted in [("MGH",), ("MGH", "MGH Pediatrics")]:
            subset = panel.loc[~sites.isin(omitted)]
            samples, people = roster(subset, MODELS)
            counts, rejected = site_counts(people)
            estimates = {}
            for model in MODELS:
                by_object, _ = scores(engine, subset, model, counts, samples, people,
                                      ["A", "E", "C", "D"], ["roc_auc"])
                estimates[model] = {obj: v["roc_auc"] for obj, v in by_object.items()}
            leaders = {}
            for obj in ("A", "C", "D"):
                vals = np.stack([estimates[m][obj] for m in MODELS])
                leaders[obj] = engine._canonical_leader_sets(vals, MODELS)
            common = dict(source="PRISM", target=target, omitted_sites=" + ".join(omitted),
                          sites_retained=5-len(omitted), n_specimens=len(samples),
                          n_participants=len(people), n_cases=int(people.outcome_ibd.sum()),
                          n_controls=int(people.outcome_ibd.eq(0).sum()), accepted_draws=NBOOT,
                          one_class_draws_rejected=rejected)
            for obj in leaders:
                common["leader_" + obj] = " + ".join(sorted(leaders[obj][0]))
            for obj in ("C", "D"):
                turns = sum(x != y for x, y in zip(leaders[obj][1:], leaders["A"][1:]))
                common["turnover_" + obj + "_vs_A_draws"] = turns
                common["turnover_" + obj + "_vs_A_pct"] = 100 * turns / NBOOT
            for model, vals in estimates.items():
                row = dict(**common, model=model)
                for obj in ("A", "E", "C", "D"):
                    row[obj + "_AUROC"] = vals[obj][0]
                row["C_lo"], row["C_hi"] = engine.summarize_interval(vals["C"], "percentile_95")[2:4]
                for left, right in PAIRS[:3]:
                    label = left + "_minus_" + right
                    point, _, lo, hi, _ = engine.summarize_interval(vals[left] - vals[right], "percentile_95")
                    row[label + "_pp"] = 100 * point
                    row[label + "_lo_pp"] = 100 * lo
                    row[label + "_hi_pp"] = 100 * hi
                rows.append(row)
    return pd.DataFrame(rows)


def table4_intervals(engine, registry, weights):
    direction = "PRISM_to_HMP2"
    panel = registry.loc[registry.direction.eq(direction)]
    samples, people = roster(panel, [MODELS[-1], MODELS[0]])
    check((len(samples), len(people), people.outcome_ibd.sum()) == (385, 105, 79), "Table 4 roster")
    counts = archived_counts(weights, direction, people)
    rows = []
    for model, pairs in [(MODELS[-1], PAIRS), (MODELS[0], PAIRS[:3])]:
        arrays, jack = scores(engine, panel, model, counts, samples, people, OBJECTS, METRICS, bca=True)
        for left, right in pairs:
            for metric in METRICS:
                theta = arrays[left][metric] - arrays[right][metric]
                loo = jack[left][metric] - jack[right][metric]
                pt, _, lo, hi, excl = engine.summarize_interval(theta, "percentile_95")
                _, _, blo, bhi, bexcl = engine.summarize_interval(theta, "bca_95", loo)
                contrast = (left + " - " + right).replace("E_B", "EB")
                rows.append(dict(direction=direction, model=model, contrast=contrast, metric=metric,
                                 n_participants=len(people), accepted_draws=len(counts), point=pt,
                                 percentile_lo=lo, percentile_hi=hi, percentile_excludes_zero=excl,
                                 mid_p_BCa_lo=blo, mid_p_BCa_hi=bhi, mid_p_BCa_excludes_zero=bexcl,
                                 same_zero_decision=excl == bexcl))
    return pd.DataFrame(rows)


def source_table(engine, registry, weights, comparison_file):
    """Archive label invW identifies a prediction set. Its fitting code was unavailable."""
    comparison = pd.read_csv(comparison_file, dtype=ID_TYPES)
    models = sorted(MODELS[:-1])
    metrics = ["roc_auc", "average_precision", "ap_minus_prevalence", "ap_skill_normalized", "brier"]
    objects = ["A", "E", "C", "B", "D"]
    rows = []
    for target, scope in [("PRISM", "full"), ("NielsenHB_2014", "full"), ("NielsenHB_2014", "ESP")]:
        direction = "HMP2_full_invW_to_" + target
        full = "HMP2_full_to_" + target
        panels = [comparison[comparison.direction.eq(direction)], registry[registry.direction.eq(full)],
                  registry[registry.direction.eq("HMP2_to_" + target)]]
        if scope == "ESP":
            panels = [panel.loc[panel.origin.eq("ESP")] for panel in panels]
        samples, people = roster(panels[1], models)
        for panel in (panels[0], panels[2]):
            other, _ = roster(panel, models)
            check(other.equals(samples), "Source comparisons require identical target samples")
        counts = archived_counts(weights, full + ("__ESP" if scope == "ESP" else ""), people)
        for model in models:
            data = [scores(engine, df, model, counts, samples, people, objects, metrics)[0] for df in panels]
            for metric in metrics:
                for obj in objects:
                    x, y, z = (d[obj][metric] for d in data)
                    row = dict(direction=direction, scope=scope, model=model, metric=metric, object=obj,
                               n_draws=len(counts))
                    for key, values in [("invW", x), ("unweighted_full", y), ("matched", z),
                                        ("invW_minus_unweighted", x-y), ("invW_minus_matched", x-z)]:
                        pt, _, lo, hi, exc = engine.summarize_interval(values, "percentile_95")
                        row.update({key+"_pt": pt, key+"_lo": lo, key+"_hi": hi})
                        if "_minus_" in key:
                            row[key+"_excl0"] = exc
                    rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tables", nargs="+", choices=["S10c", "S16d", "S18b"], required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--comparison", type=Path, help="Archived source sensitivity predictions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if "S10c" in args.tables and not args.metadata:
        parser.error("--metadata is required for S10c")
    if "S18b" in args.tables and not args.comparison:
        parser.error("--comparison is required for S18b")
    if {"S16d", "S18b"}.intersection(args.tables) and not args.weights:
        parser.error("--weights is required for S16d and S18b")
    sys.path.insert(0, str(args.repo))
    import estiscore as engine
    args.output.mkdir(parents=True, exist_ok=True)
    weights = pd.read_csv(args.weights, dtype={"bootstrap_cluster": str}) if args.weights else None
    registry = pd.read_csv(args.registry, dtype=ID_TYPES, float_precision="round_trip")
    for table in args.tables:
        if table == "S10c":
            result = site_table(engine, registry, args.metadata)
            name = "S10c_PRISM_HMP2_site_omissions"
        elif table == "S16d":
            result = table4_intervals(engine, registry, weights)
            name = "S16d_table4_interval_comparison"
        else:
            result = source_table(engine, registry, weights, args.comparison)
            name = "S18b_HMP2_full_inv_cluster_source_2000"
        check(not result.isna().any().any(), "Incomplete results")
        result.to_csv(args.output / ("Supplementary_Table_" + name + ".csv"), index=False)
        print(table, len(result), "rows", flush=True)


if __name__ == "__main__":
    main()
