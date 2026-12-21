"""Decompose paired AUROC changes by case and control visit summaries."""
import argparse
import hashlib
import json
import sys
from decimal import Decimal
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

import estiscore as es
from aggregation import compare, difference, evaluate, median_score, window_terms
from analysis import as_metrics, kernels
from generate_cluster_weights import generate_shared_weights


def demo():
    """Give one synthetic control a third visit, leaving the benchmark files intact."""
    base = ROOT / "examples"
    decl = json.loads((base / "declaration.json").read_text(encoding="utf8"), parse_float=Decimal)
    data, order = [es.read_table(base / name) for name in ("predictions.csv", "order.csv")]
    third = data.loc[data.sample_id == "u4_s2"].copy()
    third["sample_id"] = "u4_s3"
    third["probability"] = third.model.map({"Model_1": 0.0625, "Model_2": 0.9375})
    data = pd.concat([data, third], ignore_index=True)
    order.loc[len(order)] = [decl["target"], "u4_s3", 3, 50]
    w, meta = generate_shared_weights(data, decl["direction"], draws=decl["expected_draws"], seed=20261212)
    return decl, data, order, w, meta


def group_run(scores, sizes, y):
    k, cases, controls, *_ = kernels(scores, sizes, y)
    m = as_metrics(k)
    median = compare(cases, np.array([median_score(v) for v in controls]))
    terms = window_terms(m["first"], m["control_specimens"], m["control_mean"], median)
    terms.update({key: m[key] for key in (
        "case_specimens", "case_mean", "both_specimens", "both_mean",
        "case_window", "case_averaging", "joint", "interaction",
    )})
    terms.update(case_only=m["case"], joint_window=m["window"], joint_averaging=m["averaging"])
    return terms


def group_contrasts(decl, data, order, weights, manifest=None, *, input_mode="python"):
    es.validate_declaration(decl)
    if not {"C", "D"} <= {rule["object"] for rule in decl["rules"]}:
        raise ValueError("Group contrasts require both C and D rules")
    if "roc_auc" not in decl["metrics"] or decl["interval"] != "percentile_95":
        raise ValueError("Group contrasts require roc_auc and percentile_95")
    if order is None or "retained_order" not in order:
        raise ValueError("Supply retained_order to identify the first specimen")
    panels, samples, people = es._collect_panels(decl, data, order)
    y = people.outcome_ibd.to_numpy()
    w, valid, rejected = es.validate_weights_and_extract(weights, decl, people.bootstrap_cluster.tolist(), y, manifest)
    payload = json.dumps(decl, sort_keys=True, separators=(",", ":"), default=str)
    task = dict(
        cases=int(y.sum()), controls=int((1 - y).sum()), valid=valid,
        n_rejected_generation_draws=es._generation_rejections(weights, manifest, None),
        n_rejected_one_class_draws=rejected,
        eligibility=decl["eligibility"], assessment_time=decl["assessment_time"],
        calendar_window_days=decl.get("calendar_window_days"),
        n_specimens=len(samples), n_runs=len(decl["expected_runs"]),
        input_mode=input_mode, declaration_sha256=hashlib.sha256(payload.encode("utf8")).hexdigest(),
    )
    ranks = order.loc[order.target.astype(str).eq(decl["target"])].copy()
    ranks["sample_id"] = ranks.sample_id.astype(str)
    ranks["retained_order"] = es._integer_column(ranks.retained_order, "retained_order", 5)
    ids = samples.join(ranks.set_index("sample_id").retained_order, on="sample_id")
    ids = ids.sort_values(["bootstrap_cluster", "retained_order"])
    sizes = ids.groupby("bootstrap_cluster").size().reindex(people.bootstrap_cluster).to_numpy()

    def one_path(runs):
        terms = [group_run(v, sizes, y) for v in runs]
        values = evaluate(terms, w[:, y == 1], w[:, y == 0])
        return {k: v[:len(w)] for k, v in values.items()}

    paths = {"C": {}, "D": {}}
    for name, panel in panels.items():
        x = panel.pivot(index="split", columns="sample_id", values="probability")[ids.sample_id].to_numpy()
        paths["C"][name] = one_path(x)
        paths["D"][name] = one_path([es.exact_mean_matrix_rows(x)])

    rows = []
    pairs = [(m, None) for m in panels] + list(combinations(panels, 2))
    for model, other in pairs:
        effects = {}
        for path, estimates in paths.items():
            d = estimates[model]
            if other is not None:
                d = difference(d, estimates[other])
                d["absolute_reduction"] = abs(d["mean_total"]) - abs(d["median_total"])
            effects[path] = d
        effects["C_minus_D"] = difference(effects["C"], effects["D"])
        for path, d in effects.items():
            for total, parts in (
                ("mean_total", ("window", "mean_step")),
                ("median_total", ("window", "median_step")),
                ("case_only", ("case_window", "case_averaging")),
                ("joint", ("joint_window", "joint_averaging")),
                ("joint", ("mean_total", "case_only", "interaction")),
            ):
                np.testing.assert_allclose(d[total], sum(d[t] for t in parts), atol=1e-12, rtol=0)
            np.testing.assert_allclose(d["mean_minus_median"], d["mean_total"] - d["median_total"], atol=1e-12, rtol=0)
            for term, v in d.items():
                lo, hi = np.quantile(v[1:], [0.025, 0.975])
                rows.append(dict(direction=decl["direction"], path=path, model=model, minus_model=other,
                                 term=term, point_pp=100 * v[0], lo_pp=100 * lo, hi_pp=100 * hi,
                                 **task))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    for key in ("declaration", "predictions", "order", "weights", "weights-manifest"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = [args.declaration, args.predictions, args.order, args.weights]
    if args.demo:
        if any(files) or args.weights_manifest:
            parser.error("Use --demo without external inputs")
        results = group_contrasts(*demo(), input_mode="demo")
    else:
        if not all(files):
            parser.error("Supply --declaration, --predictions, --order and --weights or use --demo")
        decl = json.loads(args.declaration.read_text(encoding="utf8"), parse_float=Decimal)
        meta = None
        if args.weights_manifest:
            meta = json.loads(args.weights_manifest.read_text(encoding="utf8"))
            es._verify_weights_manifest(args.weights, meta)
        results = group_contrasts(decl, *(es.read_table(f) for f in files[1:]), meta, input_mode="files")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
