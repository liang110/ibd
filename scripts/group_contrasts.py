"""Compare control visit summaries against first case scores using paired AUROC draws."""
import argparse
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
from aggregation import control_run, difference, evaluate
from generate_cluster_weights import generate_shared_weights


def demo():
    """Give one synthetic control a third visit, leaving the benchmark files intact."""
    base = ROOT / "examples"
    decl = json.loads((base / "declaration.json").read_text(encoding="utf8"))
    data, order = [es.read_table(base / name) for name in ("predictions.csv", "order.csv")]
    third = data.loc[data.sample_id == "u4_s2"].copy()
    third["sample_id"] = "u4_s3"
    third["probability"] = third.model.map({"Model_1": 0.0625, "Model_2": 0.9375})
    data = pd.concat([data, third], ignore_index=True)
    order.loc[len(order)] = [decl["target"], "u4_s3", 3, 50]
    w, meta = generate_shared_weights(data, decl["direction"], draws=decl["expected_draws"], seed=20261212)
    return decl, data, order, w, meta


def group_contrasts(decl, data, order, weights, manifest=None):
    es.validate_declaration(decl)
    if "roc_auc" not in decl["metrics"] or decl["interval"] != "percentile_95":
        raise ValueError("Group contrasts require roc_auc and percentile_95")
    if order is None or "retained_order" not in order:
        raise ValueError("Supply retained_order to identify the first specimen")
    panels, samples, people = es._collect_panels(decl, data, order)
    y = people.outcome_ibd.to_numpy()
    w, valid, rejected = es.validate_weights_and_extract(weights, decl, people.bootstrap_cluster.tolist(), y, manifest)
    ranks = order.loc[order.target.astype(str).eq(decl["target"])].copy()
    ranks["sample_id"] = ranks.sample_id.astype(str)
    ranks["retained_order"] = es._integer_column(ranks.retained_order, "retained_order", 5)
    ids = samples.join(ranks.set_index("sample_id").retained_order, on="sample_id")
    ids = ids.sort_values(["bootstrap_cluster", "retained_order"])
    sizes = ids.groupby("bootstrap_cluster").size().reindex(people.bootstrap_cluster).to_numpy()

    def one_path(runs):
        terms = []
        for v in runs:
            blocks = np.split(v, np.cumsum(sizes)[:-1])
            cases = np.array([b[0] for b, case in zip(blocks, y) if case])
            controls = [b for b, case in zip(blocks, y) if not case]
            terms.append(control_run(cases, controls, "all"))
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
            for rule in ("mean", "median"):
                np.testing.assert_allclose(d[rule + "_total"], d["window"] + d[rule + "_step"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(d["mean_minus_median"], d["mean_total"] - d["median_total"], atol=1e-12, rtol=0)
            for term, v in d.items():
                lo, hi = np.quantile(v[1:], [0.025, 0.975])
                rows.append(dict(direction=decl["direction"], path=path, model=model, minus_model=other,
                                 term=term, point_pp=100 * v[0], lo_pp=100 * lo, hi_pp=100 * hi,
                                 cases=int(y.sum()), controls=int((1 - y).sum()), valid=valid, rejected=rejected))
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
        results = group_contrasts(*demo())
    else:
        if not all(files):
            parser.error("Supply --declaration, --predictions, --order and --weights or use --demo")
        decl = json.loads(args.declaration.read_text(encoding="utf8"), parse_float=Decimal)
        meta = None
        if args.weights_manifest:
            meta = json.loads(args.weights_manifest.read_text(encoding="utf8"))
            es._verify_weights_manifest(args.weights, meta)
        results = group_contrasts(decl, *(es.read_table(f) for f in files[1:]), meta)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
