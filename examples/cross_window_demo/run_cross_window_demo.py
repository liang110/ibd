"""Reproduce the headline EstiScore cross-window decomposition on saved predictions:
Nielsen-ESP -> HMP2-full (L2 logistic regression, U = 130, N = 1,584, B_boot = 2,000):
  C(all) - C(earliest) = [E(all) - E(earliest)] + [C(all) - E(all)]
  +9.17 pp [+4.29, +14.86] = +7.74 pp [+3.16, +13.12] + +1.43 pp [+0.16, +2.76]

Usage (from repository root):
  python examples/cross_window_demo/run_cross_window_demo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from estiscore import (  # noqa: E402
    evaluate,
    evaluate_window_contrasts,
    sha256_file,
    validate_inputs,
)


def _prepare_panel(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    samples = (
        frame[["sample_id", "bootstrap_cluster", "outcome_ibd"]]
        .drop_duplicates()
        .sort_values(["bootstrap_cluster", "sample_id"])
        .reset_index(drop=True)
    )
    people = (
        samples[["bootstrap_cluster", "outcome_ibd"]]
        .drop_duplicates()
        .sort_values("bootstrap_cluster")
        .reset_index(drop=True)
    )
    return samples, people


def main():
    checksums = json.loads((HERE / "demo_checksums.json").read_text(encoding="utf-8"))["files"]
    for fname, expected_sha in checksums.items():
        actual_sha = sha256_file(HERE / fname)
        assert actual_sha == expected_sha, f"SHA-256 mismatch on {fname}: {actual_sha} != {expected_sha}"

    preds = pd.read_csv(HERE / "predictions_nielsen_esp_to_hmp2_full_l2.csv.gz", dtype={"sample_id": str, "bootstrap_cluster": str})
    order = pd.read_csv(HERE / "order_hmp2_full.csv", dtype={"sample_id": str, "participant_id": str})
    weights = pd.read_csv(HERE / "weights_hmp2_full_2000.csv.gz", dtype={"bootstrap_cluster": str})
    decl_all = json.loads((HERE / "declaration_all.json").read_text(encoding="utf-8"))
    decl_first = json.loads((HERE / "declaration_earliest.json").read_text(encoding="utf-8"))

    # 1. Execute EstiScore Rules 1-7 pre-scoring validation on both window contracts
    v_all = validate_inputs(decl_all, preds, weights, order=order)
    v_first = validate_inputs(decl_first, preds, weights, order=order)
    assert v_all["status"] == "PASS" and v_first["status"] == "PASS"

    # 2. Score single-window objects and paired cross-window contrasts via native EstiScore API
    sc_all, _ = evaluate(decl_all, preds, weights, order=order)
    sc_first, _ = evaluate(decl_first, preds, weights, order=order)
    win_df = evaluate_window_contrasts(decl_all, decl_first, preds, weights, order=order)

    sc_all_auc = sc_all.query("metric == 'roc_auc'").set_index("object")
    sc_first_auc = sc_first.query("metric == 'roc_auc'").set_index("object")
    win_auc = win_df.query("path == 'run_averaged' and metric == 'roc_auc'").set_index("contrast")

    id_err = abs(
        float(win_auc.loc["C_window_minus_C_baseline", "point"])
        - (
            float(win_auc.loc["E_window_minus_E_baseline", "point"])
            + float(win_auc.loc["C_window_minus_E_window", "point"])
        )
    )
    assert id_err < 1e-14

    rows = [
        {
            "term": "C_earliest",
            "point": float(sc_first_auc.loc["C", "point"]),
            "boot_mean": float(sc_first_auc.loc["C", "bootstrap_mean"]),
            "ci_low": float(sc_first_auc.loc["C", "ci_low"]),
            "ci_high": float(sc_first_auc.loc["C", "ci_high"]),
            "ci_excludes_zero": True,
        },
        {
            "term": "E_all",
            "point": float(sc_all_auc.loc["E", "point"]),
            "boot_mean": float(sc_all_auc.loc["E", "bootstrap_mean"]),
            "ci_low": float(sc_all_auc.loc["E", "ci_low"]),
            "ci_high": float(sc_all_auc.loc["E", "ci_high"]),
            "ci_excludes_zero": True,
        },
        {
            "term": "C_all",
            "point": float(sc_all_auc.loc["C", "point"]),
            "boot_mean": float(sc_all_auc.loc["C", "bootstrap_mean"]),
            "ci_low": float(sc_all_auc.loc["C", "ci_low"]),
            "ci_high": float(sc_all_auc.loc["C", "ci_high"]),
            "ci_excludes_zero": True,
        },
    ]
    for cli_key, ref_key in [
        ("C_window_minus_C_baseline", "C_all_minus_C_earliest"),
        ("E_window_minus_E_baseline", "E_all_minus_E_earliest"),
        ("C_window_minus_E_window", "C_all_minus_E_all"),
    ]:
        r = win_auc.loc[cli_key]
        rows.append(
            {
                "term": ref_key,
                "point": float(r["point"]),
                "boot_mean": float(r["bootstrap_mean"]),
                "ci_low": float(r["ci_low"]),
                "ci_high": float(r["ci_high"]),
                "ci_excludes_zero": bool(r["ci_excludes_zero"]),
            }
        )

    out_df = pd.DataFrame(rows)
    out_csv = HERE / "cross_window_decomposition_output.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Validated all_retained ({v_all['n_specimens']} specimens, {v_all['n_participants']} participants) vs earliest_retained ({v_first['n_specimens']} specimens)")
    print(f"Two-component decomposition residual: {id_err:.2e}")
    print(out_df.to_string(index=False))

    exp = HERE / "expected_cross_window_decomposition.csv"
    if exp.exists():
        ref = pd.read_csv(exp)
        diff = float(np.max(np.abs(out_df[["point", "ci_low", "ci_high"]].to_numpy() - ref[["point", "ci_low", "ci_high"]].to_numpy())))
        assert diff < 1e-12, f"Mismatch vs expected: {diff}"
        print(f"PASS: exact match against {exp.name} (max diff = {diff:.2e})")


if __name__ == "__main__":
    main()
