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
    _score_single_model_arrays,
    select_records_for_model,
    summarize_interval,
    validate_inputs,
    validate_weights_and_extract,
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
    preds = pd.read_csv(HERE / "predictions_nielsen_esp_to_hmp2_full_l2.csv.gz", dtype={"sample_id": str, "bootstrap_cluster": str})
    order = pd.read_csv(HERE / "order_hmp2_full.csv", dtype={"sample_id": str, "participant_id": str})
    weights = pd.read_csv(HERE / "weights_hmp2_full_2000.csv.gz", dtype={"bootstrap_cluster": str})
    decl_all = json.loads((HERE / "declaration_all.json").read_text(encoding="utf-8"))
    decl_first = json.loads((HERE / "declaration_earliest.json").read_text(encoding="utf-8"))

    # 1. Execute EstiScore Rules 1-7 pre-scoring validation on both window contracts
    v_all = validate_inputs(decl_all, preds, weights, order=order)
    v_first = validate_inputs(decl_first, preds, weights, order=order)
    assert v_all["status"] == "PASS" and v_first["status"] == "PASS"

    # 2. Extract aligned eligible panels and identical shared 2,000-draw participant weights
    f_all = select_records_for_model(preds, order, decl_all, decl_all["model"])
    f_first = select_records_for_model(preds, order, decl_first, decl_first["model"])
    s_all, p_all = _prepare_panel(f_all)
    s_first, p_first = _prepare_panel(f_first)
    assert p_all.equals(p_first) and len(p_all) == 130

    pid_list = p_all["bootstrap_cluster"].tolist()
    py = p_all["outcome_ibd"].to_numpy(dtype=np.int64)
    pw_boot, n_valid, n_rej = validate_weights_and_extract(weights, decl_all, pid_list, py)
    assert n_valid == 2000 and n_rej == 0
    pw_all = np.vstack([np.ones((1, len(pid_list)), dtype=np.float64), pw_boot])

    # 3. Score both windows with exact-rational EstiScore core on identical shared draws
    sc_all, _ = _score_single_model_arrays(decl_all, f_all, pw_all, s_all, p_all)
    sc_first, _ = _score_single_model_arrays(decl_first, f_first, pw_all, s_first, p_first)

    E_all = sc_all["E"]["roc_auc"]
    C_all = sc_all["C"]["roc_auc"]
    E_first = sc_first["E"]["roc_auc"]
    C_first = sc_first["C"]["roc_auc"]
    assert float(np.max(np.abs(E_first - C_first))) < 1e-15

    tot = C_all - C_first
    fup = E_all - E_first
    avg = C_all - E_all
    id_err = float(np.max(np.abs(tot - (fup + avg))))
    assert id_err < 1e-14

    rows = []
    for term, arr in [
        ("C_earliest", C_first),
        ("E_all", E_all),
        ("C_all", C_all),
        ("C_all_minus_C_earliest", tot),
        ("E_all_minus_E_earliest", fup),
        ("C_all_minus_E_all", avg),
    ]:
        pt, bmean, lo, hi, excl0 = summarize_interval(arr, method="percentile_95")
        rows.append({
            "term": term,
            "point": pt,
            "boot_mean": bmean,
            "ci_low": lo,
            "ci_high": hi,
            "ci_excludes_zero": excl0,
        })

    out_df = pd.DataFrame(rows)
    out_csv = HERE / "cross_window_decomposition_output.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Validated all_retained ({v_all['n_specimens']} specimens, {v_all['n_participants']} participants) vs earliest_retained ({v_first['n_specimens']} specimens)")
    print(f"Max two-component decomposition residual across 2,001 draws: {id_err:.2e}")
    print(out_df.to_string(index=False))

    exp = HERE / "expected_cross_window_decomposition.csv"
    if exp.exists():
        ref = pd.read_csv(exp)
        diff = float(np.max(np.abs(out_df[["point", "ci_low", "ci_high"]].to_numpy() - ref[["point", "ci_low", "ci_high"]].to_numpy())))
        assert diff < 1e-12, f"Mismatch vs expected: {diff}"
        print(f"PASS: exact match against {exp.name} (max diff = {diff:.2e})")


if __name__ == "__main__":
    main()
