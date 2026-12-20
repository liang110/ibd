"""Recompute Table S9 from the archived per-seed control metrics."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SCENARIOS = {
    "null": "Null",
    "batch_only": "Batch only",
    "signal_only": "Signal only",
    "signal_reversing_batch": "Reversing batch",
    "signal_topology_shift": "Signal preservation (background permutation)",
}
SEEDS = list(range(20260815, 20260825))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit_records(synthetic, leakage):
    check(set(synthetic.scenario) == set(SCENARIOS), "Unexpected scenarios")
    check(not synthetic.isna().any().any() and not leakage.isna().any().any(), "Missing result")
    check(sorted(leakage.seed) == SEEDS, "Incomplete leakage seeds")
    rows = []
    for key, label in SCENARIOS.items():
        x = synthetic.loc[synthetic.scenario.eq(key)]
        check(sorted(x.seed) == SEEDS, "Incomplete seeds for " + key)
        auc = x.target_roc_auc
        recovered = x.n_disease_features_recovered
        check(auc.between(0, 1).all() and recovered.isin(range(7)).all(), "Invalid control result")
        negative = key in ("null", "batch_only")
        if negative:
            gate = "negative_auc_0.35_to_0.65"
            rule = "AUROC from 0.35 through 0.65 inclusive"
            bad_auc = ~auc.between(0.35, 0.65)
            bad_recovery = pd.Series(False, index=x.index)
        else:
            gate = "positive_auc_0.70_and_recovery_3_of_6"
            rule = "AUROC ≥ 0.70 and ≥ 3 of 6 signal features recovered"
            bad_auc = auc.lt(0.70)
            bad_recovery = recovered.lt(3)
        passed = ~(bad_auc | bad_recovery)
        check(x.acceptance_gate.eq(gate).all() and passed.eq(x.acceptance_pass).all(),
              "Inconsistent control rule or pass indicator for " + key)
        rows.append(dict(control="Semi-synthetic control", scenario=label,
                         n_seeds=len(x), AUROC_mean=auc.mean(), AUROC_sample_SD=auc.std(ddof=1),
                         pass_criterion=rule, n_passed=passed.sum(),
                         n_failed_AUROC_only=(bad_auc & ~bad_recovery).sum(),
                         n_failed_recovery_only=None if negative else (~bad_auc & bad_recovery).sum(),
                         n_failed_both=None if negative else (bad_auc & bad_recovery).sum()))

    random = leakage.random_split_subject_overlap
    grouped = leakage.group_split_subject_overlap
    rejected = leakage.clinical_leakage_rejected
    check(random.ge(0).all() and grouped.ge(0).all() and rejected.dtype == bool, "Invalid leakage data")
    check((random.gt(0) & grouped.eq(0) & rejected).eq(leakage.acceptance_pass).all(),
          "Leakage gate differs from the archived conjunction")
    for label, overlap, auc, criterion, passed in [
        ("Random specimen split (1-NN)", random, leakage.random_split_roc_auc,
         "At least one participant in both splits", random.gt(0)),
        ("Participant-grouped split (1-NN)", grouped, leakage.group_split_roc_auc,
         "No participant in both splits", grouped.eq(0)),
    ]:
        check(auc.between(0, 1).all(), "Invalid 1-NN AUROC")
        rows.append(dict(control="Leakage control", scenario=label, n_seeds=len(leakage),
                         AUROC_mean=auc.mean(), AUROC_sample_SD=auc.std(ddof=1),
                         pass_criterion=criterion, n_passed=passed.sum(),
                         mean_participants_in_both_splits=overlap.mean()))
    rows.append(dict(control="Leakage control", scenario="Planted Fecal.Calprotectin proxy",
                     n_seeds=len(leakage), pass_criterion="Preprocessing rejected the planted feature",
                     n_passed=rejected.sum()))
    return pd.DataFrame(rows).convert_dtypes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1]/"data"/"controls")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The literal scenario "null" denotes a control, not a missing value.
    table = audit_records(pd.read_csv(args.input/"synthetic_control_metrics.csv", float_precision="round_trip",
                                      keep_default_na=False),
                          pd.read_csv(args.input/"repeated_leakage_metrics.csv", float_precision="round_trip"))
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output/"Supplementary_Table_S9_semisynthetic_and_leakage_controls.csv", index=False)
    print("S9", len(table), "rows")


if __name__ == "__main__":
    main()
