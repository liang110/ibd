"""Deterministic shared participant-cluster bootstrap multiplicity generator for Schema 1.1.

Produces a long-format CSV with exact columns:
    direction, replicate, bootstrap_cluster, weight
where replicate indexes valid two-class draws (0 .. draws-1) and weight is the
non-negative integer participant multiplicity drawn from Multinomial(U, 1/U)
(or class-stratified multinomial draws when --stratified is passed).
Also writes a companion JSON manifest documenting seed, rejected one-class draws,
eligibility scope, and SHA-256 digest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ID_FIELDS = {"direction", "target", "model", "sample_id", "bootstrap_cluster", "participant_id"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv_preserve_ids(path: Path) -> pd.DataFrame:
    cols = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(
        path,
        keep_default_na=False,
        dtype={c: "str" for c in cols if c in ID_FIELDS},
    )


def _filter_by_eligibility(
    sub: pd.DataFrame,
    order: pd.DataFrame | None,
    target: str | None,
    eligibility: str,
    calendar_window_days: float | None,
) -> pd.DataFrame:
    if eligibility == "all_retained":
        return sub
    if order is None:
        raise ValueError(f"Eligibility '{eligibility}' requires an --order table (Rule 5)")
    if "sample_id" not in sub.columns:
        raise ValueError(f"Eligibility '{eligibility}' requires 'sample_id' in predictions table (Rule 1)")

    ord_df = order.copy()
    if "participant_id" in ord_df.columns and "bootstrap_cluster" not in ord_df.columns:
        ord_df = ord_df.rename(columns={"participant_id": "bootstrap_cluster"})

    okey = "days_since_enrollment" if eligibility == "within_days_k" else "retained_order"
    for req in ("target", "sample_id", okey):
        if req not in ord_df.columns:
            raise ValueError(f"Order table missing required column '{req}' (Rule 5)")
    if target is None:
        raise ValueError(f"Eligibility '{eligibility}' requires --target when --order is supplied (Rule 5)")

    ranks = ord_df.loc[ord_df["target"].astype(str).eq(str(target))].copy()
    if ranks.empty:
        raise ValueError(f"Order table has no rows for target '{target}' (Rule 5)")
    if ranks["sample_id"].duplicated().any():
        raise ValueError("Duplicated sample_id in order table (Rule 5)")

    samples = sub[["sample_id", "bootstrap_cluster"]].drop_duplicates().merge(
        ranks[["sample_id", okey] + (["bootstrap_cluster"] if "bootstrap_cluster" in ranks.columns else [])],
        on="sample_id",
        how="left",
        suffixes=("", "_order"),
        validate="one_to_one",
    )
    if samples[okey].isna().any() or samples[okey].astype(str).eq("").any():
        raise ValueError(f"Missing '{okey}' values for eligible specimens (Rule 5)")
    if "bootstrap_cluster_order" in samples.columns:
        if not samples["bootstrap_cluster"].eq(samples["bootstrap_cluster_order"]).all():
            raise ValueError("Order table participant_id disagrees with predictions table (Rule 5)")

    if eligibility == "within_days_k":
        if calendar_window_days is None or float(calendar_window_days) < 0:
            raise ValueError("within_days_k requires non-negative --calendar-window-days (Rule 5)")
        try:
            days = pd.to_numeric(samples[okey], errors="raise").to_numpy(dtype=np.float64)
        except Exception as exc:
            raise ValueError("Non-numeric days_since_enrollment in order table (Rule 5)") from exc
        if not np.isfinite(days).all() or (days < 0).any():
            raise ValueError("Non-finite or negative days_since_enrollment in order table (Rule 5)")
        kept = samples.loc[days <= float(calendar_window_days), "sample_id"]
        if kept.empty:
            raise ValueError("No specimens retained within declared calendar_window_days (Rule 5)")
        return sub.loc[sub["sample_id"].isin(kept)].copy()

    try:
        rord = pd.to_numeric(samples[okey], errors="raise").to_numpy(dtype=np.float64)
    except Exception as exc:
        raise ValueError("Non-integer retained_order in order table (Rule 5)") from exc
    if not np.isfinite(rord).all() or not np.all(np.equal(np.mod(rord, 1.0), 0.0)):
        raise ValueError("Non-integer retained_order in order table (Rule 5)")
    cap = {"earliest_retained": 1, "first_two_retained": 2, "first_three_retained": 3}[eligibility]
    kept = samples.loc[rord.astype(np.int64) <= cap, "sample_id"]
    return sub.loc[sub["sample_id"].isin(kept)].copy()


def generate_shared_weights(
    predictions: pd.DataFrame,
    direction: str,
    draws: int = 2000,
    seed: int = 20261212,
    max_attempts_multiplier: int = 20,
    order: pd.DataFrame | None = None,
    target: str | None = None,
    eligibility: str = "all_retained",
    calendar_window_days: float | None = None,
    stratified: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Generate `draws` valid two-class participant multiplicity draws for `direction`."""
    df = predictions.copy()
    outcome_cols = [c for c in ("outcome_ibd", "y_true", "outcome") if c in df.columns]
    if len(outcome_cols) > 1:
        raise ValueError("Multiple binary outcome column aliases appear in predictions table (Rule 1)")
    aliases = {"participant_id": "bootstrap_cluster", "y_true": "outcome_ibd", "outcome": "outcome_ibd"}
    for old, new in aliases.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    required = ["direction", "bootstrap_cluster", "outcome_ibd"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for weight generation: {missing} (Rule 1)")

    keep_cols = list(required)
    if "sample_id" in df.columns:
        keep_cols.append("sample_id")
    sub = df.loc[df["direction"].astype(str).eq(str(direction)), keep_cols].copy()
    if sub.empty:
        raise ValueError(f"No rows found for direction='{direction}' (Rule 1)")

    sub["bootstrap_cluster"] = sub["bootstrap_cluster"].astype(str)
    if sub["bootstrap_cluster"].str.strip().eq("").any():
        raise ValueError("Missing or empty participant identifier (Rule 1)")

    try:
        y_num = pd.to_numeric(sub["outcome_ibd"], errors="raise").to_numpy(dtype=np.float64)
    except Exception as exc:
        raise ValueError("Non-numeric outcome_ibd encountered (Rule 2)") from exc
    if not np.isfinite(y_num).all() or not np.all(np.isin(y_num, [0.0, 1.0])):
        raise ValueError("Non-binary or non-integer outcome_ibd encountered (Rule 2)")
    sub["outcome_ibd"] = y_num.astype(np.int64)
    if not sub.groupby("bootstrap_cluster")["outcome_ibd"].nunique().eq(1).all():
        raise ValueError("Conflicting outcome_ibd within participant (Rule 2)")

    if eligibility != "all_retained":
        inferred_target = target
        if inferred_target is None and "_to_" in str(direction):
            inferred_target = str(direction).split("_to_")[-1]
        sub = _filter_by_eligibility(sub, order, inferred_target, eligibility, calendar_window_days)

    people = (
        sub[["bootstrap_cluster", "outcome_ibd"]]
        .drop_duplicates()
        .sort_values("bootstrap_cluster")
        .reset_index(drop=True)
    )
    pids = people["bootstrap_cluster"].tolist()
    py = people["outcome_ibd"].to_numpy(dtype=np.int64)
    u = len(pids)
    n_pos = int((py == 1).sum())
    n_neg = int((py == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"Cannot generate two-class draws for direction='{direction}' (pos={n_pos}, neg={n_neg}) (Rule 7b)"
        )

    rng = np.random.default_rng(seed)
    rejected = 0

    if stratified:
        pos_idx = np.flatnonzero(py == 1)
        neg_idx = np.flatnonzero(py == 0)
        mat = np.zeros((draws, u), dtype=np.int64)
        mat[:, pos_idx] = rng.multinomial(n_pos, np.full(n_pos, 1.0 / n_pos), size=draws)
        mat[:, neg_idx] = rng.multinomial(n_neg, np.full(n_neg, 1.0 / n_neg), size=draws)
    else:
        probs = np.full(u, 1.0 / u, dtype=np.float64)
        accepted = []
        max_attempts = max(draws * max_attempts_multiplier, draws + 1000)
        attempts = 0

        while len(accepted) < draws and attempts < max_attempts:
            batch = min(max(draws - len(accepted), 128), max_attempts - attempts)
            mults = rng.multinomial(u, probs, size=batch)
            attempts += batch
            has_pos = mults[:, py == 1].sum(axis=1) > 0
            has_neg = mults[:, py == 0].sum(axis=1) > 0
            ok = has_pos & has_neg
            rejected += int((~ok).sum())
            for row in mults[ok]:
                accepted.append(row)
                if len(accepted) == draws:
                    break

        if len(accepted) < draws:
            raise ValueError(
                f"Only {len(accepted)} valid two-class draws obtained after {attempts} attempts (Rule 7b)"
            )
        mat = np.vstack(accepted).astype(np.int64)  # (draws, u)

    rep_col = np.repeat(np.arange(draws, dtype=np.int64), u)
    pid_col = np.tile(np.array(pids, dtype=object), draws)
    w_col = mat.reshape(-1).astype(np.int64)

    out_df = pd.DataFrame(
        {
            "direction": str(direction),
            "replicate": rep_col,
            "bootstrap_cluster": pid_col,
            "weight": w_col,
        }
    )
    manifest = {
        "schema_version": "1.1",
        "direction": str(direction),
        "eligibility": str(eligibility),
        "calendar_window_days": float(calendar_window_days) if calendar_window_days is not None else None,
        "resampling_scheme": "class_stratified_multinomial" if stratified else "unstratified_multinomial",
        "n_participants": u,
        "n_positive_participants": n_pos,
        "n_negative_participants": n_neg,
        "seed": int(seed),
        "requested_draws": int(draws),
        "accepted_valid_draws": int(draws),
        "n_rejected_one_class_draws": int(rejected),
        "one_class_policy": "reject_draw",
    }
    return out_df, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Prediction registry or participant table CSV.")
    parser.add_argument("--direction", type=str, required=True, help="Target direction identifier.")
    parser.add_argument("--draws", type=int, default=2000, help="Number of valid two-class bootstrap draws.")
    parser.add_argument("--seed", type=int, default=20261212, help="Deterministic NumPy Generator seed.")
    parser.add_argument("--order", type=Path, default=None, help="Optional specimen-order CSV (for window-aligned weights).")
    parser.add_argument("--target", type=str, default=None, help="Target cohort name in --order table.")
    parser.add_argument(
        "--eligibility",
        type=str,
        default="all_retained",
        choices=["all_retained", "earliest_retained", "first_two_retained", "first_three_retained", "within_days_k"],
        help="Eligibility scope used to align eligible participant clusters.",
    )
    parser.add_argument("--calendar-window-days", type=float, default=None, help="Calendar cutoff k for within_days_k.")
    parser.add_argument("--stratified", action="store_true", help="Use class-stratified participant-cluster multinomial draws.")
    parser.add_argument("--output", "--out", dest="output", type=Path, required=True, help="Output long-format weights CSV.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest path.")
    args = parser.parse_args()

    df = _read_csv_preserve_ids(args.predictions)
    order_df = _read_csv_preserve_ids(args.order) if args.order is not None else None
    weights_df, manifest = generate_shared_weights(
        df,
        args.direction,
        draws=args.draws,
        seed=args.seed,
        order=order_df,
        target=args.target,
        eligibility=args.eligibility,
        calendar_window_days=args.calendar_window_days,
        stratified=args.stratified,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weights_df.to_csv(args.output, index=False)
    manifest["output_file"] = str(args.output.name)
    manifest["sha256"] = sha256_file(args.output)
    man_path = args.manifest or args.output.with_name(args.output.stem + "_manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
