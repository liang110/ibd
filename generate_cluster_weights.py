"""Generate shared participant multiplicities and a digest of the weight file."""
from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from estiscore import (
    _apply_eligibility, _calendar_limit, _canonical_columns, _check_prediction_target, _identifiers,
    _integer_column, _multiplicities_sha256, _prepare_outputs, metadata_json, participant_labels_sha256,
    read_table, sha256_file,
)


def generate_shared_weights(
    predictions: pd.DataFrame,
    direction: str,
    draws: int = 2000,
    seed: int = 20261212,
    max_attempts_multiplier: int = 20,
    order: pd.DataFrame | None = None,
    target: str | None = None,
    eligibility: str = "all_retained",
    calendar_window_days: float | Decimal | None = None,
    stratified: bool = False,
    order_key: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Generate `draws` valid two-class participant multiplicity draws for `direction`."""
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be a positive integer (Rule 7)")
    df = predictions.set_axis(_canonical_columns(predictions.columns), axis=1)

    required = ["direction", "bootstrap_cluster", "outcome_ibd"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for weight generation: {missing} (Rule 1)")

    keep_cols = list(required)
    if "sample_id" in df.columns:
        keep_cols.append("sample_id")
    if not isinstance(direction, str) or not direction or direction.strip() != direction:
        raise ValueError("Empty or padded direction identifier (Rule 1)")
    if "_to_" in direction:
        suffix = direction.split("_to_")[-1]
        if target is not None and target != suffix:
            raise ValueError("Direction target suffix disagrees with --target (Rule 6)")
        target = suffix
    if target is not None and (not isinstance(target, str) or not target or target.strip() != target):
        raise ValueError("Empty or padded target identifier (Rule 6)")
    selected = _identifiers(df["direction"], 1).eq(direction)
    if "model" in df:
        _identifiers(df.loc[selected, "model"], 1)
    if "split" in df:
        _integer_column(df.loc[selected, "split"], "run_id/split", 4, identifier=True)
    _check_prediction_target(df, selected, target)
    sub = df.loc[selected, keep_cols].copy()
    if sub.empty:
        raise ValueError(f"No rows found for direction='{direction}' (Rule 1)")

    sub["bootstrap_cluster"] = _identifiers(sub["bootstrap_cluster"], 1)

    sub["outcome_ibd"] = _integer_column(sub["outcome_ibd"], "outcome_ibd", 2, maximum=1)
    if not sub.groupby("bootstrap_cluster")["outcome_ibd"].nunique().eq(1).all():
        raise ValueError("Conflicting outcome_ibd within participant (Rule 2)")

    if "sample_id" in sub:
        sub["sample_id"] = _identifiers(sub["sample_id"], 1)
        if not sub.groupby("sample_id")["bootstrap_cluster"].nunique().eq(1).all():
            raise ValueError("Conflicting specimen ownership (Rule 2)")
    if eligibility != "within_days_k" and calendar_window_days is not None:
        raise ValueError("calendar_window_days requires within_days_k (Rule 5)")
    if order_key is not None and order_key not in ("retained_order", "days_since_enrollment"):
        raise ValueError("Unknown order_key (Rule 5)")
    if eligibility != "all_retained" or order is not None:
        if order is None:
            raise ValueError("Restricted eligibility requires an --order table (Rule 5)")
        if "sample_id" not in sub:
            raise ValueError("Specimen-order alignment requires sample_id (Rule 1)")
        if target is None:
            raise ValueError("Supply --target to select an order roster (Rule 5)")
        default_key = "days_since_enrollment" if eligibility == "within_days_k" else "retained_order"
        if eligibility == "all_retained":
            if "retained_order" not in _canonical_columns(order.columns):
                default_key = "days_since_enrollment"
        elif order_key is not None and order_key != default_key:
            raise ValueError("order_key disagrees with eligibility (Rule 5)")
        sub = _apply_eligibility(sub, order, {
            "target": target, "eligibility": eligibility, "calendar_window_days": calendar_window_days,
            "order_key": order_key or default_key,
        })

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
            f"Cannot generate two-class draws for direction='{direction}' (pos={n_pos}, neg={n_neg}) (Rule 7)"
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
            has_pos = mults[:, py == 1].sum(axis=1) > 0
            has_neg = mults[:, py == 0].sum(axis=1) > 0
            # Stop counting at the last accepted draw, even inside a batch.
            for row, valid in zip(mults, has_pos & has_neg):
                attempts += 1
                if not valid:
                    rejected += 1
                    continue
                accepted.append(row)
                if len(accepted) == draws:
                    break

        if len(accepted) < draws:
            raise ValueError(
                f"Only {len(accepted)} valid two-class draws obtained after {attempts} attempts (Rule 7)"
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
    if calendar_window_days is not None:
        limit = _calendar_limit(calendar_window_days)
        numeric = float(limit)
        calendar_window_days = numeric if Decimal(str(numeric)) == limit else limit
    manifest = {
        "schema_version": "1.0",
        "direction": str(direction),
        "eligibility": str(eligibility),
        "calendar_window_days": calendar_window_days,
        "resampling_scheme": "class_stratified_multinomial" if stratified else "unstratified_multinomial",
        "n_participants": u,
        "n_positive_participants": n_pos,
        "n_negative_participants": n_neg,
        "participant_labels_sha256": participant_labels_sha256(pids, py),
        "multiplicities_sha256": _multiplicities_sha256(np.arange(draws), mat),
        "seed": int(seed),
        "requested_draws": int(draws),
        "accepted_valid_draws": int(draws),
        "n_rejected_one_class_draws": int(rejected),
        "one_class_policy": "reject_draw",
    }
    if stratified:
        out_df.attrs["weights_manifest"] = manifest.copy()
    return out_df, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Prediction registry or participant table CSV.")
    parser.add_argument("--direction", type=str, required=True, help="Target direction identifier.")
    parser.add_argument("--draws", type=int, default=2000, help="Number of valid two-class bootstrap draws.")
    parser.add_argument("--seed", type=int, default=20261212, help="Deterministic NumPy Generator seed.")
    parser.add_argument("--order", type=Path, default=None, help="Optional specimen-order CSV (for window-aligned weights).")
    parser.add_argument("--order-key", choices=["retained_order", "days_since_enrollment"],
                        help="Require the same order key as the scoring declaration. Both fields are checked if present.")
    parser.add_argument("--target", type=str, default=None, help="Target cohort name in --order table.")
    parser.add_argument(
        "--eligibility",
        type=str,
        default="all_retained",
        choices=["all_retained", "earliest_retained", "first_two_retained", "first_three_retained", "within_days_k"],
        help="Eligibility scope used to align eligible participant clusters.",
    )
    parser.add_argument("--calendar-window-days", type=_calendar_limit, default=None, help="Calendar cutoff k for within_days_k.")
    parser.add_argument("--stratified", action="store_true", help="Use class-stratified participant-cluster multinomial draws.")
    parser.add_argument("--output", "--out", dest="output", type=Path, required=True, help="Output long-format weights CSV.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest path.")
    args = parser.parse_args()

    df = read_table(args.predictions)
    order_df = read_table(args.order) if args.order is not None else None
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
        order_key=args.order_key,
    )
    man_path = args.manifest or args.output.with_name(args.output.stem + "_manifest.json")
    _prepare_outputs(parser, args.output, man_path)
    weights_df.to_csv(args.output, index=False)
    manifest["output_file"] = str(args.output.name)
    manifest["sha256"] = sha256_file(args.output)
    text = metadata_json(manifest)
    man_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
