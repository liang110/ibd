"""Deterministic shared participant-cluster bootstrap multiplicity generator for Schema 1.1.

Produces a long-format CSV with exact columns:
    direction, replicate, bootstrap_cluster, weight
where replicate indexes valid two-class draws (0 .. draws-1) and weight is the
non-negative integer participant multiplicity drawn from Multinomial(U, 1/U).
Also writes a companion JSON manifest documenting seed, rejected one-class draws,
and SHA-256 digest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_shared_weights(
    predictions: pd.DataFrame,
    direction: str,
    draws: int = 2000,
    seed: int = 20261212,
    max_attempts_multiplier: int = 20,
) -> tuple[pd.DataFrame, dict]:
    """Generate `draws` valid two-class participant multiplicity draws for `direction`."""
    df = predictions.copy()
    aliases = {"participant_id": "bootstrap_cluster", "y_true": "outcome_ibd"}
    for old, new in aliases.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    required = ["direction", "bootstrap_cluster", "outcome_ibd"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for weight generation: {missing}")

    sub = df.loc[df["direction"].astype(str).eq(str(direction)), ["bootstrap_cluster", "outcome_ibd"]].copy()
    if sub.empty:
        raise ValueError(f"No rows found for direction='{direction}'")

    sub["bootstrap_cluster"] = sub["bootstrap_cluster"].astype(str)
    sub["outcome_ibd"] = pd.to_numeric(sub["outcome_ibd"], errors="raise").astype(int)
    if not sub["outcome_ibd"].isin([0, 1]).all():
        raise ValueError("Non-binary outcome_ibd encountered (Rule 2)")
    if not sub.groupby("bootstrap_cluster")["outcome_ibd"].nunique().eq(1).all():
        raise ValueError("Conflicting outcome_ibd within participant (Rule 2)")

    people = (
        sub.drop_duplicates()
        .sort_values("bootstrap_cluster")
        .reset_index(drop=True)
    )
    pids = people["bootstrap_cluster"].tolist()
    py = people["outcome_ibd"].to_numpy(dtype=np.int64)
    u = len(pids)
    n_pos = int((py == 1).sum())
    n_neg = int((py == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Cannot generate two-class draws for direction='{direction}' (pos={n_pos}, neg={n_neg})")

    rng = np.random.default_rng(seed)
    probs = np.full(u, 1.0 / u, dtype=np.float64)
    accepted = []
    rejected = 0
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

    mat = np.vstack(accepted)  # (draws, u)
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
    parser.add_argument("--output", "--out", dest="output", type=Path, required=True, help="Output long-format weights CSV.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest path.")
    args = parser.parse_args()

    df = pd.read_csv(args.predictions, keep_default_na=False, dtype={"direction": str})
    weights_df, manifest = generate_shared_weights(df, args.direction, draws=args.draws, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weights_df.to_csv(args.output, index=False)
    manifest["output_file"] = str(args.output.name)
    manifest["sha256"] = sha256_file(args.output)
    man_path = args.manifest or args.output.with_name(args.output.stem + "_manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
