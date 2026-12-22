"""Score repeated predictions and compare evaluation rules using paired participant draws."""
from __future__ import annotations

import argparse
import hashlib
import importlib.resources
import json
import re
import warnings
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator
from scipy.stats import norm

HERE = Path(__file__).resolve().parent


def _load_schema() -> dict:
    local = HERE / "src" / "estiscore_schema" / "estiscore_declaration.schema.json"
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    return json.loads(
        importlib.resources.files("estiscore_schema")
        .joinpath("estiscore_declaration.schema.json")
        .read_text(encoding="utf-8")
    )


SCHEMA = _load_schema()
VALIDATOR = Draft202012Validator(SCHEMA)

ALL_METRICS = (
    "roc_auc",
    "average_precision",
    "ap_minus_prevalence",
    "ap_skill_normalized",
    "ap_std_05",
    "brier",
    "brier_skill_score",
)
CORE_RANKING_METRICS = ("roc_auc", "ap_std_05", "brier")
MINIMIZE_METRICS = {"brier"}
WINDOW_PATHS = (("C", "E", "run_averaged"), ("D", "E_B", "ensemble"))
CANONICAL_PAIRS = [
    ("E", "A"),
    ("C", "E"),
    ("C", "A"),
    ("E_B", "B"),
    ("D", "E_B"),
    ("D", "B"),
    ("B", "A"),
    ("D", "C"),
    ("D", "A"),
]
NEAR_ZERO_TOL = 1e-12
BCA_ROUNDOFF = 32 * np.finfo(np.float64).eps
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_mean_float(values) -> float:
    """Compute exact arithmetic mean via Fraction.from_float, rounding once to IEEE-754 binary64."""
    vals = [float(v) for v in values]
    return float(sum((Fraction.from_float(v) for v in vals), Fraction(0)) / len(vals))


def exact_mean_matrix_rows(mat: np.ndarray) -> np.ndarray:
    """Exact column-wise mean across rows (e.g., across runs r=1..R), rounding once to binary64."""
    if mat.shape[0] == 1 or np.all(mat == mat[0:1]):
        return mat[0].astype(np.float64, copy=True)
    return np.array([exact_mean_float(mat[:, j]) for j in range(mat.shape[1])], dtype=np.float64)


def exact_group_means(vec: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Exact within-participant mean for each participant cluster, rounding once to binary64."""
    out = np.empty(len(groups), dtype=np.float64)
    for idx, g in enumerate(groups):
        out[idx] = float(vec[g[0]]) if len(g) == 1 else exact_mean_float(vec[g])
    return out


def score_vectorized_draws(
    y: np.ndarray,
    prob: np.ndarray,
    weights_mat: np.ndarray,
    chunk_size: int = 256,
) -> dict[str, np.ndarray]:
    """Compute tie-grouped binary64 weighted AUROC, AP, AP-pi, (AP-pi)/(1-pi), AP_std(0.5), Brier, and BSS.

    Group ties by exact binary64 score equality and process draws in chunks to limit memory use.
    """
    y = np.asarray(y, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    W = np.asarray(weights_mat, dtype=np.float64)
    if W.ndim == 1:
        W = W[None, :]
    n_draws = W.shape[0]

    order = np.argsort(-prob, kind="mergesort")
    p_sorted = prob[order]
    y_sorted = y[order]

    change = np.empty(len(p_sorted), dtype=bool)
    change[0] = True
    change[1:] = p_sorted[1:] != p_sorted[:-1]
    starts = np.flatnonzero(change)
    is_pos = y_sorted == 1
    is_neg = ~is_pos
    sq_err = (prob - y.astype(np.float64)) ** 2

    out = {m: np.empty(n_draws, dtype=np.float64) for m in ALL_METRICS}
    single_group = len(starts) == 1

    for s0 in range(0, n_draws, chunk_size):
        s1 = min(s0 + chunk_size, n_draws)
        Wc = W[s0:s1]
        Ws = Wc[:, order]

        pos_W = np.where(is_pos[None, :], Ws, 0.0)
        neg_W = np.where(is_neg[None, :], Ws, 0.0)
        if len(starts) == len(p_sorted):
            pg, ng = pos_W, neg_W
        else:
            pg = np.add.reduceat(pos_W, starts, axis=1)
            ng = np.add.reduceat(neg_W, starts, axis=1)

        tp = np.cumsum(pg, axis=1)
        fp = np.cumsum(ng, axis=1)
        npos = tp[:, -1]
        nneg = fp[:, -1]
        tot_w = npos + nneg
        pi = npos / tot_w

        # AUROC with half credit for ties
        auc_num = np.sum(pg * (nneg[:, None] - fp + 0.5 * ng), axis=1)
        out["roc_auc"][s0:s1] = auc_num / (npos * nneg)

        # Non-interpolated step-integral AP grouping exact ties
        denom = tp + fp
        prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
        ap = np.sum(pg * prec, axis=1) / npos
        out["average_precision"][s0:s1] = ap

        if single_group:
            out["ap_minus_prevalence"][s0:s1] = 0.0
            out["ap_skill_normalized"][s0:s1] = 0.0
            out["ap_std_05"][s0:s1] = 0.5
        else:
            ap_minus_pi = ap - pi
            out["ap_minus_prevalence"][s0:s1] = ap_minus_pi
            out["ap_skill_normalized"][s0:s1] = np.divide(
                ap_minus_pi, 1.0 - pi, out=np.zeros_like(ap_minus_pi), where=(1.0 - pi) > 0
            )
            # PPV_0.5 = TPR / (TPR + FPR) = (nneg * tp) / (nneg * tp + npos * fp)
            num_std = nneg[:, None] * tp
            den_std = num_std + npos[:, None] * fp
            ppv_05 = np.divide(num_std, den_std, out=np.zeros_like(num_std), where=den_std > 0)
            out["ap_std_05"][s0:s1] = np.sum(pg * ppv_05, axis=1) / npos

        brier = (Wc @ sq_err) / tot_w
        out["brier"][s0:s1] = brier
        bs_ref = pi * (1.0 - pi)
        out["brier_skill_score"][s0:s1] = np.divide(
            bs_ref - brier, bs_ref, out=np.zeros_like(brier), where=bs_ref > 0
        )

    return out


def _declared_models(declaration: dict) -> list[str]:
    if "models" in declaration:
        return list(declaration["models"])
    return [str(declaration["model"])]


def validate_declaration(declaration: dict) -> None:
    """Enforce EstiScore JSON schema contract and semantic validation checks (Rules 5-7)."""
    if isinstance(declaration, dict) and "calendar_window_days" in declaration:
        _calendar_limit(declaration["calendar_window_days"])
    error = next(VALIDATOR.iter_errors(declaration), None)
    if error is not None:
        path = error.json_path
        msg = error.message
        is_r5 = any(
            k in path or k in msg
            for k in ("eligibility", "assessment_time", "order_key", "calendar_window_days")
        )
        rule_tag = "Rule 5" if is_r5 else "Rule 6"
        raise ValueError(f"Scoring declaration failed schema at {path} ({rule_tag}): {msg}")
    if "_to_" in declaration["direction"] and declaration["direction"].split("_to_")[-1] != declaration["target"]:
        raise ValueError("Direction target suffix disagrees with declared target (Rule 6)")
    if declaration["min_valid_draws"] > declaration["expected_draws"]:
        raise ValueError("min_valid_draws cannot exceed expected_draws (Rule 7)")
    rule_objects = [r["object"] for r in declaration["rules"]]
    if len(rule_objects) != len(set(rule_objects)):
        raise ValueError("Duplicate rule object declared in rules (Rule 6)")


def _canonical_columns(columns) -> list[str]:
    aliases = {
        "run_id": "split",
        "participant_id": "bootstrap_cluster",
        "y_true": "outcome_ibd",
        "outcome": "outcome_ibd",
        "y_prob": "probability",
        "replicate_id": "replicate",
        "multiplicity": "weight",
    }
    names = ["" if c is None else str(c).strip() for c in columns]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Empty or duplicate column name (Rule 1)")
    canonical = [aliases.get(c, c) for c in names]
    if len(set(canonical)) != len(names):
        raise ValueError("Multiple aliases for one column (Rule 1)")
    return canonical


def read_table(path: Path) -> pd.DataFrame:
    # Read the header as data before pandas can suffix duplicate names.
    raw = pd.read_csv(path, header=None, nrows=1, dtype=str, keep_default_na=False)
    cols = _canonical_columns(raw.iloc[0])
    # Preserve numeric tokens until the selected panel is known. In particular, pandas
    # would infer TRUE/FALSE as bool and round some fractional identifiers to integers.
    as_text = {
        "direction", "target", "model", "sample_id", "bootstrap_cluster", "probability",
        "outcome_ibd", "split", "retained_order", "days_since_enrollment", "replicate", "weight",
    }
    frame = pd.read_csv(
        path, header=0, names=cols, float_precision="round_trip", keep_default_na=False,
        dtype={c: str for c in cols if c in as_text},
    )
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("More data fields than header columns (Rule 1)")
    # Preserve the numeric API for ordinary integer labels, run IDs and visit indices.
    for col in ("outcome_ibd", "split", "retained_order", "days_since_enrollment"):
        if col in frame and frame[col].str.fullmatch(r"[0-9]{1,18}").all():
            frame[col] = frame[col].astype(np.int64)
    return frame


def _decimal(value) -> Decimal:
    """Check the supplied decimal token before any binary64 rounding or integer cast."""
    if isinstance(value, (float, np.float32, np.float64)) and np.isfinite(value):
        return Decimal.from_float(float(value))
    token = str(value).strip()
    if not DECIMAL.fullmatch(token):
        raise ValueError("Expected a finite decimal number")
    try:
        return Decimal(token)
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal number") from exc


def _calendar_limit(value) -> Decimal:
    try:
        limit = _decimal(str(value))
    except ValueError as exc:
        raise ValueError("Expected decimal calendar_window_days (Rule 5)") from exc
    if limit < 0 or not np.isfinite(float(limit)):
        raise ValueError("Expected finite non-negative calendar_window_days (Rule 5)")
    return limit


def metadata_json(fields: dict) -> str:
    """Emit flat CLI metadata without rounding decimal day limits through binary64."""
    def token(value):
        if isinstance(value, Decimal) and value.is_finite():
            return str(value)
        return json.dumps(value, allow_nan=False)
    items = (f"  {json.dumps(k)}: {token(v)}" for k, v in fields.items())
    return "{\n" + ",\n".join(items) + "\n}"


def _identifiers(values: pd.Series, rule: int) -> pd.Series:
    names = values.astype(str)
    keys = names.drop_duplicates()
    if values.isna().any() or keys.eq("").any() or keys.str.strip().ne(keys).any():
        raise ValueError(f"Missing, empty or padded {values.name} identifier (Rule {rule})")
    if values.nunique() > len(keys):
        raise ValueError(f"Ambiguous {values.name} identifiers after string conversion (Rule {rule})")
    return names


def _integer_column(
    series: pd.Series, field: str, rule: int, maximum: int = 2**63 - 1, *, identifier: bool = False
) -> np.ndarray:
    """Normalize equivalent integral tokens without passing identifiers through float."""
    def parse(value) -> int:
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            number = int(value)
        else:
            if identifier and isinstance(value, str) and value != value.strip():
                raise ValueError
            number = _decimal(value)
            if number != number.to_integral_value():
                raise ValueError
        if number < 0 or number > maximum:
            raise ValueError
        return int(number)

    try:
        return np.fromiter(map(parse, series), dtype=np.int64, count=len(series))
    except ValueError as exc:
        padding = " without surrounding whitespace" if identifier else ""
        raise ValueError(f"Expected a non-negative integer {field} at most {maximum}{padding} (Rule {rule})") from exc


def _probability(value) -> float:
    number = _decimal(value)
    if not 0 <= number <= 1:
        raise ValueError("Expected a probability in [0, 1] (Rule 3)")
    return float(number)


def _check_prediction_target(records: pd.DataFrame, selected: pd.Series, target: str | None) -> None:
    if "target" in records:
        names = _identifiers(records.loc[selected, "target"], 6)
        if names.nunique() > 1 or (target is not None and not names.eq(target).all()):
            raise ValueError("Prediction target disagrees with declared target (Rule 6)")


def participant_labels_sha256(pid_list: list[str], py: np.ndarray) -> str:
    pairs = sorted((str(pid), int(y)) for pid, y in zip(pid_list, py, strict=True))
    data = json.dumps(pairs, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _multiplicities_sha256(replicates, matrix) -> str:
    """Hash dimensions, sorted draw IDs and counts in lexical participant order as little-endian int64."""
    digest = hashlib.sha256()
    for values in (matrix.shape, replicates, matrix):
        digest.update(np.asarray(values, dtype="<i8", order="C"))
    return digest.hexdigest()


def _validate_order_table(
    sub: pd.DataFrame,
    order: pd.DataFrame,
    declaration: dict,
) -> pd.DataFrame:
    """Validate specimen-order alignment and key integrity (Rule 5)."""
    order = order.set_axis(_canonical_columns(order.columns), axis=1)
    okey = declaration["order_key"]
    if "target" not in order.columns or "sample_id" not in order.columns or okey not in order.columns:
        raise ValueError(f"Specimen-order table missing required columns ('target', 'sample_id', '{okey}') (Rule 5)")
    order_fields = [c for c in ("retained_order", "days_since_enrollment") if c in order]
    rank_cols = ["sample_id", *order_fields]
    has_order_pid = "bootstrap_cluster" in order.columns
    if has_order_pid:
        rank_cols.append("bootstrap_cluster")
    ranks = order.loc[_identifiers(order["target"], 5).eq(declaration["target"]), rank_cols].copy()
    if ranks.empty:
        raise ValueError(f"Specimen-order table has no rows for target '{declaration['target']}' (Rule 5)")
    if ranks.isna().any().any():
        raise ValueError("Missing specimen-order identifier or visit field (Rule 5)")
    ranks["sample_id"] = _identifiers(ranks["sample_id"], 5)
    if ranks["sample_id"].duplicated().any():
        raise ValueError("Duplicated specimen-order keys (Rule 5)")

    pred_sids = set(sub["sample_id"].astype(str).unique())
    roster_sids = set(ranks["sample_id"].unique())
    missing_from_preds = roster_sids - pred_sids
    if missing_from_preds:
        raise ValueError(
            f"Prediction registry omits {len(missing_from_preds)} specimen(s) present in target order roster "
            f"for target '{declaration['target']}' (Rule 5)"
        )

    if has_order_pid:
        ranks["bootstrap_cluster"] = _identifiers(ranks["bootstrap_cluster"], 5)
        ranks = ranks.rename(columns={"bootstrap_cluster": "_order_participant_id"})
    samples = sub[["sample_id", "bootstrap_cluster"]].drop_duplicates().merge(
        ranks, on="sample_id", how="left", validate="one_to_one"
    )
    if not samples[okey].notna().all() or samples[okey].astype(str).str.strip().eq("").any():
        raise ValueError(f"Missing within-participant '{okey}' values (Rule 5)")
    if has_order_pid and not samples["bootstrap_cluster"].eq(samples["_order_participant_id"]).all():
        raise ValueError("Specimen-order participant_id disagrees with prediction registry participant_id (Rule 5)")

    if "days_since_enrollment" in samples:
        try:
            days = samples["days_since_enrollment"].astype(str).map(_decimal)
        except ValueError as exc:
            raise ValueError("Non-numeric days_since_enrollment value detected (Rule 5)") from exc
        if not np.isfinite(days.to_numpy(dtype=np.float64)).all() or (days < 0).any():
            raise ValueError("Non-finite or negative days_since_enrollment not permitted (Rule 5)")
        samples["days_since_enrollment"] = days
    if "retained_order" not in samples:
        return samples

    samples["retained_order"] = _integer_column(samples["retained_order"], "retained_order", 5)
    if samples.duplicated(["bootstrap_cluster", "retained_order"]).any():
        raise ValueError("Tied within-participant retained_order ranks (Rule 5)")
    # Both fields, when supplied, describe the same chronology. Ranks break same-day ties.
    for pid, grp in samples.sort_values("retained_order").groupby("bootstrap_cluster"):
        if not np.array_equal(grp["retained_order"].to_numpy(), np.arange(1, len(grp) + 1)):
            raise ValueError(f"Incomplete or non-contiguous retained_order for participant {pid} (Rule 5)")
        if "days_since_enrollment" in grp and not grp["days_since_enrollment"].is_monotonic_increasing:
            raise ValueError("days_since_enrollment decreases in retained_order sequence (Rule 5)")
    return samples


def select_records_for_model(
    frame: pd.DataFrame,
    order: pd.DataFrame | None,
    declaration: dict,
    model_name: str,
) -> pd.DataFrame:
    """Validate and filter prediction records for a single model (Rules 1-5)."""
    return _apply_eligibility(_full_model_records(frame, declaration, model_name), order, declaration)


def _full_model_records(frame: pd.DataFrame, declaration: dict, model_name: str) -> pd.DataFrame:
    frame = frame.set_axis(_canonical_columns(frame.columns), axis=1, copy=False)
    required = ["sample_id", "bootstrap_cluster", "split", "outcome_ibd", "probability"]
    missing_cols = [c for c in ["direction", "model", *required] if c not in frame.columns]
    if missing_cols:
        raise ValueError(f"Missing required prediction columns {missing_cols} (Rule 1)")

    selected = _identifiers(frame["direction"], 1).eq(declaration["direction"]) & (
        _identifiers(frame["model"], 1).eq(model_name)
    )
    _check_prediction_target(frame, selected, declaration["target"])
    sub = frame.loc[selected, required].copy()
    if sub.empty or sub.isna().any().any():
        raise ValueError(f"Empty or missing prediction records for '{model_name}' (Rule 1)")
    for field in ("sample_id", "bootstrap_cluster"):
        sub[field] = _identifiers(sub[field], 1)

    sub["split"] = _integer_column(sub["split"], "run_id/split", 4, identifier=True)

    if sub.duplicated(["sample_id", "split"]).any():
        raise ValueError(f"Duplicate (direction, model, run_id, sample_id) keys for '{model_name}' (Rule 1)")

    sub["outcome_ibd"] = _integer_column(sub["outcome_ibd"], "outcome_ibd", 2, maximum=1)

    try:
        sub["probability"] = np.fromiter(map(_probability, sub["probability"]), dtype=np.float64, count=len(sub))
    except ValueError as exc:
        raise ValueError(f"Invalid probability outside the numeric [0, 1] contract for '{model_name}' (Rule 3)") from exc

    # Rule 2: within-participant constant binary label policy
    if not sub.groupby("sample_id")[["bootstrap_cluster", "outcome_ibd"]].nunique().eq(1).all().all():
        raise ValueError(f"Conflicting specimen ownership or outcome_ibd across runs for '{model_name}' (Rule 2)")
    if not sub.groupby("bootstrap_cluster")["outcome_ibd"].nunique().eq(1).all():
        raise ValueError(
            f"Conflicting outcome_ibd within participant violating constant_within_participant for '{model_name}' (Rule 2)"
        )

    # Rule 4: complete run x specimen coverage grid
    if set(sub["split"]) != set(declaration["expected_runs"]):
        raise ValueError(f"Incomplete or mismatched source-run panel for '{model_name}' (Rule 4)")
    if not sub.groupby("sample_id")["split"].size().eq(len(declaration["expected_runs"])).all():
        raise ValueError(f"Incomplete run-by-specimen grid for '{model_name}' (Rule 4)")

    return sub


def _apply_eligibility(sub: pd.DataFrame, order: pd.DataFrame | None, declaration: dict) -> pd.DataFrame:
    """Use the same specimen roster and order checks for weighting and scoring."""
    elig = declaration["eligibility"]
    if elig == "all_retained":
        if order is not None:
            _validate_order_table(sub, order, declaration)
        return sub

    if order is None:
        raise ValueError("Restricted eligibility requires specimen-order table (Rule 5)")

    samples = _validate_order_table(sub, order, declaration)
    okey = declaration["order_key"]
    if elig == "within_days_k":
        limit = _calendar_limit(declaration.get("calendar_window_days"))
        kept = samples.loc[samples[okey] <= limit, "sample_id"]
        if kept.empty:
            raise ValueError("No specimens retained within declared calendar_window_days (Rule 5)")
        return sub.loc[sub["sample_id"].isin(kept)].copy()

    cap = {"earliest_retained": 1, "first_two_retained": 2, "first_three_retained": 3}.get(elig)
    if cap is None:
        raise ValueError("Unknown eligibility (Rule 5)")
    kept = samples.loc[samples[okey] <= cap, "sample_id"]
    return sub.loc[sub["sample_id"].isin(kept)].copy()


def _rejection_count(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("n_rejected_one_class_draws must be a non-negative integer (Rule 7)")
    return int(value)


def _generation_rejections(weights, manifest, supplied) -> int | None:
    """Generation rejects are outside the supplied draw matrix."""
    if supplied is not None:
        supplied = _rejection_count(supplied)
    if manifest is None:
        manifest = weights.attrs.get("weights_manifest")
    if manifest is None:
        return supplied
    recorded = _rejection_count(manifest.get("n_rejected_one_class_draws"))
    if supplied is not None and recorded != supplied:
        raise ValueError("Generation rejection count disagrees with weights manifest (Rule 7)")
    return recorded


def validate_weights_and_extract(
    weights: pd.DataFrame,
    declaration: dict,
    pid_list: list[str],
    py: np.ndarray,
    weights_manifest: dict | None = None,
) -> tuple[np.ndarray, int, int]:
    """Enforce Rule 7 (weights matrix integrity, participant alignment, and valid two-class draws)."""
    weights = weights.set_axis(_canonical_columns(weights.columns), axis=1, copy=False)
    req_w = ["direction", "replicate", "bootstrap_cluster", "weight"]
    missing_w = [c for c in req_w if c not in weights.columns]
    if missing_w:
        raise ValueError(f"Weights table missing columns {missing_w} (Rule 7)")

    selected = _identifiers(weights["direction"], 7).eq(declaration["direction"])
    local_w = weights.loc[selected, req_w].copy()
    local_w["replicate"] = _integer_column(local_w["replicate"], "replicate index", 7, identifier=True)
    if local_w.empty or local_w["replicate"].nunique() != declaration["expected_draws"]:
        raise ValueError("Requested draw set does not match expected_draws (Rule 7)")
    if local_w.isna().any().any():
        raise ValueError("Missing participant bootstrap multiplicities (Rule 7)")
    local_w["bootstrap_cluster"] = _identifiers(local_w["bootstrap_cluster"], 7)
    if local_w.duplicated(["replicate", "bootstrap_cluster"]).any():
        raise ValueError("Missing or duplicate participant bootstrap multiplicities (Rule 7)")

    weight_pids = set(local_w["bootstrap_cluster"].unique())
    target_pids = set(pid_list)
    if weight_pids != target_pids:
        raise ValueError(
            f"Bootstrap weights participant set disagrees with eligible target participants "
            f"(extra={len(weight_pids - target_pids)}, missing={len(target_pids - weight_pids)}) (Rule 7)"
        )

    local_w["weight"] = _integer_column(local_w["weight"], "bootstrap multiplicity", 7, maximum=len(pid_list))

    w_piv = (
        local_w.pivot(index="replicate", columns="bootstrap_cluster", values="weight")
        .reindex(columns=pid_list)
        .sort_index()
    )
    if w_piv.isna().any().any():
        n_miss = int(w_piv.isna().sum().sum())
        raise ValueError(
            f"Incomplete dense (replicate, bootstrap_cluster) weights matrix: {n_miss} missing cell(s); "
            f"explicitly supply all U={len(pid_list)} participants for every replicate (Rule 7)"
        )
    pw_boot = w_piv.to_numpy(dtype=np.float64)
    row_sums = pw_boot.sum(axis=1)
    if not np.all(row_sums == float(len(pid_list))):
        raise ValueError(
            f"Bootstrap replicate multiplicity sum must equal U={len(pid_list)} participants for every draw (Rule 7)"
        )

    positive = pw_boot[:, py == 1].sum(axis=1)
    n_pos = int(py.sum())
    valid_mask = (positive > 0) & (positive < len(pid_list))
    valid_count = int(valid_mask.sum())
    rejected_count = int((~valid_mask).sum())
    if len(w_piv) != declaration["expected_draws"] or valid_count + rejected_count != len(w_piv):
        raise ValueError("Draw matrix size or accepted/rejected counts disagree with expected_draws (Rule 7)")
    manifest = weights_manifest if weights_manifest is not None else weights.attrs.get("weights_manifest")
    if manifest is not None:
        if not isinstance(manifest, dict):
            raise ValueError("Expected a weights manifest object (Rule 7)")
        scheme = manifest.get("resampling_scheme")
        if scheme not in ("class_stratified_multinomial", "unstratified_multinomial"):
            raise ValueError("Missing or unknown resampling scheme (Rule 7)")
        stratified = scheme == "class_stratified_multinomial"
        expected = {
            "direction": declaration["direction"],
            "requested_draws": declaration["expected_draws"],
            "accepted_valid_draws": valid_count,
            "n_participants": len(pid_list),
            "n_positive_participants": n_pos,
            "n_negative_participants": len(pid_list) - n_pos,
            "participant_labels_sha256": participant_labels_sha256(pid_list, py),
        }
        for key, value in expected.items():
            actual = manifest.get(key)
            if actual != value or (isinstance(value, int) and type(actual) is not int):
                raise ValueError(f"Weights manifest disagrees with {key} (Rule 7)")
        rejected = _rejection_count(manifest.get("n_rejected_one_class_draws"))
        if stratified and rejected:
            raise ValueError("Class-stratified generation cannot reject one-class draws (Rule 7)")
        if stratified and not np.all(positive == n_pos):
            raise ValueError("Class-stratified draws must preserve both class counts in every replicate (Rule 7)")
        if "multiplicities_sha256" in manifest:
            actual = _multiplicities_sha256(w_piv.index, w_piv.sort_index(axis=1).to_numpy())
            if actual != manifest["multiplicities_sha256"]:
                raise ValueError("Weights manifest disagrees with multiplicities_sha256 (Rule 7)")
    else:
        stratified = valid_count >= 10 and np.all(positive[valid_mask] == n_pos)

    if declaration["interval"] == "bca_95" and stratified:
        warnings.warn(
            "bca_95 uses unstratified leave-one-participant-out jackknife acceleration; "
            "supplied cluster weights appear class-stratified. Consider percentile_95 for matched inference.",
            UserWarning,
        )
    if valid_count < declaration["min_valid_draws"]:
        raise ValueError(
            f"Only {valid_count} valid two-class draws retained ({rejected_count} rejected), "
            f"below min_valid_draws={declaration['min_valid_draws']} (Rule 7)"
        )

    accepted = pw_boot[valid_mask]
    if valid_count > 1 and np.all(accepted == accepted[0]):
        warnings.warn(
            "All accepted bootstrap draws have identical participant weights. "
            "Check the supplied counts before interpreting zero-width intervals.",
            UserWarning,
        )
    pw_all = np.vstack([np.ones((1, len(pid_list)), dtype=np.float64), accepted])
    return pw_all, valid_count, rejected_count


def _verify_weights_manifest(weights_path: Path, manifest: dict) -> int:
    if not isinstance(manifest, dict):
        raise ValueError("Expected a weights manifest object (Rule 7)")
    expected_sha = manifest.get("sha256")
    if not isinstance(expected_sha, str) or not expected_sha.strip():
        raise ValueError("Weights manifest is missing required non-empty 'sha256' digest (Rule 7)")
    actual_sha = sha256_file(weights_path)
    if str(actual_sha).lower() != expected_sha.strip().lower():
        raise ValueError(
            f"Weights CSV SHA-256 mismatch against manifest ({actual_sha} != {expected_sha}) (Rule 7)"
        )
    return _rejection_count(manifest.get("n_rejected_one_class_draws"))


def _midp_counts(boot: np.ndarray, point: float) -> tuple[int, int]:
    """Allow roundoff in the statistic only, never in the prediction ranks."""
    tol = BCA_ROUNDOFF * np.maximum(max(1.0, abs(point)), np.abs(boot))
    delta = boot - point
    return np.count_nonzero(delta < -tol), np.count_nonzero(np.abs(delta) <= tol)


def summarize_interval(
    values: np.ndarray,
    method: str,
    jackknife_values: np.ndarray | None = None,
) -> tuple[float, float, float, float, bool]:
    """Return (point, boot_mean, ci_low, ci_high, ci_excludes_zero) with near-zero tolerance guard (1e-12)."""
    point = float(values[0])
    boot = np.asarray(values[1:], dtype=np.float64)
    bmean = float(np.mean(boot))

    if method == "bca_95":
        if jackknife_values is None or np.size(jackknife_values) < 2:
            raise ValueError("BCa requires leave-one-participant-out jackknife values")
        j_arr = np.asarray(jackknife_values, dtype=np.float64)
        if not np.all(np.isfinite(j_arr)):
            raise ValueError("Non-finite leave-one-out jackknife value encountered under bca_95 (Rule 6)")
        n_boot = len(boot)
        less, tied = _midp_counts(boot, point)
        prop_less = (less + 0.5 * tied) / n_boot
        prop_less = min(max(prop_less, 0.5 / n_boot), 1.0 - 0.5 / n_boot)
        z0 = float(norm.ppf(prop_less))
        acc = 0.0
        if np.ptp(j_arr) > BCA_ROUNDOFF * max(1.0, np.max(np.abs(j_arr))):
            j_diff = np.mean(j_arr) - j_arr
            acc = float(np.sum(j_diff ** 3) / (6 * np.sum(j_diff ** 2) ** 1.5))

        def adj_alpha(z_a: float) -> float:
            d = 1.0 - acc * (z0 + z_a)
            if d <= 1e-12:
                return 0.025 if z_a < 0 else 0.975
            q = float(norm.cdf(z0 + (z0 + z_a) / d))
            return min(max(q, 0.0), 1.0)

        a_lo = adj_alpha(float(norm.ppf(0.025)))
        a_hi = adj_alpha(float(norm.ppf(0.975)))
        if a_lo > a_hi:
            a_lo, a_hi = 0.025, 0.975
        lo = float(np.quantile(boot, a_lo, method="linear"))
        hi = float(np.quantile(boot, a_hi, method="linear"))
    else:
        lo, hi = [float(x) for x in np.quantile(boot, [0.025, 0.975], method="linear")]

    if abs(point) <= NEAR_ZERO_TOL and abs(lo) <= NEAR_ZERO_TOL and abs(hi) <= NEAR_ZERO_TOL:
        excl0 = False
    else:
        excl0 = bool(lo > NEAR_ZERO_TOL or hi < -NEAR_ZERO_TOL)
    return point, bmean, lo, hi, excl0


def _task_fields(declaration: dict, py: np.ndarray) -> dict:
    return {
        "endpoint": declaration["endpoint"],
        "positive_class": declaration["positive_class"],
        "interval": declaration["interval"],
        "calendar_window_days": declaration.get("calendar_window_days"),
        "n_positive_participants": int(py.sum()),
        "n_negative_participants": int(len(py) - py.sum()),
    }


def _collect_panels(declaration: dict, records: pd.DataFrame, order: pd.DataFrame | None):
    """Check the full selected model grid and ownership, including out-of-window specimens."""
    models = _declared_models(declaration)
    frames = {}
    reference = None
    for m in models:
        full = _full_model_records(records, declaration, m)
        panel = (
            full[["sample_id", "bootstrap_cluster", "outcome_ibd"]]
            .drop_duplicates()
            .sort_values(["bootstrap_cluster", "sample_id"])
            .reset_index(drop=True)
        )
        if reference is None:
            reference = panel
        elif not panel.equals(reference):
            rule = 5 if order is not None else 7
            raise ValueError(f"Model '{m}' full specimen/participant panel disagrees with '{models[0]}' (Rule {rule})")
        frames[m] = _apply_eligibility(full, order, declaration)
    samples = reference.loc[reference["sample_id"].isin(frames[models[0]]["sample_id"])].reset_index(drop=True)
    people = samples[["bootstrap_cluster", "outcome_ibd"]].drop_duplicates().reset_index(drop=True)
    return frames, samples, people


def validate_inputs(
    declaration: dict,
    records: pd.DataFrame,
    weights: pd.DataFrame,
    order: pd.DataFrame | None = None,
    n_rejected_generation_draws: int | None = None,
    *,
    weights_manifest: dict | None = None,
) -> dict:
    """Run all 7 pre-scoring rules without computing scores (--validate-only)."""
    validate_declaration(declaration)
    models = _declared_models(declaration)
    _, ref_samples, ref_people = _collect_panels(declaration, records, order)

    pid_list = ref_people["bootstrap_cluster"].tolist()
    py = ref_people["outcome_ibd"].to_numpy(dtype=np.int64)
    if declaration["interval"] == "bca_95":
        if int((py == 1).sum()) < 2 or int((py == 0).sum()) < 2:
            raise ValueError(
                "bca_95 requires at least 2 positive and 2 negative eligible participants for finite jackknife (Rule 6)"
            )
    _, valid_count, rejected_count = validate_weights_and_extract(weights, declaration, pid_list, py, weights_manifest)
    n_rejected_generation_draws = _generation_rejections(weights, weights_manifest, n_rejected_generation_draws)
    out = {
        "status": "PASS",
        **_task_fields(declaration, py),
        "schema_version": declaration["schema_version"],
        "direction": declaration["direction"],
        "models": models,
        "upstream_run_semantics": declaration["upstream_run_semantics"],
        "eligibility": declaration["eligibility"],
        "n_specimens": int(len(ref_samples)),
        "n_participants": int(len(ref_people)),
        "n_runs": int(len(declaration["expected_runs"])),
        "expected_draws": int(declaration["expected_draws"]),
        "accepted_draws": valid_count,
        "n_rejected_one_class_draws": rejected_count,
    }
    if n_rejected_generation_draws is not None:
        out["n_rejected_generation_draws"] = n_rejected_generation_draws
    return out


def _score_single_model_arrays(
    declaration: dict,
    frame: pd.DataFrame,
    pw_all: np.ndarray,
    samples: pd.DataFrame,
    people: pd.DataFrame,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]] | None]:
    pid_list = people["bootstrap_cluster"].tolist()
    pid_to_idx = {p: i for i, p in enumerate(pid_list)}
    groups = [np.flatnonzero(samples["bootstrap_cluster"].eq(p).to_numpy()) for p in pid_list]
    n_j_per_spec = np.array([len(groups[pid_to_idx[p]]) for p in samples["bootstrap_cluster"]], dtype=np.float64)
    spec_to_pidx = np.array([pid_to_idx[p] for p in samples["bootstrap_cluster"]], dtype=np.int64)

    y = samples["outcome_ibd"].to_numpy(dtype=np.int64)
    py = people["outcome_ibd"].to_numpy(dtype=np.int64)
    sw_all = pw_all[:, spec_to_pidx]
    equal_counts = np.all(n_j_per_spec == n_j_per_spec[0])
    fw_all = sw_all if equal_counts else sw_all / n_j_per_spec[None, :]

    run_ids = sorted(declaration["expected_runs"])
    prob_mat = (
        frame.pivot(index="split", columns="sample_id", values="probability")
        .reindex(index=run_ids, columns=samples["sample_id"])
        .to_numpy(dtype=np.float64)
    )

    # Exact-rational probability aggregation (single binary64 rounding per averaging step)
    p_bar = exact_mean_matrix_rows(prob_mat)
    q_runs = np.vstack([exact_group_means(prob_mat[r], groups) for r in range(len(run_ids))])
    q_bar = exact_group_means(p_bar, groups)

    requested_objects = [r["object"] for r in declaration["rules"]]
    requested_metrics = list(declaration["metrics"])

    def mean_over_runs(eval_fn, mat_ref: np.ndarray):
        if len(run_ids) > 1 and np.all(mat_ref == mat_ref[0:1]):
            pr0 = eval_fn(0)
            return {m: pr0[m].copy() for m in requested_metrics}
        per_run = [eval_fn(r) for r in range(len(run_ids))]
        return {m: np.mean([pr[m] for pr in per_run], axis=0) for m in requested_metrics}

    scores_by_obj: dict[str, dict[str, np.ndarray]] = {}
    if "A" in requested_objects:
        scores_by_obj["A"] = mean_over_runs(lambda r: score_vectorized_draws(y, prob_mat[r], sw_all), prob_mat)
    if "E" in requested_objects:
        scores_by_obj["E"] = mean_over_runs(lambda r: score_vectorized_draws(y, prob_mat[r], fw_all), prob_mat)
    if "C" in requested_objects:
        scores_by_obj["C"] = mean_over_runs(lambda r: score_vectorized_draws(py, q_runs[r], pw_all), q_runs)
    if "B" in requested_objects:
        scores_by_obj["B"] = score_vectorized_draws(y, p_bar, sw_all)
    if "E_B" in requested_objects:
        scores_by_obj["E_B"] = score_vectorized_draws(y, p_bar, fw_all)
    if "D" in requested_objects:
        scores_by_obj["D"] = score_vectorized_draws(py, q_bar, pw_all)

    jk_by_obj = None
    if declaration["interval"] == "bca_95":
        # Standard leave-one-participant-out jackknife acceleration (matched to unstratified cluster resampling;
        # under class-stratified bootstrap weights, standard LOO serves as an unstratified jackknife approximation).
        if int((py == 1).sum()) < 2 or int((py == 0).sum()) < 2:
            raise ValueError(
                "bca_95 requires at least 2 positive and 2 negative eligible participants for finite jackknife (Rule 6)"
            )
        u = len(people)
        pw_jk = np.ones((u, u), dtype=np.float64) - np.eye(u, dtype=np.float64)
        sw_jk = pw_jk[:, spec_to_pidx]
        fw_jk = sw_jk if equal_counts else sw_jk / n_j_per_spec[None, :]
        jk_by_obj = {}
        if "A" in requested_objects:
            jk_by_obj["A"] = mean_over_runs(lambda r: score_vectorized_draws(y, prob_mat[r], sw_jk), prob_mat)
        if "E" in requested_objects:
            jk_by_obj["E"] = mean_over_runs(lambda r: score_vectorized_draws(y, prob_mat[r], fw_jk), prob_mat)
        if "C" in requested_objects:
            jk_by_obj["C"] = mean_over_runs(lambda r: score_vectorized_draws(py, q_runs[r], pw_jk), q_runs)
        if "B" in requested_objects:
            jk_by_obj["B"] = score_vectorized_draws(y, p_bar, sw_jk)
        if "E_B" in requested_objects:
            jk_by_obj["E_B"] = score_vectorized_draws(y, p_bar, fw_jk)
        if "D" in requested_objects:
            jk_by_obj["D"] = score_vectorized_draws(py, q_bar, pw_jk)

    return scores_by_obj, jk_by_obj


def _canonical_leader_sets(oriented_mat: np.ndarray, sorted_models: list[str]) -> list[frozenset[str]]:
    """Return exact tie-aware leader sets at tolerance NEAR_ZERO_TOL, invariant to input model order."""
    best = np.max(oriented_mat, axis=0)
    is_leader = (best[None, :] - oriented_mat) <= NEAR_ZERO_TOL
    n_cols = oriented_mat.shape[1]
    return [
        frozenset(sorted_models[i] for i in np.flatnonzero(is_leader[:, col]))
        for col in range(n_cols)
    ]


def _format_leader_set(lset: frozenset[str]) -> str:
    return "|".join(sorted(lset))


def evaluate(
    declaration: dict,
    records: pd.DataFrame,
    weights: pd.DataFrame,
    order: pd.DataFrame | None = None,
    n_rejected_generation_draws: int | None = None,
    *,
    weights_manifest: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate a single-model or multi-model declaration and return (scores_df, contrasts_df)."""
    scores_df, contrasts_df, _ = evaluate_full(
        declaration,
        records,
        weights,
        order,
        n_rejected_generation_draws=n_rejected_generation_draws,
        weights_manifest=weights_manifest,
    )
    return scores_df, contrasts_df


def evaluate_full(
    declaration: dict,
    records: pd.DataFrame,
    weights: pd.DataFrame,
    order: pd.DataFrame | None = None,
    n_rejected_generation_draws: int | None = None,
    *,
    weights_manifest: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate declaration returning (scores_df, contrasts_df, rankings_df)."""
    validate_declaration(declaration)
    models = _declared_models(declaration)

    frames_by_model, ref_samples, ref_people = _collect_panels(declaration, records, order)

    pid_list = ref_people["bootstrap_cluster"].tolist()
    py = ref_people["outcome_ibd"].to_numpy(dtype=np.int64)
    pw_all, valid_count, rejected_count = validate_weights_and_extract(weights, declaration, pid_list, py, weights_manifest)
    n_rejected_generation_draws = _generation_rejections(weights, weights_manifest, n_rejected_generation_draws)

    # Complete-target prevalences for specimen-weighted (A, B) vs participant-weighted (C, D, E, E_B) objects
    pi_specimen = float(ref_samples["outcome_ibd"].mean())
    pi_participant = float(ref_people["outcome_ibd"].mean())

    requested_metrics = list(declaration["metrics"])
    requested_objects = [r["object"] for r in declaration["rules"]]
    score_rows, contrast_rows = [], []
    all_draw_arrays: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    all_jk_arrays: dict[str, dict[str, dict[str, np.ndarray]] | None] = {}
    task = _task_fields(declaration, py)

    for m_name in models:
        scores_by_obj, jk_by_obj = _score_single_model_arrays(
            declaration, frames_by_model[m_name], pw_all, ref_samples, ref_people
        )
        all_draw_arrays[m_name] = scores_by_obj
        all_jk_arrays[m_name] = jk_by_obj

        common = {
            **task,
            "schema_version": declaration["schema_version"],
            "direction": declaration["direction"],
            "model": m_name,
            "upstream_run_semantics": declaration["upstream_run_semantics"],
            "eligibility": declaration["eligibility"],
            "n_specimens": int(len(ref_samples)),
            "n_participants": int(len(ref_people)),
            "n_runs": int(len(declaration["expected_runs"])),
            "expected_draws": int(declaration["expected_draws"]),
            "accepted_draws": valid_count,
            "n_rejected_one_class_draws": rejected_count,
            "n_rejected_generation_draws": (
                n_rejected_generation_draws if n_rejected_generation_draws is not None else pd.NA
            ),
        }

        for rule in declaration["rules"]:
            obj = rule["object"]
            obj_pi = pi_specimen if rule["target_weighting"] == "equal_specimens" else pi_participant
            obj_bs_ref = obj_pi * (1.0 - obj_pi)
            for m in requested_metrics:
                jk_v = jk_by_obj[obj][m] if jk_by_obj is not None else None
                pt, bmean, lo, hi, _ = summarize_interval(scores_by_obj[obj][m], declaration["interval"], jk_v)
                score_rows.append(
                    {
                        **common,
                        **rule,
                        "weighted_prevalence": obj_pi,
                        "constant_brier_baseline": obj_bs_ref,
                        "metric": m,
                        "point": pt,
                        "bootstrap_mean": bmean,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )

        for left, right in CANONICAL_PAIRS:
            if left in scores_by_obj and right in scores_by_obj:
                for m in requested_metrics:
                    diff_v = scores_by_obj[left][m] - scores_by_obj[right][m]
                    jk_v = (jk_by_obj[left][m] - jk_by_obj[right][m]) if jk_by_obj is not None else None
                    pt, bmean, lo, hi, excl0 = summarize_interval(diff_v, declaration["interval"], jk_v)
                    contrast_rows.append(
                        {
                            **common,
                            "left_object": left,
                            "right_object": right,
                            "contrast": f"{left}_minus_{right}",
                            "metric": m,
                            "point": pt,
                            "bootstrap_mean": bmean,
                            "ci_low": lo,
                            "ci_high": hi,
                            "ci_excludes_zero": excl0,
                        }
                    )

    # Permutation-invariant tie-aware multi-model ranking audit with top-2 margin 95% CIs and Delta_DID
    ranking_rows = []
    if len(models) >= 2:
        sorted_models = sorted(models)
        rank_metrics = [m for m in CORE_RANKING_METRICS if m in requested_metrics]
        if not rank_metrics:
            rank_metrics = list(requested_metrics)

        for r_metric in rank_metrics:
            sign = -1.0 if r_metric in MINIMIZE_METRICS else 1.0
            oriented_by_obj: dict[str, np.ndarray] = {}
            jk_oriented_by_obj: dict[str, np.ndarray | None] = {}
            leader_info: dict[str, tuple[frozenset[str], list[frozenset[str]], int, int]] = {}

            for obj in requested_objects:
                mat = sign * np.vstack([all_draw_arrays[m][obj][r_metric] for m in sorted_models])  # (M, 1 + B)
                oriented_by_obj[obj] = mat
                if declaration["interval"] == "bca_95":
                    jk_oriented_by_obj[obj] = sign * np.vstack(
                        [all_jk_arrays[m][obj][r_metric] for m in sorted_models]
                    )
                else:
                    jk_oriented_by_obj[obj] = None

                lsets = _canonical_leader_sets(mat, sorted_models)
                plug_set = lsets[0]
                boot_sets = lsets[1:]
                # Canonical plug-in ordering strictly aligned with NEAR_ZERO_TOL leader sets
                # (avoiding decimal-rounding boundary discontinuities while preserving alphabetical tie-breaks).
                plug_vals = mat[:, 0]
                in_leader = sorted(
                    [i for i in range(len(sorted_models)) if sorted_models[i] in plug_set],
                    key=lambda i: sorted_models[i],
                )
                rem = [i for i in range(len(sorted_models)) if sorted_models[i] not in plug_set]
                rem_ordered: list[int] = []
                while rem:
                    best_rem = max(float(plug_vals[i]) for i in rem)
                    band = sorted(
                        [i for i in rem if (best_rem - float(plug_vals[i])) <= NEAR_ZERO_TOL],
                        key=lambda i: sorted_models[i],
                    )
                    rem_ordered.extend(band)
                    band_set = set(band)
                    rem = [i for i in rem if i not in band_set]
                plug_order = in_leader + rem_ordered
                top1_idx, top2_idx = plug_order[0], plug_order[1]
                margin_vec = mat[top1_idx] - mat[top2_idx]
                jk_margin = (
                    (jk_oriented_by_obj[obj][top1_idx] - jk_oriented_by_obj[obj][top2_idx])
                    if jk_oriented_by_obj[obj] is not None
                    else None
                )
                m_pt, _, m_lo, m_hi, m_excl0 = summarize_interval(margin_vec, declaration["interval"], jk_margin)
                instab = float(np.mean([bs != plug_set for bs in boot_sets]))
                tie_rate = float(np.mean([len(bs) > 1 for bs in boot_sets]))
                leader_info[obj] = (plug_set, boot_sets, top1_idx, top2_idx)

                ranking_rows.append(
                    {
                        **task,
                        "direction": declaration["direction"],
                        "eligibility": declaration["eligibility"],
                        "metric": r_metric,
                        "analysis_type": "within_object_instability_baseline",
                        "object_or_contrast": obj,
                        "plugin_leader": _format_leader_set(plug_set),
                        "plugin_runner_up": sorted_models[top2_idx],
                        "plugin_top2_margin": m_pt,
                        "plugin_top2_margin_ci_low": m_lo,
                        "plugin_top2_margin_ci_high": m_hi,
                        "plugin_top2_margin_ci_excludes_zero": m_excl0,
                        "turnover_or_instability_rate": instab,
                        "boot_tie_rate": tie_rate,
                        "plugin_leader_flipped": False,
                        "did_top2_pair": "",
                        "did_top2_point": np.nan,
                        "did_top2_ci_low": np.nan,
                        "did_top2_ci_high": np.nan,
                        "did_top2_ci_excludes_zero": False,
                        "n_models": len(sorted_models),
                        "accepted_draws": valid_count,
                    }
                )

            for left, right in CANONICAL_PAIRS:
                if left in leader_info and right in leader_info:
                    l_plug, l_boot, _, _ = leader_info[left]
                    r_plug, r_boot, r_top1, r_top2 = leader_info[right]
                    turnover = float(np.mean([lb != rb for lb, rb in zip(l_boot, r_boot)]))
                    tie_either = float(np.mean([(len(lb) > 1 or len(rb) > 1) for lb, rb in zip(l_boot, r_boot)]))
                    # Paired difference-in-differences for reference object's plug-in top-1 vs top-2
                    did_vec = (oriented_by_obj[left][r_top1] - oriented_by_obj[left][r_top2]) - (
                        oriented_by_obj[right][r_top1] - oriented_by_obj[right][r_top2]
                    )
                    if jk_oriented_by_obj[left] is not None and jk_oriented_by_obj[right] is not None:
                        jk_did = (jk_oriented_by_obj[left][r_top1] - jk_oriented_by_obj[left][r_top2]) - (
                            jk_oriented_by_obj[right][r_top1] - jk_oriented_by_obj[right][r_top2]
                        )
                    else:
                        jk_did = None
                    d_pt, _, d_lo, d_hi, d_excl0 = summarize_interval(did_vec, declaration["interval"], jk_did)
                    ranking_rows.append(
                        {
                            **task,
                            "direction": declaration["direction"],
                            "eligibility": declaration["eligibility"],
                            "metric": r_metric,
                            "analysis_type": "cross_object_leader_turnover",
                            "object_or_contrast": f"{left}_vs_{right}",
                            "plugin_leader": f"{_format_leader_set(r_plug)} -> {_format_leader_set(l_plug)}",
                            "plugin_runner_up": "",
                            "plugin_top2_margin": np.nan,
                            "plugin_top2_margin_ci_low": np.nan,
                            "plugin_top2_margin_ci_high": np.nan,
                            "plugin_top2_margin_ci_excludes_zero": False,
                            "turnover_or_instability_rate": turnover,
                            "boot_tie_rate": tie_either,
                            "plugin_leader_flipped": bool(l_plug != r_plug),
                            "did_top2_pair": f"{sorted_models[r_top1]}_minus_{sorted_models[r_top2]}",
                            "did_top2_point": d_pt,
                            "did_top2_ci_low": d_lo,
                            "did_top2_ci_high": d_hi,
                            "did_top2_ci_excludes_zero": d_excl0,
                            "n_models": len(sorted_models),
                            "accepted_draws": valid_count,
                        }
                    )

    return pd.DataFrame(score_rows), pd.DataFrame(contrast_rows), pd.DataFrame(ranking_rows)


def _validate_cross_window_declarations(declaration: dict, baseline_declaration: dict) -> list[str]:
    """Validate structural compatibility between two window declarations (Rule 6)."""
    validate_declaration(declaration)
    validate_declaration(baseline_declaration)
    if _declared_models(declaration) != _declared_models(baseline_declaration):
        raise ValueError("Cross-window declarations must specify identical model lists (Rule 6)")
    for key in (
        "direction",
        "target",
        "endpoint",
        "positive_class",
        "positive_label",
        "label_policy",
        "upstream_run_semantics",
        "expected_draws",
        "min_valid_draws",
        "interval",
    ):
        if declaration[key] != baseline_declaration[key]:
            raise ValueError(f"Cross-window declarations disagree on '{key}' (Rule 6)")
    if sorted(declaration["expected_runs"]) != sorted(baseline_declaration["expected_runs"]):
        raise ValueError("Cross-window declarations disagree on 'expected_runs' (Rule 6)")
    shared_metrics = [m for m in declaration["metrics"] if m in baseline_declaration["metrics"]]
    if not shared_metrics:
        raise ValueError("Cross-window declarations share no common declared metrics (Rule 6)")
    shared_objects = {r["object"] for r in declaration["rules"]} & {
        r["object"] for r in baseline_declaration["rules"]
    }
    if not any({mean, eqp} <= shared_objects for mean, eqp, _ in WINDOW_PATHS):
        raise ValueError(
            "Cross-window decomposition requires objects ('C', 'E') and/or ('D', 'E_B') in both declarations (Rule 6)"
        )
    return shared_metrics


def evaluate_window_contrasts(
    declaration: dict,
    baseline_declaration: dict,
    records: pd.DataFrame,
    weights: pd.DataFrame,
    order: pd.DataFrame | None,
    n_rejected_generation_draws: int | None = None,
    *,
    weights_manifest: dict | None = None,
) -> pd.DataFrame:
    """Evaluate paired cross-window estimand decomposition on shared participant-cluster draws.

    For two declarations sharing the same target participant roster and bootstrap multiplicities,
    decomposes participant-level shifts across windows (w_1 vs w_0) into follow-up score shift
    and within-participant averaging shift along run-averaged (C, E) and ensemble (D, E_B) paths:
      C(w_1) - C(w_0) = [E(w_1) - E(w_0)] + ([C(w_1) - E(w_1)] - [C(w_0) - E(w_0)]),
    where C(w_0) - E(w_0) == 0 identically whenever baseline w_0 is single-visit (earliest_retained).
    """
    if order is None:
        raise ValueError("Cross-window contrast evaluation requires specimen-order table (--order) (Rule 5)")
    shared_metrics = _validate_cross_window_declarations(declaration, baseline_declaration)
    models = _declared_models(declaration)

    cur_frames, cur_samples, cur_people = _collect_panels(declaration, records, order)
    base_frames, base_samples, base_people = _collect_panels(baseline_declaration, records, order)
    if not cur_people.equals(base_people):
        raise ValueError(
            "Cross-window contrast requires identical eligible target participant sets across windows "
            f"({len(cur_people)} vs {len(base_people)}); restrict to a common participant roster first (Rule 7)"
        )

    pid_list = cur_people["bootstrap_cluster"].tolist()
    py = cur_people["outcome_ibd"].to_numpy(dtype=np.int64)
    pw_all, valid_count, rejected_count = validate_weights_and_extract(weights, declaration, pid_list, py, weights_manifest)
    n_rejected_generation_draws = _generation_rejections(weights, weights_manifest, n_rejected_generation_draws)

    cur_label = (
        f"{declaration['eligibility']}_{declaration['calendar_window_days']}d"
        if declaration["eligibility"] == "within_days_k"
        else declaration["eligibility"]
    )
    base_label = (
        f"{baseline_declaration['eligibility']}_{baseline_declaration['calendar_window_days']}d"
        if baseline_declaration["eligibility"] == "within_days_k"
        else baseline_declaration["eligibility"]
    )

    rows = []
    for m_name in models:
        sc_cur, jk_cur = _score_single_model_arrays(
            declaration, cur_frames[m_name], pw_all, cur_samples, cur_people
        )
        sc_base, jk_base = _score_single_model_arrays(
            baseline_declaration, base_frames[m_name], pw_all, base_samples, base_people
        )

        common = {
            **_task_fields(declaration, py),
            "baseline_calendar_window_days": baseline_declaration.get("calendar_window_days"),
            "schema_version": declaration["schema_version"],
            "direction": declaration["direction"],
            "model": m_name,
            "upstream_run_semantics": declaration["upstream_run_semantics"],
            "window_eligibility": cur_label,
            "baseline_eligibility": base_label,
            "n_specimens_window": int(len(cur_samples)),
            "n_specimens_baseline": int(len(base_samples)),
            "n_participants": int(len(cur_people)),
            "n_runs": int(len(declaration["expected_runs"])),
            "expected_draws": int(declaration["expected_draws"]),
            "accepted_draws": valid_count,
            "n_rejected_one_class_draws": rejected_count,
            "n_rejected_generation_draws": (
                n_rejected_generation_draws if n_rejected_generation_draws is not None else pd.NA
            ),
        }

        for obj_mean, obj_eqp, path_name in WINDOW_PATHS:
            if (
                obj_mean in sc_cur
                and obj_eqp in sc_cur
                and obj_mean in sc_base
                and obj_eqp in sc_base
            ):
                for metric in shared_metrics:
                    c_cur = sc_cur[obj_mean][metric]
                    e_cur = sc_cur[obj_eqp][metric]
                    c_base = sc_base[obj_mean][metric]
                    e_base = sc_base[obj_eqp][metric]

                    terms = [
                        (f"{obj_mean}_window_minus_{obj_mean}_baseline", c_cur - c_base),
                        (f"{obj_eqp}_window_minus_{obj_eqp}_baseline", e_cur - e_base),
                        (f"{obj_mean}_window_minus_{obj_eqp}_window", c_cur - e_cur),
                        (f"{obj_mean}_baseline_minus_{obj_eqp}_baseline", c_base - e_base),
                        (f"net_averaging_{obj_mean}_minus_{obj_eqp}", (c_cur - e_cur) - (c_base - e_base)),
                    ]
                    jk_terms = {}
                    if jk_cur is not None and jk_base is not None:
                        jc_cur = jk_cur[obj_mean][metric]
                        je_cur = jk_cur[obj_eqp][metric]
                        jc_base = jk_base[obj_mean][metric]
                        je_base = jk_base[obj_eqp][metric]
                        jk_terms = {
                            f"{obj_mean}_window_minus_{obj_mean}_baseline": jc_cur - jc_base,
                            f"{obj_eqp}_window_minus_{obj_eqp}_baseline": je_cur - je_base,
                            f"{obj_mean}_window_minus_{obj_eqp}_window": jc_cur - je_cur,
                            f"{obj_mean}_baseline_minus_{obj_eqp}_baseline": jc_base - je_base,
                            f"net_averaging_{obj_mean}_minus_{obj_eqp}": (jc_cur - je_cur) - (jc_base - je_base),
                        }

                    for contrast_name, arr in terms:
                        pt, bmean, lo, hi, excl0 = summarize_interval(
                            arr, declaration["interval"], jk_terms.get(contrast_name)
                        )
                        rows.append(
                            {
                                **common,
                                "path": path_name,
                                "contrast": contrast_name,
                                "metric": metric,
                                "point": pt,
                                "bootstrap_mean": bmean,
                                "ci_low": lo,
                                "ci_high": hi,
                                "ci_excludes_zero": excl0,
                            }
                        )

    return pd.DataFrame(rows)


def _prepare_outputs(parser: argparse.ArgumentParser, *paths: Path) -> None:
    """Check destinations before writing any of the paired outputs."""
    targets = [path.resolve() for path in paths]
    for i, path in enumerate(targets):
        if path.is_dir() or any(parent in targets for parent in path.parents):
            parser.error(f"output path is a directory or needed as one: {path}")
        if path in targets[:i] or (path.exists() and any(p.exists() and p.samefile(path) for p in targets[:i])):
            parser.error(f"output paths must be distinct: {path}")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declaration", type=Path, required=True, help="EstiScore JSON declaration path.")
    parser.add_argument(
        "--baseline-declaration",
        type=Path,
        default=None,
        help="Optional baseline-window JSON declaration for paired cross-window decomposition.",
    )
    parser.add_argument("--predictions", type=Path, required=True, help="Supplied upstream prediction registry CSV.")
    parser.add_argument("--weights", type=Path, required=True, help="Shared participant-cluster weights CSV.")
    parser.add_argument(
        "--weights-manifest",
        type=Path,
        default=None,
        help="Optional weights manifest JSON for SHA-256 verification and generation-stage rejected-draw tracking.",
    )
    parser.add_argument("--order", type=Path, default=None,
                        help="Specimen ordering CSV (required for restricted eligibility or cross-window comparisons).")
    parser.add_argument("--validate-only", action="store_true", help="Run Rules 1-7 pre-scoring validation and exit.")
    parser.add_argument("--output", "--out", dest="output", type=Path, default=None, help="Output scores CSV path.")
    parser.add_argument("--contrasts-output", type=Path, default=None, help="Output contrasts CSV path.")
    parser.add_argument("--ranking-output", type=Path, default=None, help="Optional multi-model leader-turnover CSV path.")
    parser.add_argument(
        "--window-contrasts-output",
        type=Path,
        default=None,
        help="Optional cross-window decomposition CSV path when --baseline-declaration is supplied.",
    )
    args = parser.parse_args()
    if args.window_contrasts_output is not None and args.baseline_declaration is None:
        parser.error("--window-contrasts-output requires --baseline-declaration")

    decl = json.loads(args.declaration.read_text(encoding="utf-8"), parse_float=Decimal)
    base_decl = (
        json.loads(args.baseline_declaration.read_text(encoding="utf-8"), parse_float=Decimal)
        if args.baseline_declaration is not None
        else None
    )
    preds_df = read_table(args.predictions)
    weights_df = read_table(args.weights)
    order_df = read_table(args.order) if args.order is not None else None

    gen_rejected = manifest = None
    if args.weights_manifest is not None:
        manifest = json.loads(args.weights_manifest.read_text(encoding="utf-8"), parse_float=Decimal)
        gen_rejected = _verify_weights_manifest(args.weights, manifest)

    design = dict(n_rejected_generation_draws=gen_rejected, weights_manifest=manifest)
    if args.validate_only:
        summary = validate_inputs(decl, preds_df, weights_df, order_df, **design)
        if base_decl is not None:
            if order_df is None:
                raise ValueError("Cross-window contrast evaluation requires specimen-order table (--order) (Rule 5)")
            _validate_cross_window_declarations(decl, base_decl)
            base_summary = validate_inputs(base_decl, preds_df, weights_df, order_df, **design)
            if summary["n_participants"] != base_summary["n_participants"]:
                raise ValueError("Cross-window contrast requires identical eligible target participant sets (Rule 7)")
            summary["baseline_eligibility"] = base_summary["eligibility"]
            summary["baseline_calendar_window_days"] = base_summary["calendar_window_days"]
            summary["baseline_n_specimens"] = base_summary["n_specimens"]
        print(metadata_json(summary))
        return

    if args.output is None:
        parser.error("--output is required unless --validate-only is specified")

    # Finish the paired evaluation before writing any single-window results.
    if base_decl is not None:
        win_contrasts = evaluate_window_contrasts(
            decl,
            base_decl,
            preds_df,
            weights_df,
            order_df,
            **design,
        )
    scores, contrasts, rankings = evaluate_full(
        decl,
        preds_df,
        weights_df,
        order_df,
        **design,
    )
    out_con = args.contrasts_output or args.output.with_name(args.output.stem + "_contrasts.csv")
    outputs = [(args.output, scores), (out_con, contrasts)]
    if not rankings.empty:
        out_rank = args.ranking_output or args.output.with_name(args.output.stem + "_rankings.csv")
        outputs.append((out_rank, rankings))
    if base_decl is not None:
        out_win = args.window_contrasts_output or args.output.with_name(args.output.stem + "_window_contrasts.csv")
        outputs.append((out_win, win_contrasts))
    _prepare_outputs(parser, *(path for path, _ in outputs))
    for path, table in outputs:
        table.to_csv(path, index=False)


if __name__ == "__main__":
    main()
