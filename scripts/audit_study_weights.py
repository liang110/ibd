"""Validate the S10a participant archive, build S10b and optionally reproduce S17a,b."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import estiscore as score

B = 2000
MODELS = ["logistic_l2", "elastic_net", "linear_svm", "random_forest", "xgboost", "shallow_mlp_es_off"]
OBJECTS = ["A", "E", "C", "B", "E_B", "D"]
METRICS = ["roc_auc", "average_precision", "ap_skill_normalized", "ap_std_05", "brier"]
PAIRS = [("E", "A"), ("C", "E"), ("C", "A"), ("D", "A")]
S10A = "Supplementary_Table_S10a_input_manifest.csv"
S10B = "Supplementary_Table_S10b_weight_layout.csv"
S17A = "Supplementary_Table_S17a_subtype_CD_vs_UC_stratified_2000.csv"
S17B = "Supplementary_Table_S17b_subtype_CD_vs_UC_leaders_2000.csv"
REGISTRY = "master_prediction_registry.csv.gz"
WEIGHTS = "master_shared_weights_2000.csv.gz"
DEMO = "weights_hmp2_full_2000.csv.gz"
DEMO_SCOPE = "NielsenESP_to_HMP2_full"
CROSSWALK = "all_cohorts_subtype_crosswalk.csv"
PERSON = "bootstrap_cluster"
LABEL = "outcome_ibd"
SAMPLE = "sample_id"
RUNS = list(range(1, 11))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_archive(path, manifest, name):
    """Only S10a-authenticated study inputs qualify for positive-count expansion."""
    row = manifest.loc[name]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256, f"{name} SHA-256 mismatch")
    frame = pd.read_csv(path, keep_default_na=False, float_precision="round_trip",
                        dtype={PERSON: str, SAMPLE: str, "participant_id": str, "direction": str})
    require(len(frame) == int(row.records), f"{name} record count mismatch")
    return frame


def validate_registry(frame):
    key = ["direction", "model", "split", SAMPLE]
    require(not frame.duplicated(key).any(), "Duplicate prediction key")
    require(frame.probability.between(0, 1).all() and frame[LABEL].isin([0, 1]).all(),
            "Invalid probability or label")
    require(frame[SAMPLE].str.strip().ne("").all() and frame[PERSON].str.strip().ne("").all(),
            "Blank specimen or participant identifier")
    links = frame[[SAMPLE, PERSON, LABEL]].drop_duplicates()
    require(links[SAMPLE].is_unique, "Inconsistent specimen links")
    expected = set(MODELS + ["prevalence_baseline", "shallow_mlp_es_on"])
    require(frame.direction.nunique() == 13, "Unexpected number of registry directions")
    for direction, group in frame.groupby("direction"):
        require(set(group.model) == expected and set(group.split) == set(RUNS)
                and len(group) == group[SAMPLE].nunique() * len(expected) * len(RUNS),
                f"Incomplete prediction grid in {direction}")
        require(group.groupby(PERSON)[LABEL].nunique().eq(1).all()
                and group.groupby(PERSON).origin.nunique().eq(1).all(), f"Inconsistent roster in {direction}")
    return links


def align_subtypes(links, crosswalk):
    require(crosswalk[SAMPLE].is_unique and set(crosswalk[SAMPLE]) == set(links[SAMPLE]),
            "Subtype crosswalk must cover the specimen roster exactly once")
    joined = links.merge(crosswalk, on=SAMPLE, suffixes=("", "_cross"), validate="one_to_one")
    require((joined[PERSON] == joined.participant_id).all()
            and (joined[LABEL] == joined.outcome_ibd_cross).all(), "Crosswalk participant or outcome mismatch")
    require(joined.subtype.isin(["CD", "UC", "Control"]).all()
            and joined.subtype.eq("Control").eq(joined[LABEL].eq(0)).all()
            and joined.groupby(PERSON).subtype.nunique().eq(1).all(), "Inconsistent subtype")
    return joined.set_index(SAMPLE).subtype


def scope_map(registry):
    scopes = {}
    for direction in sorted(registry.direction.unique()):
        scopes[direction] = (direction, "all")
        if direction.endswith("_to_NielsenHB_2014"):
            scopes[direction + "__ESP"] = (direction, "ESP")
    require(len(scopes) == 16, "Expected 13 registry directions and three Spain-only targets")
    return scopes


def expand_positive(rows, roster, draws=B):
    """Check the roster and all margins before constructing the dense participant matrix."""
    require(roster.is_unique and set(rows[PERSON]) == set(roster), "Unexpected participant roster")
    require(not rows.duplicated(["replicate", PERSON]).any(), "Duplicate replicate and participant")
    require(set(rows.replicate) == set(range(draws)), "Unexpected replicate IDs")
    w = rows.weight.to_numpy(dtype=float)
    require(np.isfinite(w).all() and (w > 0).all() and (w == np.floor(w)).all(),
            "Expected positive integer counts")
    require(rows.groupby("replicate").weight.sum().eq(len(roster)).all(),
            "Positive counts must sum to the full scope size in every draw")
    return (rows.pivot(index="replicate", columns=PERSON, values="weight")
            .reindex(index=range(draws), columns=roster).fillna(0).astype(np.int64))


def long_weights(scope, matrix):
    return pd.DataFrame({"direction": scope, "replicate": np.repeat(matrix.index, len(matrix.columns)),
                         PERSON: np.tile(matrix.columns, len(matrix)), "weight": matrix.to_numpy().ravel()})


def check_dense(scope, dense, people, draws=B):
    declaration = dict(direction=scope, expected_draws=draws, min_valid_draws=draws)
    return score.validate_weights_and_extract(dense, declaration, people[PERSON].tolist(),
                                              people[LABEL].to_numpy(dtype=int))


def restrict_draws(matrix, people):
    """Restrict columns of validated parent draws. Retain paired draws with both classes."""
    counts = matrix.loc[:, people[PERSON]].to_numpy()
    case = people[LABEL].to_numpy() == 1
    n1, n0 = counts[:, case].sum(axis=1), counts[:, ~case].sum(axis=1)
    valid = (n1 > 0) & (n0 > 0)
    require(valid.any(), "No two-class draws for this subset")
    weights = np.vstack([np.ones(len(people)), counts[valid]])
    return weights, int((~valid).sum()), n1[valid], n0[valid]


def span(values):
    return f"{int(values.min())} to {int(values.max())}"


def direct_d_auc(frame, samples, people, weights):
    """Independent D AUROC via weighted case-control pairs and exact probability means."""
    from fractions import Fraction

    def mean(values):
        return float(sum(map(Fraction.from_float, map(float, values))) / len(values))

    by_specimen = frame.groupby(SAMPLE, sort=False).probability.agg(mean)
    p = samples[SAMPLE].map(by_specimen).groupby(samples[PERSON]).agg(mean).loc[people[PERSON]].to_numpy()
    case = people[LABEL].to_numpy() == 1
    delta = p[case, None] - p[None, ~case]
    kernel = (delta > 0) + 0.5 * (delta == 0)
    w1, w0 = weights[:, case], weights[:, ~case]
    return ((w1 @ kernel) * w0).sum(axis=1) / (w1.sum(axis=1) * w0.sum(axis=1))


def leader_rows(scores, base, use_sets=True):
    leaders = {}
    for obj in ["A", "C", "D"]:
        auc = np.vstack([scores[m][obj]["roc_auc"] for m in MODELS])
        if use_sets:
            leaders[obj] = np.array([score._format_leader_set(s)
                                     for s in score._canonical_leader_sets(auc, MODELS)])
        else:
            leaders[obj] = np.array(MODELS)[np.argmax(auc, axis=0)]
    a = leaders["A"]
    for obj in ["C", "D"]:
        other = leaders[obj]
        yield dict(**base, contrast=f"{obj}_vs_A", leader_right=a[0], leader_left=other[0],
                   plugin_flipped=a[0] != other[0], turnover_rate=np.mean(a[1:] != other[1:]),
                   within_right_instability=np.mean(a[1:] != a[0]),
                   within_left_instability=np.mean(other[1:] != other[0]))


def subtype_scores(panel, samples, matrix, scope, subtype):
    selected = samples.loc[samples.subtype.isin([subtype, "Control"])].reset_index(drop=True)
    people = selected[[PERSON, LABEL]].drop_duplicates().reset_index(drop=True)
    weights, rejected, n1, n0 = restrict_draws(matrix, people)
    info = dict(scope=scope, subtype=f"{subtype}_vs_Control", n_cases_participants=int(people[LABEL].sum()),
                n_controls_participants=int((1 - people[LABEL]).sum()))
    counts = dict(accepted_draws=len(weights) - 1, n_rejected_one_class_draws=rejected)
    detail = dict(**info, n_specimens=len(selected), **counts)
    declaration = dict(expected_runs=RUNS, interval="percentile_95", metrics=METRICS,
                       rules=[{"object": obj} for obj in OBJECTS])
    scores = {}
    rows = []
    panel = panel.loc[panel[SAMPLE].isin(selected[SAMPLE])]
    for model in MODELS:
        frame = panel.loc[panel.model == model]
        obj, _ = score._score_single_model_arrays(declaration, frame, weights, selected, people)
        np.testing.assert_allclose(obj["D"]["roc_auc"], direct_d_auc(frame, selected, people, weights),
                                   rtol=0, atol=1e-14)
        scores[model] = obj
        vectors = [(name, metric, obj[name][metric], False) for name in OBJECTS for metric in METRICS]
        vectors.extend((f"{left}_minus_{right}", metric, obj[left][metric] - obj[right][metric], True)
                       for left, right in PAIRS for metric in ("roc_auc", "ap_std_05"))
        for name, metric, vector, contrast in vectors:
            pt, _, low, high, excl = score.summarize_interval(vector, "percentile_95")
            rows.append(dict(**detail, model=model, object_or_contrast=name, metric=metric,
                             point=pt, ci_low=low, ci_high=high, ci_excludes_zero=excl if contrast else np.nan))
    base = {**info, **counts}
    audit = dict(**detail, case_mass=span(n1), control_mass=span(n0), total_mass=span(n1 + n0))
    return rows, list(leader_rows(scores, base)), list(leader_rows(scores, base, False)), audit


def compare(actual, path, keys, numeric):
    expected = pd.read_csv(path, float_precision="round_trip")
    a = actual.set_index(keys, verify_integrity=True).sort_index()
    b = expected.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(a.drop(columns=numeric), b.drop(columns=numeric), check_dtype=False)
    if numeric:
        np.testing.assert_allclose(a[numeric], b[numeric], atol=1e-12, rtol=0)
        print(path.name, len(a), "rows. Maximum absolute difference", float((a[numeric] - b[numeric]).abs().max().max()))
    else:
        print(path.name, len(a), "rows verified.")


def run(ssot, output, tables, crosswalk=None, verify=None, dense_dir=None, first_max=False):
    manifest = pd.read_csv(tables / S10A).set_index("file", verify_integrity=True)
    reg = read_archive(ssot / REGISTRY, manifest, REGISTRY)
    links = validate_registry(reg)
    weights = read_archive(ssot / WEIGHTS, manifest, WEIGHTS)
    demo = read_archive(tables.parent / "examples" / "cross_window_demo" / DEMO, manifest, DEMO)
    scopes = scope_map(reg)
    require(set(weights.direction) == set(scopes), "Weight keys disagree with evaluation scopes")
    require(set(demo.direction) == {DEMO_SCOPE}, "Unexpected example scope")
    if crosswalk is not None:
        reg["subtype"] = reg[SAMPLE].map(align_subtypes(links, read_archive(crosswalk, manifest, CROSSWALK)))
    output.mkdir(parents=True, exist_ok=True)
    if verify:
        require(output.resolve() != verify.resolve(), "Separate the output and comparison directories")
    if dense_dir:
        dense_dir.mkdir(parents=True, exist_ok=True)
    layout, scores, sets, first, audits = [], [], [], [], []
    unique = {}
    groups = weights.groupby("direction").indices
    for scope, (direction, origin) in scopes.items():
        panel = reg.loc[reg.direction.eq(direction)]
        if origin != "all":
            panel = panel.loc[panel.origin.eq(origin)]
        samples = panel.drop_duplicates(SAMPLE).sort_values([PERSON, SAMPLE])
        people = samples[[PERSON, LABEL]].drop_duplicates().reset_index(drop=True)
        rows = weights.iloc[groups[scope]]
        matrix = expand_positive(rows, pd.Index(people[PERSON]))
        dense = long_weights(scope, matrix)
        validated, accepted, rejected = check_dense(scope, dense, people)
        np.testing.assert_array_equal(validated[1:], matrix)
        if scope == DEMO_SCOPE:
            demo_weights, _, _ = check_dense(scope, demo, people)
            np.testing.assert_array_equal(demo_weights, validated)
            print("All", len(demo), "example cells agree with the archive.")
        if dense_dir:
            dense.to_csv(dense_dir / f"{scope}.csv.gz", index=False)
        # Equal labels, ordered participant IDs and counts identify the same draw set.
        digest = hashlib.sha256(matrix.to_numpy(dtype="<i8").tobytes()).digest()
        key = (tuple(people[PERSON]), tuple(people[LABEL]), digest)
        draw_set = unique.setdefault(key, len(unique) + 1)
        case_counts = matrix.to_numpy() @ people[LABEL].to_numpy()
        layout.append(dict(scope=scope, prediction_direction=direction, origin_filter=origin,
                           participants=len(people), specimens=len(samples), draw_set=draw_set,
                           design="Uniform participant bootstrap", archive="Positive counts only",
                           positive_rows=len(rows), zero_rows=len(dense) - len(rows), dense_rows=len(dense),
                           replicate_ids=f"0 to {B - 1}", draw_sum=len(people), case_mass=span(case_counts),
                           accepted_draws=accepted, rejected_draws=rejected,
                           S17="Restrict scope draws to subtype and controls"))
        if crosswalk is not None:
            for subtype in ("CD", "UC"):
                rows_a, rows_b, rows_first, audit = subtype_scores(panel, samples, matrix, scope, subtype)
                scores.extend(rows_a)
                sets.extend(rows_b)
                first.extend(rows_first)
                audits.append(audit)
        print(scope, "passed", flush=True)
    layout = pd.DataFrame(layout)
    layout.to_csv(output / S10B, index=False)
    print("Distinct draw sets", len(unique))
    print(layout[["participants", "positive_rows", "zero_rows", "dense_rows"]].sum().to_dict())
    if verify:
        compare(layout, verify / S10B, ["scope"], [])
    if crosswalk is None:
        return
    a, b, old = map(pd.DataFrame, (scores, sets, first))
    rates = ["turnover_rate", "within_right_instability", "within_left_instability"]
    print("Rows with rate differences between leader sets and first maximum", (b[rates] != old[rates]).sum().to_dict())
    selected = old if first_max else b
    a.to_csv(output / S17A, index=False)
    selected.to_csv(output / S17B, index=False)
    pd.DataFrame(audits).to_csv(output / "subtype_draw_counts.csv", index=False)
    (b if first_max else old).to_csv(output / ("leader_sets.csv" if first_max else "first_maximum.csv"), index=False)
    if verify:
        score_key = ["scope", "subtype", "model", "object_or_contrast", "metric"]
        endpoints = ["point", "ci_low", "ci_high"]
        d = a.loc[(a.object_or_contrast == "D") & (a.metric == "roc_auc")].set_index(score_key)
        ref = pd.read_csv(verify / S17A, float_precision="round_trip").set_index(score_key)
        print("D AUROC", len(d), "rows. Maximum absolute differences", (d[endpoints] - ref.loc[d.index, endpoints]).abs().max().to_dict())
        compare(a, verify / S17A, score_key, endpoints)
        compare(selected, verify / S17B, ["scope", "subtype", "contrast"], rates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssot", type=Path, required=True, help="Directory with the two study archives")
    parser.add_argument("--output", type=Path, default=Path("results/weight_audit"))
    parser.add_argument("--tables", type=Path, default=ROOT / "supplementary_tables")
    parser.add_argument("--crosswalk", type=Path, help="Specimen subtype crosswalk for S17a,b")
    parser.add_argument("--verify", type=Path, help="Directory with reference S10b and, if requested, S17a,b")
    parser.add_argument("--dense-dir", type=Path, help="Optional secure directory for participant-level outputs")
    parser.add_argument("--first-max", action="store_true", help="Use the first AUROC maximum for the S17b comparison")
    run(**vars(parser.parse_args()))
