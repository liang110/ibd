"""Recompute specimen eligibility and L2 activity contrasts from prediction records.

S2a gives cohort eligibility and participant denominators.
S12f uses all HMP2 controls and case specimens with a recorded marker.
S19e gives model-specific specimen scores at five retained-abundance floors.
The S6 floor summaries are means over all 36 direction-model combinations.
No individual-level records are written. See docs/strata.md for input fields.
"""
from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd


CORE = ["HMP2_to_PRISM", "HMP2_to_NielsenHB_2014", "PRISM_to_HMP2",
        "PRISM_to_NielsenHB_2014", "NielsenHB_2014_to_HMP2", "NielsenHB_2014_to_PRISM"]
FULL = ["PRISM_to_HMP2_full", "NielsenESP_to_HMP2_full", "NielsenHB_2014_to_HMP2_full"]
MODELS = ["logistic_l2", "elastic_net", "linear_svm", "random_forest", "xgboost", "shallow_mlp_es_off"]
COHORT = {"HMP2": "HMP2_full", "NielsenHB_2014": "Nielsen_full", "PRISM": "PRISM"}
TARGET = {"HMP2": "HMP2-matched", "NielsenHB_2014": "Nielsen-full", "PRISM": "PRISM"}
L2 = "logistic_l2"
FLOORS = [0, .25, .50, .75, .90]
S2A = "Supplementary_Table_S2a_cohorts_and_hmp2_curation.csv"
S6 = "Supplementary_Table_S6_contract_mass_and_prism_internal.csv"
S12F = "Supplementary_Table_S12f_HMP2_activity_stratified_C_minus_E.csv"
S19E = "Supplementary_Table_S19e_retained_mass_eligibility.csv"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def roster(data, direction):
    group = data[data.direction == direction]
    base = group[group.model == L2]
    people = base.loc[base.split.eq(base.split.min()), ["sample_id", "bootstrap_cluster", "outcome_ibd"]]
    require(people.sample_id.is_unique and not people.isna().any().any(), "Invalid roster")
    require(people.groupby("bootstrap_cluster").outcome_ibd.nunique().eq(1).all(), "Unstable outcome")
    return people.sort_values(["bootstrap_cluster", "sample_id"]).reset_index(drop=True)


def probabilities(group, model, base):
    rows = group.loc[group.model.eq(model)]
    linked = rows.merge(base, on=["sample_id", "bootstrap_cluster", "outcome_ibd"], validate="many_to_one")
    require(len(rows) == len(linked) == len(base) * 10, "Incomplete grid or roster mismatch")
    p = linked.pivot(index="split", columns="sample_id", values="probability").loc[:, base.sample_id].to_numpy()
    require(p.shape == (10, len(base)) and np.all((p >= 0) & (p <= 1)), "Invalid predictions")
    return p


def counts(weights, direction, participants):
    frame = weights[weights.direction.eq(direction)]
    a = frame.pivot(index="replicate", columns="bootstrap_cluster", values="weight").fillna(0)
    require(set(a.columns) == set(participants) and len(a) == 2000, "Participant weights mismatch")
    require((a.sum(axis=1) == len(participants)).all() and a.min().min() >= 0
            and (a == np.floor(a)).all().all(), "Invalid resampling counts")
    return a


def classify(cases):
    """Thresholds apply to the marker attached to each metagenome."""
    clinical = cases.hbi.where(cases.diagnosis.eq("CD"), cases.sccai)
    cut = cases.diagnosis.map({"CD": 5, "UC": 3})
    return [
        ("fecalcal_ge_150", cases.fecalcal.ge(150), cases.fecalcal.lt(150)),
        ("clinical_HBI5_SCCAI3", clinical.ge(cut), clinical.lt(cut)),
    ]


def auc_kernels(arm):
    """Compute E and C pairwise concordance with a half credit for ties."""
    def values(y):
        group = arm[arm.outcome_ibd == y].groupby("bootstrap_cluster", sort=True)
        arrays = [a.to_numpy() for _, a in group.p]
        means = [float(sum(map(Fraction.from_float, a)) / len(a)) for a in arrays]
        sizes = np.array([len(a) for a in arrays])
        return np.concatenate(arrays), np.asarray(means), sizes, group.size().index

    def kernel(x, y):
        return (x[:, None] > y).astype(float) + 0.5 * (x[:, None] == y)

    a, p, n, ci = values(1)
    b, q, m, cj = values(0)
    visits = kernel(a, b)
    summed = np.add.reduceat(visits, np.cumsum(n) - n, axis=0)
    summed = np.add.reduceat(summed, np.cumsum(m) - m, axis=1)
    return summed / np.outer(n, m), kernel(p, q), ci, cj


def activity(data, weights, metadata):
    raw = roster(data, FULL[0])
    meta = metadata[metadata.data_type.eq("metagenomics")]
    combined = raw.merge(meta, left_on="sample_id", right_on="External ID", validate="one_to_one")
    require(len(raw) == len(combined) == 1584 and combined.bootstrap_cluster.eq(combined["Participant ID"]).all(),
            "Specimens or participants disagree")
    require(combined.outcome_ibd.eq(combined.diagnosis.ne("nonIBD").astype(int)).all(), "IBD label mismatch")
    require(combined.groupby("bootstrap_cluster").diagnosis.nunique().eq(1).all(), "Unstable diagnosis")
    require(set(combined.diagnosis) == {"CD", "UC", "nonIBD"}, "Unexpected diagnosis")
    cases = combined[combined.outcome_ibd.eq(1)]
    controls = combined[combined.outcome_ibd.eq(0)]
    require(len(cases) == 1172 and len(controls) == 412 and cases.bootstrap_cluster.nunique() == 103
            and controls.bootstrap_cluster.nunique() == 27, "Unexpected group sizes")
    for d in FULL:
        p = probabilities(data[data.direction.eq(d)], L2, combined)
        require((p == p[0]).all(), "L2 scores vary across runs, evaluate runs separately")
        by_specimen = pd.Series(p[0], index=combined.sample_id)
        w = counts(weights, d, combined.bootstrap_cluster.unique())
        for criterion, above, below in classify(cases):
            a = set(cases.loc[above, "bootstrap_cluster"])
            b = set(cases.loc[below, "bootstrap_cluster"])
            missing = set(cases.bootstrap_cluster) - a - b
            require(not (above & below).any(), "Threshold masks overlap")
            for name, mask in [("at_or_above_threshold", above), ("below_threshold", below)]:
                selected = cases[mask]
                arm = pd.concat([selected, controls], ignore_index=True)
                arm["p"] = arm.sample_id.map(by_specimen)
                E, C, pos, neg = auc_kernels(arm)
                x = w[pos].to_numpy(float)
                y = w[neg].to_numpy(float)
                denom = x.sum(axis=1) * y.sum(axis=1)
                valid = denom > 0
                draws = np.einsum("ij,ij->i", x @ (C - E), y)[valid] / denom[valid]
                lo, hi = np.quantile(draws, [.025, .975], method="linear")
                yield {
                    "direction": d, "model": L2, "activity_criterion": criterion, "case_specimen_stratum": name,
                    "n_specimens": len(arm), "n_ibd_specimens": len(selected), "n_ctrl_specimens": len(controls),
                    "n_ibd_participants": len(pos), "n_ctrl_participants": len(neg),
                    "n_ibd_participants_both_strata": len(a & b), "n_ibd_participants_either_stratum": len(a | b),
                    "n_ibd_participants_no_measurement": len(missing),
                    "n_ibd_specimens_missing": int((~(above | below)).sum()),
                    "E_auroc": E.mean(), "C_auroc": C.mean(), "C_minus_E_auroc": (C - E).mean(),
                    "C_minus_E_lo": lo, "C_minus_E_hi": hi, "ci_excludes_zero": bool(lo > 0 or hi < 0),
                    "accepted_draws": int(valid.sum()), "rejected_draws": int((~valid).sum()),
                }


def score_A(y, p):
    """AUROC, noninterpolated AP and Brier, averaged after scoring each run."""
    def run(x):
        order = np.argsort(-x, kind="stable")
        label = y[order]
        ends = np.r_[np.flatnonzero(np.diff(x[order]) != 0), len(y) - 1]
        tp = label.cumsum()[ends]
        fp = ends + 1 - tp
        ap = np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / tp[-1]
        auc = np.sum(np.diff(np.r_[0, fp]) * (tp + np.r_[0, tp[:-1]])) / (2 * fp[-1] * tp[-1])
        return auc, ap, np.mean(np.square(x - y))
    return np.mean([run(row) for row in p], axis=0)


def eligibility(data, weights, masses):
    require(masses.retained_mass.between(0, 1).all(), "Invalid retained abundance")
    for d in CORE:
        group = data[data.direction.eq(d)]
        raw = roster(group, d)
        target = d.split("_to_")[1]
        mass = masses[masses.cohort == COHORT[target]].rename(columns={"participant_id": "bootstrap_cluster"})
        base = raw.merge(mass, on=["sample_id", "bootstrap_cluster", "outcome_ibd"], validate="one_to_one")
        require(len(base) == len(raw), "Unmatched abundance records")
        w = counts(weights, d, base.bootstrap_cluster.unique())
        p = {model: probabilities(group, model, base) for model in MODELS}
        for floor in FLOORS:
            mask = base.retained_mass.ge(floor)
            eligible = base[mask]
            y = eligible.outcome_ibd.to_numpy()
            ids = eligible.groupby("bootstrap_cluster").outcome_ibd.first()
            pos = ids[ids == 1].index
            neg = ids[ids == 0].index
            require(len(pos) and len(neg), "One-class estimate")
            no_case = w[pos].sum(axis=1).eq(0)
            no_control = w[neg].sum(axis=1).eq(0)
            valid = ~(no_case | no_control)
            shared = {
                "direction": d, "target": TARGET[target], "retained_mass_floor": floor,
                "n_specimens": len(y), "n_ibd_specimens": int(y.sum()), "n_ctrl_specimens": int((y == 0).sum()),
                "n_participants": len(ids), "n_ibd_participants": len(pos), "n_ctrl_participants": len(neg),
                "draws_without_cases": int(no_case.sum()), "draws_without_controls": int(no_control.sum()),
                "draws_empty": int((no_case & no_control).sum()),
                "accepted_draws": int(valid.sum()), "rejected_draws": int((~valid).sum()),
            }
            for model, grid in p.items():
                auc, ap, brier = score_A(y, grid[:, mask.to_numpy()])
                yield dict(shared, model=model, A_auroc=auc, A_ap=ap, A_brier=brier)


def update_s6(frame, details):
    """Retain unrelated S6 sections, replace all abundance rows from S19e."""
    rows = []
    for floor, g in details.groupby("retained_mass_floor"):
        require(len(g) == 36, "Incomplete model panel")
        tag = "None" if not floor else f">={floor:.2f}"
        N, U = int(g.n_specimens.median()), int(g.n_participants.median())
        rows.append([
            "Retained_mass_floor_B2000", f"{tag} (median N={N} specimens, U={U} participants)",
            g.A_auroc.mean(), g.A_ap.mean(), g.A_brier.mean(),
            f"A over 6 models x 6 directions. Min valid draws {g.accepted_draws.min()}/2000 "
            f"(max rejected {g.rejected_draws.max()}). See S19e.",
        ])
    flag = frame.Analysis.eq("Retained_mass_floor_B2000")
    require(flag.sum() == len(rows), "Invalid S6 floor section")
    output = frame.copy()
    output.loc[flag, :] = pd.DataFrame(rows, columns=frame.columns).to_numpy()
    return output



def hmp2_denominators(data, metadata):
    """Count full visits by participant membership and report age availability (S2a/S18a)."""
    full = roster(data, FULL[0])
    matched = roster(data, "PRISM_to_HMP2")
    require(set(matched.sample_id).issubset(full.sample_id) and len(matched) == 385, "Invalid matched sample")
    tab = full.merge(metadata[metadata.data_type.eq("metagenomics")],
                     left_on="sample_id", right_on="External ID", validate="one_to_one")
    require(len(tab) == len(full) and tab["Participant ID"].eq(tab.bootstrap_cluster).all(), "ID mismatch")
    group = tab.groupby("bootstrap_cluster")
    require((group[["outcome_ibd", "sex", "consent_age"]].nunique() <= 1).all().all(), "Discordant subject")
    people = group.agg(ibd=("outcome_ibd", "first"), sex=("sex", "first"), age=("consent_age", "first"),
                       n=("sample_id", "size"), first_week=("week_num", "min"))
    require(people.sex.isin(["Male", "Female"]).all(), "Unknown sex")
    member = people.index.isin(matched.bootstrap_cluster)
    require(member.sum() == 105 and len(people) == 130, "Unexpected membership")
    for name, subset in [("HMP2-full", people), ("Full visits of matched participants", people.loc[member]),
                         ("Full visits of unmatched participants", people.loc[~member])]:
        cases, controls = subset[subset.ibd.eq(1)], subset[subset.ibd.eq(0)]
        q = np.quantile(subset.age.dropna(), [.25, .5, .75])
        yield dict(population=name, participants=len(subset), specimens=int(subset.n.sum()),
                   cases=len(cases), controls=len(controls), case_specimens=int(cases.n.sum()),
                   control_specimens=int(controls.n.sum()), one_specimen_cases=int(cases.n.eq(1).sum()),
                   one_specimen_controls=int(controls.n.eq(1).sum()), sex_female=int(subset.sex.eq("Female").sum()),
                   age_available=int(subset.age.count()), age_lt18=int(subset.age.lt(18).sum()),
                   age_q25=q[0], age_median=q[1], age_q75=q[2],
                   max_first_case_week=cases.first_week.max(), max_first_control_week=controls.first_week.max())



def cohort_table(data, meta, demographics):
    """Summarize HMP2 inclusion, five cohorts and names of all evaluation settings.

    HMP2 stages come from collection metadata and eligible prediction IDs.
    The registry identifies PRISM/Nielsen rosters and origins. Subtype labels
    and covariate descriptions for these two collections are catalogue data.
    """
    rows = []
    eid, pid = "External ID", "Participant ID"
    mg = meta[meta.data_type.eq("metagenomics")].copy()
    mb = meta[meta.data_type.eq("metabolomics")].copy()
    require(mg[eid].is_unique and mb[eid].is_unique, "Duplicate records in a modality")
    mg["technical"] = mg[eid].str.endswith(("_P", "_TR"))
    distinct = mg.sort_values(["site_sub_coll", "technical", "reads_filtered", eid],
                              ascending=[True, True, False, True]).drop_duplicates("site_sub_coll")
    linked = distinct.merge(mb, on="site_sub_coll", suffixes=("_m", "_b"), validate="one_to_one")
    exact = distinct[distinct[eid].isin(mb[eid])]
    require(linked[pid + "_m"].eq(linked[pid + "_b"]).all()
            and linked.visit_num_m.eq(linked.visit_num_b).all(), "Collection links disagree")
    require(set(linked.loc[linked[eid + "_m"].eq(linked[eid + "_b"]), eid + "_m"]) == set(exact[eid]),
            "External ID and collection linkage disagree")
    retained = distinct[distinct[eid].isin(roster(data, FULL[0]).sample_id)]
    paired = retained[retained[eid].isin(exact[eid])]
    require(len(retained) == 1584 and set(paired[eid]) == set(roster(data, "PRISM_to_HMP2").sample_id),
            "HMP2 retention mismatch")
    members = retained[retained[pid].isin(paired[pid])]
    nonmembers = retained[~retained[pid].isin(paired[pid])]
    first_fc = paired.sort_values([pid, "visit_num"]).drop_duplicates(pid).fecalcal.dropna()
    low, med, high = np.quantile(first_fc, [.25, .5, .75])
    definitions = [
        ("All HMP2 metagenomic profiles", mg, "Stool profiles before selection of one profile per collection."),
        ("Distinct stool collections", distinct, f"One metagenome per collection. {len(mg)-len(distinct)} "
         "technical or repeat profiles excluded. See Methods S1 for the selection rule."),
        ("HMP2-full", retained, f"Positive mass across 126 shared taxa. {len(distinct)-len(retained)} "
         "collections lacked shared taxa."),
        ("Metabolomics matches before the mass screen", exact, f"Exact External ID matches to {len(mb)} "
         f"metabolomics records. {len(mb)-len(linked)} lacked a metagenomic collection and "
         f"{len(linked)-len(exact)} shared a collection key but had a different External ID."),
        ("HMP2-matched", paired, f"Exact matches with positive mass across the shared taxa. "
         f"{len(exact)-len(paired)} matched collections lacked shared taxa."),
        ("HMP2-full-105", members, "All retained metagenomes from participants in HMP2-matched."),
        ("Outside HMP2-full-105", nonmembers, f"All retained metagenomes from other participants. "
         f"{demographics.iloc[2].one_specimen_cases} cases provided one specimen each."),
    ]
    for name, frame, note in definitions:
        require(frame.groupby(pid).diagnosis.nunique().eq(1).all(), "Participant diagnosis mismatch")
        people = frame.drop_duplicates(pid)
        desc = {key: f"{frame.diagnosis.eq(label).sum()} / {people.diagnosis.eq(label).sum()}"
                for key, label in [("CD_spec_part", "CD"), ("UC_spec_part", "UC"), ("Ctrl_spec_part", "nonIBD")]}
        shift = people.diagnosis.ne("nonIBD").mean() - frame.diagnosis.ne("nonIBD").mean()
        rows.append(dict(Table_Part="HMP2_curation", Cohort_or_Stage=name, Specimens=len(frame),
                         Participants=len(people), **desc, Baseline_AP_shift_pp=round(100*shift, 2), Notes=note))
    for i, roster_row in enumerate([2, 4]):
        g = demographics.iloc[i]
        note = (f"Age at consent in years, median [IQR] {g.age_median:g} [{g.age_q25:g}, {g.age_q75:g}] "
                f"among {g.age_available} with age data. {g.age_lt18}/{g.age_available} aged <18. "
                f"{g.sex_female}/{g.participants} female.")
        if i == 1:
            note += (f" First matched specimen calprotectin in µg/g, median [IQR] {med:.1f} "
                     f"[{low:.1f}, {high:.1f}] among {len(first_fc)} with a measurement.")
        rows.append({**rows[roster_row], "Table_Part": "Cohort_demographics", "Notes": note})
    descriptions = [
        ("PRISM", "HMP2_to_PRISM", "88 / 88", "76 / 76",
         "Median age 38.0 [29.0, 58.0] years. Calprotectin 64.0 [20.9, 211.3] µg/g (n = 153)."),
        ("Nielsen-full", "HMP2_to_NielsenHB_2014", "21 / 13", "127 / 69",
         "Median age 50.0 [41.25, 59.0] years. 176/318 female. Median BMI 25.72 [22.67, 31.30] kg/m²."),
        ("Nielsen-ESP", "HMP2_to_NielsenHB_2014", "21 / 13", "127 / 69",
         "Spanish subset of Nielsen-full. The Danish participants all contributed a single control specimen."),
    ]
    for name, d, cd, uc, note in descriptions:
        selector = data.direction.eq(d) & data.model.eq(L2) & data.split.eq(data.split.min())
        frame = data[selector]
        if name == "Nielsen-ESP":
            frame = frame[frame.origin.eq("ESP")]
        people = frame.drop_duplicates("bootstrap_cluster")
        require(frame.outcome_ibd.sum() == int(cd.split()[0])+int(uc.split()[0])
                and people.outcome_ibd.sum() == int(cd.split()[2])+int(uc.split()[2]), "Subtype total mismatch")
        rows.append(dict(Table_Part="Cohort_demographics", Cohort_or_Stage=name, Specimens=len(frame),
                         Participants=len(people), CD_spec_part=cd, UC_spec_part=uc,
                         Ctrl_spec_part=f"{frame.outcome_ibd.eq(0).sum()} / {people.outcome_ibd.eq(0).sum()}",
                         Baseline_AP_shift_pp=round(100*(people.outcome_ibd.mean()-frame.outcome_ibd.mean()), 2),
                         Notes=note))
    for scope, text in [
        ("Column definitions", "Subtype counts give specimens / participants. The AP baseline shift in percentage "
         "points is 100 times the participant case fraction minus 100 times the specimen case fraction. "
         "Quartiles describe observed values."),
        ("HMP2-full and HMP2-matched", "Five US sites. Non-IBD controls came from clinical and endoscopy services. "
         "Faecal calprotectin, HBI, SCCAI and antibiotic data have varying completeness. Public identifiers cannot "
         "establish whether MGH participants also enrolled in PRISM."),
        ("PRISM", "US discovery at MGH (121 cases, 34 gastroenterology clinic controls) and Dutch validation "
         "in NLIBD and LifeLines DEEP (43 cases, 22 population controls). The source matrix reports calprotectin, "
         "antibiotics, steroids, mesalamine and immunosuppressants. Sex, BMI, HBI and SCCAI are unavailable."),
        ("Nielsen-full and Nielsen-ESP", "Spain contributed 82 cases and 59 controls. Denmark contributed "
         "177 controls. Antibiotic records cover Denmark only. Calprotectin, HBI and SCCAI are unavailable."),
    ]:
        rows.append(dict(Section="Covariate_and_Recruitment", Scope_or_Stage=scope, Detail=text))
    rows.append(dict(Section="Taxonomy_Provenance", Scope_or_Stage="Species labels",
                     Detail="MetaPhlAn 3 HMP2 and Nielsen profiles contain 578 and 614 species, respectively, "
                     "with 468 shared labels. The PRISM MetaPhlAn 2 matrix contains 201 features. The three-way "
                     "intersection has 126 species (Table S2b). Table S19b lists five additional synonym pairs."))
    labels = {**TARGET, "HMP2_matched": "HMP2-matched", "HMP2_full": "HMP2-full", "NielsenESP": "Nielsen-ESP"}
    settings = CORE + sorted(set(data.direction) - set(CORE))
    for d in settings:
        source, target = d.split("_to_")
        rows.append(dict(Section="Canonical_16_Scopes_Directory", Scope_or_Stage=d,
                         Detail=f"{labels[source]} to {labels[target]}. " +
                         ("Core transfer." if d in CORE else "Additional transfer.")))
    for d in settings:
        if d.endswith("_to_NielsenHB_2014"):
            rows.append(dict(Section="Canonical_16_Scopes_Directory", Scope_or_Stage=d + "__ESP",
                             Detail=f"{labels[d.split('_to_')[0]]} to Nielsen-ESP. Nested target in {d}."))
    require(sum(row.get("Section") == "Canonical_16_Scopes_Directory" for row in rows) == 16,
            "Incomplete settings directory")
    return pd.DataFrame(rows)


def main(args):
    reg = pd.read_csv(args.registry, float_precision="round_trip")
    weights = pd.read_csv(args.weights)
    cols = ["External ID", "Participant ID", "diagnosis", "hbi", "sccai", "fecalcal", "data_type",
            "sex", "consent_age", "week_num", "visit_num", "site_sub_coll", "reads_filtered"]
    meta = pd.read_csv(args.metadata, usecols=cols)
    masses = pd.read_csv(args.mass, float_precision="round_trip")
    demographics = pd.DataFrame(hmp2_denominators(reg, meta))
    cohorts = cohort_table(reg, meta, demographics)
    strata = pd.DataFrame(activity(reg, weights, meta))
    floor = pd.DataFrame(eligibility(reg, weights, masses))
    summary = update_s6(pd.read_csv(args.table_dir / S6, keep_default_na=False), floor)
    require(len(strata) == 12 and len(floor) == 180, "Unexpected table size")
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, table in [(S2A, cohorts), (S6, summary), (S12F, strata), (S19E, floor),
                            ("hmp2_denominators.csv", demographics)]:
        table.to_csv(args.out / filename, index=False, float_format="%.13g")
        print(filename, len(table))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ["registry", "metadata", "weights", "mass", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, default=Path("supplementary_tables"))
    main(parser.parse_args())
