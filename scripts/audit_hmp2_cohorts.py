"""Reconstruct the HMP2 analysis rosters and participant profile (S2a, S18a).

From the project root:
python scripts/audit_hmp2_cohorts.py --metadata hmp2_metadata_2018-08-20.csv \
    --predictions estiscore_ibd_predictions_638000.csv.gz --out-dir hmp2_audit

Requires numpy and pandas. The input prediction registry identifies retained
metagenomes after the shared-species abundance screen. Only aggregates are
written. No patient identifiers are included in the outputs.
"""
from __future__ import annotations

import argparse
from math import comb, erfc, sqrt
from pathlib import Path
import json

import numpy as np
import pandas as pd

ID, PERSON = "External ID", "Participant ID"
ANT = "Antibiotics"
IMM = "Immunosuppressants (e.g. oral corticosteroids)"
SITES = ("Cedars-Sinai", "Cincinnati", "Emory", "MGH", "MGH Pediatrics")


def require(test, message):
    if not test:
        raise ValueError(message)


def fisher(a, b, c, d):
    """Two-sided Fisher test with exact integer masses at given margins."""
    n, col, row = a+b+c+d, a+c, a+b
    obs = comb(col, a) * comb(n-col, b)
    masses = [comb(col, k)*comb(n-col, row-k)
              for k in range(max(0, col+row-n), min(col, row)+1)]
    return sum(x for x in masses if x <= obs) / comb(n, row)


def mw(a, b):
    """Mann-Whitney, two-sided normal approximation, ties and continuity."""
    v = pd.Series(np.r_[a, b])
    n, m, total = len(a), len(b), len(v)
    u = v.rank().iloc[:n].sum() - n*(n+1)/2
    t = v.value_counts()
    sd = sqrt(n*m/12 * ((total+1) - (t**3-t).sum()/(total*(total-1))))
    if sd == 0:
        return 1.
    return min(1., erfc((abs(u-n*m/2)-0.5)/(sqrt(2)*sd)))


def bh(p):
    """Benjamini-Hochberg adjusted p values within one participant scope."""
    p = np.asarray(p)
    k = len(p)
    order = np.argsort(p)
    q = np.empty(k)
    q[order] = np.minimum.accumulate((k*p[order]/np.arange(1, k+1))[::-1])[::-1]
    return q


def summary(x, kind):
    if kind == "binary":
        return f"{int(x.sum())}/{len(x)} ({100*x.mean():.1f}%)"
    lo, mid, hi = np.quantile(x, [.25, .5, .75])
    return f"{mid:.2f} [{lo:.2f}, {hi:.2f}] (mean {x.mean():.2f})"


def roster(metadata, predictions):
    keep = [ID, PERSON, "data_type", "visit_num", "week_num", "site_sub_coll",
            "reads_filtered", "site_name", "sex", "consent_age", "diagnosis",
            "fecalcal", "hbi", "sccai", ANT, IMM]
    m = pd.read_csv(metadata, usecols=keep, low_memory=False)
    z = pd.read_csv(predictions, usecols=["direction", "sample_id", "outcome_ibd"])
    full_d, matched_d = "PRISM_to_HMP2_full", "PRISM_to_HMP2"
    full = set(z.loc[z.direction == full_d, "sample_id"])
    matched = set(z.loc[z.direction == matched_d, "sample_id"])
    require(len(full)==1584 and len(matched)==385 and matched.issubset(full),
            "Unexpected external prediction roster")
    mg = m[m.data_type.eq("metagenomics")].copy()
    mb = m[m.data_type.eq("metabolomics")].copy()
    require(len(mg)==1638 and len(mb)==546 and mg[ID].is_unique and mb[ID].is_unique,
            "Unexpected HMP2 metadata release or duplicate external ID")
    mg["suffix"] = mg[ID].str.endswith(("_P", "_TR"))
    mg = (mg.sort_values(["site_sub_coll", "suffix", "reads_filtered", ID],
                         ascending=[True, True, False, True])
          .drop_duplicates("site_sub_coll"))
    require(len(mg)==1595 and mb.site_sub_coll.is_unique, "Unexpected collection keys")
    joint = mg.merge(mb, on="site_sub_coll", suffixes=("_mg", "_mb"), validate="one_to_one")
    pairs = joint[ID+"_mg"].eq(joint[ID+"_mb"])
    require((joint[PERSON+"_mg"] == joint[PERSON+"_mb"]).all() and
            (joint.visit_num_mg == joint.visit_num_mb).all(), "Discordant collection linkage")
    require(joint.loc[~pairs, "suffix"].all(), "ID mismatch without technical suffix")
    exact = set(mg[ID]).intersection(mb[ID])
    require(exact == set(joint.loc[pairs, ID+"_mg"]) and exact & full == matched,
            "Strict ID intersection does not reproduce the prediction subset")
    retained = mg[mg[ID].isin(full)].sort_values([PERSON, "visit_num"]).copy()
    require(len(retained)==1584 and not retained.duplicated([PERSON,"visit_num"]).any(),
            "Check metagenome selection and visit order")
    for d in (full_d, matched_d):
        y = z.loc[z.direction == d, ["sample_id", "outcome_ibd"]].drop_duplicates()
        verify = y.merge(retained, left_on="sample_id", right_on=ID, validate="one_to_one")
        require(len(verify)==len(y) and
                verify.outcome_ibd.eq(verify.diagnosis.ne("nonIBD").astype(int)).all(),
                "Inconsistent outcome or specimen assignment")
    retained["paired"] = retained[ID].isin(exact)
    first_matched = retained[retained.paired].drop_duplicates(PERSON)
    fc = first_matched.fecalcal.dropna()
    info = dict(metabolomics=len(mb), metabolomics_people=mb[PERSON].nunique(),
                distinct_metagenomes=len(mg), by_collection=len(joint),
                by_external_id=len(exact), without_metagenomic_collection=len(mb)-len(joint),
                different_external_id=int((~pairs).sum()),
                absent_from_retained_subset=mg.loc[mg[ID].isin(exact-full),"diagnosis"].value_counts().to_dict(),
                retained_metagenomes=len(full), matched_metagenomes=len(matched),
                matched_people=len(first_matched), first_matched_fc_n=len(fc),
                first_matched_fc_quartiles=np.quantile(fc,[.25,.5,.75]).tolist())
    return retained, info


def participant_table(records):
    for col in (ANT, IMM):
        require(records[col].isin(["Yes","No"]).all(), f"Unexpected {col} codes")
    grouped = records.groupby(PERSON)
    require((grouped[["diagnosis","site_name","sex","consent_age"]].nunique()<=1).all().all(),
            "Participant characteristics disagree")
    tab = grouped.agg(diag=("diagnosis","first"), site=("site_name","first"),
                      sex=("sex","first"), age=("consent_age","first"),
                      n=(ID,"size"), span=("week_num",lambda x:x.max()-x.min()),
                      fc_med=("fecalcal","median"), fc_first=("fecalcal","first"),
                      hbi=("hbi","median"), sccai=("sccai","median"),
                      ant=(ANT,lambda x:x.eq("Yes").any()),
                      imm=(IMM,lambda x:x.eq("Yes").any()),
                      paired=("paired","any"))
    require(len(tab)==130 and tab.paired.sum()==105 and tab.sex.isin(["Male","Female"]).all()
            and tab.site.isin(SITES).all(), "Unexpected HMP2 participant set")
    tab["case"] = tab.diag.ne("nonIBD")
    tab["cd"] = tab.diag.eq("CD")
    tab["female"] = tab.sex.eq("Female")
    tab["child"] = (tab.age<18).astype(float).where(tab.age.notna())
    tab["hbi"] = tab.hbi.where(tab.diag.eq("CD"))
    tab["sccai"] = tab.sccai.where(tab.diag.eq("UC"))
    for site in SITES:
        tab[site] = tab.site.eq(site)
    return tab


def clinical_tests(tab):
    fields = [
        ("case", "IBD diagnosis", "binary"),
        ("cd", "Crohn's disease", "binary"),
        ("n", "Retained metagenomes per participant", "continuous"),
        ("span", "Observation span across retained metagenomes (weeks)", "continuous"),
        ("age", "Age at consent (years)", "continuous"),
        ("child", "Age under 18 at consent", "binary"),
        ("female", "Female sex", "binary"),
        ("fc_med", "Median faecal calprotectin (ug/g)", "continuous"),
        ("fc_first", "Earliest available faecal calprotectin (ug/g)", "continuous"),
        ("hbi", "Median HBI in Crohn's disease", "continuous"),
        ("sccai", "Median SCCAI in ulcerative colitis", "continuous"),
        ("ant", "Antibiotic exposure at any retained visit", "binary"),
        ("imm", "Immunosuppressant or steroid exposure at any retained visit", "binary"),
        *[(s, "Enrolment site: "+s, "binary") for s in SITES]
    ]
    blocks = []
    for label, group in [("all_130",tab), ("ibd_103_only",tab[tab["case"]])]:
        rows = []
        for key, title, kind in fields:
            if key=="case" and label=="ibd_103_only":
                continue
            x = group.loc[~group.paired,key].dropna().to_numpy(float)
            y = group.loc[group.paired,key].dropna().to_numpy(float)
            require(len(x)>0 and len(y)>0, "Empty analysis group")
            if kind=="binary":
                a, c = int(x.sum()), int(y.sum())
                p = fisher(a,len(x)-a,c,len(y)-c)
                test = "Fisher exact"
            else:
                p = mw(x,y)
                test = "Mann-Whitney U with tie and continuity corrections"
            rows.append(dict(scope=label, variable=title, type=kind, excluded_25_n=len(x),
                             excluded_25_summary=summary(x,kind), matched_105_n=len(y),
                             matched_105_summary=summary(y,kind), p_value=p,
                             two_sided_test=test, visit_set="Retained stool metagenomes"))
        block = pd.DataFrame(rows)
        block["bh_fdr_q"] = bh(block.p_value)
        block["family_size"] = len(block)
        blocks.append(block)
    return pd.concat(blocks,ignore_index=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--metadata", type=Path, required=True)
    cli.add_argument("--predictions", type=Path, required=True)
    cli.add_argument("--out-dir", type=Path, required=True)
    args = cli.parse_args()
    retained, info = roster(args.metadata,args.predictions)
    tests = clinical_tests(participant_table(retained))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tests.to_csv(args.out_dir/"Supplementary_Table_S18a_HMP2_25_excluded_clinical_profile.csv", index=False)
    (args.out_dir/"hmp2_matching_counts.json").write_text(json.dumps(info,indent=2)+"\n", encoding="utf-8")


if __name__=="__main__":
    main()

