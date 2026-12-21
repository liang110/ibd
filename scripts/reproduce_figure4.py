"""Check paired Figure 4 and control-median estimates against the study workbook."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

PANELS = {
    "ESP_L2": ("NielsenESP_to_HMP2_full", "logistic_l2"),
    "full_L2": ("NielsenHB_2014_to_HMP2_full", "logistic_l2"),
    "full_MLP": ("NielsenHB_2014_to_HMP2_full", "shallow_mlp_es_off"),
}
DIFFERENCE = "full_L2_minus_MLP"
SCORES = ("first", "control_mean", "case_mean", "both_mean",
          "both_specimens", "control_specimens", "case_specimens")
FORMULAS = {
    **{key: key for key in SCORES},
    "control": "control_mean - first",
    "case": "case_mean - first",
    "joint": "both_mean - first",
    "window": "both_specimens - first",
    "averaging": "both_mean - both_specimens",
    "case_window": "case_specimens - first",
    "case_averaging": "case_mean - case_specimens",
    "control_window": "control_specimens - first",
    "control_averaging": "control_mean - control_specimens",
    "interaction": "both_mean - case_mean - control_mean + first",
}
PAIR = {"control": "first_total", "control_window": "first_window",
        "control_averaging": "first_averaging", "joint": "joint",
        "interaction": "interaction", "case": "case_only"}
MEDIANS = {
    "control_median": "control_median",
    "median_step": "control_median - control_specimens",
    "median_total": "control_median - first",
    "mean_minus_median": "control_mean - control_median",
}
FULL = ("full_L2", "full_MLP")
STUDY = "S10d S12m S12n S12o S12s S12t S12u S12v S12w S12x S12y S12z S19f S19g".split()


def table(book, name):
    if name in book.sheetnames:
        rows = book[name].values
    else:
        entry, = (r for r in book["Index"].values if r[0] == name)
        _, sheet, start, count, width = entry[:5]
        rows = book[sheet].iter_rows(min_row=start, max_row=start + count,
                                    max_col=width, values_only=True)
    return pd.DataFrame(rows, columns=next(rows))


def check_pairs(book):
    """Verify the 45 point comparisons and ranks independently from S19f."""
    scores, pairs = table(book, "S19f"), table(book, "S19g")
    roster = pd.crosstab(scores.source, scores.model)
    if roster.shape != (3, 6) or not roster.eq(1).all().all() or len(scores) != 18:
        raise ValueError("Expected six models per source in S19f")
    a, b = pairs.model_a, pairs.model_b
    keys = pd.DataFrame(dict(source=pairs.source, a=a.where(a < b, b), b=b.where(a < b, a)))
    if len(pairs) != 45 or (a == b).any() or keys.duplicated().any():
        raise ValueError("Expected 45 distinct within-source pairs in S19g")
    scores = scores.set_index(["source", "model"])
    gaps = []
    for rule in ("mean", "median"):
        changes = 100 * (scores[f"control_{rule}_auc"] - scores.first_auc)
        gap = np.array([abs(changes.at[r.source, r.model_a] - changes.at[r.source, r.model_b])
                        for r in pairs.itertuples()])
        ranks = [1 + np.count_nonzero(gap > value + 1e-10) for value in gap]
        np.testing.assert_allclose(gap, pairs[rule + "_gap_pp"], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(ranks, pairs[rule + "_rank"])
        gaps.append(gap)
    np.testing.assert_allclose(gaps[0] - gaps[1], pairs.reduction_pp, rtol=0, atol=1e-10)
    return int((pairs.reduction_pp > 1e-10).sum()), int((pairs.reduction_pp < -1e-10).sum())


def contrasts(frame, panel):
    """Calculate from the formulas above, without executing workbook text."""
    formulas = FORMULAS | MEDIANS if panel in FULL else FORMULAS
    values = {}
    for field, formula in formulas.items():
        first, *tail = formula.split()
        v = frame[f"{panel}_{first}"].to_numpy(float)
        for op, key in zip(tail[::2], tail[1::2]):
            v = {"+": np.add, "-": np.subtract}[op](v, frame[f"{panel}_{key}"].to_numpy(float))
        values[field] = v
    return values


def estimates(frame):
    """Build S10e from the observed row and the paired AUROC draws in S10d."""
    columns = [f"{panel}_{key}" for panel in PANELS for key in SCORES]
    columns.extend(f"{panel}_control_median" for panel in FULL)
    if list(frame) != ["joint_row", *columns] or len(frame) != 2001:
        raise ValueError("Expected 23 AUROCs for the observation and each of 2,000 draws")
    np.testing.assert_array_equal(frame["joint_row"], np.arange(2001))
    scores = frame[columns].to_numpy(float)
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid AUROC in S10d")
    panels = {p: contrasts(frame, p) for p in PANELS}
    out = []

    def add(panel, formulas, source):
        paired = panel == DIFFERENCE
        for field, formula in formulas.items():
            # Subtract within each draw before taking percentile limits.
            v = panels["full_L2"][field] - panels["full_MLP"][field] if paired else panels[panel][field]
            lo, hi = np.quantile(v[1:], [0.025, 0.975], method="linear")
            out.append(dict(
                panel=panel, field=field, formula_within_panel=formula,
                operation="full_L2 minus full_MLP" if paired else "single panel",
                units="AUROC x 100" if not paired and field == formula else "pp",
                source_table=source, source_term=PAIR[field] if source == "S12s" else field,
                estimate=100 * v[0], lower=100 * lo, upper=100 * hi,
            ))

    for panel in PANELS:
        add(panel, FORMULAS, "S12m")
    add(DIFFERENCE, {key: FORMULAS[key] for key in PAIR}, "S12s")
    for panel in (*FULL, DIFFERENCE):
        add(panel, MEDIANS, "S12w")
    return pd.DataFrame(out)


def check(book):
    def indexed(name, columns):
        rows = table(book, name).set_index(columns)
        if not rows.index.is_unique:
            raise ValueError(f"Duplicate keys in {name}")
        return rows

    expected = estimates(table(book, "S10d"))
    keys = ["panel", "field"]
    spec = indexed("S10e", keys)
    calculated = expected.set_index(keys)
    pd.testing.assert_frame_equal(spec.sort_index(), calculated.sort_index(), check_dtype=False,
                                  check_exact=False, rtol=0, atol=1e-10, obj="S10e")
    m = indexed("S12m", ["direction", "model", "term"])
    refs = {name: indexed(name, ["source", "model", "path", "term"]) for name in ("S12s", "S12w")}
    for r in expected.itertuples():
        if r.source_table == "S12m":
            row = m.loc[(*PANELS[r.panel], r.source_term), :]
        else:
            model = "L2_minus_MLP" if r.panel == DIFFERENCE else PANELS[r.panel][1]
            row = refs[r.source_table].loc[("Nielsen-full", model, "C", r.source_term), :]
        np.testing.assert_allclose([r.estimate, r.lower, r.upper],
                                   row[["point_pp", "lo_pp", "hi_pp"]].to_numpy(float),
                                   rtol=0, atol=1e-10, err_msg=f"{r.panel}/{r.field} vs {r.source_table}")
    return expected[["panel", "field", "estimate", "lower", "upper"]]


def compare_outputs(book, folder):
    cells = 0
    for name in STUDY:
        matches = list(folder.glob(f"Supplementary_Table_{name}_*.csv"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} CSV in {folder}. Run analysis.py with the S10a inputs.")
        path = matches[0]
        actual = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""])
        expected = table(book, name)
        if name == "S12y":
            expected["visits"] = expected["visits"].astype(str)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                      atol=1e-10, rtol=0, obj=name)
        cells += actual.size
    print(f"Matched {cells:,} data cells in {len(STUDY)} tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--results", type=Path, help="Directory written by analysis.py")
    args = parser.parse_args()
    wb = load_workbook(args.workbook, read_only=True, data_only=True)
    try:
        results = check(wb)
        print(results.to_string(index=False, float_format="{:.4f}".format))
        print(f"Matched {len(results)} estimates and {2 * len(results)} interval limits.")
        narrowed, widened = check_pairs(wb)
        print(f"Matched 45 absolute gaps per rule and ranks. Medians narrowed {narrowed} gaps and widened {widened}.")
        if args.results:
            compare_outputs(wb, args.results)
    finally:
        wb.close()
