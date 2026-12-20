"""Recalculate the paired Figure 4 estimates and compare them with the study workbook."""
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
SCORES = ("first", "case_mean", "control_mean", "both_mean",
          "both_specimens", "control_specimens", "case_specimens")
PAIR = {"control": "first_total", "control_averaging": "first_averaging",
        "control_window": "first_window", "case": "case_only",
        "joint": "joint", "interaction": "interaction"}
STUDY = "S10d S12m S12n S12o S12s S12t S12u S12v S12w S12x S12y S12z S19f".split()


def table(book, name):
    if name in book.sheetnames:
        rows = book[name].values
    else:
        entry, = (r for r in book["Index"].values if r[0] == name)
        _, sheet, start, count, width = entry[:5]
        rows = book[sheet].iter_rows(min_row=start, max_row=start + count,
                                    max_col=width, values_only=True)
    return pd.DataFrame(rows, columns=next(rows))


def contrasts(frame, panel):
    s = {key: frame[f"{panel}_{key}"].to_numpy(float) for key in SCORES}
    s["joint"] = s["both_mean"] - s["first"]
    s["window"] = s["both_specimens"] - s["first"]
    s["averaging"] = s["both_mean"] - s["both_specimens"]
    for group in ("case", "control"):
        visits = s[group + "_specimens"]
        means = s[group + "_mean"]
        s[group] = means - s["first"]
        s[group + "_window"] = visits - s["first"]
        s[group + "_averaging"] = means - visits
    s["interaction"] = s["joint"] - s["control"] - s["case"]
    return s


def check(book):
    frame = table(book, "S10d")
    np.testing.assert_array_equal(frame.pop("joint_row"), np.arange(2001))
    if frame.shape != (2001, 21) or not np.isfinite(frame.to_numpy(float)).all():
        raise ValueError("Expected 21 AUROCs for the observation and each of 2,000 draws")
    if not ((frame >= 0) & (frame <= 1)).all().all():
        raise ValueError("Invalid AUROC in S10d")
    spec = table(book, "S10e").set_index(["panel", "field"])
    m = table(book, "S12m").set_index(["direction", "model", "term"])
    s = table(book, "S12s").set_index(["source", "model", "path", "term"])
    if not all(t.index.is_unique for t in (spec, m, s)):
        raise ValueError("Duplicate keys in comparison tables")
    panels = {p: contrasts(frame, p) for p in PANELS}
    # Subtract within each shared draw before taking the percentile limits.
    panels[DIFFERENCE] = {k: panels["full_L2"][k] - panels["full_MLP"][k] for k in PAIR}
    out = []
    for panel, terms in panels.items():
        for field, values in terms.items():
            ref = spec.loc[(panel, field), :]
            if panel == DIFFERENCE:
                source, term = "S12s", PAIR[field]
                row = s.loc[("Nielsen-full", "L2_minus_MLP", "C", term), :]
            else:
                source, term = "S12m", field
                row = m.loc[(*PANELS[panel], term), :]
            if (ref.source_table, ref.source_term) != (source, term):
                raise ValueError(f"Unexpected reference for {panel}/{field}")
            triple = 100 * np.r_[values[0], np.quantile(values[1:], [0.025, 0.975])]
            for record, keys in [(ref, ["estimate", "lower", "upper"]),
                                 (row, ["point_pp", "lo_pp", "hi_pp"])]:
                np.testing.assert_allclose(triple, record[keys].to_numpy(float), rtol=0,
                                           atol=1e-10, err_msg=f"{panel}/{field}")
            out.append((panel, field, *triple))
    if len(out) != len(spec):
        raise ValueError("Unexpected rows in S10e")
    return pd.DataFrame(out, columns=["panel", "field", "estimate", "lower", "upper"])


def compare_outputs(book, folder):
    cells = 0
    for name in STUDY:
        path, = folder.glob(f"Supplementary_Table_{name}_*.csv")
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
        estimates = check(wb)
        print(estimates.to_string(index=False, float_format="{:.4f}".format))
        print(f"Matched {len(estimates)} estimates and {2 * len(estimates)} interval limits.")
        if args.results:
            compare_outputs(wb, args.results)
    finally:
        wb.close()
