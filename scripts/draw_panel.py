"""Render Supplementary Figure S6 from EstiScore Table S12m."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

SOURCES = [
    ("NielsenESP_to_HMP2_full", "Nielsen-ESP"),
    ("PRISM_to_HMP2_full", "PRISM"),
    ("NielsenHB_2014_to_HMP2_full", "Nielsen-full"),
]
MODELS = [
    ("logistic_l2", "L2"),
    ("elastic_net", "Elastic net"),
    ("linear_svm", "Linear SVM"),
    ("random_forest", "Random forest"),
    ("xgboost", "XGBoost"),
    ("shallow_mlp_es_off", "MLP"),
]
COLUMNS = [
    ("control_window", "Control window", "#007F76", "o", 3.7),
    ("control_averaging", "Control averaging", "#C75D13", "^", 4.1),
    ("control", "Controls only", "#115395", "D", 3.6),
    ("joint", "Both groups", "#253846", "s", 3.6),
]


def load_table(tables):
    table = tables / "Supplementary_Table_S12m_group_decomposition.csv"
    data = pd.read_csv(table)
    terms = [item[0] for item in COLUMNS]
    expected = pd.MultiIndex.from_product([[s for s, _ in SOURCES],
                                           [m for m, _ in MODELS], terms],
                                          names=["direction", "model", "term"])
    data = data.loc[data.term.isin(terms)].set_index(expected.names)
    if len(data) != len(expected) or not data.index.is_unique or set(data.index) != set(expected):
        raise ValueError("Expected one estimate per model, source and term")
    data = data.reindex(expected)
    if not np.isfinite(data[["point_pp", "lo_pp", "hi_pp"]]).all().all() or not data.valid.eq(2000).all():
        raise ValueError("Incomplete interval data")
    if (data.lo_pp > data.point_pp).any() or (data.hi_pp < data.point_pp).any():
        raise ValueError("A point lies outside the plotted interval")
    vals = data.point_pp.unstack()
    np.testing.assert_allclose(vals.control_window + vals.control_averaging, vals.control,
                               atol=1e-9, rtol=0)
    return data


def draw(data, out):
    family = next(fam for fam in ["Arial", "Helvetica", "DejaVu Sans"]
                  if any(f.name == fam for f in font_manager.fontManager.ttflist))
    plt.rcParams.update({"font.family": family, "font.size": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "text.color": "#16222E",
                         "savefig.facecolor": "white", "savefig.dpi": 600})
    # Coordinates in printer's points to control type size at the publication width.
    width, height = 504, 462
    fig = plt.figure(figsize=(width/72, height/72), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    left, right, margin = 66, 3, 6
    cw = (width - left - right) / 4
    row_height, group_height = 20.6, 13.4
    first_top = 16
    min_pp, max_pp = -16, 21
    if data.lo_pp.min() < min_pp or data.hi_pp.max() > max_pp:
        raise ValueError("Interval exceeds the published axis limits")

    def x(col, value):
        return left + col*cw + margin + (value-min_pp)/(max_pp-min_pp)*(cw-2*margin)

    def label(px, py, text, size, color="#172731", align="center", bold=False, **kwargs):
        return ax.text(px, py, text, fontsize=size, color=color, ha=align, va="center",
                       fontweight="bold" if bold else "normal", **kwargs)

    def line(x1, y1, x2, y2, color, lw, **kw):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="butt", **kw)

    def num(s):
        return f"{s:.2f}".replace("-", "−")

    label(4, 7.5, "Model", 8.3, align="left", bold=True)
    for col, (_, name, color, _, _) in enumerate(COLUMNS):
        label(left + cw*(col+.5), 7.5, name, 8.3, bold=True, color=color)

    for group, (direction, name) in enumerate(SOURCES):
        top = first_top + group*(row_height*6 + group_height)
        ax.add_patch(Rectangle((1, top), width-2, group_height,
                               linewidth=0, facecolor="#EAF0F4"))
        label(4, top+group_height/2, name + "  →  HMP2-full     (n = 130)", 7.8, align="left", bold=True)
        start = top+group_height
        for k in range(1, 6):
            py = start + row_height*k
            line(2, py, width-2, py, "#D4DDE2", .34)
        for k in range(1, 4):
            px = left + cw*k
            line(px, start, px, start+6*row_height, "#C6D0D6", .42)
        for row, (model, short) in enumerate(MODELS):
            y0 = start + row_height*row
            label(4, y0+row_height/2, short, 7.6, align="left")
            for col, (term, _, color, marker, ms) in enumerate(COLUMNS):
                s = data.loc[(direction, model, term)]
                p, low, high = s.point_pp, s.lo_pp, s.hi_pp
                y = y0 + 5.45
                for tick in [-10, 0, 10, 20]:
                    pt = x(col, tick)
                    line(pt, y-4.4, pt, y+4.45, "#8193A0" if not tick else "#E0E5E9",
                         .6 if not tick else .4)
                line(x(col, low), y, x(col, high), y, color, .93)
                for end in [low, high]:
                    line(x(col, end), y-1.7, x(col, end), y+1.7, color, .8)
                ax.plot(x(col, p), y, marker=marker, markersize=ms,
                        color=color, markeredgecolor=color, markeredgewidth=.36)
                label(left+cw*(col+.5), y0+14.35,
                      f"{num(p)}  [{num(low)}, {num(high)}]", 7.1)

    base = first_top + len(SOURCES)*(row_height*6 + group_height) + 1.5
    for col in range(4):
        line(x(col, min_pp), base, x(col, max_pp), base, "#48606D", .6)
        for t in [-10, 0, 10, 20]:
            xx = x(col, t)
            line(xx, base, xx, base+2.5, "#48606D", .6)
            label(xx, base+8, str(t).replace("-", "−"), 7.25)
    label(width/2, height-8, "Change in AUROC (percentage points)     •     Estimate [95% percentile interval]", 8.0)
    fig.canvas.draw()
    extent = fig.bbox
    for item in ax.texts:
        bounds = item.get_window_extent(renderer=fig.canvas.get_renderer())
        if not extent.contains(bounds.x0, bounds.y0) or not extent.contains(bounds.x1, bounds.y1):
            raise ValueError(f"Label exceeds canvas: {item.get_text()}")
    if not out.suffix:
        out = out / "S6.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    plt.close(fig)
    print(f"Saved {out} with {family}: 18 source-model pairs and 72 percentile intervals.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tables", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    draw(load_table(args.tables), args.output)

