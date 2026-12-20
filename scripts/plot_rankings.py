"""Draw Figure 5 and Figure S3 from S13a and S13b."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

INK = "#20272f"
TEAL = "#187e79"
BLUE = "#3576b7"
NAVY = "#0f4d92"
RED = "#b64342"
ORANGE = "#d95f02"
SLATE = "#55616d"
GRID = "#dfe5ea"
MM = 1 / 25.4
PRIMARY = "six_models_es_off"
LONGITUDINAL = [
    ("PRISM_to_HMP2", "PRISM → HMP2-mat"),
    ("PRISM_to_HMP2_full", "PRISM → HMP2-full"),
    ("NielsenESP_to_HMP2_full", "N-ESP → HMP2-full"),
    ("PRISM_to_NielsenHB_2014__ESP", "PRISM → N-ESP"),
    ("HMP2_full_to_NielsenHB_2014__ESP", "HMP2-full → N-ESP"),
    ("PRISM_to_NielsenHB_2014", "PRISM → N-full"),
    ("HMP2_full_to_NielsenHB_2014", "HMP2-full → N-full"),
]
MATCHED = [
    ("HMP2_to_NielsenHB_2014", "HMP2-mat → N-full"),
    ("NielsenHB_2014_to_PRISM", "N-full → PRISM"),
    ("PRISM_to_HMP2", "PRISM → HMP2-mat"),
    ("PRISM_to_NielsenHB_2014", "PRISM → N-full"),
    ("NielsenHB_2014_to_HMP2", "N-full → HMP2-mat"),
    ("HMP2_to_PRISM", "HMP2-mat → PRISM"),
]


def styles():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7.6,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.linewidth": 0.7,
            "axes.titleweight": "bold",
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "grid.linestyle": "--",
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 6.5,
            "legend.columnspacing": 1.1,
            "legend.handletextpad": 0.45,
            "legend.handlelength": 1.5,
            "pdf.fonttype": 42,
        }
    )


def save(fig, out, stem):
    fig.canvas.draw()
    for ext in ["png", "pdf"]:
        fig.savefig(out / (stem + "." + ext), dpi=640, facecolor="white")
    plt.close(fig)


def figure_s3(rank, out):
    fig = plt.figure(figsize=(165 * MM, 94 * MM))
    left = fig.add_axes([0.157, 0.163, 0.327, 0.585])
    right = fig.add_axes([0.656, 0.163, 0.327, 0.585])
    series = [
        ("six_models_es_on", RED, "Six models, MLP with ungrouped ES"),
        (PRIMARY, TEAL, "Six models, MLP without ES"),
        ("without_MLP", "#919da9", "Five models, MLP omitted"),
    ]
    for ax, rows, comparison, ticks, title in [
        (left, MATCHED, "B_vs_A", np.arange(0, 81, 20), "Across runs (A → B)"),
        (right, LONGITUDINAL, "C_vs_A", np.arange(0, 51, 10), "Across evaluation units (A → C)"),
    ]:
        y = np.arange(len(rows))[::-1]
        for i, (panel, col, label) in enumerate(series):
            rate = [100 * rank.loc[(s, panel, comparison), "rate"] for s, _ in rows]
            ax.barh(y + (1 - i) * 0.253, rate, height=0.227, color=col, label=label)
        ax.set_yticks(y, [s for _, s in rows], fontsize=6.5)
        ax.set_xlim(0, ticks[-1] * 1.05)
        ax.set_ylim(-0.55, len(y) - 0.45)
        ax.grid(axis="x")
        ax.set_xticks(ticks)
        ax.set_xlabel("Leader turnover (%)")
        ax.set_title(title, fontsize=7.8, pad=8)
        ax.tick_params(axis="y", length=2, pad=3)
    fig.text(0.022, 0.788, "a", weight="bold", fontsize=10)
    fig.text(0.52, 0.788, "b", weight="bold", fontsize=10)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.50, 0.975),
        ncols=3,
        fontsize=6.7,
        handlelength=1.3,
    )
    save(fig, out, "FigureS3")


def figure5(rank, pairs, out):
    fig = plt.figure(figsize=(165 * MM, 111 * MM))
    a = fig.add_axes([0.156, 0.188, 0.356, 0.595])
    b = fig.add_axes([0.612, 0.188, 0.374, 0.595])
    fig.text(0.016, 0.925, "a", weight="bold", fontsize=10)
    fig.text(0.556, 0.925, "b", weight="bold", fontsize=10)
    y = np.arange(len(LONGITUDINAL))[::-1]
    legend = []
    for key, dy, col, title in [
        ("C_vs_A", 0.18, TEAL, "A → C turnover"),
        ("D_vs_B", -0.18, BLUE, "B → D turnover"),
    ]:
        rows = [rank.loc[(s, PRIMARY, key)] for s, _ in LONGITUDINAL]
        rates = np.array([100 * x.rate for x in rows])
        a.barh(y + dy, rates, height=0.316, color=col)
        changed = np.array([str(x.plugin_leader_flipped) == "True" for x in rows])
        a.scatter(rates[changed] + 3.0, (y + dy)[changed], s=16, marker="^", color=col, zorder=6)
        legend.append(Patch(color=col, label=title))
    for key, dy, col, marker in [("A", 0.089, ORANGE, "o"), ("C", -0.089, INK, "D")]:
        a.scatter(
            [100 * rank.loc[(s, PRIMARY, key), "rate"] for s, _ in LONGITUDINAL],
            y + dy,
            s=15,
            marker=marker,
            facecolor="white",
            edgecolor=col,
            linewidth=1.0,
            zorder=5,
        )
        legend.append(
            Line2D(
                [],
                [],
                marker=marker,
                linestyle="",
                markerfacecolor="white",
                markeredgecolor=col,
                markersize=4,
                label=key + " fragility",
            )
        )
    legend.append(
        Line2D(
            [], [], marker="^", linestyle="", color=INK, markersize=4.1, label="Observed leader change"
        )
    )
    a.set_yticks(y, [label for _, label in LONGITUDINAL], fontsize=6.5)
    a.tick_params(axis="y", length=2, pad=3)
    a.set_ylim(-0.62, len(y) - 0.38)
    a.set_xlim(0, 76)
    a.set_xticks([0, 20, 40, 60])
    a.grid(axis="x")
    a.set_xlabel("Turnover or fragility (%)")
    fig.legend(
        handles=[legend[i] for i in [0, 1, 4, 2, 3]],
        loc="center",
        bbox_to_anchor=(0.297, 0.907),
        ncols=2,
        fontsize=6.8,
    )
    pairs = pairs.loc[
        (pairs.cell == "B") & (pairs.metric == "roc_auc") & (pairs.model_2 == "logistic_l2")
    ].set_index(["direction", "model_1"])

    def whisker(x, v, lo, hi, color, marker):
        b.errorbar(
            x,
            100 * v,
            yerr=[[100 * (v - lo)], [100 * (hi - v)]],
            fmt=marker,
            color=color,
            markersize=4.0,
            elinewidth=0.95,
            capsize=1.9,
            capthick=0.9,
            zorder=4,
        )

    for i, s in enumerate(["NielsenHB_2014_to_PRISM", "NielsenESP_to_PRISM", "HMP2_to_NielsenHB_2014"]):
        for variant, dx, col, m in [("on", -0.132, RED, "s"), ("off", 0.132, TEAL, "o")]:
            z = pairs.loc[(s, "shallow_mlp_es_" + variant)]
            whisker(i + dx, z.point, z.ci_low, z.ci_high, col, m)
    for i, s in enumerate(["PRISM_to_HMP2", "PRISM_to_NielsenHB_2014", "HMP2_full_to_NielsenHB_2014"]):
        z = rank.loc[(s, PRIMARY, "C")]
        expected = "linear_svm" if i < 2 else "random_forest"
        if (z.target_leader, z.target_runner_up) != ("logistic_l2", expected):
            raise ValueError("The displayed model pair must match the observed Object C ranking.")
        whisker(
            i + 3,
            z.target_top2_margin,
            z.target_top2_margin_ci_low,
            z.target_top2_margin_ci_high,
            NAVY,
            "D",
        )
    b.axvline(2.5, color=SLATE, linewidth=0.8, linestyle=":")
    b.axhline(0, color=SLATE, linewidth=0.8, linestyle="--")
    b.set_xlim(-0.5, 5.5)
    b.set_ylim(-26, 13.6)
    b.text(1, 11.65, "B   Direct contrasts", ha="center", fontsize=6.6, weight="bold", color=SLATE)
    b.text(4, 11.65, "C   Top two models", ha="center", fontsize=6.6, weight="bold", color=NAVY)
    b.set_xticks(
        np.arange(6),
        [
            "N-full→\nPRISM\nMLP−L2",
            "N-ESP→\nPRISM\nMLP−L2",
            "HMP2-mat→\nN-full\nMLP−L2",
            "PRISM→\nHMP2-mat\nL2−SVM",
            "PRISM→\nN-full\nL2−SVM",
            "HMP2-full→\nN-full\nL2−RF",
        ],
        fontsize=5.65,
    )
    b.set_yticks(np.arange(-25, 11, 5))
    b.grid(axis="y")
    b.set_ylabel("Paired AUROC difference (pp)")
    fig.legend(
        handles=[
            Line2D([], [], linestyle="", marker=marker, color=col, markersize=4, label=label)
            for marker, col, label in [
                ("s", RED, "MLP with ungrouped ES − L2"),
                ("o", TEAL, "MLP without ES − L2"),
                ("D", NAVY, "Observed top two under C"),
            ]
        ],
        loc="center",
        bbox_to_anchor=(0.793, 0.907),
        fontsize=6.8,
    )
    save(fig, out, "Figure5")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables", type=Path, default=Path("supplementary_tables"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def table(key):
        (source,) = args.tables.glob("Supplementary_Table_" + key + "_*.csv")
        return pd.read_csv(source, float_precision="round_trip")

    rank = (
        table("S13a")
        .set_index(["scope", "panel", "object_or_contrast"], verify_integrity=True)
        .sort_index()
    )
    styles()
    figure5(rank, table("S13b"), args.out)
    figure_s3(rank, args.out)


if __name__ == "__main__":
    main()
