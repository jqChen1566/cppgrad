import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import jctc_style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE

MARKERS = {"1": "^", "2": "o", "12": "s", "lanthanide": "D"}
COLORS = {"1": S.ORANGE, "2": S.BLUE, "12": S.PURPLE, "lanthanide": "black"}


def load_rows():
    rows = []
    with open(DATA / "fig6_combined_benchmark.csv", newline="",
              encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "system": row["system"],
                "group": row["group"],
                "alpha": float(row["alpha_au"]),
                "re_off": float(row["Re_ECPonly_angstrom"]),
                "re_cpp": float(row["Re_CPP_angstrom"]),
                "w_off": float(row["omega_ECPonly_cm1"]),
                "w_cpp": float(row["omega_CPP_cm1"]),
            })
    return rows


def main():
    np.random.seed(0)
    S.apply_style(base=10.0)
    rows = load_rows()

    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 3.05),
                             layout="constrained")

    a_offsets = {
        "LiH": (-8, 8), "NaH": (7, -3), "CaH": (-6, -12), "SrH": (7, -10),
        "BaH": (-10, -15), "ZnH": (7, 4), "CdH": (7, -10),
        "HgH": (6, 4), "YbF": (6, 9),
    }
    b_offsets = {
        "LiH": (0, 8, "center"), "NaH": (8, 4, "left"),
        "CaH": (8, 4, "left"), "SrH": (7, 0, "left"),
        "BaH": (0, 8, "center"), "ZnH": (0, -12, "center"),
        "CdH": (7, -6, "left"), "HgH": (-8, 0, "right"),
        "YbF": (0, -16, "center"),
    }

    for row in rows:
        dre = (row["re_cpp"] - row["re_off"]) * 1000.0
        dw = row["w_cpp"] - row["w_off"]
        group = row["group"]
        color = COLORS[group]
        style = {
            "marker": MARKERS[group],
            "color": color,
            "linestyle": "none",
            "markersize": 6.0,
        }
        axes[0].plot(row["alpha"], dre, **style)
        if row["system"] == "HgH":
            axes[1].plot(row["alpha"], dw, marker=MARKERS[group],
                         color=color, linestyle="none", markersize=6.0,
                         markerfacecolor="none", markeredgewidth=1.1)
        else:
            axes[1].plot(row["alpha"], dw, **style)
        axes[0].annotate(row["system"], (row["alpha"], dre),
                         xytext=a_offsets[row["system"]],
                         textcoords="offset points", fontsize=10.0)
        bdx, bdy, bha = b_offsets[row["system"]]
        axes[1].annotate(row["system"], (row["alpha"], dw),
                         xytext=(bdx, bdy), textcoords="offset points",
                         fontsize=10.0, ha=bha, va="center")

    for ax in axes:
        ax.axhline(0.0, color=S.GRAY, linewidth=0.8, zorder=0)
        ax.set_xlabel(r"core polarizability $\alpha$ (a.u.)")
        ax.set_xlim(-0.6, 11.8)
        ax.xaxis.set_major_locator(MultipleLocator(2))

    axes[0].set_ylabel(r"$\Delta R_e$ (CPP − ECP-only, mÅ)")
    axes[0].set_ylim(-145.0, 48.0)
    axes[0].set_yticks([-120, -90, -60, -30, 0, 30])
    axes[0].set_title("(a)", loc="left", fontweight="bold")

    axes[1].set_ylabel(r"$\Delta\omega_e$ (CPP − ECP-only, cm$^{-1}$)")
    axes[1].set_ylim(-900.0, 300.0)
    axes[1].set_yticks([-800, -600, -400, -200, 0, 200])
    axes[1].set_title("(b)", loc="left", fontweight="bold")

    handles = [
        plt.Line2D([], [], marker=MARKERS["1"], color=COLORS["1"],
                   linestyle="none", markersize=6.0, label="group 1"),
        plt.Line2D([], [], marker=MARKERS["2"], color=COLORS["2"],
                   linestyle="none", markersize=6.0, label="group 2"),
        plt.Line2D([], [], marker=MARKERS["12"], color=COLORS["12"],
                   linestyle="none", markersize=6.0, label="group 12"),
        plt.Line2D([], [], marker=MARKERS["lanthanide"],
                   color=COLORS["lanthanide"], linestyle="none",
                   markersize=6.0, label="lanthanide"),
    ]
    axes[1].legend(handles=handles, fontsize=10.0, frameon=False,
                   loc="lower left", handletextpad=0.4, borderaxespad=0.4)

    S.save(fig, OUT, "fig6_combined_benchmark")


if __name__ == "__main__":
    main()
