from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch

import jctc_style as S

HERE = Path(__file__).resolve().parent
OUT = HERE


def main():
    np.random.seed(0)
    S.apply_style(base=9.0, lw=0.7)

    fig = plt.figure(figsize=(S.TOC_W, S.TOC_H))
    fig.patch.set_facecolor("white")

    ax = fig.add_axes([0.015, 0.24, 0.54, 0.74])
    ax.set_xlim(0.0, 1.353)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(Circle((0.50, 0.52), 0.24, facecolor=S.GRAY,
                        edgecolor=S.GRAY, alpha=0.16, linewidth=0.8,
                        zorder=1))
    ax.add_patch(Circle((1.05, 0.52), 0.12, facecolor=S.GRAY,
                        edgecolor=S.GRAY, alpha=0.28, linewidth=0.8,
                        zorder=1))
    ax.add_patch(Ellipse((0.60, 0.52), 0.34, 0.40, facecolor=S.BLUE,
                         edgecolor=S.BLUE, alpha=0.24, linewidth=1.0,
                         zorder=2))

    ax.text(0.45, 0.52, "+", color=S.BLUE, fontsize=10.0, ha="center",
            va="center", fontweight="bold", zorder=3)
    ax.text(0.75, 0.52, "−", color=S.BLUE, fontsize=10.0, ha="center",
            va="center", fontweight="bold", zorder=3)

    ax.add_patch(FancyArrowPatch((0.75, 0.66), (0.45, 0.66),
                                 arrowstyle="-|>", mutation_scale=7,
                                 color=S.BLUE, linewidth=1.1, zorder=4))
    ax.text(0.60, 0.72, r"$\mu = \alpha f$", color=S.BLUE, fontsize=9.0,
            ha="center", va="bottom")

    for yy in (0.44, 0.52, 0.60):
        ax.add_patch(FancyArrowPatch((0.91, yy), (0.78, yy),
                                     arrowstyle="-|>", mutation_scale=6,
                                     color=S.GRAY, linewidth=0.8,
                                     linestyle=(0, (2.2, 1.8)),
                                     alpha=0.95, zorder=3))
    ax.text(0.86, 0.68, "field", color=S.DARKGRAY, fontsize=9.0,
            ha="center", va="bottom")

    ax.text(0.50, 0.13, "Ca", fontsize=9.5, ha="center", va="center")
    ax.text(1.05, 0.26, "H", fontsize=9.5, ha="center", va="center")

    ax2 = fig.add_axes([0.595, 0.36, 0.385, 0.59])
    re, depth, alpha = 1.9, 1.0, 1.15
    r = np.linspace(0.8, 3.0, 400)
    energy = depth * (1.0 - np.exp(-alpha * (r - re))) ** 2 - depth
    ax2.plot(r, energy, color=S.BLUE, linewidth=1.2, zorder=3)
    ax2.plot([re], [-depth], marker="o", markersize=3.4,
             markerfacecolor=S.ORANGE, markeredgecolor=S.ORANGE, zorder=4)

    rt = 2.40
    et = depth * (1.0 - np.exp(-alpha * (rt - re))) ** 2 - depth
    slope = 2.0 * depth * alpha * (1.0 - np.exp(-alpha * (rt - re))) \
        * np.exp(-alpha * (rt - re))
    tt = np.linspace(rt - 0.62, rt + 0.55, 2)
    ax2.plot(tt, et + slope * (tt - rt), color=S.ORANGE, linewidth=1.3,
             linestyle=(0, (3.0, 1.8)), zorder=2)
    ax2.text(1.70, 0.86, r"$F = -\partial E/\partial R$",
             color=S.VERMILLION, fontsize=9.0, ha="left", va="bottom")

    ax2.set_xlim(0.85, 3.05)
    ax2.set_ylim(-1.18, 1.30)
    ax2.set_xticks([1, 2, 3])
    ax2.set_yticks([])
    ax2.tick_params(axis="x", labelsize=9.0, length=2.4, pad=1.5)
    ax2.set_xlabel("R", fontsize=9.0, labelpad=1.0)
    ax2.set_ylabel("E", fontsize=9.0, labelpad=1.0)

    fig.text(0.5, 0.025,
             "Analytic nuclear gradients for the\ncore-polarization potential",
             ha="center", va="bottom", fontsize=9.0, color="black",
             linespacing=1.15)

    fig.savefig(OUT / "TOC_cjq21_1.pdf")
    fig.savefig(OUT / "TOC_cjq21_1.png", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
