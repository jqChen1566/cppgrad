from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

import jctc_style as S

HERE = Path(__file__).resolve().parent
OUT = HERE


def main():
    np.random.seed(0)
    S.apply_style(base=10.0)

    labels = ["Fuentealba", "α = 0", "Stuttgart–\nKöln", "Expt."]
    re_vals = [3.89261, 3.94193, 3.88517, 3.78]
    w_vals = [1403.64, 1398.70, 1397.20, 1298.0]
    colors = [S.BLUE, S.GRAY, S.GREEN, "white"]
    edges = [S.BLUE, S.GRAY, S.GREEN, S.GRAY]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 2.75),
                             layout="constrained")

    ax = axes[0]
    ax.bar(x, re_vals, color=colors, edgecolor=edges, linewidth=0.8,
           width=0.62)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"$R_e$ (bohr)")
    ax.set_ylim(3.74, 3.98)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.annotate("", xy=(0.0, 3.89261), xytext=(1.0, 3.94193),
                arrowprops=dict(arrowstyle="->", linewidth=1.0,
                                color=S.VERMILLION, shrinkA=4, shrinkB=4))
    ax.text(0.5, 3.948, r"$-0.026$ Å", ha="center", va="bottom",
            fontsize=10.0, color=S.VERMILLION)
    ax.set_title("(a)", loc="left", fontweight="bold")

    ax = axes[1]
    ax.bar(x, w_vals, color=colors, edgecolor=edges, linewidth=0.8,
           width=0.62)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"$\omega_e$ (cm$^{-1}$)")
    ax.set_ylim(1240, 1440)
    ax.yaxis.set_major_locator(MultipleLocator(50))
    ax.annotate("", xy=(0.0, 1403.64), xytext=(1.0, 1398.70),
                arrowprops=dict(arrowstyle="->", linewidth=1.0,
                                color=S.VERMILLION, shrinkA=4, shrinkB=4))
    ax.text(0.5, 1408, r"$+4.9$", ha="center", va="bottom",
            fontsize=10.0, color=S.VERMILLION)
    ax.set_title("(b)", loc="left", fontweight="bold")

    S.save(fig, OUT, "fig2_cpp_effect")


if __name__ == "__main__":
    main()
