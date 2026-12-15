from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import jctc_style as S

HERE = Path(__file__).resolve().parent
OUT = HERE


def main():
    np.random.seed(0)
    S.apply_style(base=10.0)

    bases = ["Stuttgart-\nDZ", "6s4p", "6s4p2d", "7s5p2d"]
    xb = np.arange(4)
    re = {
        "CaH": ([3.89261, 3.9728, 3.78733], [0, 1, 2], S.BLUE),
        "SrH": ([4.22533, 4.2676, 4.07165], [0, 1, 2], S.GREEN),
        "BaH": ([4.60589, 4.5692, 4.28711, 4.28740], [0, 1, 2, 3],
                S.VERMILLION),
    }
    w = {
        "CaH": ([1403.64, 1272.5, 1291.04], [0, 1, 2], S.BLUE),
        "SrH": ([1262.78, 1154.5, 1181.69], [0, 1, 2], S.GREEN),
        "BaH": ([1131.27, 1067.8, 1120.72, 1121.19], [0, 1, 2, 3],
                S.VERMILLION),
    }
    expt = {"CaH": (3.78, 1298.0), "SrH": (4.05, 1206.0), "BaH": (4.22, 1168.0)}

    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 2.85),
                             layout="constrained")

    for idx, (ax, data, ylab) in enumerate([
        (axes[0], re, r"$R_e$ (bohr)"),
        (axes[1], w, r"$\omega_e$ (cm$^{-1}$)"),
    ]):
        for name, (vals, xs, color) in data.items():
            ax.plot(xs, vals, marker="o", markersize=4.2, linewidth=1.1,
                    color=color, label=name)
            ax.axhline(expt[name][idx], color=color, linewidth=1.0,
                       linestyle=":")
        ax.set_xticks(xb)
        ax.set_xticklabels(bases)
        ax.set_xlim(-0.45, 3.45)
        ax.set_ylabel(ylab)
        ax.legend(loc="upper right", handlelength=1.4, borderaxespad=0.4)
        ax.set_title("(a)" if idx == 0 else "(b)", loc="left",
                     fontweight="bold")

    axes[0].set_ylim(3.70, 4.68)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.1))
    axes[1].set_ylim(1040, 1440)
    axes[1].yaxis.set_major_locator(MultipleLocator(100))

    S.save(fig, OUT, "fig3_basis_convergence")


if __name__ == "__main__":
    main()
