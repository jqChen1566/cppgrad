from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

import jctc_style as S

HERE = Path(__file__).resolve().parent
OUT = HERE


def main():
    np.random.seed(0)
    S.apply_style(base=9.5)

    h = np.array([1.0e-2, 5.0e-3, 2.5e-3, 1.25e-3])
    res_40 = np.array([1.443e-6, 3.561e-7, 8.431e-8, 1.637e-8])
    res_42 = np.array([1.122e-6, 2.772e-7, 6.602e-8, 1.322e-8])
    rich = {4.0: 6.279e-9, 4.2: 4.379e-9}

    fig, ax = plt.subplots(figsize=(S.SINGLE_W, 2.62), layout="constrained")

    ax.loglog(h, res_40, "-o", color=S.BLUE, markersize=4.0, linewidth=1.1,
              label=r"$R=4.0$ bohr")
    ax.loglog(h, res_42, "-s", color=S.VERMILLION, markersize=3.9,
              linewidth=1.1, label=r"$R=4.2$ bohr")

    ref = res_40[0] * (h / h[0]) ** 2
    ax.loglog(h, ref, ":", color=S.GRAY, linewidth=1.1, label=r"$h^{2}$")

    for i, (key, value) in enumerate(rich.items()):
        ax.axhline(value, color=S.DARKGRAY, linewidth=0.9,
                   linestyle=(0, (3.5, 2.2)),
                   label="Richardson" if i == 0 else None)

    ax.text(1.22e-2, 7.8e-9, r"$6.3\times10^{-9}$", ha="right", va="bottom",
            fontsize=9.5, color=S.DARKGRAY)
    ax.text(1.22e-2, 3.45e-9, r"$4.4\times10^{-9}$", ha="right", va="top",
            fontsize=9.5, color=S.DARKGRAY)

    ax.annotate("slope 2.15", xy=(5.0e-3, 3.56e-7), xytext=(4.4e-3, 1.05e-6),
                fontsize=9.5, color=S.BLUE,
                arrowprops=dict(arrowstyle="-", linewidth=0.6, color=S.BLUE,
                                shrinkA=3.0, shrinkB=2.0))
    ax.annotate("slope 2.13", xy=(5.0e-3, 2.77e-7), xytext=(4.0e-3, 1.20e-7),
                fontsize=9.5, color=S.VERMILLION,
                arrowprops=dict(arrowstyle="-", linewidth=0.6,
                                color=S.VERMILLION, shrinkA=3.0, shrinkB=2.0))

    ax.set_xlabel(r"Step $h$ (bohr)")
    ax.set_ylabel(r"$|g_{\mathrm{analytic}}-g_{\mathrm{FD}}|$ (Hartree/bohr)")
    ax.set_xlim(9.5e-4, 1.35e-2)
    ax.set_ylim(1.0e-9, 3.2e-6)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
    ax.legend(frameon=False, loc="upper left", fontsize=9.5,
              handlelength=1.3, borderaxespad=0.3, labelspacing=0.3)

    S.save(fig, OUT, "fig_grad_scaling")


if __name__ == "__main__":
    main()
