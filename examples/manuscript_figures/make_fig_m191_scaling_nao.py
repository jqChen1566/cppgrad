import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

import jctc_style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE

ORDER = ["CaH_small", "CaH_35", "water6_70", "water4_130", "water6_132"]
KEY_LINES = [
    r"1  CaH (STO-3G)",
    r"2  CaH (6s4p2d)",
    r"3  Ca(H$_2$O)$_6$ (STO-3G)",
    r"4  Ca(H$_2$O)$_4$ (cc-pVDZ)",
    r"5  Ca(H$_2$O)$_6$ (O cc-pVDZ, H STO-3G)",
]


def main():
    np.random.seed(0)
    S.apply_style(base=9.5)
    raw = json.loads((DATA / "m191_scaling_warm.json").read_text(encoding="utf-8"))
    rows = [raw[name] for name in ORDER]

    nao = np.array([r["nao"] for r in rows], dtype=float)
    t_scf = np.array([r["t_scf"] for r in rows], dtype=float)
    t_cpp = np.array([r["t_cpp_warm"] for r in rows], dtype=float)
    t_tot = np.array([r["t_grad_total"] for r in rows], dtype=float)

    fig = plt.figure(figsize=(S.SINGLE_W, 3.42), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.46])
    ax = fig.add_subplot(gs[0])
    axk = fig.add_subplot(gs[1])
    axk.axis("off")

    ax.loglog(nao, t_scf, "-o", color=S.BLUE, markersize=4.2,
              linewidth=1.1, label=r"$t_{\mathrm{scf}}$")
    ax.loglog(nao, t_cpp, "-s", color=S.VERMILLION, markersize=4.0,
              linewidth=1.1, label=r"$t_{\mathrm{cpp}}$")
    ax.loglog(nao, t_tot, "-^", color=S.GREEN, markersize=4.2,
              linewidth=1.1, label=r"$t_{\mathrm{grad}}$")

    xg = np.array([9.0, 160.0])
    y2 = t_cpp[0] * (xg / xg[0]) ** 2
    y3 = t_cpp[0] * (xg / xg[0]) ** 3
    ax.loglog(xg, y2, "--", color=S.GRAY, linewidth=0.8)
    ax.loglog(xg, y3, ":", color=S.GRAY, linewidth=0.8)
    ax.text(30.0, t_cpp[0] * (30.0 / xg[0]) ** 2 * 1.3, r"$N^{2}$",
            color=S.DARKGRAY, fontsize=9.5, ha="center", va="bottom")
    ax.text(30.0, t_cpp[0] * (30.0 / xg[0]) ** 3 * 1.3, r"$N^{3}$",
            color=S.DARKGRAY, fontsize=9.5, ha="center", va="bottom")

    badges = [
        (0, (9.0, 0.674), (-15.0, 0.0)),
        (1, (35.0, 3.60), (0.0, -15.0)),
        (2, (72.0, 17.62), (0.0, -14.0)),
        (3, (130.0, 37.63), (-8.0, -14.0)),
        (4, (132.0, 86.94), (0.0, 11.0)),
    ]
    for idx, xy, offset in badges:
        ax.annotate(str(idx + 1), xy=xy, xytext=offset,
                    textcoords="offset points", fontsize=9.5,
                    fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.16", facecolor="white",
                              edgecolor="none", alpha=0.9),
                    zorder=5)

    ax.set_xlabel(r"$N_{\mathrm{AO}}$")
    ax.set_ylabel("wall time / s")
    ax.set_xlim(5.8, 220.0)
    ax.set_ylim(0.12, 250.0)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 4, 5, 6, 7, 8, 9)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 4, 5, 6, 7, 8, 9)))
    ax.legend(frameon=False, loc="upper left", handlelength=1.8,
              borderaxespad=0.4, labelspacing=0.35)

    for i, line in enumerate(KEY_LINES):
        axk.text(0.0, 0.98 - i * 0.205, line, transform=axk.transAxes,
                 ha="left", va="top", fontsize=9.5)

    S.save(fig, OUT, "fig_m191_scaling_nao")


if __name__ == "__main__":
    main()
