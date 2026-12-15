import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import jctc_style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE

H2MH = 1000.0


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def main():
    np.random.seed(0)
    S.apply_style(base=10.0)
    landscape = load("fig7_scf_landscape.json")
    collapse = load("fig7_scf_collapse.json")

    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE_W, 3.05),
                             layout="constrained")

    alphas = [row["alpha"] for row in landscape]
    e0 = landscape[0]["e_cold"]

    ax = axes[0]
    d_cold = [(row["e_cold"] - e0) * H2MH for row in landscape]
    d_warm = [(row["e_warm"] - e0) * H2MH for row in landscape]
    ax.plot(alphas, d_cold, "-o", color=S.BLUE, markersize=4.0,
            linewidth=1.1, label="cold start")
    ax.plot(alphas, d_warm, "--o", color=S.BLUE, markersize=4.2,
            markerfacecolor="none", linewidth=1.0, label="warm start")
    ax.axvline(3.06, color=S.GRAY, linewidth=0.7, linestyle=":")
    ax.annotate(r"$\alpha=3.06$" "\n" r"$-23.58$ mHa", xy=(3.06, -23.58),
                xytext=(2.95, 1.5), fontsize=10.0, ha="right", va="top",
                arrowprops=dict(arrowstyle="-", color=S.GRAY, linewidth=0.6,
                                shrinkA=2.0, shrinkB=2.0))
    ax.set_xlabel(r"core polarizability $\alpha$ (a.u.)")
    ax.set_ylabel(r"$E(\alpha)-E(0)$ (mHa)")
    ax.set_xlim(-0.15, 4.75)
    ax.set_ylim(-40.0, 3.0)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.legend(frameon=False, loc="lower left", handlelength=1.8)
    ax.set_title("(a)", loc="left", fontweight="bold")

    ax = axes[1]
    cyc_cold = [row["cycles_cold"] for row in landscape]
    cyc_warm = [row["cycles_warm"] for row in landscape]
    ax.plot(alphas, cyc_cold, "-s", color=S.VERMILLION, markersize=3.8,
            linewidth=1.1, label="cold start")
    ax.plot(alphas, cyc_warm, "--s", color=S.VERMILLION, markersize=4.2,
            markerfacecolor="none", linewidth=1.0, label="warm start")
    ax.set_xlabel(r"core polarizability $\alpha$ (a.u.)")
    ax.set_ylabel("SCF cycles")
    ax.set_xlim(-0.15, 4.75)
    ax.set_ylim(0, 18)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.legend(frameon=False, loc="upper left", handlelength=1.8)
    ax.set_title("(b)", loc="left", fontweight="bold")

    ax = axes[2]
    rows = [row for row in collapse if abs(row["alpha"] - 3.06) < 1e-9]
    cold = {row["R"]: row["e_tot"] for row in rows if row["tag"] == "cold"}
    scan_r = sorted(cold)
    prod_r = [3.70, 3.80, 3.90, 4.00, 4.10]
    prod_e = [-1.1817472450, -1.1819887166, -1.1816202870,
              -1.1807239237, -1.1793726596]
    union = dict(zip(scan_r, [cold[r] for r in scan_r]))
    union.update(dict(zip(prod_r, prod_e)))
    ugrid = sorted(union)
    emin = min(union.values())
    ax.plot(ugrid, [(union[r] - emin) * H2MH for r in ugrid], "-",
            color=S.BLUE, linewidth=1.1)
    ax.plot(scan_r, [(cold[r] - emin) * H2MH for r in scan_r], "o",
            color=S.BLUE, markersize=4.0, linestyle="none",
            label="scan (cold/warm)")
    ax.plot(prod_r, [(e - emin) * H2MH for e in prod_e], "s", color="black",
            markersize=4.3, markerfacecolor="none", markeredgewidth=1.0,
            linestyle="none", label="scan points (S10/S13)")
    ax.set_xlabel(r"$R$ (bohr)")
    ax.set_ylabel(r"$E-E_{\min}$ (mHa)")
    ax.set_xlim(3.3, 4.3)
    ax.set_ylim(-0.35, 6.3)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.legend(frameon=False, loc="upper center", fontsize=9.0,
              handlelength=1.6, borderaxespad=0.4)
    ax.set_title("(c)", loc="left", fontweight="bold")

    S.save(fig, OUT, "fig7_scf_landscape_m191d")


if __name__ == "__main__":
    main()
