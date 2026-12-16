import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import jctc_style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE


def main():
    np.random.seed(0)
    S.apply_style(base=10.0)
    hist = json.loads((DATA / "m191_opt_history_full.json").read_text(encoding="utf-8"))
    call = np.array([row["call"] for row in hist], dtype=float)
    energy = np.array([row["E"] for row in hist], dtype=float)
    gmax = np.array([row["gmax"] for row in hist], dtype=float)
    t_scf = np.array([row["t_scf"] for row in hist], dtype=float)
    t_grad = np.array([row["t_grad"] for row in hist], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE_W, 2.72),
                             layout="constrained")

    ax = axes[0]
    ax.plot(call, energy - energy[-1], "-o", color=S.BLUE, markersize=2.2,
            linewidth=0.9)
    ax.set_xlabel("function evaluation")
    ax.set_ylabel(r"$E-E_{\mathrm{last}}$ / Ha")
    ax.set_xlim(-2, 125)
    ax.set_ylim(-0.002, 0.044)
    ax.set_yticks([0.0, 0.01, 0.02, 0.03, 0.04])

    ax = axes[1]
    ax.semilogy(call, gmax, "-o", color=S.VERMILLION, markersize=2.2,
                linewidth=0.9)
    ax.axhline(1.0e-3, color=S.DARKGRAY, linewidth=0.8, linestyle=":")
    ax.axhline(5.0e-4, color=S.DARKGRAY, linewidth=0.8, linestyle="--")
    ax.set_xlabel("function evaluation")
    ax.set_ylabel(r"$\max|g|$ / Ha bohr$^{-1}$")
    ax.set_xlim(-2, 125)
    ax.set_ylim(2.0e-5, 4.0e-2)

    ax = axes[2]
    ax.plot(call, t_scf, "-o", color=S.BLUE, markersize=2.2, linewidth=0.9,
            label=r"$t_{\mathrm{scf}}$")
    ax.plot(call, t_grad, "-^", color=S.GREEN, markersize=2.2, linewidth=0.9,
            label=r"$t_{\mathrm{grad}}$")
    ax.set_xlabel("function evaluation")
    ax.set_ylabel("time / s")
    ax.set_xlim(-2, 125)
    ax.set_ylim(20, 130)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.52, 0.44),
              handlelength=2.0, borderaxespad=0.4)

    for ax in axes:
        for boundary in (12.5, 29.5, 105.5, 110.5):
            ax.axvline(boundary, color=S.GRAY, linewidth=0.6, linestyle="-",
                       alpha=0.7, zorder=0)

    S.save(fig, OUT, "m191_opt_convergence")


if __name__ == "__main__":
    main()
