"""SI Figure: CaF/CaO force-residual map over (alpha, rho) and valley profile.

Data snapshots in data/identifiability_grid_ca.json (64-point grid + 3x3 local
refinement) and data/identifiability_map.json (ridge fit and profile).
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import jctc_style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE


def edges_from_centers(x):
    x = np.asarray(x, dtype=float)
    mids = 0.5 * (x[:-1] + x[1:])
    return np.concatenate([[x[0] - 0.5 * (x[1] - x[0])], mids,
                           [x[-1] + 0.5 * (x[-1] - x[-2])]])


def main():
    S.apply_style(base=10.5)
    grid = json.loads((DATA / "identifiability_grid_ca.json").read_text(encoding="utf-8"))
    imap = json.loads((DATA / "identifiability_map.json").read_text(encoding="utf-8"))

    alphas = grid["grid_alpha"]
    rhos = grid["grid_rho"]
    Z = np.zeros((len(alphas), len(rhos)))
    for row in grid["rows"]:
        ia = alphas.index(row["alpha"])
        ir = rhos.index(row["rho"])
        Z[ia, ir] = row["res"]

    best = grid["best_local"]
    near = imap["points_within_1p25_min"]
    ridge = imap["near_valley_ridge_fit"]
    slope = ridge["slope_drho_dalpha"]
    intercept = ridge["intercept"]

    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 3.05),
                             layout="constrained",
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): 2D residual map, log color scale clipped at 0.05 Ha/bohr.
    ax = axes[0]
    xe = edges_from_centers(alphas)
    ye = edges_from_centers(rhos)
    norm = LogNorm(vmin=0.002, vmax=0.05, clip=True)
    mesh = ax.pcolormesh(xe, ye, Z.T, cmap="viridis", norm=norm,
                         shading="flat", rasterized=False)
    ax.set_xlim(0.0, 3.4)
    ax.set_ylim(0.7, 2.5)
    ax.set_xlabel(r"$\alpha$ (bohr$^3$)")
    ax.set_ylabel(r"$\rho$ (bohr)")
    ax.set_title("(a) Residual force map", loc="left", pad=4)

    loc = grid["local_refinement"]
    ax.plot([p["alpha"] for p in loc], [p["rho"] for p in loc], "o",
            markersize=2.8, markerfacecolor="none", markeredgecolor="white",
            markeredgewidth=0.7, linestyle="none", zorder=4)

    # Ridge line through the shallow valley and the local optimum.
    a_line = np.linspace(0.08, 0.72, 60)
    ax.plot(a_line, slope * a_line + intercept, "--", color="white",
            linewidth=1.4, dashes=(4.0, 2.2))
    ax.plot(best["alpha"], best["rho"], marker="*", markersize=11.0,
            color=S.VERMILLION, markeredgecolor="white", markeredgewidth=0.9,
            linestyle="none", zorder=5)
    ax.plot([3.06], [1.53], marker="D", markersize=5.0,
            markerfacecolor="none", markeredgecolor="white",
            markeredgewidth=1.0, linestyle="none")

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.055, pad=0.02, aspect=18,
                        extend="max")
    cbar.solids.set_rasterized(False)
    cbar.set_label(r"$|g|$ (Ha/bohr)", fontsize=10.0)
    cbar.ax.tick_params(labelsize=10.0)
    cbar.set_ticks([0.002, 0.003, 0.005, 0.01, 0.02, 0.05])
    cbar.set_ticklabels(["0.002", "0.003", "0.005", "0.01", "0.02", "0.05"])

    # Panel (b): valley profile - smallest grid residual at each alpha,
    # plus the 3x3 local optimum.
    ax = axes[1]
    prof = imap["profile_by_alpha"]
    pa = np.array([p["alpha"] for p in prof])
    pres = np.array([p["best_res_on_grid"] for p in prof])
    ax.semilogy(pa, pres, "-s", color=S.BLUE, markersize=4.2,
                linewidth=1.2, label=r"grid minimum at each $\alpha$")
    ax.semilogy([best["alpha"]], [best["res"]], marker="*", markersize=11.0,
                color=S.VERMILLION, markeredgecolor="white",
                markeredgewidth=0.9, linestyle="none",
                label="local optimum")
    ax.axhline(best["res"], color=S.GRAY, linestyle="--", linewidth=0.9)
    ax.set_xlim(-0.05, 3.25)
    ax.set_ylim(0.0018, 0.029)
    ax.set_yticks([0.002, 0.003, 0.005, 0.01, 0.02])
    ax.set_yticklabels(["0.002", "0.003", "0.005", "0.01", "0.02"])
    ax.set_xlabel(r"$\alpha$ (bohr$^3$)")
    ax.set_ylabel(r"$|g|$ (Ha/bohr)")
    ax.set_title("(b) Valley profile", loc="left", pad=4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.47, 0.99), frameon=False,
              fontsize=10.0, handletextpad=0.5, borderpad=0.1)

    S.save(fig, OUT, "fig_identifiability")


if __name__ == "__main__":
    main()
