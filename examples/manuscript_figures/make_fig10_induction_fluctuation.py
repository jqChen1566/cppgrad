import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import jctc_style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE

HARTREE_TO_WAVENUMBER = 219474.6313705
SYSTEMS = ["CaH", "BaF", "BaO", "Ca2"]
TITLES = {"CaH": "CaH", "BaF": "BaF", "BaO": "BaO", "Ca2": r"Ca$_2$"}
LABELS = {"CaH": "(a)", "BaF": "(b)", "BaO": "(c)", "Ca2": "(d)"}


def load(system):
    rows = json.loads((DATA / f"m132_{system}.json").read_text(encoding="utf-8"))
    return sorted(rows, key=lambda row: row["r_bohr"])


def arrays(rows):
    r = np.array([row["r_bohr"] for row in rows], dtype=float)
    out = {"r": r}
    for key in ("e_ind", "e_fluc", "e_cpp"):
        out[key + "_scf"] = np.array(
            [row["self_consistent"][key] for row in rows], dtype=float) * 1000.0
        out[key + "_fix"] = np.array(
            [row["fixed"][key] for row in rows], dtype=float) * 1000.0
    out["e_tot"] = np.array([row["e_tot_cpp"] for row in rows], dtype=float)
    return out


def draw_panel(ax, data):
    r = data["r"]
    ax.plot(r, data["e_ind_scf"], "-o", color=S.BLUE, markersize=3.8,
            linewidth=1.1, label=r"$E_{\mathrm{ind}}$ (self-consistent)")
    ax.plot(r, data["e_fluc_scf"], "-s", color=S.VERMILLION, markersize=3.6,
            linewidth=1.1, label=r"$E_{\mathrm{fluc}}$ (self-consistent)")
    ax.plot(r, data["e_ind_fix"], "--", color=S.BLUE, linewidth=1.0,
            alpha=0.55, label=r"$E_{\mathrm{ind}}$ (fixed density)")
    ax.plot(r, data["e_fluc_fix"], "--", color=S.VERMILLION, linewidth=1.0,
            alpha=0.55, label=r"$E_{\mathrm{fluc}}$ (fixed density)")
    ax.axhline(0.0, color=S.GRAY, linewidth=0.7, zorder=0)
    ax.set_xlabel("$R$ (bohr)")
    ax.set_ylabel("energy (mHa)")


def main():
    np.random.seed(0)
    S.apply_style(base=10.0)
    data = {system: arrays(load(system)) for system in SYSTEMS}

    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE_W, 4.9),
                             layout="constrained")
    axes = axes.ravel()

    draw_panel(axes[0], data["CaH"])
    axes[0].set_title(LABELS["CaH"] + " " + TITLES["CaH"], pad=4)
    axes[0].set_xlim(3.3, 4.75)
    axes[0].set_ylim(-33.0, 2.5)

    draw_panel(axes[1], data["BaF"])
    axes[1].set_title(LABELS["BaF"] + " " + TITLES["BaF"], pad=4)
    axes[1].set_yscale("symlog", linthresh=20.0)
    axes[1].set_xlim(2.3, 4.55)
    axes[1].set_ylim(-1.0e4, 1.5e2)
    axes[1].set_yticks([-1.0e4, -1.0e3, -1.0e2, -10.0, 0.0, 10.0, 1.0e2])
    axes[1].set_yticklabels([r"$-10^{4}$", r"$-10^{3}$", r"$-10^{2}$",
                             r"$-10$", r"$0$", r"$10$", r"$10^{2}$"])

    draw_panel(axes[2], data["BaO"])
    axes[2].set_title(LABELS["BaO"] + " " + TITLES["BaO"], pad=4)
    axes[2].set_yscale("symlog", linthresh=20.0)
    axes[2].set_xlim(2.7, 4.3)
    axes[2].set_ylim(-1.0e3, 1.5e2)
    axes[2].set_yticks([-1.0e3, -1.0e2, -10.0, 0.0, 10.0, 1.0e2])
    axes[2].set_yticklabels([r"$-10^{3}$", r"$-10^{2}$", r"$-10$",
                             r"$0$", r"$10$", r"$10^{2}$"])

    d = data["Ca2"]
    r = d["r"]
    draw_panel(axes[3], d)
    axes[3].set_title(LABELS["Ca2"] + " " + TITLES["Ca2"], pad=4)
    axes[3].set_xlim(6.8, 13.2)
    axes[3].set_ylim(-61.0, 3.0)
    e_rel = (d["e_tot"] - d["e_tot"].min()) * HARTREE_TO_WAVENUMBER
    selected = r >= 9.0
    ax_r = axes[3].twinx()
    ax_r.plot(r[selected], e_rel[selected], ":", color=S.DARKGRAY,
              linewidth=1.2)
    ax_r.set_ylim(-10.0, 265.0)
    ax_r.set_yticks([0, 50, 100, 150, 200, 250])
    ax_r.set_ylabel(r"$E_{\mathrm{tot}}-E_{\min}$ (cm$^{-1}$)",
                    color=S.DARKGRAY)
    ax_r.tick_params(axis="y", colors=S.DARKGRAY)

    handles, labels = axes[0].get_legend_handles_labels()
    order = [0, 2, 1, 3]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside lower center", ncol=2, frameon=False,
               fontsize=10.0, handlelength=2.4, columnspacing=1.6,
               labelspacing=0.35)

    S.save(fig, OUT, "fig10_induction_fluctuation")


if __name__ == "__main__":
    main()
