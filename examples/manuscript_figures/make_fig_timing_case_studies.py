import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

import jctc_style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE

DATA_DICT = {
    "a": {
        "label": "(a) 13-atom Ca(H2O)4^2+",
        "system": "Ca(H2O)4^2+",
        "natm": 13,
        "nao": 130,
        "nu": 33,
        "protocol": "global-graph; 4 pinned cores; 1 thread",
        "t_geo_s": 390.9,
        "t_ad_s": 780.5,
        "analytic_total_s": 1171.4,
        "cd_serial_s": 25799.0,
        "cd_serial_h": 7.2,
        "cd_parallel_s": 6450.0,
        "speedup_serial": 22.0,
        "speedup_parallel": 5.5,
    },
    "b": {
        "label": "(b) 19-atom Ca(H2O)6^2+",
        "system": "Ca(H2O)6^2+",
        "natm": 19,
        "nao": 132,
        "nu": 51,
        "protocol": "chunked; 4 cores / 4 threads",
        "t_scf_s": 113.6,
        "t_grad_warm_s": 127.3,
        "t_grad_cold_s": 139.2,
        "analytic_total_s": 240.9,
        "cd_serial_s": 11587.0,
        "cd_serial_h": 3.2,
        "cd_parallel_s": 2897.0,
        "speedup_serial": 48.0,
        "speedup_parallel": 12.0,
    },
}


def draw_panel(ax, data, ylim, yticks, yticklabels, title, subtitle,
               first_key, second_key, first_label, second_label,
               first_color, second_color):
    labels = ["Analytic", "CD (4-way)", "CD (serial)"]
    first = data[first_key]
    second = data[second_key]
    total = data["analytic_total_s"]
    cd4 = data["cd_parallel_s"]
    cds = data["cd_serial_s"]
    x = np.arange(3)

    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    # stacked analytic bar
    ax.bar(0, first - ylim[0], 0.62, bottom=ylim[0], color=first_color,
           edgecolor=S.DARKGRAY, linewidth=0.6)
    ax.bar(0, second, 0.62, bottom=first, color=second_color,
           edgecolor=S.DARKGRAY, linewidth=0.6)
    ax.bar(1, cd4 - ylim[0], 0.62, bottom=ylim[0], color=S.ORANGE,
           edgecolor=S.DARKGRAY, linewidth=0.6)
    ax.bar(2, cds - ylim[0], 0.62, bottom=ylim[0], color=S.VERMILLION,
           edgecolor=S.DARKGRAY, linewidth=0.6)

    # speedup multipliers above the two CD bars
    ax.text(1, cd4 * 1.16, f"{data['speedup_parallel']:.1f}×" if data['speedup_parallel'] < 10 else f"{data['speedup_parallel']:.0f}×",
            ha="center", va="bottom", fontsize=10.0)
    ax.text(2, cds * 1.16, f"{data['speedup_serial']:.0f}×",
            ha="center", va="bottom", fontsize=10.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("wall time / s")
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.set_title(title + "\n" + subtitle, loc="left", pad=6, fontsize=10.0)

    handles = [
        Patch(facecolor=first_color, edgecolor=S.DARKGRAY, linewidth=0.6,
              label=first_label),
        Patch(facecolor=second_color, edgecolor=S.DARKGRAY, linewidth=0.6,
              label=second_label),
        Patch(facecolor=S.ORANGE, edgecolor=S.DARKGRAY, linewidth=0.6,
              label="CD (4-way)"),
        Patch(facecolor=S.VERMILLION, edgecolor=S.DARKGRAY, linewidth=0.6,
              label="CD (serial)"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False,
              fontsize=10.0, handlelength=1.2, handletextpad=0.45,
              labelspacing=0.25, borderaxespad=0.35)


def main():
    S.apply_style(base=10.0)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "timing_case_studies.json").write_text(
        json.dumps(DATA_DICT, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(S.DOUBLE_W, 7.1 / 2.54), layout="constrained"
    )

    draw_panel(
        axes[0],
        DATA_DICT["a"],
        ylim=(250.0, 90000.0),
        yticks=[1000, 10000],
        yticklabels=[r"$10^3$", r"$10^4$"],
        title=r"(a) Ca(H$_2$O)$_4^{2+}$, 13 atoms (130 AO, $N_u=33$)",
        subtitle="global-graph; 4 pinned cores; 1 thread",
        first_key="t_geo_s",
        second_key="t_ad_s",
        first_label=r"$t_{\mathrm{geo}}$",
        second_label=r"$t_{\mathrm{AD}}$",
        first_color=S.BLUE,
        second_color=S.SKY,
    )
    draw_panel(
        axes[1],
        DATA_DICT["b"],
        ylim=(60.0, 26000.0),
        yticks=[100, 1000, 10000],
        yticklabels=[r"$10^2$", r"$10^3$", r"$10^4$"],
        title=r"(b) Ca(H$_2$O)$_6^{2+}$, 19 atoms (132 AO, $N_u=51$)",
        subtitle="chunked; 4 cores / 4 threads",
        first_key="t_scf_s",
        second_key="t_grad_warm_s",
        first_label=r"$t_{\mathrm{scf}}$",
        second_label=r"$t_{\mathrm{grad}}$ (warm)",
        first_color=S.BLUE,
        second_color=S.SKY,
    )

    S.save(fig, OUT, "fig_timing_case_studies")


if __name__ == "__main__":
    main()
