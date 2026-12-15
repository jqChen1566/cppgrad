import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import jctc_style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE


def main():
    np.random.seed(0)
    S.apply_style(base=9.5)
    raw = json.loads((DATA / "m191_scaling_warm.json").read_text(encoding="utf-8"))

    systems = ["CaSr", "CaZn"]
    one = {key: raw[key + "_1c"] for key in systems}
    two = {key: raw[key] for key in systems}

    x = np.arange(len(systems))
    width = 0.32
    fig, axes = plt.subplots(2, 1, figsize=(S.SINGLE_W, 3.02),
                             layout="constrained")

    panels = [
        ("CPP-SCF time", "t_scf"),
        ("total gradient time", "t_grad_total"),
    ]
    for ax, (title, key) in zip(axes, panels):
        v1 = [one[name][key] for name in systems]
        v2 = [two[name][key] for name in systems]
        ax.bar(x - width / 2, v1, width, color=S.SKY, edgecolor=S.DARKGRAY,
               linewidth=0.6, label=r"$N_{\mathrm{CPP}}=1$")
        ax.bar(x + width / 2, v2, width, color=S.BLUE, edgecolor=S.DARKGRAY,
               linewidth=0.6, label=r"$N_{\mathrm{CPP}}=2$")
        for xi, value in zip(x - width / 2, v1):
            ax.text(xi, value, f"{value:.2f}", ha="center", va="bottom",
                    fontsize=9.5)
        for xi, value in zip(x + width / 2, v2):
            ax.text(xi, value, f"{value:.2f}", ha="center", va="bottom",
                    fontsize=9.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["CaSr\n(closed shell)", "CaZn$^+$\n(open shell)"])
        ax.set_ylabel("time / s")
        ax.set_title(title, pad=4)
        ax.set_ylim(0.0, max(v1 + v2) * 1.32)
        if key == "t_scf":
            ax.set_yticks([0.0, 0.25, 0.5, 0.75])
        else:
            ax.set_yticks([0, 1, 2, 3])

    handles = [
        Patch(facecolor=S.SKY, edgecolor=S.DARKGRAY, linewidth=0.6,
              label=r"$N_{\mathrm{CPP}}=1$"),
        Patch(facecolor=S.BLUE, edgecolor=S.DARKGRAY, linewidth=0.6,
              label=r"$N_{\mathrm{CPP}}=2$"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2,
               frameon=False, fontsize=9.5, handlelength=1.6,
               columnspacing=1.8)

    S.save(fig, OUT, "fig_m191_scaling_ncpp")


if __name__ == "__main__":
    main()
