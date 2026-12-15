import matplotlib
matplotlib.use("Agg")
import matplotlib._mathtext as _mathtext

_mathtext.SHRINK_FACTOR = 0.9

import matplotlib.pyplot as plt

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
YELLOW = "#F0E442"
GRAY = "#999999"
DARKGRAY = "#4D4D4D"
LIGHTGRAY = "#D9D9D9"

SINGLE_W = 8.25 / 2.54
DOUBLE_W = 17.78 / 2.54
TOC_W = 8.25 / 2.54
TOC_H = 4.45 / 2.54


def apply_style(base=10.0, lw=0.8):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "xtick.labelsize": base,
        "ytick.labelsize": base,
        "legend.fontsize": base,
        "legend.frameon": False,
        "axes.linewidth": lw,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": lw,
        "ytick.major.width": lw,
        "xtick.minor.width": 0.6 * lw,
        "ytick.minor.width": 0.6 * lw,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "lines.linewidth": 1.1,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.8,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.02,
        "axes.grid": False,
    })


def save(fig, out_dir, stem):
    fig.savefig(out_dir / (stem + ".pdf"))
    fig.savefig(out_dir / (stem + ".png"), dpi=300)
    plt.close(fig)
