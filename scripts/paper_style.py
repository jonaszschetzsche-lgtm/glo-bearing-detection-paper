"""Common figure style of the paper figures (Fig. 2 simulation, real-data figure).

Arial at 8 pt for every text element; figures are created at the final IEEE width (single column
3.5 in, double column 7.16 in) and saved without cropping, so they are placed at 100 % scale.
Liberation Sans (metric-compatible with Arial) is used if Arial is not installed.
"""
COL_W = 3.5     # IEEE single-column width (in)
DBL_W = 7.16    # IEEE double-column width (in)
FONT_PT = 8

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold", "mathtext.sf": "sans", "mathtext.cal": "sans:italic",
    "text.usetex": False,
    "font.size": FONT_PT, "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT,
    "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
    "legend.title_fontsize": FONT_PT, "figure.titlesize": FONT_PT, "figure.labelsize": FONT_PT,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.labelpad": 2, "axes.titlepad": 3,
    "grid.color": "#D3D3D3", "grid.linestyle": ":", "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType (editable, accepted by IEEE PDF eXpress)
    "savefig.pad_inches": 0,
    "figure.constrained_layout.h_pad": 0.01, "figure.constrained_layout.w_pad": 0.01,
    "figure.constrained_layout.hspace": 0.02, "figure.constrained_layout.wspace": 0.02,
}


def apply(plt):
    plt.rcParams.update(RC)
