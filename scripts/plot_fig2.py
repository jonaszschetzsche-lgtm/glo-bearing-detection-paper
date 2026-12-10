#!/usr/bin/env python
"""Fig. 2: P_D vs SNR for 3 noise types (rows) x 2 fault types (columns).

Reads the output of run_simulation.py; runs in seconds on a CPU.

Usage:
    python scripts/plot_fig2.py                         # data/simulation/fig2_simulation.npz -> figures/fig2_pd_vs_snr.pdf
    python scripts/plot_fig2.py --layout single         # single-column variant
    python scripts/plot_fig2.py --results results/fig2_simulation.npz   # after re-running the simulation
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from glo.evaluation import pd_curve  # noqa: E402

import paper_style  # noqa: E402  (scripts/paper_style.py)
LABELS = {"glo_pulse_train": "GLO-PT (prop.)", "glo_multiharmonic": "GLO-MH (prop.)",
          "rcc": "RCC", "ics2": "ICS2", "lcgram": "LCgram", "pesogram": "PESOgram"}
ORDER = list(LABELS)  # plotting and legend order
ROWS = {"gaussian": "Gaussian", "logistic": "Logistic", "student_t": "Student-$t$"}
COLS = {"OR": "Outer race fault", "IR": "Inner race fault"}


def line_styles():
    """Proposed methods bold and filled, reference methods muted with open markers."""
    st = {
        "glo_pulse_train": dict(color="#0B4F9C", marker="o", linestyle="-", lw=1.8, ms=4.6, mfc="#0B4F9C", zorder=6),
        "glo_multiharmonic": dict(color="#C0392B", marker="s", linestyle="-", lw=1.8, ms=4.3, mfc="#C0392B", zorder=5),
    }
    ref_colors = ["#5E9373", "#9A7BB6", "#B88D45", "#6890AE"]
    ref_markers = ["^", "D", "v", ">"]
    ref_ls = [(0, (5, 2)), (0, (1, 1.5)), (0, (6, 2, 1, 2)), (0, (3, 1.5, 1, 1.5, 1, 1.5))]
    st.update({n: dict(color=c, marker=m, linestyle=l, lw=1.25, ms=4.0, mfc="white", mew=1.1, zorder=3)
               for n, c, m, l in zip(["rcc", "ics2", "lcgram", "pesogram"], ref_colors, ref_markers, ref_ls)})
    return st


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "data" / "simulation" / "fig2_simulation.npz",
                   help="output of run_simulation.py (default: the Monte Carlo results used in the paper)")
    p.add_argument("--out", type=Path, default=None,
                   help="default: figures/fig2_pd_vs_snr.pdf (double) or figures/fig2_pd_vs_snr_single.pdf")
    p.add_argument("--layout", choices=["double", "single"], default="double",
                   help="double: 7.16 in wide (one legend row); single: 3.5 in wide (IEEE column)")
    p.add_argument("--pfa", type=float, default=0.1)
    a = p.parse_args()
    out = a.out or ROOT / "figures" / ("fig2_pd_vs_snr.pdf" if a.layout == "double" else "fig2_pd_vs_snr_single.pdf")

    r = np.load(a.results)
    qf, snr = r["qf"], r["snr"]
    noise_types, fault_types = list(r["noise_types"]), list(r["fault_types"])
    methods = [str(m) for m in r["methods"]] if "methods" in r else ORDER[:2] + ORDER[3:]
    snr_db = 10 * np.log10(snr[1:])

    paper_style.apply(plt)
    single = a.layout == "single"
    size = (paper_style.COL_W, 3.9) if single else (paper_style.DBL_W, 2.85)
    st = line_styles()
    scale = 0.7 if single else 0.85   # markers and lines relative to the screen style
    for v in st.values():
        v["ms"], v["lw"] = v.get("ms", 4) * scale, v.get("lw", 1.2) * (0.8 if single else 0.85)
    fig, axs = plt.subplots(len(noise_types), len(fault_types), sharex=True, sharey=True, squeeze=False,
                            figsize=size, layout="constrained")
    for i_n, nt in enumerate(noise_types):
        for i_f, ft in enumerate(fault_types):
            ax = axs[i_n, i_f]
            for name in sorted(methods, key=ORDER.index):
                i = methods.index(name)
                ax.plot(snr_db, pd_curve(qf[i_n, i_f, i], a.pfa), label=LABELS[name],
                        markevery=max(1, len(snr_db) // 8), **st[name])
            ax.axhline(a.pfa, color="black", linestyle="--", linewidth=0.7, zorder=1)
            if i_n == 0 and i_f == 0:
                ax.text(0.97, a.pfa + 0.03, r"$P_{\mathrm{FA}}=$" + f"{a.pfa:g}", transform=ax.get_yaxis_transform(),
                        ha="right", va="bottom",
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
            ax.set_xlim(snr_db[0], snr_db[-1])
            ticks = np.arange(np.ceil(snr_db[0] / 5) * 5, snr_db[-1] + 1e-9, 5)
            ax.set_xticks(ticks, [f"{t:.0f}".replace("-", "\u2212") for t in ticks])
            ax.grid(True)
            if i_n == 0:
                ax.set_title(COLS[ft])
            if i_f == len(fault_types) - 1:
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(ROWS[nt], rotation=90, labelpad=3)
    fig.supxlabel(r"SNR in dB")
    fig.supylabel(r"$P_{\mathrm{D}}$")
    legend = {}  # one entry per method
    for ax in axs.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(l, h)
    labels = sorted(legend, key=list(LABELS.values()).index)
    handles = [legend[l] for l in labels]
    fig.legend(handles, labels, loc="outside upper center", ncol=2 if single else len(labels), frameon=False,
               columnspacing=1.0 if single else 1.2, handletextpad=0.4, handlelength=2.6 if single else 3.0,
               borderaxespad=0.1)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
