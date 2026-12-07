#!/usr/bin/env python
"""Real-data figure and tables: outer-race fault, incident 1.

Reads the detector statistics of the records of the study (scripts/compute_real_data.py):
    data/real_data/statistics.npz      the 365 records of the incident window and of H0
    data/real_data/statistics_T26.npz  the same records cropped to 26.2 s
    data/real_data/statistics_T52.npz  ... cropped to 52.4 s (robustness checks)

Time is given in days relative to the first record (day 0); one record per day at most.

Acquisition during the incident: the sampling rate was changed twice at a constant
N = 262144 samples per record,
    10 kHz -> 5 kHz   on day 35  (records 26 s -> 52 s),
    5 kHz  -> 2.5 kHz on day 60  (records 52 s -> 105 s).
The first indications of the fault appear as soon as the records are 52 s long; the true onset
may lie earlier but cannot be resolved with the 26 s records.

Labels (day ranges, last day inclusive)
------
H1          days 60 - 147: fault established (all methods agree), split into
              early H1  days 60 - 91 (first month: weak, still developing fault)
              late H1   days 92 - 147 (strong fault: every usable detector saturates).
transition  days 35 - 59: fault plausibly present but intermittent; excluded from both classes
            (reported separately against H0).
H0          days 211 - 625: healthy records after incident 1. The fault signature ends abruptly
            between day 209 and day 211 in every method (bearing repaired / replaced); H0 starts
            with the first record after it.
The period boundaries day 35 and day 60 coincide with the sampling-rate changes, so every period
has a single record length: transition 52 s, H1 105 s; H0 is 52 s except days 211 - 228 (105 s).

Evaluation protocol (identical for every method)
-----------------------------------------------
* CFAR normalization per record by the median / MAD of the off-band region (|f / f_c - 1| > 0.75 %).
* Score of a record: maximum of the normalized statistic in the fault band (|f / f_c - 1| <= 0.5 %);
  for RCC its sum over the fault band (RCC sums over the search band; at a single cyclic frequency
  RCC and ICS2 are the same statistic, so ICS2 is the fault-band maximum of the same values).
* Significance maps: empirical p-value of every normalized value w.r.t. all values (every
  frequency bin) of the H0 records.
* ROC thresholds: (1 - P_FA) quantile of the H0 scores. Alarm: at least 3 of the last 5 records
  above the P_FA = 0.01 threshold (causal: the day an online monitor would raise it).
  Label-free thresholds: quantile of the maxima (RCC: sums) over off-band windows as wide as the
  fault band, pooled over all records.
* 95 % CIs / paired p-values: stratified block bootstrap over 7-day blocks (days 0-6, 7-13, ...).

Outputs
-------
figures/fig_real_world.pdf            significance maps over time and f_f / f_shaft, early phase
                                      (days 0 - 108; one IEEE column)
results/table_periods.csv / .tex      AUC and P_D at P_FA = 0.01 per period (transition / early H1 /
                                      late H1 / H1) and the alarm days
figures/fig_real_world_roc.pdf        supplementary: ROC (H1 vs. H0) and detection rate over time
results/table_onset_sensitivity.csv / .tex   supplementary: AUC and P_D for several onsets
results/table_real_world.md           CIs, paired tests (early H1 and all of H1), label-free
                                      thresholds, calibration, alarms on H0, equal-length checks

Usage
-----
    python scripts/paper_real_data.py
    python scripts/paper_real_data.py --statistics /path/to/statistics.npz   # other statistics file
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


sys.path.insert(0, str(ROOT / "scripts"))
import paper_style  # noqa: E402

TITLE = "Outer-race fault, incident 1"
CENTER, BAND, GUARD = 6.17, 0.005, 0.0075
METHODS = ["glo_pulse_train", "glo_multiharmonic", "rcc", "ics2", "lcgram", "pesogram"]
MAP_METHODS = ["glo_pulse_train", "glo_multiharmonic", "rcc", "lcgram", "pesogram"]   # Fig. 1 rows
STATISTIC = {"ics2": "rcc"}       # at a single cyclic frequency ICS2 equals RCC: same per-frequency values
BAND_SUM = {"rcc"}                # record score: sum over the fault band (others: maximum)
PROPOSED = ["glo_pulse_train", "glo_multiharmonic"]
LABELS = {"glo_pulse_train": "GLO pulse train (prop.)", "glo_multiharmonic": "GLO multiharmonic (prop.)",
          "rcc": "RCC (band sum)", "ics2": "ICS2 (band max.)", "lcgram": "LCgram", "pesogram": "PESOgram"}
SHORT = {"glo_pulse_train": "GLO-PT", "glo_multiharmonic": "GLO-MH", "rcc": "RCC", "ics2": "ICS2",
         "lcgram": "LCgram", "pesogram": "PESOgram"}
MAP_SHORT = {"rcc": "RCC/ICS2"}   # Fig. 1: per-frequency values, identical for both
TEX = {"glo_pulse_train": "GLO-PT", "glo_multiharmonic": "GLO-MH", "rcc": "RCC", "ics2": "ICS2",
       "lcgram": "LCgram", "pesogram": "PESOgram"}
COLORS = {"glo_pulse_train": "#257de0", "glo_multiharmonic": "#f47230", "rcc": "#00b894", "ics2": "#e0a800",
          "lcgram": "#ee7fac", "pesogram": "#6a4ce2"}

# times: days relative to the first record (day 0); intervals [start, end)
WINDOW = (0, 148)                                   # incident window (supplementary figure)
FIG_WINDOW = (0, 109)                               # Fig. 1: from the first record through the early phase
H1_START = 60                                       # fault established
EARLY_END = 92                                      # early H1 = first month of H1
TRANSITION = (35, H1_START)                         # excluded from H0 and H1
# periods of Table 1 and of the vertical lines in Fig. 1: (name, TeX name, start, end, record length)
PERIODS = [("transition", "transition", TRANSITION[0], TRANSITION[1], "52 s"),
           ("early H1", r"early $\mathcal{H}_1$", H1_START, EARLY_END, "105 s"),
           ("late H1", r"late $\mathcal{H}_1$", EARLY_END, WINDOW[1], "105 s"),
           ("H1", r"$\mathcal{H}_1$ (all)", H1_START, WINDOW[1], "105 s")]
PFA, ALARM_K, ALARM_N = 0.01, 3, 5                  # alarm: >= 3 of the last 5 records detected
H0 = [(211, 626)]                                   # healthy: first record after the fault end
FS_CHANGES = [(35, "52 s"), (60, "105 s")]          # day, record length afterwards
FIRST_LEN = "26 s"                                  # record length at the window start
ONSETS = [35, 42, 52, 60, 67, 78, 92]

YLABEL = r"$f_\mathrm{f}/f_\mathrm{shaft}$"
RES_DIR, FIG_DIR = ROOT / "results", ROOT / "figures"
DATA = ROOT / "data" / "real_data"


# ============================================================================ CFAR evaluation
def normalize(t, null_mask):
    """CFAR normalization by the off-band median and MAD (per record)."""
    med = np.median(t[:, null_mask], axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(t[:, null_mask] - med), axis=1, keepdims=True)
    return (t - med) / mad


def null_windows(null, w):
    """Non-overlapping windows of w bins tiling each contiguous off-band run, starting at the grid edges."""
    out, i, n = [], 0, len(null)
    while i < n:
        if not null[i]:
            i += 1
            continue
        j = i
        while j < n and null[j]:
            j += 1
        k = (j - i) // w
        if i == 0:   # low edge run: tile from the lowest frequency up
            out += [(i + q * w, i + (q + 1) * w) for q in range(k)]
        else:        # other runs: tile from their high end down
            out += [(j - (q + 1) * w, j - q * w) for q in range(k)]
        i = j
    return out


def threshold(s_null, pfa):
    return np.quantile(s_null, 1 - pfa)


# ============================================================================ evaluation helpers
def masks(f_rel):
    rel = np.abs(f_rel / CENTER - 1)
    return rel <= BAND, rel > GUARD


def cfar_scores(r, m, f_rel):
    """Record scores (n,): fault-band maxima of the normalized statistic (sums for the methods in
    BAND_SUM), the same reduction over off-band windows as wide as the fault band (pooled), and the
    CFAR-normalized maps (n, n_f). r: statistics file, m: method."""
    in_band, null = masks(f_rel)
    z = normalize(r[STATISTIC.get(m, m)], null)
    reduce = (lambda v: v.sum(1)) if m in BAND_SUM else (lambda v: v.max(1))
    s_fault = reduce(z[:, in_band])
    s_null = np.concatenate([reduce(z[:, i0:i1]) for i0, i1 in null_windows(null, int(in_band.sum()))])
    return s_fault, s_null, z


def pointwise_log_p(z, null_values):
    """-log10 of the empirical p-value of every map value w.r.t. the given null values (pooled
    per-bin values of the H0 records, all frequencies)."""
    srt = np.sort(null_values)
    p = 1.0 - np.searchsorted(srt, z, side="right") / (len(srt) + 1)
    return -np.log10(np.maximum(p, 1.0 / (len(srt) + 1)))


def in_periods(days, periods):
    m = np.zeros(len(days), bool)
    for s0, s1 in periods:
        m |= (days >= s0) & (days < s1)
    return m


def sustained_onset(days, det, k=4, n=5):
    """First day from which at least k of n consecutive records are detected (label-free)."""
    for i in range(len(det) - n + 1):
        if det[i:i + n].sum() >= k:
            return days[i]
    return None


def auc(h, x):
    """Area under the ROC curve (Mann-Whitney), H0 scores h vs. H1 scores x."""
    r = np.argsort(np.argsort(np.r_[h, x], kind="stable"), kind="stable") + 1.0
    return (r[len(h):].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(h))


def metrics(h, x, null=None):
    """AUC and P_D at P_FA 0.01 / 0.1 (thresholds: H0 quantiles); with the off-band null also the
    label-free P_D at 0.01 / 0.1."""
    out = {"AUC": auc(h, x)}
    for q in (0.01, 0.1):
        out[f"P_D@{q:g}"] = (x > np.quantile(h, 1 - q)).mean()
    if null is not None:
        for q in (0.01, 0.1):
            out[f"P_D@{q:g} off-band"] = (x > threshold(null, q)).mean()
    return out


def bootstrap(h_by_m, x_by_m, h_blocks, x_blocks, n_boot=2000, seed=0):
    """Stratified block bootstrap over 7-day blocks (H0 and H1 blocks resampled separately, the
    same resample for every method -> paired). Returns {method: {metric: (n_boot,)}}."""
    rng = np.random.default_rng(seed)
    gh = [np.flatnonzero(h_blocks == b) for b in np.unique(h_blocks)]
    gx = [np.flatnonzero(x_blocks == b) for b in np.unique(x_blocks)]
    out = {m: {} for m in h_by_m}
    for i in range(n_boot):
        ph = np.concatenate([gh[j] for j in rng.integers(0, len(gh), len(gh))])
        px = np.concatenate([gx[j] for j in rng.integers(0, len(gx), len(gx))])
        for m in h_by_m:
            for k, v in metrics(h_by_m[m][ph], x_by_m[m][px]).items():
                out[m].setdefault(k, np.empty(n_boot))[i] = v
    return out


def weeks(d):
    """7-day block index of day d (days 0-6: 0, 7-13: 1, ...)."""
    return d // 7


def _ci(v):
    lo, hi = np.quantile(v, [0.025, 0.975])
    return f"[{lo:.2f}, {hi:.2f}]"


# ============================================================================ evaluate
def evaluate(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = np.load(a.statistics)
    days = np.array(r["day"], dtype=int)            # days since the first record
    f_rel = r["f_rel"]
    h0 = h0_mask(days)
    S = {}   # method -> fault-band maxima (n,), off-band null maxima, -log10 p maps (n, n_f)
    for m in METHODS:
        s_fault, s_null, z = cfar_scores(r, m, f_rel)
        # p-values w.r.t. all bins of the H0 records (healthy: every frequency is null; same reference as the ROC)
        S[m] = dict(fault=s_fault, null=s_null, logp=pointwise_log_p(z, z[h0].ravel()))

    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paper_style.apply(plt)
    alarms = {m: alarm_day(days, threshold_ratio(S, days, m)) for m in METHODS}
    fig_maps(plt, days, f_rel, S)
    table_periods(days, S, alarms)
    fig_roc(plt, days, S)
    table_onsets(days, S)
    md = report(days, S, period_mask(days, "early H1"), "early H1 (headline)")
    md += report(days, S, h1_mask(days), "H1 (all)", calibration=True)
    for path in a.statistics_equal:
        md += report_equal_duration(path, f_rel)
    (RES_DIR / "table_real_world.md").write_text("\n".join(md))
    print("\n".join(md))


def h0_mask(days):
    return in_periods(days, H0)


def h1_mask(days, onset=H1_START):
    return (days >= onset) & (days < WINDOW[1])


def period_mask(days, name):
    _, _, s0, s1, _ = next(p for p in PERIODS if p[0] == name)
    return (days >= s0) & (days < s1)


def window_idx(days):
    return np.flatnonzero((days >= WINDOW[0]) & (days < WINDOW[1]))


def day_ticks(ax, d, step=20):
    """Ticks every `step` days on a record-index axis (d: days of the records)."""
    days = np.arange(0, d[-1] + 1, step)
    ax.set_xticks([np.searchsorted(d, t) - 0.5 for t in days], [str(t) for t in days])
    ax.set_xlabel("day")


def _edges(f):
    d = np.diff(f)
    return np.r_[f[0] - d[0] / 2, f[:-1] + d / 2, f[-1] + d[-1] / 2]


def _save_fig(fig, name):
    import matplotlib.pyplot as plt
    out = FIG_DIR / f"{name}.pdf"
    fig.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"saved {out}")


def threshold_ratio(S, days, m, pfa=PFA):
    """Record score / detection threshold ((1 - pfa) quantile of the H0 scores), (n,): > 1 is a detection."""
    return S[m]["fault"] / np.quantile(S[m]["fault"][h0_mask(days)], 1 - pfa)


def alarm_day(days, ratio, start=TRANSITION[0], end=WINDOW[1], k=ALARM_K, n=ALARM_N):
    """First record in [start, end) at which at least k of the last n records are detected (ratio > 1)."""
    det = ratio > 1
    for i in np.flatnonzero((days >= start) & (days < end)):
        if det[max(0, i - n + 1):i + 1].sum() >= k:
            return days[i]
    return None


def _fmt_day(d):
    return str(int(d))


def fig_maps(plt, days, f_rel, S, vmax=4.0):
    """Fig. 1 (one IEEE column, 3.5 in), the early phase FIG_WINDOW: significance maps of the five
    detectors; color: -log10 p of each value w.r.t. the method's own null (all bins of the H0
    records, the same healthy reference as the ROC). Vertical lines: the period boundaries of
    Table 1 (the first two coincide with the sampling-rate changes; record length in the labels)."""
    idx = np.flatnonzero((days >= FIG_WINDOW[0]) & (days < FIG_WINDOW[1]))
    d = days[idx]
    pos = lambda day: np.searchsorted(d, day) - 0.5
    x = np.arange(len(idx) + 1) - 0.5
    shown = PERIODS[:3]                                                # transition, early H1, late H1
    lines = [pos(p[2]) for p in shown]
    fig, axs = plt.subplots(len(MAP_METHODS), 1, figsize=(paper_style.COL_W, 3.4), sharex=True, layout="constrained")
    for ax, m in zip(axs, MAP_METHODS):
        im = ax.pcolormesh(x, _edges(f_rel), S[m]["logp"][idx].T, cmap="viridis", vmin=0, vmax=vmax,
                           shading="flat", rasterized=True)
        for c in lines:
            ax.axvline(c, color="w", lw=0.6, ls=(0, (2.5, 1.5)))
        ax.text(0.006, 0.94, MAP_SHORT.get(m, SHORT[m]), transform=ax.transAxes, ha="left", va="top",
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))
        ax.set_yticks([6.1, 6.2])
    # period labels (with record length) above the first panel
    bounds = [-0.5] + lines + [len(idx) - 0.5]
    names = ["before"] + [p[1] for p in shown]
    lens = [FIRST_LEN] + [p[4] for p in shown]
    for b0, b1, nm, ln in zip(bounds[:-1], bounds[1:], names, lens):
        axs[0].text((b0 + b1) / 2, 1.04, f"{nm}\n" + rf"($T={ln.split()[0]}\,$s)", transform=axs[0].get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=6.5, linespacing=1.0)
    cb = fig.colorbar(im, ax=axs, extend="max", ticks=range(int(vmax) + 1), shrink=0.75, aspect=25, pad=0.015)
    cb.set_label(r"$-\log_{10} p$", labelpad=1)
    cb.ax.tick_params(width=0.5, length=2, pad=1)
    cb.outline.set_linewidth(0.5)
    # day ticks: period boundaries and window edges; minor ticks every 7 days
    major = [FIG_WINDOW[0]] + [p[2] for p in shown] + [FIG_WINDOW[1]]
    axs[-1].set_xticks([pos(t) for t in major], [_fmt_day(t) for t in major])
    axs[-1].set_xticks([pos(t) for t in range(0, FIG_WINDOW[1], 7) if d[0] <= t], minor=True)
    axs[-1].tick_params(axis="x", which="minor", length=1.5, width=0.4)
    axs[-1].set_xlim(-0.5, len(idx) - 0.5)
    axs[-1].set_xlabel("day", labelpad=1)
    fig.supylabel(YLABEL)
    out = FIG_DIR / "fig_real_world.pdf"
    fig.savefig(out, dpi=600)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"saved {out}")


def _style(m):
    return dict(color=COLORS[m], lw=1.4 if m in PROPOSED else 0.9, ls="-" if m in PROPOSED else (0, (4, 1.5)))


def fig_roc(plt, days, S, pfa=0.01):
    """Supplementary (one column): ROC H1 vs. H0, and the detection rate over the window
    (7 records, centered) at the H0-calibrated P_FA = pfa."""
    h0, h1 = h0_mask(days), h1_mask(days)
    idx = window_idx(days)
    d = days[idx]
    grid = np.logspace(np.log10(1 / h0.sum()), 0, 300)
    fig, axs = plt.subplots(2, 1, figsize=(paper_style.COL_W, 4.2), layout="constrained")
    for m in METHODS:
        h, xx = S[m]["fault"][h0], S[m]["fault"][h1]
        axs[0].semilogx(grid, [(xx > np.quantile(h, 1 - q)).mean() for q in grid],
                        label=f"{LABELS[m]} ({auc(h, xx):.2f})", **_style(m))
        det = (S[m]["fault"][idx] > np.quantile(h, 1 - pfa)).astype(float)
        axs[1].plot(np.arange(len(idx)), [det[max(0, i - 3):i + 4].mean() for i in range(len(det))], **_style(m))
    axs[0].semilogx(grid, grid, color="#999999", lw=0.5, ls=":")
    axs[0].set(xlim=(grid[0], 1), ylim=(0, 1.01), xlabel=r"$P_\mathrm{FA}$", ylabel=r"$P_\mathrm{D}$")
    axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=6.5,
                  title="method (AUC)", title_fontsize=6.5, columnspacing=1.0, handlelength=2.0)
    for c, _ in FS_CHANGES:
        axs[1].axvline(np.searchsorted(d, c) - 0.5, color="#191919", lw=0.5, ls=(0, (3, 2)))
    axs[1].axhline(pfa, color="#999999", lw=0.5, ls=":")
    axs[1].set(xlim=(-0.5, len(idx) - 0.5), ylim=(0, 1.02), ylabel=rf"detection rate ($P_\mathrm{{FA}}={pfa:g}$)")
    day_ticks(axs[1], d)
    for ax in axs:
        ax.grid(color="#e6e6e6", lw=0.4)
    _save_fig(fig, "fig_real_world_roc")


def table_onsets(days, S):
    """Table 1: AUC and P_D at P_FA = 0.01 (H0-calibrated threshold) for H1 = [onset, window end).
    CSV (one row per onset, two columns per method) and LaTeX (best value per row and metric bold)."""
    h0 = h0_mask(days)
    rows = []
    for on in ONSETS:
        h1 = h1_mask(days, on)
        row = {"H1 start (day)": on, "H1 records": int(h1.sum())}
        for m in METHODS:
            v = metrics(S[m]["fault"][h0], S[m]["fault"][h1])
            row[f"{SHORT[m]} AUC"], row[f"{SHORT[m]} P_D"] = v["AUC"], v["P_D@0.01"]
        rows.append(row)
    out = RES_DIR / "table_onset_sensitivity.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"# {TITLE}. Days relative to the first record. H0: days {H0[0][0]} to {H0[0][1] - 1} "
                    f"({h0.sum()} records); H1: records from 'H1 start' to day {WINDOW[1] - 1}. P_D at P_FA = 0.01 "
                    "(threshold: 99 % quantile of the H0 scores)."])
        w.writerow(list(rows[0]))
        for row in rows:
            w.writerow([f"{v:.3f}" if isinstance(v, float) else v for v in row.values()])
    print(f"saved {out}")

    n_m = len(METHODS)
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Detection performance on incident~1 for different assumed fault onsets: AUC and "
             r"$P_\mathrm{D}$ at $P_\mathrm{FA}=0.01$. $\mathcal{H}_0$: " + f"{h0.sum()}"
             + rf" healthy records (days {H0[0][0]}--{H0[0][1] - 1}); $\mathcal{{H}}_1$: records from the given "
               rf"day to day {WINDOW[1] - 1}. Days relative to the first record. Best value per row in bold.}}",
             r"\label{tab:onset}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lc" + "cc" * n_m + "}", r"\toprule",
             r"$\mathcal{H}_1$ from day & records & "
             + " & ".join(rf"\multicolumn{{2}}{{c}}{{{TEX[m]}}}" for m in METHODS) + r" \\",
             " ".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(n_m)),
             " & & " + " & ".join([r"AUC & $P_\mathrm{D}$"] * n_m) + r" \\", r"\midrule"]
    for row in rows:
        best = {k: max(row[f"{SHORT[m]} {k}"] for m in METHODS) for k in ("AUC", "P_D")}
        cells = []
        for m in METHODS:
            for k in ("AUC", "P_D"):
                s = f"{row[f'{SHORT[m]} {k}']:.2f}"
                cells.append(rf"\textbf{{{s}}}" if s == f"{best[k]:.2f}" else s)
        lines.append(f"{row['H1 start (day)']} & {row['H1 records']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out = RES_DIR / "table_onset_sensitivity.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"saved {out}")


def table_periods(days, S, alarms):
    """Table 1: AUC and P_D at P_FA = PFA (H0-calibrated threshold) per period, and the alarm day
    (>= ALARM_K of the last ALARM_N records detected). CSV and LaTeX (best value per row bold)."""
    h0 = h0_mask(days)
    rows = []
    for name, tex, s0, s1, ln in PERIODS:
        msk = period_mask(days, name)
        row = {"period": name, "tex": tex, "from day": s0, "to day": s1 - 1, "T": ln, "records": int(msk.sum())}
        for m in METHODS:
            v = metrics(S[m]["fault"][h0], S[m]["fault"][msk])
            row[f"{SHORT[m]} AUC"], row[f"{SHORT[m]} P_D"] = v["AUC"], v["P_D@0.01"]
        rows.append(row)
    out = RES_DIR / "table_periods.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"# {TITLE}. Days relative to the first record. H0: days {H0[0][0]} to {H0[0][1] - 1} "
                    f"({h0.sum()} records). P_D at P_FA = {PFA:g} (threshold: {100 * (1 - PFA):g} % quantile of the "
                    f"H0 scores). Alarm (day): >= {ALARM_K} of the last {ALARM_N} records detected, searched from "
                    f"day {TRANSITION[0]}."])
        keys = [k for k in rows[0] if k != "tex"]
        w.writerow(keys)
        for row in rows:
            w.writerow([f"{row[k]:.3f}" if isinstance(row[k], float) else row[k] for k in keys])
        w.writerow(["alarm"] + [""] * 5 + sum([[str(alarms[m] or "none"), ""] for m in METHODS], []))
    print(f"saved {out}")

    n_m = len(METHODS)
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Detection performance on incident~1 per period: AUC and $P_\mathrm{D}$ at "
             rf"$P_\mathrm{{FA}}={PFA:g}$ (threshold from the {h0.sum()} healthy records, days {H0[0][0]}--{H0[0][1] - 1}), "
             rf"and the alarm day (at least {ALARM_K} of the last {ALARM_N} records detected). Days relative to the "
             r"first record; $T$: record length. Best value per row in bold.}",
             r"\label{tab:periods}", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{lccc" + "cc" * n_m + "}", r"\toprule",
             r"period & days & $T$ & records & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{TEX[m]}}}" for m in METHODS) + r" \\",
             " ".join(rf"\cmidrule(lr){{{5 + 2 * i}-{6 + 2 * i}}}" for i in range(n_m)),
             " & & & & " + " & ".join([r"AUC & $P_\mathrm{D}$"] * n_m) + r" \\", r"\midrule"]
    for j, row in enumerate(rows):
        if j == len(rows) - 1:
            lines.append(r"\midrule")
        best = {k: max(row[f"{SHORT[m]} {k}"] for m in METHODS) for k in ("AUC", "P_D")}
        cells = []
        for m in METHODS:
            for k in ("AUC", "P_D"):
                v = f"{row[f'{SHORT[m]} {k}']:.2f}"
                cells.append(rf"\textbf{{{v}}}" if v == f"{best[k]:.2f}" else v)
        days_tex = f"{row['from day']}--{row['to day']}"
        lines.append(f"{row['tex']} & {days_tex} & {row['T'].replace(' ', '~')} & {row['records']} & "
                     + " & ".join(cells) + r" \\")
    first = min((a for a in alarms.values() if a is not None), default=None)
    cells = []
    for m in METHODS:
        v = "none" if alarms[m] is None else f"day~{_fmt_day(alarms[m])}"
        if alarms[m] is not None and alarms[m] == first:
            v = rf"\textbf{{{v}}}"
        cells.append(rf"\multicolumn{{2}}{{c}}{{{v}}}")
    lines += [r"\midrule", r"alarm & & & & " + " & ".join(cells) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out = RES_DIR / "table_periods.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"saved {out}")


def report(days, S, h1, title, calibration=False):
    h0 = h0_mask(days)
    idx = window_idx(days)
    d = days[idx]
    h1d = days[h1]
    md = [f"# {TITLE}: {title}", "",
          f"Days relative to the first record. H0: days {', '.join(f'{a} - {b - 1}' for a, b in H0)} ({h0.sum()} "
          f"records). H1: days {h1d.min()} - {h1d.max()} ({h1.sum()} records). Transition days {TRANSITION[0]} - "
          f"{TRANSITION[1] - 1} excluded. 95 % CIs / paired p-values: stratified block bootstrap over 7-day blocks "
          "(2000 resamples).", ""]
    hm = {m: S[m]["fault"][h0] for m in METHODS}
    xm = {m: S[m]["fault"][h1] for m in METHODS}
    boot = bootstrap(hm, xm, weeks(days[h0]), weeks(days[h1]))
    md += ["| method | AUC [95% CI] | P_D@0.01 [95% CI] | P_D@0.1 [95% CI] | P_D@0.01 / 0.1 off-band (label-free) "
           "| first sustained detection (day; 4 of 5, off-band 0.01) | transition: detections @0.01 (H0 thr.) |",
           "|---" * 7 + "|"]
    tr = in_periods(days, [TRANSITION])
    vals = {}
    for m in METHODS:
        v = metrics(hm[m], xm[m], S[m]["null"])
        vals[m] = v
        s = sustained_onset(d, S[m]["fault"][idx] > threshold(S[m]["null"], 0.01))
        so = "never" if s is None else str(s)
        ntr = int((S[m]["fault"][tr] > np.quantile(hm[m], 0.99)).sum())
        md.append(f"| {LABELS[m]} | {v['AUC']:.3f} {_ci(boot[m]['AUC'])} | {v['P_D@0.01']:.2f} "
                  f"{_ci(boot[m]['P_D@0.01'])} | {v['P_D@0.1']:.2f} {_ci(boot[m]['P_D@0.1'])} | "
                  f"{v['P_D@0.01 off-band']:.2f} / {v['P_D@0.1 off-band']:.2f} | {so} | {ntr} / {tr.sum()} |")
    best = max(PROPOSED, key=lambda m: vals[m]["AUC"])
    md += ["", f"Paired differences {LABELS[best]} minus reference (95 % CI; one-sided bootstrap p for "
               "'reference >= proposed'):", "",
           "| reference | dAUC | p | dP_D@0.01 | p | dP_D@0.1 | p |", "|---" * 7 + "|"]
    for m in METHODS:
        if m in PROPOSED:
            continue
        row = []
        for k in ("AUC", "P_D@0.01", "P_D@0.1"):
            dlt = boot[best][k] - boot[m][k]
            row += [f"{vals[best][k] - vals[m][k]:+.3f} {_ci(dlt)}", f"{(dlt <= 0).mean():.3f}"]
        md.append(f"| {LABELS[m]} | " + " | ".join(row) + " |")
    if not calibration:
        return md + [""]
    md += ["", "## Calibration of the label-free off-band thresholds",
           f"In-band exceedance rate of the {h0.sum()} H0 records (should be close to the nominal P_FA):", "",
           "| method | nominal 0.01 | nominal 0.05 | nominal 0.1 |", "|---" * 4 + "|"]
    for m in METHODS:
        emp = [(hm[m] > threshold(S[m]["null"], q)).mean() for q in (0.01, 0.05, 0.1)]
        md.append(f"| {LABELS[m]} | " + " | ".join(f"{e:.3f}" for e in emp) + " |")
    md += ["", f"## Alarm rule on H0 (>= {ALARM_K} of the last {ALARM_N} consecutive H0 records above the "
               f"P_FA = {PFA:g} threshold)", "",
           "| method | H0 records with the alarm condition | alarm episodes | first H0 alarm (day) |", "|---" * 4 + "|"]
    for m in METHODS:
        det = (threshold_ratio(S, days, m) > 1)[h0]
        cond = np.array([det[max(0, i - ALARM_N + 1):i + 1].sum() >= ALARM_K for i in range(len(det))])
        episodes = int(np.sum(cond & ~np.r_[False, cond[:-1]]))
        first = str(days[h0][np.argmax(cond)]) if cond.any() else "never"
        md.append(f"| {LABELS[m]} | {cond.sum()} / {len(cond)} | {episodes} | {first} |")
    md.append("")
    return md


def report_equal_duration(path, f_rel):
    """Robustness: every record (window and H0) cropped to the same duration; same labels and protocol."""
    if not Path(path).exists():
        return []
    r = np.load(path)
    de = np.array(r["day"], dtype=int)
    o = np.argsort(de, kind="stable")
    de = de[o]
    h0 = h0_mask(de)
    msk = {p[0]: period_mask(de, p[0]) for p in PERIODS}
    md = [f"## Robustness: every record cropped to the same duration ({Path(path).name})",
          f"H0 {h0.sum()} records; " + ", ".join(f"{k} {v.sum()}" for k, v in msk.items()) + " records.", "",
          "| method | " + " | ".join(f"{k}: AUC / P_D@{PFA:g}" for k in msk) + " |", "|---" * (len(msk) + 1) + "|"]
    for m in METHODS:
        s_fault = cfar_scores({k: r[k][o] for k in set(STATISTIC.get(q, q) for q in METHODS)}, m, f_rel)[0]
        cells = []
        for v_msk in msk.values():
            v = metrics(s_fault[h0], s_fault[v_msk])
            cells.append(f"{v['AUC']:.3f} / {v['P_D@0.01']:.2f}")
        md.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
    md.append("")
    return md


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--statistics", type=Path, default=DATA / "statistics.npz")
    p.add_argument("--statistics-equal", type=Path, nargs="*",
                   default=[DATA / "statistics_T26.npz", DATA / "statistics_T52.npz"],
                   help="statistics of the records cropped to the same duration (robustness checks; "
                        "missing files are skipped)")
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
