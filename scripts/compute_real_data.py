#!/usr/bin/env python
"""Detector statistics of the real-data records (real-data figure and tables).

Reads the records of the study (one vibration channel, outer-race fault, kinematic order 6.17):
    data/real_data/vibration.npy   (n_records, 262144) float32 signals
    data/real_data/records.csv     record, day, fs_hz, shaft_hz (same row order; day: days since the
                                   first record)
and computes, for every record, the statistic of every detector on a grid of cyclic fault
frequencies f_f / f_shaft = 6.17 / (1 -+ 0.02) (200 points), maximized over the bandpass filter bank:

    AR(10) prewhitening (Yule-Walker, Eqs. (25), (26)), applied to all detectors
    GLO pulse train / multiharmonic: generalized envelope (38), Stage 2 (pulse train / Eq. (42))
    RCC (= ICS2 at a single frequency), LCgram, PESOgram: harmonic sums of the envelope spectra

Output (one .npz): day, fs, f_rel, config and one (n_records, 200) array per method.
With --duration every record is cropped to its first T seconds before processing
(robustness checks with equal record lengths, T = 26.2144 s and 52.4288 s).

Usage:
    python scripts/compute_real_data.py                     # -> data/real_data/statistics.npz
    python scripts/compute_real_data.py --duration 26.2144  # -> data/real_data/statistics_T26.npz
    python scripts/compute_real_data.py --duration 52.4288  # -> data/real_data/statistics_T52.npz
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from glo import benchmarks, detector, envelope, filters

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "real_data"


def load_records(data_dir=DATA):
    """Signals (n, N) (memory-mapped) and the rows of records.csv (day, fs_hz, shaft_hz)."""
    x = np.load(data_dir / "vibration.npy", mmap_mode="r")
    with open(data_dir / "records.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(x), "vibration.npy and records.csv do not match"
    return x, rows


def output_frequencies(cfg):
    """Cyclic fault frequency grid f_f / f_shaft of the results (ascending, uniform)."""
    rel, n = cfg["detector"]["period_rel_range"], cfg["detector"]["n_periods"]
    return np.linspace(cfg["fault_order"] / (1 + rel), cfg["fault_order"] / (1 - rel), n)


def prewhiten(x, cfg):
    """AR(m) prewhitening by Yule-Walker; the first and last `trim` samples are dropped."""
    pre = cfg["prewhitening"]
    return envelope.prewhiten_ar(x, pre["ar_order"])[:, pre["trim"]:-pre["trim"]]


def record_statistics(z, fs, fshaft, cfg, device):
    """{method: (200,) statistic over the cyclic frequency grid, maximized over the filter bank}."""
    det = cfg["detector"]
    h_grid, _, _ = filters.filter_bank_coeffs(fs=fs, device=device, **det["filter_bank"])
    Pf = fs / (cfg["fault_order"] * fshaft)
    P_grid = detector.period_grid(Pf, det["period_rel_range"], det["n_periods"], device=device)
    n = det["n_periods"]
    out = {}
    if {"glo_pulse_train", "glo_multiharmonic"} & set(cfg["methods"]):
        y, cy = envelope.extract_envelope(x=z, h=h_grid, noise_type=det["noise_model"],
                                          highpass_bins=det["envelope_highpass_bins"],
                                          remove_mean=det["envelope_remove_mean"])
        if "glo_pulse_train" in cfg["methods"]:
            # evaluated directly at the periods of the output frequency grid (ascending frequency)
            P_out = torch.tensor(fs / (output_frequencies(cfg) * fshaft), dtype=torch.float32, device=device)
            out["glo_pulse_train"] = detector.glo_pulse_train(
                y, cy, P_out, Pf / det["pulse_width_divisor_fault"], solver=det["pulse_train_solver"],
                linear_iters=det["linear_iters"])
        if "glo_multiharmonic" in cfg["methods"]:
            t = detector.glo_multiharmonic(y, cy, P_grid[0], P_grid[-1], det["n_harmonics"],
                                           nfft_factor=det["nfft_factor"], decimation=det["multiharmonic_decimation"])
            out["glo_multiharmonic"] = F.interpolate(t, size=n, mode="linear", align_corners=False)
        del y, cy
    bench = [m for m in benchmarks.BENCHMARKS if m in cfg["methods"]]
    if bench:
        stats = benchmarks.all_statistics_per_frequency(z, h_grid, P_grid[0], P_grid[-1], K=det["n_harmonics"],
                                                        nfft_factor=det["nfft_factor"], methods=bench)
        for k, t in stats.items():
            out[k] = F.interpolate(t, size=n, mode="linear", align_corners=False)
    return {k: torch.max(v[0], dim=0)[0].cpu().numpy() for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "real_data.json")
    p.add_argument("--data", type=Path, default=DATA, help="folder with vibration.npy and records.csv")
    p.add_argument("--duration", type=float, default=None, help="crop every record to its first T seconds")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    out = a.out or DATA / ("statistics.npz" if a.duration is None else f"statistics_T{a.duration:.0f}.npz")
    signals, rows = load_records(a.data)
    print(f"{len(rows)} records in {a.data}")
    days, fss, stats = [], [], {m: [] for m in cfg["methods"]}
    for i, row in enumerate(rows):
        fs, fshaft = float(row["fs_hz"]), float(row["shaft_hz"])
        x = torch.as_tensor(np.array(signals[i])).unsqueeze(0).to(a.device)
        if a.duration is not None:
            x = x[:, :int(round(a.duration * fs))]
        with torch.no_grad():
            s = record_statistics(prewhiten(x, cfg), fs, fshaft, cfg, a.device)
        days.append(int(row["day"]))
        fss.append(fs)
        for m in cfg["methods"]:
            stats[m].append(s[m])
        if (i + 1) % 25 == 0 or i == len(rows) - 1:
            print(f"  [{i + 1}/{len(rows)}] day {row['day']}  fs = {fs:g} Hz, T = {x.shape[-1] / fs:.1f} s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, day=np.array(days), fs=np.array(fss),
             f_rel=output_frequencies(cfg), config=json.dumps(cfg), **{m: np.stack(v) for m, v in stats.items()})
    print(f"saved {out}")


if __name__ == "__main__":
    main()
