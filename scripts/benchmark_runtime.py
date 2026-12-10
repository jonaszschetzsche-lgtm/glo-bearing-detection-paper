#!/usr/bin/env python
"""Runtime of every detector per record (Table: computational cost).

One simulated record with the settings of configs/simulation.json (f_s = 2500 Hz,
N = 262144 samples, i.e. 104.9 s, full filter bank and cyclic-frequency grid) is processed
end to end by each detector, from the raw record to the maximized test statistic:

    GLO pulse train / multiharmonic   AR prewhitening + generalized envelope (Stage 1) + Stage 2
    RCC, ICS2, LCgram, PESOgram       AR prewhitening + envelope spectra + statistic

Each detector runs on its own (no sharing of spectra between the reference methods), outer race
(unmodulated) and inner race (modulated) fault, on the GPU and on the CPU. Reported: median and
standard deviation over the timed repetitions, after warm-up runs (GPU timings synchronized).
Stage 1 of the GLO detectors is also timed separately.

Outputs: results/runtime.csv, results/runtime.md and results/runtime.tex

Usage:
    python scripts/benchmark_runtime.py                                  # cuda:0 and cpu
    python scripts/benchmark_runtime.py --devices cuda:0 --reps 20
    python scripts/benchmark_runtime.py --devices cpu --threads 8
"""
import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from glo import benchmarks, detector, envelope, filters, simulation

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["glo_pulse_train", "glo_multiharmonic", "rcc", "ics2", "lcgram", "pesogram"]
LABELS = {"glo_pulse_train": "GLO pulse train (prop.)", "glo_multiharmonic": "GLO multiharmonic (prop.)",
          "rcc": "RCC", "ics2": "ICS2", "lcgram": "LCgram", "pesogram": "PESOgram",
          "stage1": "GLO Stage 1 only (prewhitening + envelope)"}


def make_record(cfg, fault_type, device, snr_db=-25.0, seed=0):
    """One record x (1, N) with a fault at the given SNR, as in run_simulation.simulate_case."""
    torch.manual_seed(seed)
    fs, N = cfg["fs"], round(cfg["T"] * cfg["fs"])
    Pf = fs / (cfg["fault_orders"][fault_type] * cfg["fshaft"])
    Pm = fs / cfg["fshaft"] if fault_type == "IR" else None
    h = simulation.impulse_response(fs, cfg["fc"], cfg["B"], cfg["impulse_response_length"], device=device)
    s = simulation.random_excitation(torch.full((1,), Pf, device=device), 1, N, cfg["rel_jitter"],
                                     cfg["excitation_length"], device=device)
    if Pm is not None:
        s *= simulation.modulation_envelope(1, Pm, N, sigma=Pm / cfg["modulation_width_divisor"], device=device)
    s = simulation.convolve_impulse_response(h, s)
    w = simulation.iid_noise(N, 1, "logistic", df=cfg["student_t_df"], device=device)
    a = simulation.default_ar_coeffs(**cfg["ar_poles"], device=device)
    s, w = simulation.apply_ar_filter(s, a), simulation.apply_ar_filter(w, a)
    pw = (1.483 * torch.median(torch.abs(w - torch.median(w)))) ** 2
    return torch.sqrt(10 ** (snr_db / 10) * pw / torch.var(s)) * s + w


def detectors(cfg, fault_type, device):
    """{name: fn(x) -> maximized statistic} with all per-configuration setup (filter bank, grids)
    done beforehand, as in a monitoring system that processes record after record."""
    fs, det = cfg["fs"], cfg["detector"]
    Pf = fs / (cfg["fault_orders"][fault_type] * cfg["fshaft"])
    Pm = fs / cfg["fshaft"] if fault_type == "IR" else None
    h_grid, _, _ = filters.filter_bank_coeffs(fs=fs, device=device, **det["filter_bank"])
    P_grid = detector.period_grid(Pf, det["period_rel_range"], det["n_periods"], device=device)
    K = det["n_harmonics"]
    sb = det["n_sidebands_modulated"] if Pm is not None else 0
    P_mod = Pm if Pm is not None else 1
    sigma_f = Pf / det["pulse_width_divisor_fault"]
    sigma_m = Pm / det["pulse_width_divisor_modulation"] if Pm is not None else None
    order = det["prewhitening_ar_order"]

    def stage1(x):
        z = envelope.prewhiten_ar(x, order)
        return envelope.extract_envelope(x=z, h=h_grid, noise_type=det["noise_model"],
                                         highpass_bins=det["envelope_highpass_bins"],
                                         remove_mean=det.get("envelope_remove_mean", True))

    def glo_pt(x):
        y, cy = stage1(x)
        t = detector.glo_pulse_train(y, cy, P_grid, sigma_f, P_mod=Pm, sigma_m=sigma_m,
                                     **detector.pulse_train_solver_kwargs(det))
        return t.max()

    def glo_mh(x):
        y, cy = stage1(x)
        t = detector.glo_multiharmonic(y, cy, P_grid[0], P_grid[-1], K, P_mod=P_mod, sidebands=sb,
                                       nfft_factor=det["multiharmonic_nfft_factor"],
                                       decimation=det.get("multiharmonic_decimation"))
        return t.max()

    def bench(name):
        def fn(x):
            z = envelope.prewhiten_ar(x, order)
            t = benchmarks.all_statistics(z, h_grid, P_grid[0], P_grid[-1], K=K, P_mod=P_mod, sidebands=sb,
                                          nfft_factor=det.get("benchmark_nfft_factor", 4), methods=[name])[name]
            return t.max()
        return fn

    fns = {"glo_pulse_train": glo_pt, "glo_multiharmonic": glo_mh, "stage1": lambda x: stage1(x)[0].sum()}
    fns.update({m: bench(m) for m in benchmarks.BENCHMARKS if m in METHODS})
    return fns


def time_fn(fn, x, device, warmup, reps):
    sync = (lambda: torch.cuda.synchronize(device)) if str(device).startswith("cuda") else (lambda: None)
    with torch.no_grad():
        for _ in range(warmup):
            fn(x)
        sync()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn(x)
            sync()
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts), (statistics.stdev(ts) if len(ts) > 1 else 0.0)


def device_name(device):
    if str(device).startswith("cuda"):
        return torch.cuda.get_device_name(torch.device(device))
    cpu = platform.processor() or "CPU"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"{cpu}, {torch.get_num_threads()} threads"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "simulation.json")
    p.add_argument("--devices", nargs="+", default=["cuda:0", "cpu"] if torch.cuda.is_available() else ["cpu"])
    p.add_argument("--faults", nargs="+", default=["OR", "IR"])
    p.add_argument("--methods", nargs="+", default=METHODS + ["stage1"], choices=METHODS + ["stage1"])
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--reps", type=int, default=10, help="timed repetitions on the GPU")
    p.add_argument("--cpu-reps", type=int, default=3, help="timed repetitions on the CPU")
    p.add_argument("--threads", type=int, default=None, help="CPU threads (default: torch default)")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "runtime")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    cfg = json.loads(a.config.read_text())
    N = round(cfg["T"] * cfg["fs"])
    fb = cfg["detector"]["filter_bank"]
    print(f"record: N = {N} samples, f_s = {cfg['fs']} Hz, T = {N / cfg['fs']:.1f} s; "
          f"{fb['n_fc'] * fb['n_bw']} bandpass filters, {cfg['detector']['n_periods']} periods")
    rows = []
    for dev in a.devices:
        name = device_name(dev)
        reps, warm = (a.reps, a.warmup) if dev.startswith("cuda") else (a.cpu_reps, min(a.warmup, 1))
        for ft in a.faults:
            x = make_record(cfg, ft, dev)
            fns = detectors(cfg, ft, dev)
            for m in a.methods:
                med, sd = time_fn(fns[m], x, dev, warm, reps)
                rows.append(dict(device=dev, device_name=name, fault=ft, method=m, median_s=med, std_s=sd, reps=reps))
                print(f"{dev:7s} {ft}  {LABELS[m]:44s} {med:9.4f} s  (std {sd:.4f}, {reps} reps)", flush=True)
            del x, fns
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    get = {(r["device"], r["fault"], r["method"]): r for r in rows}
    devs = list(dict.fromkeys(r["device"] for r in rows))
    md = [f"# Runtime per record (N = {N}, {N / cfg['fs']:.1f} s at {cfg['fs']} Hz), median ± std in s", "",
          "Devices: " + "; ".join(f"{d} = {get[next(k for k in get if k[0] == d)]['device_name']}" for d in devs), "",
          "| method | " + " | ".join(f"{d} {ft}" for d in devs for ft in a.faults) + " |",
          "|---" * (1 + len(devs) * len(a.faults)) + "|"]
    for m in a.methods:
        md.append(f"| {LABELS[m]} | " + " | ".join(
            f"{get[d, ft, m]['median_s']:.3f} ± {get[d, ft, m]['std_s']:.3f}" for d in devs for ft in a.faults) + " |")
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tex = [r"\begin{tabular}{l" + "r" * (len(devs) * len(a.faults)) + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{{len(a.faults)}}}{{c}}{{{'GPU' if d.startswith('cuda') else 'CPU'}}}"
                              for d in devs) + r" \\",
           "Method & " + " & ".join(ft for _ in devs for ft in a.faults) + r" \\", r"\midrule"]
    for m in [m for m in a.methods if m != "stage1"]:
        tex.append(f"{LABELS[m]} & " + " & ".join(f"{get[d, ft, m]['median_s']:.2f}" for d in devs for ft in a.faults)
                   + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    a.out.with_suffix(".tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"saved {a.out.with_suffix('.csv')}, .md, .tex")


if __name__ == "__main__":
    main()
