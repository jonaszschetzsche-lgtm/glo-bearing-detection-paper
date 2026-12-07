#!/usr/bin/env python
"""Monte Carlo simulation behind Fig. 2 (P_D vs SNR).

For every noise type x fault type, one batch of fault signals s and noise w is drawn and
reused for all SNRs. SNR index 0 (SNR = 1e-10) is the noise-only case used to calibrate the
detection thresholds. The maximized test statistic of each detector is stored in

    qf[noise, fault, method, snr, trial]

and written to an .npz file. Progress is checkpointed after every (noise, fault) case, so an
interrupted run resumes where it stopped.

Usage:
    python scripts/run_simulation.py                                   # full run (GPU, hours)
    python scripts/run_simulation.py --device cuda:0 --cases gaussian:IR logistic:IR gaussian:OR --out results/g0.npz &
    python scripts/run_simulation.py --device cuda:1 --cases student_t:IR logistic:OR student_t:OR --out results/g1.npz
    python scripts/run_simulation.py --merge results/g0.npz results/g1.npz --out results/fig2_simulation.npz
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from glo import benchmarks, detector, envelope, filters, simulation

METHODS = ["glo_pulse_train", "glo_multiharmonic", "rcc", "ics2", "lcgram", "pesogram"]
ROOT = Path(__file__).resolve().parents[1]


def _over_filters(fn, M, chunk):
    """fn(filter slice) -> (B, m, ...), or a dict of those, for chunks of the filter bank,
    concatenated along dim 1."""
    if not chunk or chunk >= M:
        return fn(slice(None))
    parts = [fn(slice(i, i + chunk)) for i in range(0, M, chunk)]
    if isinstance(parts[0], dict):
        return {k: torch.cat([p[k] for p in parts], dim=1) for k in parts[0]}
    return torch.cat(parts, dim=1)


def simulate_case(cfg, noise_type, fault_type, snr, methods, device, log, filter_chunk=0):
    fs, N = cfg["fs"], round(cfg["T"] * cfg["fs"])  # T = 104.8576 s: N = 262144 as the real-data records
    det = cfg["detector"]
    trials, bs = cfg["mc_trials"], cfg["batch_size"]
    Pf = fs / (cfg["fault_orders"][fault_type] * cfg["fshaft"])
    Pm = fs / cfg["fshaft"] if fault_type == "IR" else None

    h = simulation.impulse_response(fs, cfg["fc"], cfg["B"], cfg["impulse_response_length"], device=device)
    h_grid, _, _ = filters.filter_bank_coeffs(fs=fs, device=device, **det["filter_bank"])

    # true fault period of every trial: Pf (1 + u), u ~ U[-d, d], so that it does not sit at a fixed
    # position relative to the period grid of the pulse-train GLO (the interval must cover at least
    # one grid step). The modulation (shaft) period Pm is kept at its nominal value.
    d = cfg["true_period_rel_range"]
    grid_step = 2 * det["period_rel_range"] / (det["n_periods"] - 1)
    if 2 * d < grid_step:
        raise ValueError(f"true_period_rel_range {d} gives an interval narrower than the period grid step {grid_step:.2e}")
    if d > det["period_rel_range"]:
        raise ValueError("true_period_rel_range must not exceed detector.period_rel_range")
    Pf_true = Pf * (1 + d * (2 * torch.rand(trials, device=device) - 1))
    s = simulation.random_excitation(Pf_true, trials, N, cfg["rel_jitter"], cfg["excitation_length"], device=device)
    if Pm is not None:
        s *= simulation.modulation_envelope(trials, Pm, N, sigma=Pm / cfg["modulation_width_divisor"], device=device)
    s = simulation.convolve_impulse_response(h, s)
    w = simulation.iid_noise(N, trials, noise_type, df=cfg["student_t_df"], device=device)
    if cfg["ar_coloring"]:
        # signal and noise share the propagation path, hence the same AR coloration
        a = simulation.default_ar_coeffs(**cfg["ar_poles"], device=device)
        s = simulation.apply_ar_filter(s, a)
        w = simulation.apply_ar_filter(w, a)
    # signal power: sample variance; noise power: squared scaled MAD (robust, Gaussian-consistent)
    ps = torch.var(s)
    pw = (1.483 * torch.median(torch.abs(w - torch.median(w)))) ** 2

    P_grid = detector.period_grid(Pf, det["period_rel_range"], det["n_periods"], device=device)
    P_min, P_max = P_grid[0], P_grid[-1]
    K = det["n_harmonics"]
    sb = det["n_sidebands_modulated"] if Pm is not None else 0
    P_mod = Pm if Pm is not None else 1
    sigma_f = Pf / det["pulse_width_divisor_fault"]
    sigma_m = Pm / det["pulse_width_divisor_modulation"] if Pm is not None else None

    qf = np.zeros((len(METHODS), len(snr), trials), dtype=np.float32)
    for i_snr in range(len(snr)):
        t0 = time.time()
        theta = torch.sqrt(snr[i_snr] * pw / ps)
        for j in range(trials // bs):
            sl = slice(j * bs, (j + 1) * bs)
            x = theta * s[sl] + w[sl]
            stats = {}
            # AR prewhitening (Sec. II-D), used by the GLO detectors and the reference detectors alike
            z = envelope.prewhiten_ar(x, det["prewhitening_ar_order"]) if det["prewhitening_ar_order"] else x
            if {"glo_pulse_train", "glo_multiharmonic"} & set(methods):
                y, cy = envelope.extract_envelope(x=z, h=h_grid, noise_type=det["noise_model"],
                                               highpass_bins=det["envelope_highpass_bins"],
                                               remove_mean=det.get("envelope_remove_mean", True))
                if "glo_pulse_train" in methods:
                    stats["glo_pulse_train"] = detector.glo_pulse_train(
                        y, cy, P_grid, sigma_f, P_mod=Pm, sigma_m=sigma_m, **detector.pulse_train_solver_kwargs(det))
                if "glo_multiharmonic" in methods:
                    stats["glo_multiharmonic"] = _over_filters(lambda f: detector.glo_multiharmonic(
                        y[:, f], cy[:, f], P_min, P_max, K, P_mod=P_mod, sidebands=sb,
                        nfft_factor=det["multiharmonic_nfft_factor"], decimation=det.get("multiharmonic_decimation")),
                        len(h_grid), filter_chunk)
                del y, cy
            bench = [m for m in benchmarks.BENCHMARKS if m in methods]
            if bench:
                stats.update(_over_filters(lambda f: benchmarks.all_statistics(
                    z, h_grid[f], P_min, P_max, K=K, P_mod=P_mod, sidebands=sb,
                    nfft_factor=det.get("benchmark_nfft_factor", 2), methods=bench), len(h_grid), filter_chunk))
            for name, t in stats.items():
                qf[METHODS.index(name), i_snr, sl] = torch.max(t.flatten(start_dim=1), dim=-1)[0].cpu().numpy()
        log(f"  {noise_type:9s} {fault_type}  SNR {i_snr + 1:2d}/{len(snr)}  {time.time() - t0:6.1f} s")
    return qf


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "simulation.json")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "fig2_simulation.npz")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--filter-chunk", type=int, default=0,
                   help="process the filter bank in chunks of this many filters to save GPU memory "
                        "(same results; 0 = all at once, ~8 GiB at full scale; 25 fits a 4 GB GPU)")
    p.add_argument("--cases", nargs="+", default=None, metavar="NOISE:FAULT",
                   help="compute only these cases, e.g. gaussian:OR student_t:IR (to split a run over GPUs; "
                        "seeds are per case, so the merged result equals a single run); merge with --merge")
    p.add_argument("--merge", nargs="+", type=Path, default=None,
                   help="merge result files of runs with disjoint --cases into --out and exit")
    a = p.parse_args()

    if a.merge:
        rs = [np.load(f) for f in a.merge]
        qf, done = np.zeros_like(rs[0]["qf"]), np.zeros_like(rs[0]["done"])
        for r in rs:
            qf[r["done"]] = r["qf"][r["done"]]
            done |= r["done"]
        np.savez(a.out, **{k: rs[0][k] for k in rs[0].files if k not in ("qf", "done")}, qf=qf, done=done)
        print(f"merged {len(rs)} files ({done.sum()}/{done.size} cases) -> {a.out}")
        return

    cfg = json.loads(a.config.read_text())
    torch.manual_seed(cfg["seed"])
    snr = torch.concat((torch.tensor([1e-10]), torch.logspace(cfg["snr_log10_min"], cfg["snr_log10_max"], cfg["n_snr"])))
    shape = (len(cfg["noise_types"]), len(cfg["fault_types"]), len(METHODS), len(snr), cfg["mc_trials"])

    partial = a.out.with_suffix(".partial.npz")
    qf, done = np.zeros(shape, dtype=np.float32), np.zeros(shape[:2], dtype=bool)
    if partial.exists():
        ck = np.load(partial)
        if ck["qf"].shape == shape:
            qf, done = ck["qf"], ck["done"]
            print(f"resuming from {partial} ({done.sum()}/{done.size} cases done)")

    for i_n, noise_type in enumerate(cfg["noise_types"]):
        for i_f, fault_type in enumerate(cfg["fault_types"]):
            if done[i_n, i_f] or (a.cases and f"{noise_type}:{fault_type}" not in a.cases):
                continue
            # reseed per case so that a resumed run gives the same numbers as an uninterrupted one
            torch.manual_seed(cfg["seed"] + 1000 * i_n + i_f)
            qf[i_n, i_f] = simulate_case(cfg, noise_type, fault_type, snr, a.methods, a.device, print, a.filter_chunk)
            done[i_n, i_f] = True
            a.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(partial, qf=qf, done=done)

    np.savez(a.out, qf=qf, snr=snr.numpy(), methods=np.array(METHODS), noise_types=np.array(cfg["noise_types"]),
             fault_types=np.array(cfg["fault_types"]), config=json.dumps(cfg), done=done)
    partial.unlink(missing_ok=True)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
