# GLO rolling bearing fault detection: code and data of the paper

This repository holds the code and data behind Fig. 2 (simulation), the real-data figure,
the real-data tables and the runtime table of the paper.

## Installation

```bash
conda env create -f environment.yml      # Python 3.11, PyTorch 2.6 (CUDA 12.4), installs glo in editable mode
conda activate glo
pytest                                   # about 15 s on the CPU
```

A CUDA GPU is needed only to rerun the Monte Carlo simulation in a reasonable time. Every
other step also runs on the CPU (`--device cpu`).

## Reproducing the results

| Result | Command | Input | Output |
|---|---|---|---|
| Fig. 2 (P_D vs SNR) | `python scripts/plot_fig2.py [--layout single]` | `data/simulation/fig2_simulation.npz` | `figures/fig2_pd_vs_snr[_single].pdf` |
| Real-data figure, period table, ROC, onset table | `python scripts/paper_real_data.py` | `data/real_data/statistics[_T26,_T52].npz` | `figures/fig_real_world[_roc].pdf`, `results/table_periods.{csv,tex}`, `results/table_onset_sensitivity.{csv,tex}`, `results/table_real_world.md` |
| Runtime table | `python scripts/benchmark_runtime.py [--devices cuda:0 cpu]` | `configs/simulation.json` | `results/runtime.{csv,md,tex}` |

The figures and tables are created from precomputed detector statistics in `data/`. To
recompute these statistics:

```bash
# Simulation: 1000 trials, about 8 h on two RTX A6000 GPUs (split the cases between GPUs, then merge)
python scripts/run_simulation.py --device cuda:0 --cases gaussian:IR logistic:IR gaussian:OR --out results/g0.npz &
python scripts/run_simulation.py --device cuda:1 --cases student_t:IR logistic:OR student_t:OR --out results/g1.npz
python scripts/run_simulation.py --merge results/g0.npz results/g1.npz --out results/fig2_simulation.npz
python scripts/plot_fig2.py --results results/fig2_simulation.npz

# Real data: statistics of the 365 records of the study (a few minutes on a GPU, about 30 min on a CPU)
python scripts/compute_real_data.py                       # -> data/real_data/statistics.npz
python scripts/compute_real_data.py --duration 26.2144    # -> data/real_data/statistics_T26.npz
python scripts/compute_real_data.py --duration 52.4288    # -> data/real_data/statistics_T52.npz
```

`compute_real_data.py` reads the records from `data/real_data/vibration.npy` and
`data/real_data/records.csv`. Recomputing on another GPU or on the CPU reproduces the statistics
exactly for four methods and to within about 10⁻⁵ (relative) for the GLO pulse train (iterative
NNLS solver in float32).

## Code

```
glo/                         detector library (PyTorch, runs on the CPU or GPU)
  envelope.py                AR prewhitening (Yule-Walker), generalized envelope (36), covariance (37)
  noise_models.py            score functions of the Gaussian and logistic noise models
  filters.py                 bandpass filter bank
  pulse_train.py             pulse-train subspace: linear (OR) and bilinear (IR) NNLS, FISTA solver
  multiharmonic.py           multiharmonic subspace statistic (40)
  decimation.py              lowpass + decimation of the envelope before Stage 2 ("auto" factor)
  detector.py                GLO pulse train / multiharmonic detectors, period grid
  benchmarks.py              reference methods: RCC, ICS2, LCgram, PESOgram
  simulation.py              fault and noise signal model of the simulation
  evaluation.py              P_D / P_FA from simulated statistics
scripts/
  run_simulation.py          Monte Carlo simulation -> statistics for Fig. 2
  plot_fig2.py               Fig. 2
  compute_real_data.py       detector statistics of the real-data records
  paper_real_data.py         real-data evaluation: figure, period table and alarms, ROC, onset table, bootstrap CIs
  benchmark_runtime.py       runtime per 105 s record, every method, OR / IR, GPU / CPU
  paper_style.py             common figure style (Arial 8 pt, IEEE column widths)
configs/
  simulation.json            simulation and detector settings (Fig. 2, runtime)
  real_data.json             detector settings of the real-data study
tests/                       unit tests and a smoke test of the simulation and Fig. 2 scripts
```

## Data

The simulation data are included. The real-data recordings (one vibration channel of an
industrial machine, 365 records, 366 MB) and the statistics derived from them are not stored in
this repository; they are archived on Zenodo (<https://doi.org/10.5281/zenodo.25047778>).
Download the archive and place its files in `data/real_data/` as shown below to run
`compute_real_data.py` and `paper_real_data.py`; `figures/` and `results/` contain the
outputs obtained with them.

```
data/
  simulation/fig2_simulation.npz       4 MB  qf[noise(3), fault(2), method(6), snr(31), trial(1000)],
                                             SNR grid, noise/fault/method labels, config
  real_data/
    vibration.npy                   366 MB  (365, 262144) float32: the vibration signal of every record
                                             (N = 262144 samples; record length N / fs)
    records.csv                       8 kB  one row per record, same order as vibration.npy:
                                             record (index), day (days since the first record),
                                             fs_hz (sampling frequency), shaft_hz (shaft frequency,
                                             nominal 0.64 Hz)
    statistics.npz                  1.5 MB  output of compute_real_data.py: statistic of every method
                                             on the f_f/f_shaft grid (365 x 200), day, fs, f_rel, config
    statistics_T26.npz                       the same with every record cropped to 26.2144 s
    statistics_T52.npz                       the same with every record cropped to 52.4288 s
```

Time is given in days relative to the first record (day 0); there is at most one record per
day. The records cover incident 1 (days 0 to 147; outer-race fault, kinematic order 6.17) and the
healthy reference after the repair (days 211 to 625). The sampling rate was 10 kHz until day 34,
5 kHz from day 35 (one record at 20 kHz on day 56), 2.5 kHz from day 60 to day 228 and 5 kHz from
day 230; the number of samples per record is constant.
Load them with

```python
import csv, numpy as np
x = np.load("data/real_data/vibration.npy", mmap_mode="r")         # x[i]: record i
rows = list(csv.DictReader(open("data/real_data/records.csv")))      # rows[i]["day"], ["fs_hz"], ...
```

Method order: GLO pulse train, GLO multiharmonic, RCC, ICS2, LCgram, PESOgram (simulation).
The real-data statistics files hold GLO pulse train, GLO multiharmonic, RCC, LCgram and PESOgram
per cyclic frequency; at a single cyclic frequency RCC equals ICS2. `paper_real_data.py` scores a
record by the maximum of the normalized statistic over the fault band, except for RCC, whose
score is the sum over the fault band; ICS2 is scored by the maximum of the same values.

## License

The code in this repository is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE)
(`PolyForm-Noncommercial-1.0.0`; non-commercial and academic/research use permitted; commercial use
requires a separate license). The real-world dataset on Zenodo is licensed under CC BY-NC 4.0.

Required Notice: Copyright 2026 Jonas Zschetzsche (https://github.com/jonaszschetzsche-lgtm/glo-bearing-detection-paper)
