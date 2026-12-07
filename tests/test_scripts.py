"""End-to-end smoke test of the Fig. 2 pipeline with a tiny configuration (CPU, < 1 min)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from glo.evaluation import pd_curve

ROOT = Path(__file__).resolve().parents[1]


def test_pd_curve():
    rng = np.random.default_rng(0)
    t = np.stack([rng.normal(size=2000), rng.normal(size=2000), rng.normal(10, 1, size=2000)])
    pd = pd_curve(t, 0.1)
    assert abs(pd[0] - 0.1) < 0.03 and pd[1] == 1.0


def test_simulation_and_plot(tmp_path):
    cfg = json.loads((ROOT / "configs" / "simulation.json").read_text())
    cfg.update({"T": 4, "mc_trials": 2, "n_snr": 2, "noise_types": ["student_t"]})
    cfg["detector"]["filter_bank"].update({"n_fc": 2, "n_bw": 2})
    cfg["detector"]["n_periods"] = 5
    cfg["true_period_rel_range"] = 0.003  # covers the step of the 5-point grid
    cfg["detector"]["bilinear_outer_iters"] = 2
    cfg["snr_log10_min"], cfg["snr_log10_max"] = -3, -1
    cfg_path, out = tmp_path / "cfg.json", tmp_path / "sim.npz"
    cfg_path.write_text(json.dumps(cfg))
    run = [sys.executable, "-W", "ignore"]
    subprocess.run(run + [str(ROOT / "scripts" / "run_simulation.py"), "--config", str(cfg_path), "--out", str(out),
                          "--device", "cpu"], check=True)
    r = np.load(out)
    assert r["qf"].shape == (1, 2, 6, 3, 2)
    assert np.all(r["qf"] != 0)
    subprocess.run(run + [str(ROOT / "scripts" / "plot_fig2.py"), "--results", str(out), "--out",
                          str(tmp_path / "fig2.pdf")], check=True)
    assert (tmp_path / "fig2.pdf").stat().st_size > 1000
