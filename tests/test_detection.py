"""Every detector should peak at the true cyclic fault frequency for a clearly visible fault."""
import pytest
import torch

from glo import benchmarks, detector, envelope, filters, simulation

FS, T, FSHAFT = 5000, 12, 0.63
N = FS * T


def faulty_signal(fault, snr_db, seed=0):
    torch.manual_seed(seed)
    Pf = FS / ({"OR": 6.2, "IR": 8.8}[fault] * FSHAFT)
    s = simulation.random_excitation(Pf, 1, N, 0.02, 5)
    if fault == "IR":
        Pm = FS / FSHAFT
        s *= simulation.modulation_envelope(1, Pm, N, sigma=Pm / 20)
    s = simulation.convolve_impulse_response(simulation.impulse_response(FS, 500, 125, 200), s)
    w = simulation.iid_noise(N, 1, "student_t", df=3)
    a = simulation.default_ar_coeffs()
    s, w = simulation.apply_ar_filter(s, a), simulation.apply_ar_filter(w, a)
    theta = torch.sqrt(10 ** (snr_db / 10) * (1.483 * (w - w.median()).abs().median()) ** 2 / s.var())
    return theta * s + w, Pf


@pytest.fixture(scope="module")
def bank():
    h, _, _ = filters.filter_bank_coeffs(FS, f1=400, f2=600, bw1=100, bw2=200, n_fc=3, n_bw=2)
    return h


def peak_index(t):
    """Index of the maximum over the search grid after maximizing over the filters."""
    return int(torch.argmax(torch.max(t[0], dim=0)[0]))


@pytest.mark.parametrize("fault", ["OR", "IR"])
def test_detectors_peak_at_true_frequency(fault, bank):
    x, Pf = faulty_signal(fault, snr_db=-15)
    Pm = FS / FSHAFT if fault == "IR" else None
    P_grid = detector.period_grid(Pf, 0.02, 21)  # true period at index 10
    z = envelope.prewhiten_ar(x, 10)
    y, cy = envelope.extract_envelope(z, bank, "logistic")

    t_pt = detector.glo_pulse_train(y, cy, P_grid, Pf / 80, P_mod=Pm, sigma_m=Pm / 50 if Pm else None)
    assert abs(peak_index(t_pt) - 10) <= 1

    sb = 2 if fault == "IR" else 0
    t_mh = detector.glo_multiharmonic(y, cy, P_grid[0], P_grid[-1], 5, P_mod=Pm or 1, sidebands=sb)
    t_pes = benchmarks.pesogram_per_frequency(x, bank, P_grid[0], P_grid[-1], 5, P_mod=Pm or 1, sidebands=sb, nfft_factor=4)
    for t in (t_mh, t_pes):  # FFT search grid, ascending frequency: true frequency in the middle
        n = t.shape[-1]
        assert abs(peak_index(t) - (n - 1) / 2) <= max(1, 0.05 * n)


def test_maximized_statistics_increase_with_snr(bank):
    """The maximized statistic of every detector is larger with a fault than without."""
    stats = {}
    for snr_db in (-60, -15):
        x, Pf = faulty_signal("OR", snr_db, seed=3)
        P_grid = detector.period_grid(Pf, 0.02, 11)
        y, cy = envelope.extract_envelope(envelope.prewhiten_ar(x, 10), bank, "logistic")
        cur = {
            "glo_pulse_train": detector.glo_pulse_train(y, cy, P_grid, Pf / 80),
            "glo_multiharmonic": detector.glo_multiharmonic(y, cy, P_grid[0], P_grid[-1], 5),
        }
        for name in ("rcc", "ics2", "lcgram", "pesogram"):
            cur[name] = getattr(benchmarks, name)(x, bank, P_grid[0], P_grid[-1], K=5)
        stats[snr_db] = {k: float(v.max()) for k, v in cur.items()}
    for name in stats[-60]:
        assert stats[-15][name] > stats[-60][name], name


@pytest.mark.parametrize("fault", ["OR", "IR"])
def test_fista_matches_pgd(fault, bank):
    """Both NNLS solvers give the same maximized pulse-train statistic."""
    x, Pf = faulty_signal(fault, snr_db=-20, seed=4)
    Pm = FS / FSHAFT if fault == "IR" else None
    P_grid = detector.period_grid(Pf, 0.02, 11)
    y, cy = envelope.extract_envelope(envelope.prewhiten_ar(x, 10), bank, "logistic")
    kw = dict(P_mod=Pm, sigma_m=Pm / 50 if Pm else None)
    t_f = detector.glo_pulse_train(y, cy, P_grid, Pf / 80, solver="fista", **kw).max()
    t_p = detector.glo_pulse_train(y, cy, P_grid, Pf / 80, solver="pgd", **kw).max()
    assert abs(t_f - t_p) / t_p < 1e-3


def test_shared_benchmarks_match_individual(bank):
    x, Pf = faulty_signal("IR", snr_db=-20, seed=6)
    P_grid = detector.period_grid(Pf, 0.02, 11)
    args = (x, bank, P_grid[0], P_grid[-1])
    kw = dict(K=5, P_mod=FS / FSHAFT, sidebands=2, nfft_factor=2)
    shared = benchmarks.all_statistics(*args, **kw)
    for name in benchmarks.BENCHMARKS:
        assert torch.equal(shared[name], getattr(benchmarks, name)(*args, **kw)), name


def test_per_frequency_benchmarks_reduce_to_maximized(bank):
    """Summing the per-frequency RCC over f_f gives the scalar RCC; for ICS2 and LCgram, which maximize
    every harmonic separately before summing, the per-frequency maximum is a lower bound."""
    x, Pf = faulty_signal("IR", snr_db=-20, seed=6)
    P_grid = detector.period_grid(Pf, 0.02, 11)
    args = (x, bank, P_grid[0], P_grid[-1])
    kw = dict(K=5, P_mod=FS / FSHAFT, sidebands=2, nfft_factor=2)
    per_f = benchmarks.all_statistics_per_frequency(*args, **kw)
    scalar = benchmarks.all_statistics(*args, **kw)
    torch.testing.assert_close(per_f["rcc"].sum(-1), scalar["rcc"])
    for name in ("ics2", "lcgram"):
        assert torch.all(per_f[name].max(-1)[0] <= scalar[name] * (1 + 1e-5)), name
    torch.testing.assert_close(per_f["pesogram"], benchmarks.pesogram_per_frequency(*args, **kw))


def test_window_restricted_interaction_tensor_is_exact(bank):
    """The bilinear interaction tensor restricted to the modulation windows equals the full one."""
    import torch.nn.functional as F
    from glo import pulse_train
    x, Pf = faulty_signal("IR", snr_db=-20, seed=7)
    Pm = FS / FSHAFT
    y, _ = envelope.extract_envelope(envelope.prewhiten_ar(x, 10), bank, "logistic")
    P1, P2 = detector.period_grid(Pf, 0.02, 5), torch.tensor([Pm])
    Ht1, s1, _ = pulse_train.pulse_train_basis(P1, N, Pf / 80)
    Ht2, s2, _ = pulse_train.pulse_train_basis(P2, N, Pm / 50)
    Q, K1, K2 = len(P1), Ht1.shape[0] // len(P1), Ht2.shape[0]
    H2 = F.conv1d(Ht2.to_dense().unsqueeze(1), s2.view(1, 1, -1), padding=len(s2) // 2).view(K2, N)
    W_full = pulse_train._interaction_tensor_full(Ht1, H2, s1, y, Q, K1, K2, N)
    plan = pulse_train._window_plan(Ht1, Ht2, s1, s2, N)
    W = pulse_train._interaction_tensor(plan, H2, s1, y, Q, K1, K2)
    assert torch.allclose(W, W_full, rtol=0, atol=1e-5 * W_full.abs().max())


@pytest.mark.parametrize("fault", ["OR", "IR"])
def test_multiharmonic_decimation_is_exact(fault, bank):
    """Decimating the envelope before the multiharmonic GLO leaves the statistic unchanged."""
    x, Pf = faulty_signal(fault, snr_db=-20, seed=8)
    Pm, sb = (FS / FSHAFT, 2) if fault == "IR" else (1, 0)
    P_grid = detector.period_grid(Pf, 0.02, 11)
    y, cy = envelope.extract_envelope(envelope.prewhiten_ar(x, 10), bank, "logistic")
    assert detector.multiharmonic_decimation(P_grid[0], 5, Pm, sb, "auto") >= 16
    t0 = detector.glo_multiharmonic(y, cy, P_grid[0], P_grid[-1], 5, P_mod=Pm, sidebands=sb)
    t1 = detector.glo_multiharmonic(y, cy, P_grid[0], P_grid[-1], 5, P_mod=Pm, sidebands=sb, decimation="auto")
    assert t1.shape == t0.shape
    assert torch.allclose(t1, t0, rtol=1e-4, atol=1e-4 * t0.abs().max())


def test_pulse_train_decimation_close(bank):
    x, Pf = faulty_signal("OR", snr_db=-15, seed=9)
    P_grid = detector.period_grid(Pf, 0.02, 11)
    y, cy = envelope.extract_envelope(envelope.prewhiten_ar(x, 10), bank, "logistic")
    assert detector.pulse_train_decimation(Pf / 80, None, "auto") > 1
    t0 = detector.glo_pulse_train(y, cy, P_grid, Pf / 80).max()
    t1 = detector.glo_pulse_train(y, cy, P_grid, Pf / 80, decimation="auto").max()
    assert abs(t1 - t0) / t0 < 0.05
