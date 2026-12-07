"""End-to-end GLO statistics for one fault type (Stage 2 of Fig. 1)."""
import torch

from glo import decimation as dec
from glo import multiharmonic, pulse_train


def period_grid(P, rel_range, n, device=None):
    """Candidate fault periods P (1 +- rel_range), linear in period (ascending)."""
    return torch.linspace(P * (1 - rel_range), P * (1 + rel_range), n, device=device)


def pulse_train_decimation(sigma_f, sigma_m=None, decimation="auto", tol=1e-4):
    """Decimation factor for the pulse-train model: the passband must cover the Gaussian pulse
    spectrum down to tol (bilinear model: the sum of both pulse bandwidths, since the model is
    the product of the fault and the modulation pulse trains)."""
    f_sig = dec.pulse_bandwidth(sigma_f, tol) + (dec.pulse_bandwidth(sigma_m, tol) if sigma_m else 0.0)
    return dec.resolve_factor(decimation, f_sig)


def parse_decimation(value):
    """Command-line value of a decimation option: "off" -> None, "auto", or an integer factor."""
    if value in (None, "off", "none", "0", "1"):
        return None
    return "auto" if value == "auto" else int(value)


def multiharmonic_decimation(P_min, n_harmonics, P_mod=1, sidebands=0, decimation="auto"):
    """Decimation factor for the multiharmonic model: the passband must cover its highest line,
    K / P_min + sidebands / P_mod. The automatic factor is a power of two, so the FFT search
    grid stays the same as at full rate and the statistic is unchanged up to float rounding."""
    f_sig = n_harmonics / float(P_min) + (sidebands / float(P_mod) if sidebands else 0.0)
    return dec.resolve_factor(decimation, f_sig, power_of_two=True)


def glo_pulse_train(y, cy, P_grid, sigma_f, P_mod=None, sigma_m=None, solver="fista", linear_iters=None,
                    outer_iters=None, inner_iters=None, decimation=None, decimation_tol=1e-4):
    """GLO statistic with the periodic pulse subspace for every (filter, period): (B, M, Q).

    Linear model (4) if P_mod is None (unmodulated faults), bilinear model (5) otherwise.
    solver: "fista" (default) or "pgd" (submitted version). Iteration counts left at None
    take the solver's defaults, pulse_train.SOLVER_DEFAULTS.
    decimation: None (full rate), "auto" (largest factor whose flat passband covers the pulse
    spectrum down to decimation_tol) or an integer factor; see glo.decimation.
    """
    D = pulse_train_decimation(sigma_f, sigma_m if P_mod is not None else None, decimation, decimation_tol)
    if D > 1:
        y, cy = dec.decimate_envelope(y, cy, D)
        P_grid, sigma_f = P_grid / D, sigma_f / D
        if P_mod is not None:
            P_mod, sigma_m = P_mod / D, sigma_m / D
    N = y.shape[-1]
    if P_mod is None:
        Ht, sp, rsp = pulse_train.cached_basis(P_grid, N, sigma_f, y.device)
        _, T = pulse_train.solve_linear(y, cy, Ht, sp, rsp, sigma_f, N / P_grid, max_iter=linear_iters,
                                        solver=solver)
        return T
    C, W = pulse_train.prepare_bilinear(
        y=y, P1=P_grid, P2=torch.tensor([P_mod], device=y.device), sigma1=sigma_f, sigma2=sigma_m, cy=cy
    )
    _, _, T = pulse_train.solve_bilinear(W, C, N, outer_iters=outer_iters, inner_iters=inner_iters, solver=solver)
    return T


def pulse_train_solver_kwargs(det):
    """glo_pulse_train solver and decimation arguments from a config's "detector" section;
    absent or null iteration counts take the solver's defaults."""
    return {"solver": det.get("pulse_train_solver", "fista"), "linear_iters": det.get("linear_iters"),
            "outer_iters": det.get("bilinear_outer_iters"), "inner_iters": det.get("bilinear_inner_iters"),
            "decimation": det.get("pulse_train_decimation"),
            "decimation_tol": det.get("pulse_train_decimation_tol", 1e-4)}


def glo_multiharmonic(y, cy, P_min, P_max, n_harmonics, P_mod=1, sidebands=0, nfft_factor=4, decimation=None):
    """GLO statistic with the multiharmonic subspace, Eq. (42), on the FFT search grid: (B, M, n_psi).

    decimation: None (full rate), "auto" (largest factor whose flat passband covers the highest
    harmonic/sideband) or an integer factor. The FFT size is chosen so that the search grid is
    at least as fine as at full rate.
    """
    D = multiharmonic_decimation(P_min, n_harmonics, P_mod, sidebands, decimation)
    nfft = n_norm = None
    if D > 1:
        N = y.shape[-1]
        nfft = multiharmonic.nextpow2(-(-multiharmonic.nextpow2(N) * nfft_factor // D))
        n_norm = N / D
        y, cy = dec.decimate_envelope(y, cy, D, crop=False)
        nfft = max(nfft, multiharmonic.nextpow2(y.shape[-1]))
        P_min, P_max, P_mod = P_min / D, P_max / D, P_mod / D
    return multiharmonic.spectral_summation(y, P_min, P_max, K=n_harmonics, P_mod=P_mod, sidebands=sidebands,
                                           nfft_factor=nfft_factor, cy=cy, nfft=nfft, n_norm=n_norm)
