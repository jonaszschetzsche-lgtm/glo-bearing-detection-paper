"""Optional low-rate Stage 2: lowpass and decimate the generalized envelope before model fitting.

The periodic envelope models of Stage 2 only occupy low frequencies: the multiharmonic
subspace (38) consists of the lines k f_f + m f_m, and the periodic pulse subspace (41) of
Gaussian pulses whose spectrum exp(-2 pi^2 sigma_p^2 f^2) is negligible beyond a few
1/(2 pi sigma_p). Lowpass filtering y with a filter that is flat (gain 1) over that band
leaves y^T d unchanged for every model vector d in the band, so the statistics can be
computed from the decimated envelope

    y_D[n] = (h * y)[n D],     with covariance  c_D[k] = int P_y(f) |H(f)|^2 e^{j 2 pi f k D} df,

at a fraction 1/D of the cost. H is 1 up to f_pass = 1/(4D) and falls to 0 with a
raised-cosine taper at f_stop = 1/(2D) (frequencies in cycles per original sample), so
nothing aliases. Remaining differences to the full-rate statistic come from rounding the
pulse positions to the coarser sample grid and from the slightly different FFT search grid.
"""
import math

import torch
import torch.nn.functional as F

from glo.multiharmonic import envelope_psd

PAD = 64  # zero guard (decimated samples) on both sides of the record during filtering


def passband_edge(D: int) -> float:
    """Upper edge of the flat passband of the anti-aliasing filter, cycles per original sample."""
    return 1.0 / (4 * D)


def lowpass_response(f, D: int):
    """|H(f)|: 1 below 1/(4D), raised-cosine taper to 0 at 1/(2D), 0 above (f >= 0)."""
    f_pass, f_stop = 1.0 / (4 * D), 1.0 / (2 * D)
    t = ((f - f_pass) / (f_stop - f_pass)).clamp(0, 1)
    return 0.5 * (1 + torch.cos(torch.pi * t))


def pulse_bandwidth(sigma: float, tol: float = 1e-4) -> float:
    """Frequency (cycles/sample) above which a Gaussian pulse of width sigma has a spectrum
    below tol relative to its DC value: exp(-2 pi^2 sigma^2 f^2) = tol."""
    return math.sqrt(math.log(1 / tol) / (2 * math.pi**2)) / sigma


def auto_factor(f_signal: float) -> int:
    """Largest integer D whose flat passband (up to 1/(4D)) still covers f_signal."""
    return max(1, int(math.floor(1.0 / (4 * f_signal))))


def resolve_factor(decimation, f_signal: float, power_of_two: bool = False) -> int:
    """decimation: None/0/1 (off), "auto", or an integer factor D. Returns D >= 1.

    power_of_two: round the automatic factor down to a power of two (keeps FFT grids aligned).
    """
    if decimation in (None, 0, 1, "off", False):
        return 1
    if decimation == "auto":
        D = auto_factor(f_signal)
        return 1 << (D.bit_length() - 1) if power_of_two else D
    D = int(decimation)
    if D > 1 and passband_edge(D) < f_signal:
        import warnings
        warnings.warn(f"decimation factor {D}: passband edge {passband_edge(D):.4g} cycles/sample is below the "
                      f"model bandwidth {f_signal:.4g}; the statistic will differ from the full-rate one")
    return max(1, D)


def _smooth(n: int) -> bool:
    for q in (2, 3, 5):
        while n % q == 0:
            n //= q
    return n == 1


def _fast_length(n: int, D: int) -> int:
    """Smallest n_tot >= n with a 5-smooth FFT size n_tot * D (or n_tot itself if D is not 5-smooth)."""
    m = n
    while not (_smooth(m * D) or (not _smooth(D) and _smooth(m))):
        m += 1
    return m


def decimate_envelope(y: torch.Tensor, cy: torch.Tensor, D: int, crop: bool = True, n_freq: int = 8192):
    """Lowpass + decimate the envelope by D and compute the covariance of the result.

    Args:
        y: (B, M, N) envelope (zero outside the record).
        cy: (1, M, 2L) covariance of y in circular layout (envelope.envelope_covariance).
        crop: True returns the decimated record y_D[n] = (h * y)[n D], n = 0..ceil(N/D)-1, which
            is all that a model vector supported on the record sees (pulse train). False keeps
            the filter's spill-over before and after the record (zero guards included), so that
            Fourier coefficients of the decimated sequence equal H(f) Y(f) exactly (multiharmonic;
            the time origin is shifted, which does not affect |Y|).
    Returns:
        y_D: (B, M, n_D), cy_D: (1, M, 2 L_D) in the same circular layout as cy.
    """
    if D == 1:
        return y, cy
    B, M, N = y.shape
    N_d = -(-N // D)
    # zero guards of PAD decimated samples on both sides, so the (circular) FFT filtering does not
    # wrap the end of the record onto its start (the filter's time spread is a few times 4D samples)
    n_tot = _fast_length(N_d + 2 * PAD, D)
    Y = torch.fft.rfft(F.pad(y, (PAD * D, n_tot * D - PAD * D - N)), dim=-1)[..., : n_tot // 2 + 1]
    f = torch.arange(n_tot // 2 + 1, device=y.device, dtype=y.dtype) / (n_tot * D)
    y_d = torch.fft.irfft(Y * lowpass_response(f, D), n=n_tot, dim=-1) / D
    del Y
    if crop:
        y_d = y_d[..., PAD:PAD + N_d].contiguous()

    # c_D[k] = 2 int_0^{1/(2D)} P_y(f) |H(f)|^2 cos(2 pi f k D) df   (trapezoidal rule)
    L = cy.shape[-1] // 2
    L_d = -(-L // D) + 64  # covariance support after decimation, plus the decay of the taper's sidelobes
    f = torch.linspace(0, 1.0 / (2 * D), n_freq, device=cy.device, dtype=cy.dtype)
    w = torch.full_like(f, f[1].item())
    w[0] = w[-1] = f[1].item() / 2
    S = envelope_psd(cy, f) * (lowpass_response(f, D) ** 2 * w)  # (1, M, n_freq)
    lags = torch.arange(L_d, device=cy.device, dtype=cy.dtype)
    c_pos = 2 * S @ torch.cos(2 * torch.pi * D * f.unsqueeze(1) * lags.unsqueeze(0))  # (1, M, L_d)
    cy_d = torch.zeros((1, cy.shape[1], 2 * L_d), device=cy.device, dtype=cy.dtype)
    cy_d[..., :L_d] = c_pos
    cy_d[..., L_d + 1:] = c_pos[..., 1:].flip(-1)
    return y_d, cy_d
