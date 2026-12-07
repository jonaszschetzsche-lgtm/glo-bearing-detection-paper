"""Stage 1: generalized envelope extraction (Sec. II-E)."""
import torch
import torch.nn.functional as F

from glo.filters import correlate_filterbank
from glo.noise_models import NOISE_MODELS


def yule_walker(x: torch.Tensor, order: int):
    """Yule-Walker AR estimate per row of x (B, N): coefficients phi (B, m) with
    x[n] = sum_k phi_k x[n-k] + e[n], and innovation variance sigma2 (B,)."""
    N = x.shape[-1]
    x = x - x.mean(dim=-1, keepdim=True)
    n_fft = 2 ** ((2 * N - 1).bit_length())
    X = torch.fft.rfft(x, n=n_fft, dim=-1)
    r = torch.fft.irfft(X * torch.conj(X), n=n_fft, dim=-1)[:, : order + 1] / N
    ii = torch.arange(order, device=x.device)
    R = r[:, torch.abs(ii.unsqueeze(0) - ii.unsqueeze(1))]
    phi = torch.linalg.solve(R, r[:, 1:].unsqueeze(-1)).squeeze(-1)
    sigma2 = r[:, 0] - torch.einsum("bi,bi->b", phi, r[:, 1:])
    return phi, sigma2


def ar_prewhitening_filter(x: torch.Tensor, order: int) -> torch.Tensor:
    """FIR prewhitening filter a[k] = a_k / sigma, k = 0..m (a_0 = 1) of Eq. (26), per row of x: (B, m+1)."""
    phi, sigma2 = yule_walker(x, order)
    return torch.cat([torch.ones_like(phi[:, :1]), -phi], dim=-1) / torch.sqrt(sigma2).unsqueeze(-1)


def prewhiten_ar(x: torch.Tensor, order: int) -> torch.Tensor:
    """Prewhitening z[n] = sum_{k=0}^m a[k] x[n-k] with a[k] = a_k / sigma, Eq. (26).

    The AR parameters (a_1..a_m, sigma) of Eq. (25) are estimated from x under H0
    (Yule-Walker, i.e. the Gaussian approximate MLE), separately for every row of x (B, N).
    """
    a = ar_prewhitening_filter(x, order)
    B, N = x.shape
    z = F.conv1d(F.pad(x.unsqueeze(0), (order, 0)), a.flip(-1).unsqueeze(1), groups=B)
    return z.squeeze(0)


def envelope_covariance(h: torch.Tensor, I: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """Autocovariance sequence c_y[k] of the generalized envelope under H0, Eq. (39).

    Returns shape (1, M, 2L) in circular layout: lags 0..L-1 at indices 0..L-1, lag +-L
    (always zero) at index L, lags -(L-1)..-1 at indices L+1..2L-1.
    """
    n = 2 * h.shape[-1]  # >= 2L-1, so the circular autocorrelation equals the linear one
    r_h = torch.fft.irfft(torch.fft.rfft(h, n=n).abs() ** 2, n=n).unsqueeze(0)
    r_h2 = torch.fft.irfft(torch.fft.rfft(h**2, n=n).abs() ** 2, n=n).unsqueeze(0)
    return 2 * (I**2) * (r_h**2) + (kappa - 2 * I**2) * r_h2


def extract_envelope(x: torch.Tensor, h: torch.Tensor, noise_type: str = "logistic", fit_noise_pdf: bool = True,
                     highpass_bins: int = 0, remove_mean: bool = True):
    """Generalized data envelope y[n] (Eq. 38) for every bandpass filter in h.

    Args:
        x: prewhitened data z[n], shape (B, N).
        h: bandpass filter bank u[n], shape (M, L).
        highpass_bins: if > 0, zero the lowest FFT bins of y (not part of the paper's method).
        remove_mean: subtract the time average of y (default). Under H0,
            E[y] = ||u||^2 (E[phi(z)^2] - E[phi'(z)]), which vanishes only if the data follow
            the assumed noise density (information identity E[phi^2] = E[phi'] = I). Under a
            distribution mismatch (e.g. Gaussian or Student-t data with the logistic score) the
            envelope has a non-zero mean: about +0.04 (Gaussian) and -0.10 (Student-t, 3 dof)
            standard deviations in the simulation. The multiharmonic model (harmonics k >= 1)
            ignores it, but the non-negative pulse-train model has a DC component and fits a
            positive offset as signal, which inflates the statistic under H0 and costs
            detection power (inner race, Gaussian noise: P_D 0.78 -> 0.98 at -20 dB with the
            mean removed). Removing the mean drops a negligible part of the pulse energy.
            C_y is not modified (the change of the covariance is of order 1/N).
    Returns:
        y: (B, M, N) generalized envelope.
        cy: (1, M, 2L) its autocovariance sequence under H0, Eq. (39).
    """
    noise_model = NOISE_MODELS[noise_type.lower()]()
    if fit_noise_pdf:
        noise_model.fit(x)
    z1 = noise_model.score(x)          # phi(z[n])
    z2 = noise_model.ofi(x).float()    # phi'(z[n])
    I, kappa = noise_model.get_theoretical_moments()

    y = correlate_filterbank(z1, h) ** 2 - correlate_filterbank(z2, h**2)
    cy = envelope_covariance(h, I, kappa)

    if remove_mean:  # non-zero E[y] under noise-model mismatch, see docstring
        y = y - y.mean(dim=-1, keepdim=True)

    if highpass_bins > 0:
        y_fft = torch.fft.rfft(y, dim=-1)
        y_fft[..., :highpass_bins] = 0
        y = torch.fft.irfft(y_fft, n=y.shape[-1], dim=-1)
    return y, cy
