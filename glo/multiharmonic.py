"""Stage 2a: GLO statistic with the multiharmonic subspace (Eqs. 40-42)."""
import torch


def nextpow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def harmonic_bins(P_min, P_max, nfft, K, P_mod=1, sidebands=0, device=None):
    """Normalized cyclic search frequencies psi in [1/P_max, 1/P_min) on the nfft grid,
    and the FFT bin of every harmonic/sideband k*psi + m/P_mod, k=1..K, |m|<=sidebands."""
    psi_search = torch.arange(1 / P_max, 1 / P_min, 1 / nfft, device=device)
    k = torch.arange(1, K + 1, device=device)
    m = torch.arange(-sidebands, sidebands + 1, device=device)
    psi_vec = (psi_search.reshape(-1, 1, 1) * k.reshape(1, -1, 1) + m.reshape(1, 1, -1) / P_mod).reshape(-1)
    idcs = (nfft * psi_vec).round().to(torch.int32)
    return psi_search, idcs, len(k), len(m)


def envelope_psd(cy, psi):
    """P_y(psi) = sum_k c_y[k] exp(-j 2 pi psi k), the PSD of y at normalized frequencies psi.

    Args:
        cy: (1, M, 2L) autocovariance in circular layout (see envelope.envelope_covariance).
        psi: (F,) normalized frequencies (cycles/sample).
    Returns:
        (1, M, F)
    """
    n = cy.shape[-1]
    j = torch.arange(n, device=cy.device)
    lag = torch.where(j <= n // 2, j, j - n).to(cy.dtype)
    return cy @ torch.cos(2 * torch.pi * lag.unsqueeze(1) * psi.to(cy.dtype).unsqueeze(0))


def spectral_summation(y, P_min, P_max, K, P_mod=1, sidebands=0, nfft_factor=16, cy=None, nfft=None, n_norm=None):
    """Multiharmonic statistic for every search frequency f_f.

    With the envelope covariance cy this is the GLO statistic of Eq. (42),
        T(f_f) = sqrt( 2/N * sum_{k, m} |Y(k f_f + m f_m)|^2 / P_y(k f_f + m f_m) ),
    with k = 1..K and |m| <= sidebands. Without cy it is the plain sum of |Y|^2 / N
    (not normalized; only kept for comparison with the submitted version).

    Args:
        y: generalized envelope, shape (B, M, N).
        P_min, P_max: range of the cyclic fault period in samples.
        nfft: FFT size (default nextpow2(N) * nfft_factor).
        n_norm: record length N in the normalization 2/N (default y.shape[-1]).
    Returns:
        (B, M, n_psi) statistic over the search grid (ascending frequency).
    """
    B, M, N = y.shape
    if nfft is None:
        nfft = nextpow2(N) * nfft_factor
    n = N if n_norm is None else n_norm
    psi_search, idcs, nk, nm = harmonic_bins(P_min, P_max, nfft, K, P_mod, sidebands, device=y.device)
    y_spec = torch.abs(torch.fft.rfft(y, dim=-1, n=nfft)) ** 2 / n
    n_y_spec = y_spec.shape[-1]
    y_spec = torch.concat((y_spec, torch.zeros((B, M, 1), device=y.device, dtype=y.dtype)), dim=-1)
    idcs[idcs >= n_y_spec] = -1
    terms = y_spec[..., idcs]
    if cy is None:
        return terms.reshape(B, M, len(psi_search), nk, nm).sum(-1).sum(-1)
    Py = envelope_psd(cy, idcs.to(y.dtype) / nfft).clamp_min(1e-12 * cy[..., :1])
    return torch.sqrt(2 * (terms / Py).reshape(B, M, len(psi_search), nk, nm).sum(-1).sum(-1))
