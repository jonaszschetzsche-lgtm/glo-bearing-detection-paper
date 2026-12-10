"""Reference detectors of Table I: RCC, ICS2, LCgram, PESOgram (Sec. III-A).

All functions take the raw data x (B, N), the bandpass filter bank (M, L) and the
cyclic period search range [P_min, P_max] in samples, and return one statistic per
bandpass filter (B, M), except `pesogram_per_frequency`, which returns (B, M, n_psi).
"""
import torch

from glo.filters import filterbank_conv1d
from glo.multiharmonic import harmonic_bins, nextpow2


def analytic_envelope(y):
    """|y_a[n]| with y_a the analytic signal of y (last dimension)."""
    N = y.shape[-1]
    Y = torch.fft.fft(y, dim=-1)
    if N % 2 == 0:
        Y[..., 1 : N // 2] *= 2
        Y[..., N // 2 + 1 :] = 0
    else:
        Y[..., 1 : (N + 1) // 2] *= 2
        Y[..., (N + 1) // 2 :] = 0
    return torch.abs(torch.fft.ifft(Y, dim=-1))


def _pad_zero(S):
    B, M, _ = S.shape
    return torch.concat((S, torch.zeros((B, M, 1), device=S.device, dtype=S.dtype)), dim=-1)


def _gather(S, P_min, P_max, nfft, K, P_mod, sidebands):
    """S evaluated at k*psi + m/P_mod, shape (B, M, n_psi, K, 2*sidebands+1)."""
    B, M, n_spec = S.shape
    psi_search, idcs, nk, nm = harmonic_bins(P_min, P_max, nfft, K, P_mod, sidebands, device=S.device)
    idcs[idcs >= n_spec] = -1
    return _pad_zero(S)[..., idcs].reshape(B, M, len(psi_search), nk, nm)


def _nfft(N, nfft_factor):
    return nextpow2(N) * nfft_factor


def ses_squared(x, filterbank, nfft_factor=4):
    """SES^2 of Eq. (42) for every filter (DC kept, it normalizes RCC and ICS2), and the FFT size."""
    N = x.shape[-1]
    nfft = _nfft(N, nfft_factor)
    y = filterbank_conv1d(x, filterbank)
    return torch.abs(torch.fft.rfft(y**2, dim=-1, n=nfft)) ** 2 / N, nfft


def _remove_mean(v):
    return v - v.mean(dim=-1, keepdim=True)


def les_squared(x, filterbank, nfft_factor=4):
    """LES^2 of Eq. (43), of the mean-removed log-envelope, for every filter, and the FFT size."""
    N = x.shape[-1]
    nfft = _nfft(N, nfft_factor)
    y = analytic_envelope(filterbank_conv1d(x, filterbank)).clamp_min(1e-30)
    return torch.abs(torch.fft.rfft(_remove_mean(torch.log(y)), dim=-1, n=nfft)) ** 2 / N, nfft


def _rcc(SES, P_min, P_max, nfft, K, P_mod, sidebands):
    return _gather(SES, P_min, P_max, nfft, K, P_mod, sidebands).flatten(start_dim=2).sum(-1) / SES[..., 0]


def _ics2(SES, P_min, P_max, nfft, K, P_mod, sidebands):
    S = _gather(SES, P_min, P_max, nfft, K, P_mod, sidebands).sum(dim=-1)
    return torch.max(S, dim=2)[0].sum(-1) / SES[..., 0]


def _lcgram(LSES, P_min, P_max, nfft, K, P_mod, sidebands):
    S = _gather(LSES, P_min, P_max, nfft, K, P_mod, sidebands).sum(dim=-1)
    return torch.max(S, dim=2)[0].sum(-1)


def _pesogram(PES, P_min, P_max, nfft, K, P_mod, sidebands):
    S = _gather(PES, P_min, P_max, nfft, K, P_mod, sidebands).sum(dim=-1)
    S = torch.max(S, dim=2)[0].sum(-1)
    return S / (PES.sum(-1) - S)


def rcc(x, filterbank, P_min, P_max, K, P_mod=1, sidebands=0, nfft_factor=4):
    SES, nfft = ses_squared(x, filterbank, nfft_factor)
    return _rcc(SES, P_min, P_max, nfft, K, P_mod, sidebands)


def ics2(x, filterbank, P_min, P_max, K, P_mod=1, sidebands=0, nfft_factor=4):
    SES, nfft = ses_squared(x, filterbank, nfft_factor)
    return _ics2(SES, P_min, P_max, nfft, K, P_mod, sidebands)


def lcgram(x, filterbank, P_min, P_max, K, P_mod=1, sidebands=0, nfft_factor=4):
    LSES, nfft = les_squared(x, filterbank, nfft_factor)
    return _lcgram(LSES, P_min, P_max, nfft, K, P_mod, sidebands)


def _normalized(S):
    return S / S.amax(dim=-1, keepdim=True).clamp_min(1e-30)


def product_envelope_spectrum(x, filterbank, nfft):
    """PES = SES * LES * ES (Eqs. 42-44) of the mean-removed squared, log- and plain envelopes,
    each normalized to its maximum (which does not affect the PESOgram ratio)."""
    y = filterbank_conv1d(x, filterbank)
    env = analytic_envelope(y).clamp_min(1e-30)
    spectra = []
    for v in (y**2, torch.log(env), env):
        spectra.append(_normalized(torch.abs(torch.fft.rfft(_remove_mean(v), dim=-1, n=nfft))))
    return spectra[0] * spectra[1] * spectra[2]


def pesogram(x, filterbank, P_min, P_max, K, P_mod=1, sidebands=0, nfft_factor=4):
    nfft = _nfft(x.shape[-1], nfft_factor)
    PES = product_envelope_spectrum(x, filterbank, nfft)
    return _pesogram(PES, P_min, P_max, nfft, K, P_mod, sidebands)


BENCHMARKS = ("rcc", "ics2", "lcgram", "pesogram")


def all_statistics(x, filterbank, P_min, P_max, K, P_mod=1, sidebands=0, nfft_factor=4, methods=BENCHMARKS):
    """The requested reference detectors at once, with the same values as the individual functions.

    The bandpass signal, the analytic envelope and the envelope spectra are computed once and
    shared: RCC and ICS2 use the same SES^2, LCgram and PESOgram the same log-envelope spectrum.
    Returns {name: (B, M)}.
    """
    N = x.shape[-1]
    nfft = _nfft(N, nfft_factor)
    args = (P_min, P_max, nfft, K, P_mod, sidebands)
    y = filterbank_conv1d(x, filterbank)
    out = {}
    if {"rcc", "ics2"} & set(methods):
        SES = torch.abs(torch.fft.rfft(y**2, dim=-1, n=nfft)) ** 2 / N
        for name, fn in (("rcc", _rcc), ("ics2", _ics2)):
            if name in methods:
                out[name] = fn(SES, *args)
        del SES
    if {"lcgram", "pesogram"} & set(methods):
        env = analytic_envelope(y).clamp_min(1e-30)
        L = torch.abs(torch.fft.rfft(_remove_mean(torch.log(env)), dim=-1, n=nfft))
        if "lcgram" in methods:
            out["lcgram"] = _lcgram(L**2 / N, *args)
        if "pesogram" in methods:
            # same multiplication order as product_envelope_spectrum: (SES * LES) * ES
            PES = _normalized(torch.abs(torch.fft.rfft(_remove_mean(y**2), dim=-1, n=nfft)))
            PES *= _normalized(L)
            del L
            PES *= _normalized(torch.abs(torch.fft.rfft(_remove_mean(env), dim=-1, n=nfft)))
            out["pesogram"] = _pesogram(PES, *args)
    return {name: out[name] for name in methods}


def all_statistics_per_frequency(x, filterbank, P_min, P_max, K, P_mod=1, sidebands=0, nfft_factor=4,
                                 methods=BENCHMARKS):
    """The requested reference detectors evaluated at every search frequency (no maximization or
    summation over f_f), {name: (B, M, n_psi)}, sharing spectra as in `all_statistics`.

    Every statistic is the harmonic (and sideband) sum at f_f, as in `pesogram_per_frequency`. At a
    single frequency the DC-normalized SES^2 sum is both the RCC and the ICS2 term, so those two rows
    are identical; the scalar versions differ only in how the search band is reduced (RCC: sum over
    it; ICS2, LCgram, PESOgram: maximum per harmonic, then sum), which this function does not do.
    """
    N = x.shape[-1]
    nfft = _nfft(N, nfft_factor)
    args = (P_min, P_max, nfft, K, P_mod, sidebands)
    harmonic_sum = lambda S: _gather(S, *args).sum(dim=-1).sum(dim=-1)  # (B, M, n_psi)
    y = filterbank_conv1d(x, filterbank)
    out = {}
    if {"rcc", "ics2"} & set(methods):
        SES = torch.abs(torch.fft.rfft(y**2, dim=-1, n=nfft)) ** 2 / N
        t = harmonic_sum(SES) / SES[..., :1]
        del SES
        for name in ("rcc", "ics2"):
            if name in methods:
                out[name] = t
    if {"lcgram", "pesogram"} & set(methods):
        env = analytic_envelope(y).clamp_min(1e-30)
        L = torch.abs(torch.fft.rfft(_remove_mean(torch.log(env)), dim=-1, n=nfft))
        if "lcgram" in methods:
            out["lcgram"] = harmonic_sum(L**2 / N)
        if "pesogram" in methods:
            PES = _normalized(torch.abs(torch.fft.rfft(_remove_mean(y**2), dim=-1, n=nfft)))
            PES *= _normalized(L)
            del L
            PES *= _normalized(torch.abs(torch.fft.rfft(_remove_mean(env), dim=-1, n=nfft)))
            S = harmonic_sum(PES)
            out["pesogram"] = S / (PES.sum(-1, keepdim=True) - S)
    return {name: out[name] for name in methods}


def pesogram_per_frequency(x, filterbank, P_min, P_max, K, P_mod=1, sidebands=0, nfft_factor=16):
    """PESOgram evaluated at every search frequency (no maximization over f_f), (B, M, n_psi)."""
    nfft = _nfft(x.shape[-1], nfft_factor)
    PES = product_envelope_spectrum(x, filterbank, nfft)
    S = _gather(PES, P_min, P_max, nfft, K, P_mod, sidebands).sum(dim=-1).sum(-1)
    return S / (PES.sum(-1, keepdim=True) - S)
