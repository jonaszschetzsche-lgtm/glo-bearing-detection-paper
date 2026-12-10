"""Synthetic bearing fault signals and noise (Sec. III-B)."""
import math

import torch


def impulse_response(fs, fc, B, length, device=None):
    """Uncolored impulse response u[n] = exp(-pi B n/fs) cos(2 pi fc n/fs), n < length."""
    t = torch.arange(length, device=device, dtype=torch.float32) / fs
    return torch.exp(-B * torch.pi * t) * torch.cos(2 * torch.pi * fc * t)


def random_excitation(P, B, N, rel_jitter, excitation_length, device=None):
    """Excitation sequence e[n] of Eq. (45): N(0,1) samples in windows of length L at
    jittered pulse times n0 + kP + Delta_k, with n0 ~ U[0, P) and 3 sigma_Delta = rel_jitter * P.
    P is a scalar or a tensor of B periods (one per trial). Returns (B, N)."""
    P = torch.as_tensor(P, device=device, dtype=torch.float32).reshape(-1, 1).expand(B, 1)
    sigma_delta = (P * rel_jitter) / 3.0
    max_pulses = int(N / P.min().item()) + 3
    k_indices = torch.arange(-2, max_pulses - 2, device=device, dtype=torch.float32)
    n0 = torch.rand((B, 1), device=device) * P
    deltas = torch.randn((B, len(k_indices)), device=device) * sigma_delta
    pulse_indices = (n0 + (k_indices * P) + deltas).round().long()
    valid_starts = (pulse_indices >= 0) & (pulse_indices < N)
    excitations = torch.empty((B, pulse_indices.size(1), excitation_length), device=device).normal_(0, 1)
    target = pulse_indices.unsqueeze(-1) + torch.arange(excitation_length, device=device).view(1, 1, -1)
    valid = valid_starts.unsqueeze(-1) & (target < N)
    batch = torch.arange(B, device=device).view(B, 1, 1).expand_as(target)
    out = torch.zeros((B, N), device=device, dtype=torch.float32)
    out.index_put_((batch[valid], target[valid]), excitations[valid], accumulate=True)
    return out


def modulation_envelope(B, P, N, sigma, device=None):
    """Gaussian pulse train sum_k exp(-(n - kP - n0)^2 / (2 sigma^2)), n0 ~ U[0, P). Returns (B, N)."""
    n = torch.arange(N, device=device, dtype=torch.float32)
    n0 = torch.empty((B, 1), device=device, dtype=torch.float32).uniform_(0, P)
    diff = (n - n0) % P
    inv_2sq = 1.0 / (2.0 * sigma**2)
    return (
        torch.exp(-(diff**2) * inv_2sq)
        + torch.exp(-((diff - P) ** 2) * inv_2sq)
        + torch.exp(-((diff + P) ** 2) * inv_2sq)
    )


def convolve_impulse_response(h, excitation):
    """Causal convolution of each row of excitation (B, N) with h, truncated to N."""
    N = excitation.size(1)
    n_fft = 1 << (N + h.size(-1) - 2).bit_length()
    return torch.fft.irfft(torch.fft.rfft(excitation, n=n_fft) * torch.fft.rfft(h, n=n_fft), n=n_fft)[:, :N]


def iid_noise(N, B, noise_type, df=3.0, device=None):
    """IID noise z[n] (gaussian / logistic / student_t), scaled to unit robust scale 1.483 MAD."""
    if noise_type == "gaussian":
        noise = torch.randn((B, N), device=device)
    elif noise_type == "student_t":
        noise = torch.distributions.StudentT(torch.tensor(df, device=device, dtype=torch.float32)).sample((B, N))
    elif noise_type == "logistic":
        noise = torch.logit(torch.rand((B, N), device=device), eps=1e-7)
    else:
        raise ValueError(f"Invalid noise type: {noise_type}")
    median = noise.median(dim=1, keepdim=True).values
    sigma = torch.abs(noise - median).median(dim=1, keepdim=True).values * 1.483
    noise /= sigma + 1e-8
    return noise


def ar_coeffs_from_poles(poles):
    """Real polynomial coefficients [1, a_1, ..., a_p] from conjugate-paired complex poles."""
    coeffs = torch.zeros(poles.size(0) + 1, dtype=poles.dtype, device=poles.device)
    coeffs[0] = 1.0
    for i, p in enumerate(poles):
        coeffs[1 : i + 2] -= p * coeffs[0 : i + 1]
    return coeffs.real


def default_ar_coeffs(radii=(0.4, 0.6, 0.4), angles=(0.01, 0.13, 0.25), device=None):
    """AR(6) coloring filter with poles r_i exp(+-j 2 pi theta_i)."""
    r = torch.tensor(radii, device=device, dtype=torch.float32)
    theta = 2 * math.pi * torch.tensor(angles, device=device, dtype=torch.float32)
    poles = torch.cat([r * torch.exp(1j * theta), r * torch.exp(-1j * theta)])
    return ar_coeffs_from_poles(poles)


def apply_ar_filter(x, a):
    """All-pole filtering 1/A(z) along the last dimension (circular, via FFT)."""
    N = x.size(-1)
    return torch.fft.irfft(torch.fft.rfft(x, n=N) / (torch.fft.rfft(a, n=N) + 1e-8), n=N)
