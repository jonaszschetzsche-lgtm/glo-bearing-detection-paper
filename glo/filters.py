"""Bandpass filter bank and convolution helpers."""
import torch
import torch.nn.functional as F


def filter_bank_coeffs(fs, device="cpu", f1=200, f2=800, bw1=50, bw2=300, n_fc=30, n_bw=5):
    """Grid of bandpass impulse responses u[n] = exp(-pi B n/fs) cos(2 pi fc n/fs), Eq. (35).

    Returns h of shape (n_fc * n_bw, L) and the flattened (fc, B) of each row
    (row index = i_fc * n_bw + i_bw). L is chosen so the slowest-decaying filter
    falls to 1 % of its peak.
    """
    f1, f2 = min(fs / 2 - 10, f1), min(fs / 2 - 1, f2)
    f_c_vec = torch.linspace(f1, f2, n_fc, device=device)
    bw_vec = torch.linspace(bw1, bw2, n_bw, device=device)
    f_c_mesh, bw_mesh = torch.meshgrid(f_c_vec, bw_vec, indexing="ij")
    min_bw = torch.min(bw_vec)
    max_n = int(fs / (torch.pi * min_bw) * torch.log(torch.tensor(100.0)))
    n = torch.arange(max_n, device=device).view(1, -1)
    f_c_flat = f_c_mesh.reshape(-1, 1)
    bw_flat = bw_mesh.reshape(-1, 1)
    h = torch.exp(-bw_flat * torch.pi / fs * n) * torch.cos(2 * torch.pi * f_c_flat / fs * n)
    return h, f_c_flat.squeeze(), bw_flat.squeeze()


def filterbank_conv1d(data: torch.Tensor, filterbank: torch.Tensor) -> torch.Tensor:
    """Bandpass signal x[n] * h[-n] (up to a delay of L-1) for every filter: (B, N) -> (B, M, N)."""
    B, N = data.shape
    M, q = filterbank.shape
    x = data.unsqueeze(0)
    w = filterbank.repeat(B, 1).unsqueeze(1)
    x_padded = F.pad(x, (q - 1, 0))
    out = F.conv1d(x_padded, w, groups=B)
    return out.view(B, M, N)


def correlate_filterbank(data: torch.Tensor, filterbank: torch.Tensor) -> torch.Tensor:
    """Anti-causal filtering data[n] * u[-n] for every filter: (B, N), (M, L) -> (B, M, N).

    out[b, m, n] = sum_k u_m[k] data[b, n + k], with zeros beyond the end of the record.
    """
    B, N = data.shape
    M, L = filterbank.shape
    x = F.pad(data.unsqueeze(0), (0, L - 1))
    w = filterbank.repeat(B, 1).unsqueeze(1)
    return F.conv1d(x, w, groups=B).view(B, M, N)


def fft_convolve1d(x: torch.Tensor, h: torch.Tensor, mode: str = "full") -> torch.Tensor:
    """Linear convolution over the last dimension via FFT (numpy-style modes)."""
    N = x.size(-1)
    M = h.size(-1)
    L = N + M - 1
    n_fft = 1 << (L - 1).bit_length()
    out = torch.fft.irfft(torch.fft.rfft(x, n=n_fft, dim=-1) * torch.fft.rfft(h, n=n_fft, dim=-1), n=n_fft, dim=-1)
    out = out[..., :L]
    if mode == "full":
        return out
    if mode == "same":
        start = (M - 1) // 2
        return out[..., start : start + max(N, M)]
    if mode == "valid":
        return out[..., M - 1 : N] if N >= M else out[..., N - 1 : M]
    raise ValueError(f"Invalid mode '{mode}'.")
