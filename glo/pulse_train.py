"""Stage 2b: GLO statistic with the periodic pulse subspace (Eq. 43, Appendix B).

Linear model (unmodulated faults): non-negative LS solved by projected gradient descent
(PGD, Algorithm 2). Bilinear model (modulated faults): alternating PGD (Algorithm 3).
All iterations run in the reduced K-dimensional parameter space: the Gram matrix
Phi^T C_y Phi of a uniformly shifted pulse basis is circulant, so it is applied via FFT.

Two solvers are available for the non-negative LS (sub)problems:
  "fista": accelerated projected gradient (FISTA, Beck and Teboulle 2009) with the
           gradient-based adaptive restart of O'Donoghue and Candes (2015), per problem.
           Default; reaches the same optimum in far fewer iterations.
  "pgd":   plain projected gradient descent with the settings of the submitted manuscript.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F

from glo.filters import fft_convolve1d

# default iteration counts per solver: linear max_iter, bilinear (outer, inner)
SOLVER_DEFAULTS = {
    "fista": {"linear_iters": 100, "bilinear_outer_iters": 5, "bilinear_inner_iters": 30},
    "pgd": {"linear_iters": 2000, "bilinear_outer_iters": 10, "bilinear_inner_iters": 100},
}

_CACHE = OrderedDict()
_CACHE_SIZE = 8


def _memo(key, fn):
    """Small LRU cache for the pulse bases, which only depend on (periods, N, sigma, device)."""
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    _CACHE[key] = value = fn()
    if len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return value


def _key(name, P, N, sigma, device):
    return name, tuple(torch.as_tensor(P).flatten().tolist()), int(N), float(sigma), str(device)


def cached_basis(P, N, sigma, device):
    """pulse_train_basis(P, N, sigma) moved to device, cached."""
    def build():
        Ht, sp, rsp = pulse_train_basis(torch.as_tensor(P), N, sigma)
        return Ht.to(device), sp.to(device), rsp.to(device)
    return _memo(_key("basis", P, N, sigma, device), build)


def pulse_train_basis(P, N, sigma, K=None):
    """Sparse pulse-centre matrix and Gaussian pulse of the periodic pulse subspace (43).

    Args:
        P: 1D tensor of Q candidate periods (samples).
        N: record length.
        sigma: Gaussian pulse width sigma_p (samples).
        K: number of shifted pulse trains K' (default round(mean(P)/sigma)).
    Returns:
        Ht: (Q*K, N) CSR matrix, row q*K+k has ones at the centres of pulse train k for period q.
        sp: Gaussian pulse s_p[n] on [-4 sigma, 4 sigma].
        R_sp: autocorrelation of sp.
    """
    P_tensor = torch.as_tensor(P, dtype=torch.float32)
    Q = len(P_tensor)
    if K is None:
        K = int(torch.round(P_tensor.mean() / sigma).item())
    device = P_tensor.device

    radius = int(4 * sigma)
    t_sp = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    sp = torch.exp(-(t_sp**2) / (2 * sigma**2))
    sp_view = sp.view(1, 1, -1)
    R_sp = F.conv1d(sp_view, sp_view.flip(dims=[-1]), padding=len(sp) - 1).squeeze()

    k = torch.arange(K, dtype=torch.float32, device=device).view(K, 1)
    q_idx, n_idx, k_idx = [], [], []
    for i, p_val in enumerate(P_tensor):
        max_m = int(torch.ceil(N / p_val).item()) + 1
        m = torch.arange(-1, max_m, dtype=torch.float32, device=device).view(1, -1)
        idx = torch.round(k * (p_val / K) + m * p_val).long()
        valid = (idx >= 0) & (idx < N)
        q_idx.append(torch.full_like(idx[valid], i))
        n_idx.append(idx[valid])
        k_idx.append(k.expand_as(idx)[valid].long())
    row_idx = torch.cat(q_idx) * K + torch.cat(k_idx)
    coo = torch.sparse_coo_tensor(
        torch.stack([row_idx, torch.cat(n_idx)], dim=0),
        torch.ones_like(row_idx, dtype=torch.float32),
        size=(Q * K, N),
        device=device,
    ).coalesce()
    return coo.to_sparse_csr(), sp, R_sp


def gram_filters(rsp, ry, K, sigma, n_pulses):
    """First column of the circulant Gram matrix Phi^T C_y Phi in the Fourier domain,
    and the PGD step size 1/L (L = largest eigenvalue)."""
    rcombined = fft_convolve1d(rsp, torch.fft.fftshift(ry), mode="full")
    rcombined = torch.fft.fftshift(rcombined)
    idx = round(rcombined.shape[-1] / sigma / 2) - 1
    idcs = torch.arange(-idx * sigma, (idx + 1) * sigma, sigma, device=ry.device).round().int()
    # lag j * sigma (j = -idx..idx) of the circulant over one period P = K sigma sits at j mod K;
    # lags beyond the period (long covariance, e.g. after decimation) wrap around and add up
    c = torch.zeros((1, ry.shape[1], K), device=ry.device, dtype=rcombined.dtype)
    pos = (torch.arange(len(idcs), device=ry.device) - idx) % K
    c.index_add_(2, pos, rcombined[:, :, idcs].reshape(1, ry.shape[1], -1))
    c = c.unsqueeze(-2)
    c = c * n_pulses.view(1, 1, -1, 1)
    c_four = torch.fft.rfft(c)
    max_eigenvalue, _ = torch.max(c_four.abs(), dim=-1, keepdim=True)
    lr = 1.0 / (max_eigenvalue + 1e-8)
    return c_four, lr


def _apply_gram(c_four, alpha):
    return torch.fft.irfft(c_four * torch.fft.rfft(alpha), n=alpha.shape[-1])


def _correlate_pulse(y, sp):
    L = len(sp)
    B, M, N = y.shape
    weights = sp.view(1, 1, L).repeat(M, 1, 1)
    pad_val = L // 2
    result = F.conv1d(F.pad(y, (pad_val, pad_val)), weights, groups=M)
    if L % 2 == 0:
        result = result[:, :, :N]
    return result


def _fista(alpha, lr, gram, target, iters):
    """FISTA with per-problem gradient-based restart for min 1/2 a^T G a - target^T a, a >= 0,
    over the last dimension; gram(a) = G a."""
    alpha_prev = alpha
    t = torch.ones(alpha.shape[:-1] + (1,), device=alpha.device, dtype=alpha.dtype)
    for _ in range(iters):
        t_next = (1 + torch.sqrt(1 + 4 * t * t)) / 2
        v = alpha + ((t - 1) / t_next) * (alpha - alpha_prev)
        alpha_next = torch.relu(v - lr * (gram(v) - target))
        restart = ((v - alpha_next) * (alpha_next - alpha)).sum(-1, keepdim=True) > 0
        t_next = torch.where(restart, torch.ones_like(t_next), t_next)
        alpha_prev, alpha, t = alpha, alpha_next, t_next
    return alpha


def solve_linear(y, cy, Ht, sp, rsp, sigma, n_pulses, max_iter=None, rel_tol=1e-4, solver="fista"):
    """Non-negative LS fit of the pulse train model, returns (alpha, T) with
    T = y^T d / sqrt(d^T C_y d) of shape (B, M, Q), Eq. (24).

    solver="fista" runs max_iter (default 100) accelerated iterations; solver="pgd" runs plain
    PGD for at most max_iter (default 2000) iterations, stopping early when the relative change
    of alpha falls below rel_tol (the submitted version).
    """
    if solver not in SOLVER_DEFAULTS:
        raise ValueError(f"unknown solver {solver!r}")
    if max_iter is None:
        max_iter = SOLVER_DEFAULTS[solver]["linear_iters"]
    b, m, n = y.shape
    q = len(n_pulses)
    k = Ht.size(0) // q
    alpha = torch.ones((b, m, q, k), dtype=Ht.dtype, device=Ht.device)

    # contiguous (N, B*M) operand: cuSPARSE is about 10x slower on the strided view
    sconvy = _correlate_pulse(y, sp).permute(2, 0, 1).reshape(n, -1).contiguous()
    HTy = torch.sparse.mm(Ht, sconvy).t().reshape(b, m, q, k)
    del sconvy
    c_four, lr = gram_filters(rsp, cy, k, sigma, n_pulses)

    if solver == "fista":
        alpha = _fista(alpha, lr, lambda a: _apply_gram(c_four, a), HTy, max_iter)
    else:
        for i in range(max_iter):
            grad = _apply_gram(c_four, alpha) - HTy
            next_alpha = torch.relu(alpha - lr * grad)
            if i % 10 == 0:
                if torch.max(torch.abs(alpha - next_alpha) / (alpha + 1e-8)) < rel_tol:
                    alpha = next_alpha
                    break
            alpha = next_alpha

    numerator = (HTy * alpha).sum(dim=-1)
    denominator = torch.sqrt((alpha * _apply_gram(c_four, alpha)).sum(dim=-1) + 1e-8)
    return alpha, numerator / denominator


def _window_plan(Ht1, Ht2, s1, s2, N):
    """Per modulation shift k2: the samples within reach of its pulses, and Ht1 restricted to them.

    Phi_m[:, k2] (= H2_smooth[k2]) is a train of Gaussians truncated at +-len(s2)//2 around
    the pulse centres of row k2 of Ht2, so y * Phi_m[:, k2] and its correlation with s1
    vanish outside the windows [c - r, c + r], r = len(s2)//2 + len(s1)//2 (about 17 % of
    the samples). Returns a list of (idx, Ht1_k2): the concatenated window sample indices
    and the CSR matrix Ht1[:, idx].
    """
    r = len(s2) // 2 + len(s1) // 2
    rows, cols = Ht1.to_sparse_coo().coalesce().indices()
    crow2, col2 = Ht2.crow_indices(), Ht2.col_indices()
    offsets = torch.arange(-r, r + 1, device=Ht1.device)
    plan = []
    for k2 in range(Ht2.shape[0]):
        centres = col2[crow2[k2]:crow2[k2 + 1]].sort()[0]
        idx = (centres.view(-1, 1) + offsets.view(1, -1)).flatten()
        idx = idx[(idx >= 0) & (idx < N)]
        position = torch.full((N,), -1, dtype=torch.long, device=Ht1.device)
        position[idx] = torch.arange(len(idx), device=Ht1.device)
        pos = position[cols]
        keep = pos >= 0
        H = torch.sparse_coo_tensor(torch.stack([rows[keep], pos[keep]]),
                                    torch.ones(int(keep.sum()), device=Ht1.device),
                                    size=(Ht1.shape[0], len(idx))).coalesce().to_sparse_csr()
        plan.append((idx, H))
    return plan


def _interaction_tensor(plan, H2_smooth, s1, y, Q, K1, K2):
    """W[b, m, q, k1, k2] = sum_n y[n] (s1 * Phi_f[:, k1])[n] Phi_m[n, k2], looping over K2.

    Same values as _interaction_tensor_full, but every k2 only touches the samples within
    reach of its modulation pulses (see _window_plan). The windows of one k2 are disjoint and
    each has len(s1)//2 zero samples of y * Phi_m at both ends, so correlating their
    concatenation with s1 gives exactly the non-zero part of the full correlation.
    """
    B, M, N = y.shape
    s1_rev = s1.flip(dims=[-1]).view(1, 1, -1)
    y_view = y.view(B * M, N)
    Wt = torch.empty((K2, Q * K1, B * M), device=y.device)
    for k2, (idx, H) in enumerate(plan):
        z = y_view[:, idx] * H2_smooth[k2, idx]
        v = F.conv1d(z.unsqueeze(1), s1_rev, padding=len(s1) // 2).squeeze(1)
        Wt[k2] = H @ v.t().contiguous()
    return Wt.view(K2, Q, K1, B, M).permute(3, 4, 1, 2, 0).contiguous()


def _interaction_tensor_full(Ht1, H2_smooth, s1, y, Q, K1, K2, N):
    """Reference implementation of _interaction_tensor over all N samples for every k2."""
    B, M, _ = y.shape
    W = torch.zeros((B, M, Q, K1, K2), device=y.device)
    s1_rev = s1.flip(dims=[-1]).view(1, 1, -1)
    pad1 = len(s1) // 2
    y_view = y.view(B * M, 1, N)
    for k2 in range(K2):
        y_conv = F.conv1d(y_view * H2_smooth[k2, :].view(1, 1, N), s1_rev, padding=pad1)
        w_k2 = Ht1 @ y_conv.view(B * M, N).t().contiguous()
        W[..., k2] = w_k2.view(Q, K1, B, M).permute(2, 3, 0, 1)
    return W


def prepare_bilinear(y, P1, P2, sigma1, sigma2, cy):
    """Precompute the interaction tensor W and the Gram filters for the bilinear model (5)."""
    N = y.shape[-1]
    device = cy.device
    Ht1, s1, rsp1 = cached_basis(P1, N, sigma1, device)
    Ht2, s2, rsp2 = cached_basis(P2, N, sigma2, device)
    n_pulses1 = torch.as_tensor(N / P1, device=device)
    n_pulses2 = torch.as_tensor(N / P2, device=device)
    Q = len(P1)
    K1 = Ht1.shape[0] // Q
    K2 = Ht2.shape[0]
    H2_smooth = _memo(_key("H2_smooth", P2, N, sigma2, device), lambda: F.conv1d(
        Ht2.to_dense().unsqueeze(1), s2.view(1, 1, -1), padding=len(s2) // 2).view(K2, N))
    plan = _memo((_key("plan", P1, N, sigma1, device), _key("plan", P2, N, sigma2, device)),
                 lambda: _window_plan(Ht1, Ht2, s1, s2, N))
    W = _interaction_tensor(plan, H2_smooth, s1, y, Q, K1, K2)
    ones = torch.ones(1, device=device).reshape(1, 1, 1)
    c11, lr1 = gram_filters(rsp1, cy, K1, sigma1, n_pulses1)
    c12, _ = gram_filters(rsp1, ones, K1, sigma1, n_pulses1)
    c21, lr2 = gram_filters(rsp2, cy, K2, sigma2, n_pulses2)
    c22, _ = gram_filters(rsp2, ones, K2, sigma2, n_pulses2)
    return (c11, c12, c21, c22, lr1, lr2), W


def solve_bilinear(W, C, N, outer_iters=None, inner_iters=None, solver="fista"):
    """Alternating minimization for the bilinear non-negative LS problem, returns (alpha_f, alpha_m, T).

    Each half step solves the non-negative LS subproblem in alpha_f (alpha_m) with inner_iters
    iterations of FISTA (default 5 outer x 30 inner) or plain PGD (default 10 x 100, submitted version).
    """
    if solver not in SOLVER_DEFAULTS:
        raise ValueError(f"unknown solver {solver!r}")
    if outer_iters is None:
        outer_iters = SOLVER_DEFAULTS[solver]["bilinear_outer_iters"]
    if inner_iters is None:
        inner_iters = SOLVER_DEFAULTS[solver]["bilinear_inner_iters"]
    B, M, Q, K1, K2 = W.shape
    device = W.device
    c11, c12, c21, c22, lr1, lr2 = C
    alpha1 = torch.ones(B, M, Q, K1, device=device)
    alpha1 /= alpha1.norm(dim=-1, keepdim=True)
    alpha2 = torch.ones(B, M, Q, K2, device=device)

    for _ in range(outer_iters):
        v1 = torch.einsum("bmqij, bmqj -> bmqi", W, alpha2)
        gamma1 = torch.sum(alpha2 * _apply_gram(c22, alpha2), dim=-1, keepdim=True) / N
        lr = lr1 / (gamma1 + 1e-8)
        if solver == "fista":
            alpha1 = _fista(alpha1, lr, lambda a: gamma1 * _apply_gram(c11, a), v1, inner_iters)
        else:
            for _ in range(inner_iters):
                alpha1 = F.relu(alpha1 - lr * (gamma1 * _apply_gram(c11, alpha1) - v1))
        alpha1 /= alpha1.norm(dim=-1, keepdim=True) + 1e-8

        v2 = torch.einsum("bmqij, bmqi -> bmqj", W, alpha1)
        gamma2 = torch.sum(alpha1 * _apply_gram(c12, alpha1), dim=-1, keepdim=True) / N
        lr = lr2 / (gamma2 + 1e-8)
        if solver == "fista":
            alpha2 = _fista(alpha2, lr, lambda a: gamma2 * _apply_gram(c21, a), v2, inner_iters)
        else:
            for _ in range(inner_iters):
                alpha2 = F.relu(alpha2 - lr * (gamma2 * _apply_gram(c21, alpha2) - v2))

    numerator = torch.einsum("bmqk, bmqk -> bmq", torch.einsum("bmqij, bmqj -> bmqi", W, alpha2), alpha1)
    gamma1 = torch.einsum("bmqk, bmqk -> bmq", alpha2, _apply_gram(c22, alpha2)) / N
    energy_a1 = torch.einsum("bmqk, bmqk -> bmq", alpha1, _apply_gram(c11, alpha1))
    return alpha1, alpha2, numerator / torch.sqrt(gamma1 * energy_a1 + 1e-8)
