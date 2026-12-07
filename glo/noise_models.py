"""Driving-noise models z[n] for the generalized envelope (Sec. II-D).

Each model provides the memoryless score function phi(z) (Eq. 28) and the observed
Fisher information phi'(z) (Eq. 31), a maximum-likelihood fit of its location/scale
under H0, and the moments I = E{phi^2} and kappa = E{(phi^2 - phi')^2} needed for the
envelope covariance C_y (Eq. 39).
"""
import math

import torch


class BaseNoise:
    """Base class for 1D noise PDFs used in locally optimum (LO) detection."""

    def fit(self, x: torch.Tensor):
        raise NotImplementedError

    def score(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def ofi(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def pdf(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def scale(self) -> torch.Tensor:
        """Scale parameter; sets the integration range of get_theoretical_moments."""
        raise NotImplementedError

    def get_theoretical_moments(self, steps: int = 10000, n_std: float = 15.0):
        """I = E{phi^2} and kappa = E{(phi^2 - phi')^2} by numerical integration.

        Returns tensors of shape (1, 1, 1) for broadcasting against (B, M, L).
        """
        scale = self.scale
        x = torch.linspace(-n_std * scale.item(), n_std * scale.item(), steps, device=scale.device) + self.mu
        dx = x[1] - x[0]
        p_x = self.pdf(x)
        s_x = self.score(x)
        o_x = self.ofi(x)
        I = torch.sum((s_x**2) * p_x) * dx
        kappa = torch.sum(((s_x**2 - o_x) ** 2) * p_x) * dx
        return I.view(1, 1, 1), kappa.view(1, 1, 1)


class GaussianNoise(BaseNoise):
    def __init__(self, mu=0.0, sigma=1.0):
        self.mu = torch.tensor(mu, dtype=torch.float32)
        self.sigma = torch.tensor(sigma, dtype=torch.float32)

    @property
    def scale(self):
        return self.sigma

    def fit(self, x: torch.Tensor):
        self.mu = torch.mean(x)
        self.sigma = torch.std(x)

    def pdf(self, x):
        z = (x - self.mu) / self.sigma
        return torch.exp(-0.5 * z**2) / (self.sigma * math.sqrt(2 * math.pi))

    def score(self, x):
        return -(x - self.mu) / (self.sigma**2)

    def ofi(self, x):
        return torch.ones_like(x) / (self.sigma**2)


class LogisticNoise(BaseNoise):
    """Logistic distribution p(z) = 1/(4s) sech^2((z-mu)/(2s)), Eqs. (32), (33)."""

    def __init__(self, mu=0.0, s=1.0):
        self.mu = torch.tensor(mu, dtype=torch.float32)
        self.s = torch.tensor(s, dtype=torch.float32)

    @property
    def scale(self):
        return self.s

    def fit(self, x: torch.Tensor, max_iter: int = 15):
        """MAD initialization followed by L-BFGS maximum likelihood (H0 estimate)."""
        mu_init = torch.median(x)
        mad = torch.median(torch.abs(x - mu_init)) + 1e-8
        s_init = mad / 1.09861228867  # CDF(MAD) = 0.75  =>  s = MAD / ln(3)

        mu = torch.nn.Parameter(mu_init.clone().detach())
        log_s = torch.nn.Parameter(torch.log(s_init).detach())
        optimizer = torch.optim.LBFGS([mu, log_s], max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            s = torch.exp(log_s)
            z = (x - mu) / s
            nll = (torch.log(s) + z + 2.0 * torch.nn.functional.softplus(-z)).mean()
            nll.backward()
            return nll

        optimizer.step(closure)
        self.mu = mu.detach()
        self.s = torch.exp(log_s).detach()

    def pdf(self, x):
        z2 = (x - self.mu) / (2.0 * self.s)
        return (1.0 - torch.tanh(z2) ** 2) / (4.0 * self.s)

    def score(self, x):
        z2 = (x - self.mu) / (2.0 * self.s)
        return (1.0 / self.s) * torch.tanh(z2)

    def ofi(self, x):
        z2 = (x - self.mu) / (2.0 * self.s)
        return (1.0 - torch.tanh(z2) ** 2) / (2.0 * self.s**2)


NOISE_MODELS = {"gaussian": GaussianNoise, "logistic": LogisticNoise}
