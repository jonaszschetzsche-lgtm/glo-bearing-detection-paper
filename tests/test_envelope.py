import pytest
import torch

from glo import envelope, filters, multiharmonic, simulation
from glo.noise_models import LogisticNoise

FS = 5000


@pytest.fixture(scope="module")
def h0_envelope():
    """Generalized envelope of IID logistic noise for two bandpass filters."""
    torch.manual_seed(0)
    h, _, _ = filters.filter_bank_coeffs(FS, f1=500, f2=500, bw1=100, bw2=300, n_fc=1, n_bw=2)
    z = 0.7 * torch.logit(torch.rand(2, 400_000), eps=1e-7)
    y, cy = envelope.extract_envelope(z, h, "logistic")
    return y[..., 500:-500], cy


@pytest.mark.parametrize("s", [1e-3, 1.0, 30.0])
def test_logistic_moments(s):
    I, kappa = LogisticNoise(0.0, s).get_theoretical_moments()
    assert float(I) * s**2 == pytest.approx(1 / 3, rel=1e-3)
    assert float(kappa) * s**4 == pytest.approx(0.2, rel=1e-3)


def test_envelope_is_zero_mean_under_h0(h0_envelope):
    y, cy = h0_envelope
    assert torch.all(y.mean(dim=(0, 2)).abs() < 0.02 * cy[0, :, 0].sqrt())


@pytest.mark.parametrize("lag", [0, 2, 5])
def test_covariance_matches_empirical(h0_envelope, lag):
    """Eq. (39): c_y[k] = 2 I^2 r_u[k]^2 + (kappa - 2 I^2) r_u2[k]."""
    y, cy = h0_envelope
    n = y.shape[-1]
    emp = (y[..., : n - lag] * y[..., lag:]).mean(dim=(0, 2))
    # 3 % of the variance c_y[0]: Monte Carlo error; the minus sign of the submitted Eq. (39) is off by up to 9 %
    assert torch.all((emp - cy[0, :, lag]).abs() <= 0.03 * cy[0, :, 0])


def test_multiharmonic_is_calibrated_under_h0(h0_envelope):
    """Eq. (42): every term |Y|^2/(N P_y) has unit mean under H0, for every filter."""
    y, cy = h0_envelope
    P = FS / (6.2 * 0.63)
    for K, S, P_mod in [(5, 0, 1), (3, 2, FS / 0.63)]:
        T = multiharmonic.spectral_summation(y, 0.98 * P, 1.02 * P, K, P_mod, S, nfft_factor=4, cy=cy)
        mean = (T**2 / 2).mean(dim=(0, 2))
        assert torch.allclose(mean, torch.full_like(mean, K * (2 * S + 1)), rtol=0.1)


def test_ar_prewhitening():
    torch.manual_seed(1)
    w = simulation.apply_ar_filter(3 * torch.randn(2, 200_000), simulation.default_ar_coeffs())
    z = envelope.prewhiten_ar(w, 10)[:, 100:]
    zc = z - z.mean(-1, keepdim=True)
    assert torch.allclose(z.var(-1), torch.ones(2), rtol=0.02)
    for k in range(1, 6):
        acf = (zc[:, :-k] * zc[:, k:]).mean(-1) / zc.var(-1)
        assert torch.all(acf.abs() < 0.01)


def test_mean_removed_under_noise_model_mismatch():
    """Gaussian data with the logistic score: E[phi^2] != E[phi'], so the raw envelope has a
    clearly non-zero mean under H0; extract_envelope removes it by default."""
    torch.manual_seed(1)
    h, _, _ = filters.filter_bank_coeffs(FS, f1=500, f2=500, bw1=100, bw2=300, n_fc=1, n_bw=2)
    z = torch.randn(2, 400_000)
    y_raw, cy = envelope.extract_envelope(z, h, "logistic", remove_mean=False)
    y, _ = envelope.extract_envelope(z, h, "logistic")
    rel_raw = y_raw.mean(-1) / cy[..., 0].sqrt()
    assert (rel_raw > 0.01).all()                       # bias, >> 1/sqrt(N) = 0.0016
    assert y.mean(-1).abs().max() < 1e-5 * cy[..., 0].sqrt().min()
    assert torch.allclose(y, y_raw - y_raw.mean(-1, keepdim=True))
