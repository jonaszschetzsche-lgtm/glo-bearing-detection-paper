"""Threshold calibration and detection probability (Sec. III-B, Fig. 2)."""
import numpy as np
import scipy.interpolate


def pd_curve(t, target_pfa):
    """Detection probability for every SNR.

    Args:
        t: test statistics of shape (n_snr, n_trials); row 0 holds the H0 (noise-only)
           statistics used to set the threshold for the false-alarm rate target_pfa.
    Returns:
        P_D for rows 1..n_snr-1.
    """
    t0 = t[0]
    lo, hi = t0.min(), t0.max()
    gamma = np.linspace(lo - (hi - lo) * 0.01, hi + (hi - lo) * 0.01, 10000)
    pfa = (t0 > gamma[:, None]).sum(axis=1) / t0.shape[-1]
    upfa, uidx = np.unique(pfa, return_index=True)
    thr = scipy.interpolate.interp1d(upfa, gamma[uidx], bounds_error=False, fill_value="extrapolate")(target_pfa)
    return (t[1:] > thr).mean(-1)
