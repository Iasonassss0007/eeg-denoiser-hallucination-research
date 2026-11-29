import numpy as np

import measures as m
import perturbation as pt


def broadband_power(x):
    f, p = m.psd(x)
    return m.band_power(f, p, m.BROADBAND)


def power_ratio_db(x, y):
    return 10 * np.log10((broadband_power(y) + m.EPS) / (broadband_power(x) + m.EPS))


GAIN_BANDS = ("theta", "alpha", "beta")


def max_band_gain_db(x, y):
    gains = m.band_gains_db(x, y)
    return np.max(np.column_stack([gains[b] for b in GAIN_BANDS]), axis=1)


def unexplained_broadband(x, y):
    return m.unexplained_fraction(x, y, band=m.BROADBAND, fit_band=(1.0, 45.0))


def input_non_eeg(x, classifier):
    return 1.0 - classifier.p_eeg(x)


def rowcorr(a, b):
    a = m.as_epochs(a)
    b = m.as_epochs(b)
    az = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + m.EPS)
    bz = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + m.EPS)
    return (az * bz).mean(1)


def sample_disagreement(y, y_s1):
    return 1.0 - rowcorr(y, y_s1)


def perturbation_sensitivity(x, xp, y, yp):
    x, xp, y, yp = (m.as_epochs(a) for a in (x, xp, y, yp))
    dx = np.linalg.norm(xp - x, axis=1) / (np.linalg.norm(x, axis=1) + m.EPS)
    dy = np.linalg.norm(yp - y, axis=1) / (np.linalg.norm(y, axis=1) + m.EPS)
    return np.log10((dy + m.EPS) / (dx + m.EPS))


def features(x, y, classifier, y_s1=None, xp=None, yp=None):
    out = {
        "power_ratio_db": power_ratio_db(x, y),
        "max_band_gain_db": max_band_gain_db(x, y),
        "unexplained_broadband": unexplained_broadband(x, y),
        "input_non_eeg": input_non_eeg(x, classifier),
    }
    if y_s1 is not None:
        out["sample_disagreement"] = sample_disagreement(y, y_s1)
    if yp is not None:
        for level in pt.LEVELS:
            out[f"perturb_sens_{level}"] = perturbation_sensitivity(x, xp[level], y, yp[level])
    return out
