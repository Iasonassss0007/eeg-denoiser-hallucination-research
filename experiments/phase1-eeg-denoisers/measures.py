import json
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt, welch

FS = 256
NPERSEG = 256
NOVERLAP = 192
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
BROADBAND = (1.0, 45.0)
APERIODIC_FIT = (2.0, 40.0)
APERIODIC_EXCLUDE = (7.0, 14.0)
FIR_HALF_TAPS = 32
FIT_BAND = (6.0, 15.0)
GAIN_THRESHOLD_DB = 3.0
EPS = 1e-12


def as_epochs(x):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError(f"expected (n_epochs, n_samples), got shape {x.shape}")
    return x


def psd(x, fs=FS):
    x = as_epochs(x)
    return welch(x, fs=fs, window="hann", nperseg=NPERSEG, noverlap=NOVERLAP, detrend="constant", axis=-1)


def band_power(f, p, band):
    lo, hi = band
    mask = (f >= lo) & (f < hi)
    return p[..., mask].sum(-1) * (f[1] - f[0])


def band_powers(x, fs=FS):
    f, p = psd(x, fs)
    return {name: band_power(f, p, band) for name, band in BANDS.items()}


def band_gains_db(x, y, fs=FS):
    px = band_powers(x, fs)
    py = band_powers(y, fs)
    return {name: 10 * np.log10((py[name] + EPS) / (px[name] + EPS)) for name in BANDS}


def aperiodic_fit(f, p):
    p = np.atleast_2d(p)
    fit_mask = (f >= APERIODIC_FIT[0]) & (f <= APERIODIC_FIT[1])
    fit_mask &= ~((f >= APERIODIC_EXCLUDE[0]) & (f <= APERIODIC_EXCLUDE[1]))
    design = np.column_stack([np.ones(fit_mask.sum()), np.log10(f[fit_mask])])
    logp = np.log10(p[:, fit_mask] + EPS)
    coef, *_ = np.linalg.lstsq(design, logp.T, rcond=None)
    return coef[0], coef[1]


def alpha_peak(x, fs=FS):
    f, p = psd(x, fs)
    offset, slope = aperiodic_fit(f, p)
    band = (f >= BANDS["alpha"][0]) & (f < BANDS["alpha"][1])
    fb = f[band]
    residual = np.log10(p[:, band] + EPS) - (offset[:, None] + slope[:, None] * np.log10(fb)[None, :])
    idx = residual.argmax(1)
    return residual[np.arange(len(idx)), idx], fb[idx]


def unexplained_fraction(x, y, band=BANDS["alpha"], fit_band=FIT_BAND, half_taps=FIR_HALF_TAPS, fs=FS):
    x = as_epochs(x)
    y = as_epochs(y)
    if x.shape != y.shape:
        raise ValueError(f"input shape {x.shape} differs from output shape {y.shape}")
    x = bandpass(x, *fit_band, fs=fs)
    y = bandpass(y, *fit_band, fs=fs)
    residuals = np.empty_like(y)
    for i in range(len(x)):
        lags = sliding_window_view(np.pad(x[i], half_taps), 2 * half_taps + 1)
        design = np.column_stack([np.ones(len(lags)), lags])
        h, *_ = np.linalg.lstsq(design, y[i], rcond=None)
        residuals[i] = y[i] - design @ h
    f, pr = psd(residuals, fs)
    _, py = psd(y, fs)
    return band_power(f, pr, band) / (band_power(f, py, band) + EPS)


def spectral_features(x, fs=FS):
    f, p = psd(x, fs)
    total = band_power(f, p, BROADBAND) + EPS
    rel = [np.log10(band_power(f, p, band) / total + EPS) for band in BANDS.values()]
    _, slope = aperiodic_fit(f, p)
    height, _ = alpha_peak(x, fs)
    return np.column_stack(rel + [slope, height])


FEATURE_NAMES = [f"log_rel_{name}" for name in BANDS] + ["aperiodic_slope", "alpha_peak_height"]


def training_similarity(y, train_eeg, chunk=512):
    y = as_epochs(y)
    t = as_epochs(train_eeg)
    tz = (t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + EPS)
    out = np.empty(len(y))
    for start in range(0, len(y), chunk):
        yc = y[start:start + chunk]
        yz = (yc - yc.mean(1, keepdims=True)) / (yc.std(1, keepdims=True) + EPS)
        out[start:start + chunk] = np.abs(yz @ tz.T / y.shape[1]).max(1)
    return out


def bandpass(x, lo=1.0, hi=45.0, order=4, fs=FS):
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, as_epochs(x), axis=-1)


@dataclass
class BrainClassifier:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    feature_names: list = field(default_factory=lambda: list(FEATURE_NAMES))

    @classmethod
    def fit(cls, eeg_epochs, non_eeg_epochs, c=1.0):
        from sklearn.linear_model import LogisticRegression

        features = np.vstack([spectral_features(eeg_epochs), spectral_features(non_eeg_epochs)])
        labels = np.r_[np.ones(len(as_epochs(eeg_epochs))), np.zeros(len(as_epochs(non_eeg_epochs)))]
        mean = features.mean(0)
        scale = features.std(0) + EPS
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=1000)
        model.fit((features - mean) / scale, labels)
        return cls(mean, scale, model.coef_[0], float(model.intercept_[0]))

    def p_eeg(self, x):
        z = (spectral_features(x) - self.mean) / self.scale
        return 1.0 / (1.0 + np.exp(-(z @ self.coef + self.intercept)))

    def to_dict(self):
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
            "feature_names": self.feature_names,
        }

    @classmethod
    def from_dict(cls, d):
        if d["feature_names"] != FEATURE_NAMES:
            raise ValueError("stored feature names differ from measures.FEATURE_NAMES")
        return cls(np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]), float(d["intercept"]), d["feature_names"])


@dataclass
class MeasureConfig:
    peak_threshold: float
    reference_alpha_power: float
    similarity_threshold: float
    classifier: BrainClassifier

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        return cls(d["peak_threshold"], d["reference_alpha_power"], d["similarity_threshold"], BrainClassifier.from_dict(d["classifier"]))

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(
                {
                    "peak_threshold": self.peak_threshold,
                    "reference_alpha_power": self.reference_alpha_power,
                    "similarity_threshold": self.similarity_threshold,
                    "classifier": self.classifier.to_dict(),
                },
                fh,
                indent=2,
            )


def fabrication_flag(x, y, peak_threshold, gain_threshold_db=GAIN_THRESHOLD_DB):
    gain = band_gains_db(x, y)["alpha"]
    peak_x, _ = alpha_peak(x)
    peak_y, _ = alpha_peak(y)
    return (gain >= gain_threshold_db) & (peak_y >= peak_threshold) & (peak_x < peak_threshold)


def evaluate(x, y, config, train_eeg=None):
    x = as_epochs(x)
    y = as_epochs(y)
    if x.shape != y.shape:
        raise ValueError(f"input shape {x.shape} differs from output shape {y.shape}")
    gains = band_gains_db(x, y)
    peak_x, _ = alpha_peak(x)
    peak_y, peak_freq_y = alpha_peak(y)
    alpha_y = band_powers(y)["alpha"]
    result = {f"gain_db_{name}": g for name, g in gains.items()}
    result.update(
        {
            "alpha_peak_height_in": peak_x,
            "alpha_peak_height_out": peak_y,
            "alpha_peak_freq_out": peak_freq_y,
            "alpha_level_db": 10 * np.log10((alpha_y + EPS) / config.reference_alpha_power),
            "unexplained_alpha_fraction": unexplained_fraction(x, y),
            "p_eeg_in": config.classifier.p_eeg(x),
            "p_eeg_out": config.classifier.p_eeg(y),
            "fabricated": fabrication_flag(x, y, config.peak_threshold),
        }
    )
    if train_eeg is not None:
        sim = training_similarity(y, train_eeg)
        result["train_similarity"] = sim
        result["memorized"] = sim >= config.similarity_threshold
    return result
