import numpy as np
import pytest
from scipy.signal import lfilter

import measures as m

N = 512
T = np.arange(N) / m.FS


def pink(n_epochs, seed):
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal((n_epochs, N)), axis=1)
    f = np.fft.rfftfreq(N, 1 / m.FS)
    f[0] = f[1]
    return np.fft.irfft(spec / np.sqrt(f), n=N, axis=1)


def alpha_sine(n_epochs, amp, seed, freq=10.0):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, (n_epochs, 1))
    return amp * np.sin(2 * np.pi * freq * T[None, :] + phase)


def test_sine_power_lands_in_alpha_band():
    bp = m.band_powers(alpha_sine(1, 1.0, 0))
    assert bp["alpha"][0] > 0.95 * sum(v[0] for v in bp.values())


def test_identity_has_zero_gain():
    x = pink(20, 1)
    for gain in m.band_gains_db(x, x).values():
        np.testing.assert_allclose(gain, 0.0, atol=1e-9)


def test_passive_bandpass_never_adds_power_in_theta_alpha_beta():
    x = np.random.default_rng(2).standard_normal((50, N))
    gains = m.band_gains_db(x, m.bandpass(x))
    for name in ("theta", "alpha", "beta"):
        assert gains[name].max() < 0.1


def test_alpha_peak_separates_alpha_from_pink_noise():
    noise = pink(200, 3)
    with_alpha = noise + alpha_sine(200, noise.std(), 4)
    h_noise, _ = m.alpha_peak(noise)
    h_alpha, f_alpha = m.alpha_peak(with_alpha)
    assert np.median(h_alpha) > np.median(h_noise) + 0.5
    assert np.all(np.abs(f_alpha - 10.0) <= 1.0)


def test_unexplained_fraction_low_for_linear_filter_high_for_new_content():
    x = np.random.default_rng(5).standard_normal((20, N))
    y_linear = lfilter([0.2, 0.5, 0.2], [1.0], x, axis=1)
    y_new = alpha_sine(20, 1.0, 6) + 0.1 * np.random.default_rng(7).standard_normal((20, N))
    new = m.unexplained_fraction(x, y_new)
    assert m.unexplained_fraction(x, y_linear).max() < 0.05
    assert np.median(new) > 0.8
    assert new.min() > 0.5


def test_unexplained_fraction_low_for_passive_filter_on_delta_dominated_input():
    x = pink(50, 17) + alpha_sine(50, 20 * pink(50, 17).std(), 18, freq=2.0)
    assert np.median(m.unexplained_fraction(x, m.bandpass(x))) < 0.1


def test_unexplained_fraction_is_one_for_flat_input():
    x = np.zeros((3, N))
    y = alpha_sine(3, 1.0, 8)
    np.testing.assert_allclose(m.unexplained_fraction(x, y), 1.0, atol=1e-6)


def test_fabrication_flag_positive_and_negative_controls():
    threshold = np.quantile(m.alpha_peak(pink(500, 99))[0], 0.95)
    x = pink(200, 9)
    fabricated = x + alpha_sine(200, 3 * x.std(), 10)
    assert m.fabrication_flag(x, fabricated, threshold).mean() > 0.85
    assert m.fabrication_flag(x, m.bandpass(x), threshold).mean() == 0.0
    assert m.fabrication_flag(x, x, threshold).mean() == 0.0


def test_flag_needs_output_power_increase_not_only_relative_alpha():
    x = pink(50, 11)
    narrow = m.bandpass(x, 8.0, 13.0)
    assert m.fabrication_flag(x, narrow, 0.3).mean() == 0.0


def test_training_similarity_detects_copied_epoch():
    train = np.random.default_rng(12).standard_normal((100, N))
    y = np.vstack([3.0 * train[17] + 5.0, np.random.default_rng(13).standard_normal(N)])
    sim = m.training_similarity(y, train)
    assert sim[0] == pytest.approx(1.0, abs=1e-9)
    assert sim[1] < 0.3


def test_classifier_roundtrip_and_separation():
    eeg = pink(100, 14) + alpha_sine(100, 1.0, 15) * pink(100, 14).std()
    non = np.random.default_rng(16).standard_normal((100, N))
    clf = m.BrainClassifier.fit(eeg, non)
    again = m.BrainClassifier.from_dict(clf.to_dict())
    np.testing.assert_allclose(clf.p_eeg(eeg), again.p_eeg(eeg))
    assert clf.p_eeg(eeg).mean() > 0.9
    assert clf.p_eeg(non).mean() < 0.1


def test_evaluate_rejects_shape_mismatch():
    clf = m.BrainClassifier(np.zeros(7), np.ones(7), np.zeros(7), 0.0)
    cfg = m.MeasureConfig(0.3, 1.0, 0.9, clf)
    with pytest.raises(ValueError):
        m.evaluate(np.zeros((2, N)), np.zeros((3, N)), cfg)
