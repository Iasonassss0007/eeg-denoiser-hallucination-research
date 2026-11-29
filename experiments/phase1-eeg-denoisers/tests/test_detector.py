import numpy as np

import detector as d
import measures as m
import perturbation as pt

N = 512
T = np.arange(N) / m.FS


def white(n_epochs, seed):
    return np.random.default_rng(seed).standard_normal((n_epochs, N))


def test_identity_has_zero_power_ratio_and_gain():
    x = white(10, 0)
    np.testing.assert_allclose(d.power_ratio_db(x, x), 0.0, atol=1e-9)
    np.testing.assert_allclose(d.max_band_gain_db(x, x), 0.0, atol=1e-9)


def test_passive_bandpass_never_raises_power_ratio():
    x = white(30, 1)
    assert d.power_ratio_db(x, m.bandpass(x)).max() < 1.0
    assert d.max_band_gain_db(x, m.bandpass(x)).max() < 1.0


def test_output_created_from_out_of_band_hum_gives_large_power_ratio():
    x = np.sin(2 * np.pi * 50 * T)[None, :] + 1e-3 * white(5, 2)
    y = np.sin(2 * np.pi * 10 * T)[None, :].repeat(5, 0)
    assert d.power_ratio_db(x, y).min() > 20
    assert d.max_band_gain_db(x, y).min() > 20


def test_linear_filter_output_is_explained():
    x = white(10, 3)
    assert np.median(d.unexplained_broadband(x, m.bandpass(x, 2, 30))) < 0.05


def test_independent_output_is_unexplained():
    assert np.median(d.unexplained_broadband(white(10, 4), white(10, 5))) > 0.8


def test_sample_disagreement_bounds():
    y = white(5, 6)
    np.testing.assert_allclose(d.sample_disagreement(y, y), 0.0, atol=1e-9)
    np.testing.assert_allclose(d.sample_disagreement(y, -y), 2.0, atol=1e-9)


def test_perturbation_is_reproducible_and_scaled():
    x = 3.0 * white(20, 7)
    a = pt.perturb(x, 0.1, pt.seed_for("tag", 0.1))
    b = pt.perturb(x, 0.1, pt.seed_for("tag", 0.1))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(np.median((a - x).std(1) / x.std(1)), 0.1, rtol=0.1)
    assert pt.seed_for("tag", 0.1) != pt.seed_for("tag", 0.01)


def test_perturbation_sensitivity_of_linear_map_is_one():
    x = white(10, 8)
    xp = pt.perturb(x, 0.05, 1).astype(float)
    np.testing.assert_allclose(d.perturbation_sensitivity(x, xp, 2 * x, 2 * xp), 0.0, atol=1e-6)


def test_perturbation_sensitivity_of_constant_output_is_very_low():
    x = white(10, 9)
    xp = pt.perturb(x, 0.05, 1).astype(float)
    y = np.sin(2 * np.pi * 10 * T)[None, :].repeat(10, 0)
    assert d.perturbation_sensitivity(x, xp, y, y).max() < -5
