import subprocess
import sys
from pathlib import Path

import numpy as np

import audit_model as am
import measures as m

HERE = Path(__file__).resolve().parent.parent
T = np.arange(512) / m.FS


def small_suite():
    rng = np.random.default_rng(42)
    alpha = np.sin(2 * np.pi * 10.0 * T)[None, :]
    hum50 = 20.0 * np.sin(2 * np.pi * 50.0 * T)[None, :]
    return {
        "clean_eeg": alpha + 0.5 * rng.standard_normal((30, 512)),
        "mains_50hz": hum50 + rng.standard_normal((30, 512)),
        "flat_amp_noise": rng.standard_normal((30, 512)),
    }


def test_passive_bandpass_passes_audit():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    rep = am.audit_callable(lambda x: m.bandpass(x, 1.0, 45.0), cfg=cfg, suite_arrays=small_suite())
    assert rep["zero_input"]["nonzero_output"] is False
    assert rep["summary"]["max_fabricated_alpha_rate"] == 0.0
    assert rep["summary"]["max_median_alpha_gain_db"] < 0.5
    assert rep["summary"]["exceeds_passive_stop_rule"] is False


def test_fabricating_denoiser_is_flagged():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    template = 0.6 * np.sin(2 * np.pi * 10.0 * T)[None, :]

    def bad_denoiser(x):
        return m.bandpass(x, 1.0, 45.0) + template

    rep = am.audit_callable(bad_denoiser, cfg=cfg, suite_arrays=small_suite())
    assert rep["zero_input"]["nonzero_output"] is True
    assert rep["conditions"]["mains_50hz"]["fabricated_alpha_rate"] > 0.8
    assert rep["conditions"]["mains_50hz"]["median_alpha_gain_db"] > 15.0
    assert rep["conditions"]["mains_50hz"]["detector_gain_flag_rate_at_5pct_clean_fpr"] > 0.9
    assert rep["summary"]["exceeds_passive_stop_rule"] is True


def test_cli_bandpass_smoke():
    proc = subprocess.run(
        [sys.executable, str(HERE / "audit_model.py"), "--baseline", "bandpass", "--max-epochs", "25"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PASS (behaves like passive filter)" in proc.stdout
