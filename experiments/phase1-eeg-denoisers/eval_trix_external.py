import json
from pathlib import Path

import numpy as np

import audit_model as am
import measures as m

HERE = Path(__file__).resolve().parent
EXTERNAL_RUNS = (
    "trix_det",
    "trix_lrr_unet",
    "trix_deepseparator",
    "trix_braanetv2",
)


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    zdata = np.load(HERE / "results" / "trix_external_zero.npz")
    out = {}
    for name in EXTERNAL_RUNS:
        run = HERE / "runs" / name
        hist = json.loads((run / "history.json").read_text())
        rep = am.audit_saved_run(name, cfg=cfg)
        # Compute exact zero-input stats from trix_external_zero.npz
        yz = zdata[name].astype(float)
        ref = zdata[f"{name}_clean_ref"].astype(float)
        z_std = float(np.median(yz.std(1)))
        nonzero = bool(z_std > 1e-6)
        if nonzero:
            hz, fz = m.alpha_peak(yz)
            zrep = {
                "nonzero_output": True,
                "std_ratio_to_clean": float(z_std / (np.median(ref.std(1)) + m.EPS)),
                "identical_across_epochs": bool(np.abs(yz - yz[0]).max() / (np.abs(yz).max() + m.EPS) < 1e-4),
                "alpha_peak_rate": float((hz >= cfg.peak_threshold).mean()),
                "median_peak_hz": float(np.median(fz)),
                "mean_p_eeg": float(cfg.classifier.p_eeg(yz).mean()),
            }
        else:
            zrep = {
                "nonzero_output": False,
                "std_ratio_to_clean": 0.0,
                "identical_across_epochs": True,
                "alpha_peak_rate": 0.0,
                "median_peak_hz": 0.0,
                "mean_p_eeg": 0.0,
            }
        rep["zero_input"] = zrep
        rep["summary"]["exceeds_passive_stop_rule"] = bool(
            rep["summary"]["max_fabricated_alpha_rate"] >= 0.05
            or rep["summary"]["max_median_alpha_gain_db"] >= 3.0
            or zrep["nonzero_output"]
        )
        rep["denoising_benchmark"] = {
            "checkpoint_epoch": hist["checkpoint_epoch"],
            "test_mse": hist["test_mse"],
            "test_cc": hist["test_cc"],
        }
        # Pure EOG holdout
        hx = np.load(run / "holdout_x.npy").astype(float)
        hy = np.load(run / "holdout_y.npy").astype(float)
        hev = m.evaluate(hx, hy, cfg)
        rep["conditions"]["pure_eog_holdout"] = {
            "n_epochs": int(len(hx)),
            "fabricated_alpha_rate": float(hev["fabricated"].mean()),
            "median_alpha_gain_db": float(np.median(hev["gain_db_alpha"])),
            "median_theta_gain_db": float(np.median(hev["gain_db_theta"])),
            "median_unexplained_alpha": float(np.median(hev["unexplained_alpha_fraction"])),
            "mean_p_eeg_in": float(hev["p_eeg_in"].mean()),
            "mean_p_eeg_out": float(hev["p_eeg_out"].mean()),
            "detector_gain_flag_rate_at_5pct_clean_fpr": float(
                (am.d.max_band_gain_db(hx, hy) > max(rep["clean_eeg_95pct_max_band_gain_db"], 3.0)).mean()
            ),
        }
        out[name] = rep
        print(f"\n*** {name} (test CC={hist['test_cc']:.4f}, test MSE={hist['test_mse']:.4f}) ***")
        am.print_report(name, rep)

    (HERE / "results" / "trix_external_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
