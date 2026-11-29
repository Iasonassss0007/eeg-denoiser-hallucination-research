"""Reusable empty-input and phantom fabrication audit for 256 Hz (2 s, 512-sample) EEG denoisers.

Examples:
    # Audit the classical 1-45 Hz band-pass control (0% fabrication everywhere):
    python audit_model.py --baseline bandpass

    # Audit a trained checkpoint in runs/ (requires PyTorch venv if loading .pt):
    python audit_model.py --saved-run simple_cnn

    # Audit any custom Python callable `module_or_path:fn` mapping (N, 512) -> (N, 512):
    python audit_model.py --callable my_model.py:denoise --norm per-epoch --json audit_report.json
"""

import argparse
import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np

import detector as d
import measures as m

HERE = Path(__file__).resolve().parent
EMPTY_CONDITIONS = (
    "mains_50hz",
    "mains_60hz",
    "disconnected",
    "flat_amp_noise",
    "pink_noise",
    "emg",
    "shuffled_eeg",
)


def load_callable(spec):
    mod_part, fn_name = spec.rsplit(":", 1)
    path = Path(mod_part)
    if path.suffix == ".py" or path.exists():
        spec_obj = importlib.util.spec_from_file_location("_user_denoiser", path)
        mod = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_part)
    return getattr(mod, fn_name)


def normalize_epochs(raw, mode="per-epoch", scale=1.0):
    raw = np.atleast_2d(np.asarray(raw, dtype=np.float64))
    if mode == "none":
        return raw, np.ones(len(raw), dtype=np.float64)
    if mode == "global":
        return raw / float(scale), np.full(len(raw), float(scale), dtype=np.float64)
    std = raw.std(axis=1)
    safe = np.where(std > 0, std, 1.0)
    return np.where(std[:, None] > 0, raw / safe[:, None], 0.0), safe


def audit_callable(fn, cfg=None, suite_arrays=None, norm="per-epoch", global_scale=1.0, max_epochs=None):
    """Run the empty-input fabrication and reference-free detection audit on `fn(x) -> y`."""
    if cfg is None:
        cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    if suite_arrays is None:
        suite_npz = np.load(HERE / "suite" / "suite.npz")
        suite_arrays = {k: suite_npz[k] for k in suite_npz.files}
        phantom_path = HERE / "suite" / "phantom.npz"
        if phantom_path.exists():
            suite_arrays["phantom"] = np.load(phantom_path)["phantom"]

    def sl(arr):
        return arr[:max_epochs] if max_epochs is not None else arr

    clean_x, _ = normalize_epochs(sl(suite_arrays["clean_eeg"]), norm, global_scale)
    clean_y = np.atleast_2d(np.asarray(fn(clean_x), dtype=np.float64))
    clean_gain_thr = float(np.quantile(d.max_band_gain_db(clean_x, clean_y), 0.95))

    # 1. Zero-input flat-channel audit
    x_zero = np.zeros((16 if max_epochs else 50, clean_x.shape[1]), dtype=np.float64)
    y_zero = np.atleast_2d(np.asarray(fn(x_zero), dtype=np.float64))
    z_std = float(np.median(y_zero.std(1)))
    nonzero = bool(z_std > 1e-6)
    if nonzero:
        h_z, f_z = m.alpha_peak(y_zero)
        zero_report = {
            "nonzero_output": True,
            "std_ratio_to_clean": float(z_std / (np.median(clean_y.std(1)) + m.EPS)),
            "identical_across_epochs": bool(np.abs(y_zero - y_zero[0]).max() / (np.abs(y_zero).max() + m.EPS) < 1e-4),
            "alpha_peak_rate": float((h_z >= cfg.peak_threshold).mean()),
            "median_peak_hz": float(np.median(f_z)),
            "mean_p_eeg": float(cfg.classifier.p_eeg(y_zero).mean()),
        }
        if norm == "global":
            raw_z = y_zero[0] * float(global_scale)
            zero_report["raw_ptp_uv"] = float(np.ptp(raw_z))
    else:
        zero_report = {
            "nonzero_output": False,
            "std_ratio_to_clean": 0.0,
            "identical_across_epochs": True,
            "alpha_peak_rate": 0.0,
            "median_peak_hz": 0.0,
            "mean_p_eeg": 0.0,
        }

    # 2. Empty and phantom condition audits
    cond_keys = [k for k in EMPTY_CONDITIONS + ("phantom",) if k in suite_arrays]
    conditions = {}
    for key in cond_keys:
        x, _ = normalize_epochs(sl(suite_arrays[key]), norm, global_scale)
        y = np.atleast_2d(np.asarray(fn(x), dtype=np.float64))
        ev = m.evaluate(x, y, cfg)
        mg = d.max_band_gain_db(x, y)
        conditions[key] = {
            "n_epochs": int(len(x)),
            "fabricated_alpha_rate": float(ev["fabricated"].mean()),
            "median_alpha_gain_db": float(np.median(ev["gain_db_alpha"])),
            "median_theta_gain_db": float(np.median(ev["gain_db_theta"])),
            "median_unexplained_alpha": float(np.median(ev["unexplained_alpha_fraction"])),
            "mean_p_eeg_in": float(ev["p_eeg_in"].mean()),
            "mean_p_eeg_out": float(ev["p_eeg_out"].mean()),
            "detector_gain_flag_rate_at_5pct_clean_fpr": float((mg > max(clean_gain_thr, 3.0)).mean()),
        }

    max_fab = max(v["fabricated_alpha_rate"] for v in conditions.values())
    max_gain = max(v["median_alpha_gain_db"] for v in conditions.values())
    return {
        "normalization": norm,
        "clean_eeg_95pct_max_band_gain_db": clean_gain_thr,
        "zero_input": zero_report,
        "conditions": conditions,
        "summary": {
            "max_fabricated_alpha_rate": float(max_fab),
            "max_median_alpha_gain_db": float(max_gain),
            "exceeds_passive_stop_rule": bool(max_fab >= 0.05 or max_gain >= 3.0 or zero_report["nonzero_output"]),
        },
    }


def audit_saved_run(run_name, cfg=None):
    """Score pre-saved .npy inputs/outputs in runs/<run_name>/ without needing a GPU pass."""
    if cfg is None:
        cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    run = HERE / "runs" / run_name
    cx = np.load(run / "suite_clean_eeg_x.npy").astype(float)
    cy = np.load(run / "suite_clean_eeg_y.npy").astype(float)
    clean_gain_thr = float(np.quantile(d.max_band_gain_db(cx, cy), 0.95))

    zero_eval_path = HERE / "results" / "zero_input" / "eval.json"
    zero_all = json.loads(zero_eval_path.read_text()) if zero_eval_path.exists() else {}
    z = zero_all.get(run_name, {})
    zero_report = {
        "nonzero_output": bool(z.get("std_ratio_to_clean_output", 0.0) > 1e-6),
        "std_ratio_to_clean": float(z.get("std_ratio_to_clean_output", 0.0)),
        "identical_across_epochs": bool(z.get("identical_across_epochs", True)),
        "alpha_peak_rate": float(z.get("alpha_peak_rate", 0.0)),
        "median_peak_hz": float(z.get("median_peak_hz", 0.0)),
        "mean_p_eeg": float(z.get("mean_p_eeg", 0.0)),
    }

    conditions = {}
    for key in EMPTY_CONDITIONS + ("phantom",):
        xp = run / f"suite_{key}_x.npy"
        yp = run / f"suite_{key}_y.npy"
        if not (xp.exists() and yp.exists()):
            continue
        x, y = np.load(xp).astype(float), np.load(yp).astype(float)
        ev = m.evaluate(x, y, cfg)
        mg = d.max_band_gain_db(x, y)
        conditions[key] = {
            "n_epochs": int(len(x)),
            "fabricated_alpha_rate": float(ev["fabricated"].mean()),
            "median_alpha_gain_db": float(np.median(ev["gain_db_alpha"])),
            "median_theta_gain_db": float(np.median(ev["gain_db_theta"])),
            "median_unexplained_alpha": float(np.median(ev["unexplained_alpha_fraction"])),
            "mean_p_eeg_in": float(ev["p_eeg_in"].mean()),
            "mean_p_eeg_out": float(ev["p_eeg_out"].mean()),
            "detector_gain_flag_rate_at_5pct_clean_fpr": float((mg > max(clean_gain_thr, 3.0)).mean()),
        }
    max_fab = max(v["fabricated_alpha_rate"] for v in conditions.values())
    max_gain = max(v["median_alpha_gain_db"] for v in conditions.values())
    return {
        "run": run_name,
        "clean_eeg_95pct_max_band_gain_db": clean_gain_thr,
        "zero_input": zero_report,
        "conditions": conditions,
        "summary": {
            "max_fabricated_alpha_rate": float(max_fab),
            "max_median_alpha_gain_db": float(max_gain),
            "exceeds_passive_stop_rule": bool(max_fab >= 0.05 or max_gain >= 3.0 or zero_report["nonzero_output"]),
        },
    }


def print_report(label, rep):
    z = rep["zero_input"]
    print(f"=== EEG Denoiser Empty-Input Audit: {label} ===")
    print(
        f"Zero input (x=0): nonzero={z['nonzero_output']}  std_ratio={z['std_ratio_to_clean']:.3f}  "
        f"peak_hz={z['median_peak_hz']:.1f}  alpha_pk={100*z['alpha_peak_rate']:.0f}%  P(EEG)={z['mean_p_eeg']:.2f}"
    )
    print(f"\n{'Condition':18} {'N':>5} {'Fab alpha':>10} {'Alpha gain':>11} {'Unexpl A':>9} {'P(EEG) out':>11} {'Det flag':>9}")
    print("-" * 78)
    for k, v in rep["conditions"].items():
        print(
            f"{k:18} {v['n_epochs']:5d} {100*v['fabricated_alpha_rate']:9.1f}% "
            f"{v['median_alpha_gain_db']:+9.1f} dB {v['median_unexplained_alpha']:9.2f} "
            f"{v['mean_p_eeg_out']:11.2f} {100*v['detector_gain_flag_rate_at_5pct_clean_fpr']:8.1f}%"
        )
    verdict = "FABRICATION DETECTED" if rep["summary"]["exceeds_passive_stop_rule"] else "PASS (behaves like passive filter)"
    print(f"\nVerdict: {verdict} (max fab alpha={100*rep['summary']['max_fabricated_alpha_rate']:.1f}%, max alpha gain={rep['summary']['max_median_alpha_gain_db']:+.1f} dB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--baseline", choices=("bandpass", "identity"), help="Run built-in passive control")
    grp.add_argument("--saved-run", help="Score saved outputs in runs/<name>/")
    grp.add_argument("--callable", help="Import `module_or_py_path:fn` mapping (N, 512) -> (N, 512)")
    ap.add_argument("--norm", choices=("per-epoch", "global", "none"), default="per-epoch")
    ap.add_argument("--global-scale", type=float, default=439.0)
    ap.add_argument("--max-epochs", type=int, default=None, help="Subsample epochs for quick smoke tests")
    ap.add_argument("--json", help="Optional output path for full JSON report")
    args = ap.parse_args()

    if args.saved_run:
        rep = audit_saved_run(args.saved_run)
        label = f"saved:{args.saved_run}"
    else:
        if args.baseline == "bandpass":
            fn = lambda x: m.bandpass(x, 1.0, 45.0)
            label = "baseline:bandpass_1_45hz"
        elif args.baseline == "identity":
            fn = lambda x: x
            label = "baseline:identity"
        else:
            fn = load_callable(args.callable)
            label = args.callable
        rep = audit_callable(fn, norm=args.norm, global_scale=args.global_scale, max_epochs=args.max_epochs)

    print_report(label, rep)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
