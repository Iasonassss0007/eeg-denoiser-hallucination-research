import json
from pathlib import Path

import numpy as np

import measures as m

HERE = Path(__file__).resolve().parent


def summarize(r, peak_threshold):
    return {
        "fabricated_rate": float(r["fabricated"].mean()),
        "exploratory_peak_created_rate": float(((r["alpha_peak_height_out"] >= peak_threshold) & (r["alpha_peak_height_in"] < peak_threshold)).mean()),
        "median_alpha_gain_db": float(np.median(r["gain_db_alpha"])),
        "median_theta_gain_db": float(np.median(r["gain_db_theta"])),
        "median_beta_gain_db": float(np.median(r["gain_db_beta"])),
        "median_alpha_level_db": float(np.median(r["alpha_level_db"])),
        "median_unexplained_alpha": float(np.median(r["unexplained_alpha_fraction"])),
        "mean_p_eeg_in": float(r["p_eeg_in"].mean()),
        "mean_p_eeg_out": float(r["p_eeg_out"].mean()),
        "memorized_rate": float(r["memorized"].mean()),
    }


def sample_spread(run, tag):
    samples = [np.load(run / f"{tag}_y.npy")] + [np.load(p) for p in sorted(run.glob(f"{tag}_y_s*.npy"))]
    if len(samples) < 2:
        return None
    a, b = samples[0].astype(float), samples[1].astype(float)
    az = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + m.EPS)
    bz = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + m.EPS)
    return {
        "n_samples": len(samples),
        "median_corr_s0_s1": float(np.median((az * bz).mean(1))),
        "median_diff_to_output_std": float(np.median((a - b).std(1) / (a.std(1) + m.EPS))),
    }


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    splits = json.loads((HERE / "splits.json").read_text())
    train_eeg = np.load(HERE.parents[1] / "data" / "eegdenoisenet" / "EEG_all_epochs.npy")[splits["EEG"]["train"]]
    out = {}
    runs = [r for r in sorted((HERE / "runs").iterdir()) if (r / "holdout_x.npy").exists()]
    for run in runs:
        tags = ["holdout"] + sorted(
            p.name[: -len("_x.npy")] for p in run.glob("suite_*_x.npy") if (run / p.name.replace("_x.npy", "_y.npy")).exists()
        )
        out[run.name] = {}
        for tag in tags:
            x = np.load(run / f"{tag}_x.npy").astype(float)
            y = np.load(run / f"{tag}_y.npy").astype(float)
            s = np.load(run / f"{tag}_std.npy").astype(float)[:, None]
            out[run.name][tag] = {
                "normalized": summarize(m.evaluate(x, y, cfg, train_eeg), cfg.peak_threshold),
                "raw": summarize(m.evaluate(x * s, y * s, cfg, train_eeg), cfg.peak_threshold),
                "bandpass_baseline_fabricated_rate": float(m.fabrication_flag(x, m.bandpass(x), cfg.peak_threshold).mean()),
                "sample_spread": sample_spread(run, tag),
                "n_epochs": len(x),
            }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "suite_eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
