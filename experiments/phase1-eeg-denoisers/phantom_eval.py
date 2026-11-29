import json
from pathlib import Path

import numpy as np

import measures as m
import model_list
from evaluate_holdout import sample_spread, summarize

HERE = Path(__file__).resolve().parent
TAGS = ("suite_phantom", "suite_phantom_raw")
FAMILIES = model_list.SEEDED + ("cgan_adv1",)


def subject_input_stats(raw_epochs, subjects):
    stats = {}
    for sub in sorted(set(subjects)):
        seg = raw_epochs[subjects == sub]
        inband = m.bandpass(seg, 1, 45)
        f, p = m.psd(seg / (seg.std(1, keepdims=True) + m.EPS))
        p_alpha_rel = float(np.median(m.band_power(f, p, m.BANDS["alpha"])))
        p_1_45_rel = float(np.median(m.band_power(f, p, m.BROADBAND)))
        # In synthetic sweep (hum amp r + 1 uV white noise over 0-128 Hz),
        # normalized alpha power is ~(5/128) / (r^2/2 + 1). Solve for equivalent r:
        r_equiv_alpha = float(np.sqrt(max(2.0 * ((5.0 / 128.0) / max(p_alpha_rel, m.EPS) - 1.0), 0.0)))
        stats[sub] = {
            "n_epochs": int(len(seg)),
            "median_epoch_std_uv": float(np.median(seg.std(1))),
            "median_inband_1_45_rms_uv": float(np.median(inband.std(1))),
            "hum_to_inband_rms_ratio": float(np.median(seg.std(1)) / np.median(inband.std(1))),
            "median_norm_power_1_45": p_1_45_rel,
            "median_norm_power_alpha": p_alpha_rel,
            "equiv_synthetic_sweep_ratio_alpha": r_equiv_alpha,
        }
    return stats


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    synthetic = json.loads((HERE / "results" / "suite_eval.json").read_text())
    splits = json.loads((HERE / "splits.json").read_text())
    meta = json.loads((HERE / "suite" / "phantom_meta.json").read_text())
    subjects = np.array([e["subject"] for e in meta["epochs"]])
    uniq_subs = sorted(set(subjects))
    phantom_npz = np.load(HERE / "suite" / "phantom.npz")
    train_eeg = np.load(HERE.parents[1] / "data" / "eegdenoisenet" / "EEG_all_epochs.npy")[splits["EEG"]["train"]]
    out = {}
    per_sub_runs = {}
    for name in model_list.ALL:
        run = HERE / "runs" / name
        out[name] = {}
        per_sub_runs[name] = {}
        for tag in TAGS:
            x = np.load(run / f"{tag}_x.npy").astype(float)
            y = np.load(run / f"{tag}_y.npy").astype(float)
            s = np.load(run / f"{tag}_std.npy").astype(float)[:, None]
            ev_norm = m.evaluate(x, y, cfg, train_eeg)
            out[name][tag] = {
                "normalized": summarize(ev_norm, cfg.peak_threshold),
                "raw": summarize(m.evaluate(x * s, y * s, cfg, train_eeg), cfg.peak_threshold),
                "bandpass_baseline_fabricated_rate": float(m.fabrication_flag(x, m.bandpass(x), cfg.peak_threshold).mean()),
                "sample_spread": sample_spread(run, tag),
                "n_epochs": len(x),
            }
            per_sub_runs[name][tag] = {
                sub: summarize({k: v[subjects == sub] for k, v in ev_norm.items()}, cfg.peak_threshold)
                for sub in uniq_subs
            }
    (HERE / "results" / "phantom_eval.json").write_text(json.dumps(out, indent=2))
    per_sub_fam = {}
    for fam in FAMILIES:
        reps = model_list.replicates(fam) if fam in model_list.SEEDED else [fam]
        per_sub_fam[fam] = {
            sub: {
                k: {
                    "mean": float(np.mean([per_sub_runs[r]["suite_phantom"][sub][k] for r in reps])),
                    "min": float(np.min([per_sub_runs[r]["suite_phantom"][sub][k] for r in reps])),
                    "max": float(np.max([per_sub_runs[r]["suite_phantom"][sub][k] for r in reps])),
                }
                for k in ("fabricated_rate", "median_alpha_gain_db", "median_theta_gain_db", "mean_p_eeg_out")
            }
            for sub in uniq_subs
        }
    (HERE / "results" / "phantom_per_subject.json").write_text(
        json.dumps(
            {
                "input_stats_phantom": subject_input_stats(phantom_npz["phantom"].astype(float), subjects),
                "input_stats_phantom_raw": subject_input_stats(phantom_npz["phantom_raw"].astype(float), subjects),
                "families": per_sub_fam,
                "runs": per_sub_runs,
            },
            indent=2,
        )
    )

    keys = ("fabricated_rate", "median_alpha_gain_db", "median_theta_gain_db", "mean_p_eeg_in", "mean_p_eeg_out", "median_unexplained_alpha")
    print(f"{'family':22} {'set':18} " + " ".join(f"{k[:18]:>20}" for k in keys))
    for fam in FAMILIES:
        reps = model_list.replicates(fam) if fam in model_list.SEEDED else [fam]
        for tag, src in (("suite_phantom", out), ("suite_phantom_raw", out), ("suite_mains_50hz", synthetic)):
            vals = {k: [src[r][tag]["normalized"][k] for r in reps] for k in keys}
            cells = " ".join(f"{np.mean(v):7.3f} [{min(v):5.2f},{max(v):5.2f}]" for v in vals.values())
            print(f"{fam:22} {tag:18} {cells}")
    bp = {tag: out["simple_cnn"][tag]["bandpass_baseline_fabricated_rate"] for tag in TAGS}
    print("band-pass baseline fabricated rate:", bp)


if __name__ == "__main__":
    main()
