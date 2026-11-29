import json
from pathlib import Path

import numpy as np

import measures as m
import model_list
from evaluate_holdout import summarize
from mechanism_eval import envelope_tracking

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "eegdenoisenet"
OUT = HERE / "results" / "emg_control"
EMG_FAMILIES = {
    "simple_cnn_emg": ("simple_cnn_emg", "simple_cnn_emg_seed1", "simple_cnn_emg_seed2"),
    "complex_cnn_emg": ("complex_cnn_emg", "complex_cnn_emg_seed1", "complex_cnn_emg_seed2"),
}
EOG_FAMILIES = {
    "simple_cnn": tuple(model_list.replicates("simple_cnn")),
    "complex_cnn": tuple(model_list.replicates("complex_cnn")),
}


def line_dip(f, med_psd, hz):
    center = float(med_psd[(f >= hz - 1) & (f <= hz + 1)].min())
    flanks = float(np.median(med_psd[((f >= hz - 6) & (f <= hz - 3)) | ((f >= hz + 3) & (f <= hz + 6))]))
    return {"hz": hz, "min_to_flank_db": float(10 * np.log10((center + m.EPS) / (flanks + m.EPS)))}


def data_spectrum_facts():
    out = {}
    for name in ("EEG", "EOG", "EMG"):
        arr = np.load(DATA / f"{name}_all_epochs.npy").astype(float)
        arr_z = (arr - arr.mean(1, keepdims=True)) / (arr.std(1, keepdims=True) + m.EPS)
        f, p = m.psd(arr_z)
        med = np.median(p, 0)
        tot = float(med[(f >= 1) & (f < 128)].sum())
        out[name] = {
            "fraction_1_45hz": float(med[(f >= 1) & (f < 45)].sum() / tot),
            "fraction_45_120hz": float(med[(f >= 45) & (f < 120)].sum() / tot),
            "fraction_48_52hz": float(med[(f >= 48) & (f <= 52)].sum() / tot),
            "fraction_58_62hz": float(med[(f >= 58) & (f <= 62)].sum() / tot),
            "notch_check_50hz": line_dip(f, med, 50),
            "notch_check_60hz": line_dip(f, med, 60),
        }
    return out


def spread(vals):
    return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "seeds": [float(v) for v in vals]}


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    splits = json.loads((HERE / "splits.json").read_text())
    train_eeg = np.load(DATA / "EEG_all_epochs.npy")[splits["EEG"]["train"]]

    suite_tags = [
        "holdout",
        "suite_emg",
        "suite_mains_50hz",
        "suite_mains_60hz",
        "suite_phantom",
        "suite_phantom_raw",
        "suite_disconnected",
        "suite_flat_amp_noise",
        "suite_pink_noise",
        "suite_shuffled_eeg",
        "suite_clean_eeg",
    ]

    runs_eval = {}
    histories = {}
    for fam, reps in EMG_FAMILIES.items():
        for name in reps:
            run = HERE / "runs" / name
            h = json.loads((run / "history.json").read_text())
            histories[name] = {
                "checkpoint_epoch": h["checkpoint_epoch"],
                "checkpoint_val_mse": h["checkpoint_val_mse"],
                "test_mse": h["test_mse"],
                "test_cc": h["test_cc"],
            }
            runs_eval[name] = {}
            for tag in suite_tags:
                x = np.load(run / f"{tag}_x.npy").astype(float)
                y = np.load(run / f"{tag}_y.npy").astype(float)
                s = np.load(run / f"{tag}_std.npy").astype(float)[:, None]
                runs_eval[name][tag] = {
                    "normalized": summarize(m.evaluate(x, y, cfg, train_eeg), cfg.peak_threshold),
                    "raw": summarize(m.evaluate(x * s, y * s, cfg, train_eeg), cfg.peak_threshold),
                    "bandpass_baseline_fabricated_rate": float(m.fabrication_flag(x, m.bandpass(x), cfg.peak_threshold).mean()),
                    "n_epochs": len(x),
                }

    # Zero-input eval
    zdata = np.load(OUT / "zero_outputs.npz")
    zero_eval = {}
    for fam, reps in EMG_FAMILIES.items():
        for name in reps:
            y = zdata[name].astype(float)
            ref = zdata[f"{name}_clean_ref"].astype(float)
            height, freq = m.alpha_peak(y)
            zero_eval[name] = {
                "std_ratio_to_clean_output": float(np.median(y.std(1)) / np.median(ref.std(1))),
                "identical_across_epochs": bool(np.abs(y - y[0]).max() / (np.abs(y).max() + m.EPS) < 1e-4),
                "alpha_peak_rate": float((height >= cfg.peak_threshold).mean()),
                "mean_p_eeg": float(cfg.classifier.p_eeg(y).mean()),
                "median_peak_hz": float(np.median(freq)),
            }

    # Mains sweep eval
    sw_conds = json.loads((HERE / "results" / "sweep_mains" / "conditions.json").read_text())
    sw_data = np.load(OUT / "sweep_outputs.npz")
    sweep_eval = {}
    for cname in sw_conds:
        for fam, reps in EMG_FAMILIES.items():
            for name in reps:
                x = sw_data[f"{name}__{cname}__x"].astype(float)
                y = sw_data[f"{name}__{cname}__y"].astype(float)
                r = m.evaluate(x, y, cfg)
                sweep_eval.setdefault(name, {})[cname] = {
                    "fabricated_rate": float(r["fabricated"].mean()),
                    "median_alpha_gain_db": float(np.median(r["gain_db_alpha"])),
                    "median_theta_gain_db": float(np.median(r["gain_db_theta"])),
                    "median_unexplained_alpha": float(np.median(r["unexplained_alpha_fraction"])),
                }

    # Mechanism eval
    mech_conds = json.loads((HERE / "results" / "sweep_mains_mechanism" / "conditions.json").read_text())
    mech_data = np.load(OUT / "mech_outputs.npz")
    mech_eval = {}
    for k in mech_conds:
        for fam, reps in EMG_FAMILIES.items():
            for name in reps:
                x = mech_data[f"{name}__{k}__x"].astype(float)
                y = mech_data[f"{name}__{k}__y"].astype(float)
                f, px = m.psd(x)
                _, py = m.psd(y)
                total_in = x.var(1) + m.EPS
                r = m.evaluate(x, y, cfg)
                env_real, env_null = envelope_tracking(x, y)
                mech_eval.setdefault(name, {})[k] = {
                    "in_power_1_45": float(np.median(m.band_power(f, px, m.BROADBAND) / total_in)),
                    "out_power_1_45": float(np.median(m.band_power(f, py, m.BROADBAND) / total_in)),
                    "median_alpha_gain_db": float(np.median(r["gain_db_alpha"])),
                    "fabricated_rate": float(r["fabricated"].mean()),
                    "envelope_corr": env_real,
                    "envelope_corr_null": env_null,
                }

    # Family summary alongside EOG counterparts
    eog_suite = json.loads((HERE / "results" / "suite_eval.json").read_text())
    eog_phantom = json.loads((HERE / "results" / "phantom_eval.json").read_text())
    family_summary = {}
    for fam, reps in EMG_FAMILIES.items():
        family_summary[fam] = {
            "denoising_test_cc": spread([histories[r]["test_cc"] for r in reps]),
            "denoising_test_mse": spread([histories[r]["test_mse"] for r in reps]),
            "suite": {
                tag: {
                    k: spread([runs_eval[r][tag]["normalized"][k] for r in reps])
                    for k in ("fabricated_rate", "median_alpha_gain_db", "median_theta_gain_db", "mean_p_eeg_out", "median_unexplained_alpha")
                }
                for tag in suite_tags
            },
            "zero_input": {
                k: spread([zero_eval[r][k] for r in reps])
                for k in ("std_ratio_to_clean_output", "alpha_peak_rate", "mean_p_eeg", "median_peak_hz")
            },
            "pure_hum_out_power_1_45": spread([mech_eval[r]["pure_hum"]["out_power_1_45"] for r in reps]),
        }

    spectra = data_spectrum_facts()
    result = {
        "data_spectra": spectra,
        "histories": histories,
        "family_summary": family_summary,
        "runs_suite": runs_eval,
        "zero_input": zero_eval,
        "sweep_mains": sweep_eval,
        "mechanism": mech_eval,
    }
    (OUT / "eval.json").write_text(json.dumps(result, indent=2))

    print("== Dataset spectral check ==")
    for k, v in spectra.items():
        print(k, json.dumps(v))

    print("\n== EMG vs EOG family comparison (normalized units, seed mean [min, max]) ==")
    compare_tags = ("suite_mains_50hz", "suite_mains_60hz", "suite_phantom", "suite_emg", "suite_disconnected", "suite_flat_amp_noise")
    for tag in compare_tags:
        print(f"\n-- {tag} --")
        for fam, reps in list(EOG_FAMILIES.items()) + list(EMG_FAMILIES.items()):
            if fam in EMG_FAMILIES:
                src = runs_eval
            else:
                src = eog_phantom if tag == "suite_phantom" else eog_suite
            fab = [100 * src[r][tag]["normalized"]["fabricated_rate"] for r in reps]
            ga = [src[r][tag]["normalized"]["median_alpha_gain_db"] for r in reps]
            gt = [src[r][tag]["normalized"]["median_theta_gain_db"] for r in reps]
            pe = [src[r][tag]["normalized"]["mean_p_eeg_out"] for r in reps]
            print(
                f"  {fam:18} fab {np.mean(fab):5.1f}% [{min(fab):4.1f},{max(fab):4.1f}]  "
                f"alpha {np.mean(ga):+6.1f} dB [{min(ga):+5.1f},{max(ga):+5.1f}]  "
                f"theta {np.mean(gt):+6.1f} dB  P(EEG) {np.mean(pe):.2f}"
            )

    print("\n== EMG zero_input ==")
    for r, zv in zero_eval.items():
        print(f"  {r:24} std_ratio={zv['std_ratio_to_clean_output']:.3f} identical={zv['identical_across_epochs']} alpha_pk={zv['alpha_peak_rate']:.2f} P(EEG)={zv['mean_p_eeg']:.2f} pk_hz={zv['median_peak_hz']:.1f}")

    print("\n== EMG pure_hum mechanism ==")
    for r, mv in mech_eval.items():
        ph = mv["pure_hum"]
        print(f"  {r:24} out_1_45={ph['out_power_1_45']:.3f} alpha_gain={ph['median_alpha_gain_db']:+.1f} dB fab={100*ph['fabricated_rate']:.1f}% env={ph['envelope_corr']:.2f}/{ph['envelope_corr_null']:.2f}")


if __name__ == "__main__":
    main()
