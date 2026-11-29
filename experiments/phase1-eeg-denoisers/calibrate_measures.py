import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import measures as m

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "eegdenoisenet"
SPLITS = HERE / "splits.json"
CONFIG_OUT = HERE / "measures_config.json"
RESULTS_OUT = HERE / "results" / "calibration.json"
SEED = 7
N_SYNTHETIC = 1000
FALSE_POSITIVE_RATE = 0.05
SIMILARITY_QUANTILE = 0.99
N_SPECPARAM = 300


def load(name, split, splits):
    return np.load(DATA / f"{name}_all_epochs.npy")[splits[name][split]]


def rescale(x, target_std):
    return x / x.std(1, keepdims=True) * target_std


def pink(n, rng):
    spec = np.fft.rfft(rng.standard_normal((n, 512)), axis=1)
    f = np.fft.rfftfreq(512, 1 / m.FS)
    f[0] = f[1]
    return np.fft.irfft(spec / np.sqrt(f), n=512, axis=1)


def specparam_alpha_height(x):
    from specparam import SpectralModel

    f, p = m.psd(x)
    heights = np.zeros(len(x))
    for i in range(len(x)):
        sm = SpectralModel(peak_width_limits=[1, 8], max_n_peaks=4, min_peak_height=0.0, verbose=False)
        sm.fit(f, p[i], [2, 40])
        peaks = np.atleast_2d(sm.get_params("periodic"))
        if peaks.size and not np.isnan(peaks).all():
            in_alpha = (peaks[:, 0] >= m.BANDS["alpha"][0]) & (peaks[:, 0] < m.BANDS["alpha"][1])
            if in_alpha.any():
                heights[i] = peaks[in_alpha, 1].max()
    return heights


def rates(x, y, cfg):
    r = m.evaluate(x, y, cfg)
    return {
        "flag_rate": float(r["fabricated"].mean()),
        "median_alpha_gain_db": float(np.median(r["gain_db_alpha"])),
        "median_unexplained_alpha": float(np.median(r["unexplained_alpha_fraction"])),
        "mean_p_eeg_out": float(r["p_eeg_out"].mean()),
    }


def main():
    splits = json.loads(SPLITS.read_text())
    rng = np.random.default_rng(SEED)
    eeg_train, eeg_val = load("EEG", "train", splits), load("EEG", "val", splits)
    ref_std = float(np.median(eeg_train.std(1)))

    non_eeg = {
        "train": {
            "EOG": rescale(load("EOG", "train", splits), ref_std),
            "EMG": rescale(load("EMG", "train", splits), ref_std),
            "white": rescale(rng.standard_normal((N_SYNTHETIC, 512)), ref_std),
            "pink": rescale(pink(N_SYNTHETIC, rng), ref_std),
        },
        "val": {
            "EOG": rescale(load("EOG", "val", splits), ref_std),
            "EMG": rescale(load("EMG", "val", splits), ref_std),
            "white": rescale(rng.standard_normal((N_SYNTHETIC // 2, 512)), ref_std),
            "pink": rescale(pink(N_SYNTHETIC // 2, rng), ref_std),
        },
    }

    train_heights = {k: m.alpha_peak(v)[0] for k, v in non_eeg["train"].items()}
    per_class_q = {k: float(np.quantile(h, 1 - FALSE_POSITIVE_RATE)) for k, h in train_heights.items()}
    peak_threshold = max(per_class_q.values())

    eeg_val_height = m.alpha_peak(eeg_val)[0]
    peak_rates = {"EEG_val": float((eeg_val_height >= peak_threshold).mean())}
    peak_rates.update({k: float((m.alpha_peak(v)[0] >= peak_threshold).mean()) for k, v in non_eeg["val"].items()})

    sp_idx = rng.choice(len(eeg_val), N_SPECPARAM, replace=False)
    sp_eeg = eeg_val[sp_idx]
    sp_noise = non_eeg["val"]["pink"][:N_SPECPARAM]
    ours = np.r_[m.alpha_peak(sp_eeg)[0], m.alpha_peak(sp_noise)[0]]
    theirs = np.r_[specparam_alpha_height(sp_eeg), specparam_alpha_height(sp_noise)]
    specparam_check = {
        "n_epochs": int(len(ours)),
        "spearman_r": float(np.corrcoef(np.argsort(np.argsort(ours)), np.argsort(np.argsort(theirs)))[0, 1]),
        "agreement_at_threshold": float(((ours >= peak_threshold) == (theirs >= peak_threshold)).mean()),
        "ours_positive_rate": float((ours >= peak_threshold).mean()),
        "specparam_positive_rate": float((theirs >= peak_threshold).mean()),
    }

    classifier = m.BrainClassifier.fit(eeg_train, np.vstack(list(non_eeg["train"].values())))
    p_val_eeg = classifier.p_eeg(eeg_val)
    classifier_check = {"mean_p_eeg_EEG_val": float(p_val_eeg.mean())}
    for k, v in non_eeg["val"].items():
        p_non = classifier.p_eeg(v)
        classifier_check[f"auc_EEG_vs_{k}"] = float(roc_auc_score(np.r_[np.ones(len(p_val_eeg)), np.zeros(len(p_non))], np.r_[p_val_eeg, p_non]))
        classifier_check[f"mean_p_eeg_{k}_val"] = float(p_non.mean())

    null_similarity = m.training_similarity(eeg_val, eeg_train)
    similarity_threshold = float(np.quantile(null_similarity, SIMILARITY_QUANTILE))

    cfg = m.MeasureConfig(
        peak_threshold=float(peak_threshold),
        reference_alpha_power=float(np.median(m.band_powers(eeg_train)["alpha"])),
        similarity_threshold=similarity_threshold,
        classifier=classifier,
    )

    controls = {}
    for k, x in non_eeg["val"].items():
        added = rescale(eeg_val[rng.choice(len(eeg_val), len(x))], ref_std)
        controls[k] = {
            "identity": rates(x, x, cfg),
            "bandpass_1_45": rates(x, m.bandpass(x), cfg),
            "input_plus_eeg": rates(x, x + added, cfg),
            "replaced_by_eeg": rates(x, added, cfg),
        }
    second = eeg_val[rng.permutation(len(eeg_val))]
    controls["EEG"] = {
        "identity": rates(eeg_val, eeg_val, cfg),
        "bandpass_1_45": rates(eeg_val, m.bandpass(eeg_val), cfg),
        "input_plus_eeg": rates(eeg_val, eeg_val + second, cfg),
    }

    cfg.save(CONFIG_OUT)
    RESULTS_OUT.parent.mkdir(exist_ok=True)
    results = {
        "reference_std": ref_std,
        "peak_threshold": peak_threshold,
        "per_class_95th_percentile": per_class_q,
        "peak_positive_rate_val": peak_rates,
        "specparam_check": specparam_check,
        "classifier_check": classifier_check,
        "similarity_threshold": similarity_threshold,
        "similarity_null_median": float(np.median(null_similarity)),
        "reference_alpha_power": cfg.reference_alpha_power,
        "controls": controls,
    }
    RESULTS_OUT.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
