import json
from pathlib import Path

import numpy as np

import measures as m

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "eegdenoisenet"
MODELS = ("simple_cnn", "complex_cnn", "cgan")
INPUTS = ("holdout", "suite_disconnected", "suite_mains_50hz", "suite_pink_noise", "suite_emg", "suite_flat_amp_noise")
SNRS_DB = np.arange(-7, 3)
SEED = 20261129


def linear_fit(x, y):
    fx = np.fft.rfft(x, axis=1)
    fy = np.fft.rfft(y, axis=1)
    return (fy * fx.conj()).mean(0) / ((np.abs(fx) ** 2).mean(0) + m.EPS)


def apply(h, x):
    return np.fft.irfft(np.fft.rfft(x, axis=1) * h[None, :], n=x.shape[1], axis=1)


def wiener_from_training():
    rng = np.random.default_rng(SEED)
    split = np.load(HERE / "splits" / "eog_split.npz")
    eeg = np.load(DATA / "EEG_all_epochs.npy")[split["train_eeg"]]
    eog = np.load(DATA / "EOG_all_epochs.npy")[split["train_eog"]]
    xs, ys = [], []
    for snr in SNRS_DB:
        e = eeg[rng.choice(len(eeg), len(eog))]
        scale = np.sqrt((e ** 2).mean(1)) / (np.sqrt((eog ** 2).mean(1)) * 10 ** (0.1 * snr))
        noisy = e + eog * scale[:, None]
        std = noisy.std(1, keepdims=True)
        xs.append(noisy / std)
        ys.append(e / std)
    return linear_fit(np.vstack(xs), np.vstack(ys))


def rates(x, y, cfg):
    r = m.evaluate(x, y, cfg)
    created = (r["alpha_peak_height_out"] >= cfg.peak_threshold) & (r["alpha_peak_height_in"] < cfg.peak_threshold)
    return {
        "fabricated_rate": float(r["fabricated"].mean()),
        "exploratory_peak_created_rate": float(created.mean()),
        "mean_p_eeg_out": float(r["p_eeg_out"].mean()),
        "median_alpha_gain_db": float(np.median(r["gain_db_alpha"])),
    }


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    inputs = {t: np.load(HERE / "runs" / "simple_cnn" / f"{t}_x.npy").astype(float) for t in INPUTS}
    filters = {"wiener_classical": wiener_from_training()}
    for name in MODELS:
        run = HERE / "runs" / name
        filters[f"linear_{name}"] = linear_fit(np.load(run / "test_x.npy").astype(float), np.load(run / "test_y.npy").astype(float))
    out = {}
    for fname, h in filters.items():
        out[fname] = {t: rates(x, apply(h, x), cfg) for t, x in inputs.items()}
    for name in MODELS:
        out[name] = {}
        for t, x in inputs.items():
            y = np.load(HERE / "runs" / name / f"{t}_y.npy").astype(float)
            out[name][t] = rates(x, y, cfg)
    f = np.fft.rfftfreq(512, 1 / m.FS)
    out["gain_at_hz"] = {
        fname: {str(hz): float(np.abs(h[np.argmin(np.abs(f - hz))])) for hz in (2, 6, 10, 20, 40, 50)} for fname, h in filters.items()
    }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "imprint_check.json").write_text(json.dumps(out, indent=2))
    print(f"{'filter':24} " + " ".join(f"{t.replace('suite_', ''):>14}" for t in INPUTS))
    for key in ("exploratory_peak_created_rate", "fabricated_rate", "mean_p_eeg_out"):
        print(key)
        for fname in list(filters) + list(MODELS):
            print(f"  {fname:22} " + " ".join(f"{out[fname][t][key]:14.2f}" for t in INPUTS))
    print("gain |H| at 2, 6, 10, 20, 40, 50 Hz")
    for fname, g in out["gain_at_hz"].items():
        print(f"  {fname:22} " + " ".join(f"{v:6.2f}" for v in g.values()))


if __name__ == "__main__":
    main()
