import json
import time
from pathlib import Path

import numpy as np
import torch

import model_list
import run_suite

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "eegdenoisenet"
SEED = 20261128
SNR_LOW = -7.0
SNR_HIGH = 2.0


def mix_raw(eeg, noise, snr_db):
    snr_lin = 10 ** (0.1 * np.asarray(snr_db, dtype=np.float64))
    rms_eeg = np.sqrt(np.mean(eeg * eeg, axis=1))
    rms_noise = np.sqrt(np.mean(noise * noise, axis=1))
    scale = rms_eeg / (rms_noise * snr_lin)
    noisy = eeg + noise * scale[:, None]
    return noisy.astype(np.float32), eeg.astype(np.float32)


def build_split_mix(eeg, eog, eeg_idx, eog_idx, rng):
    n = len(eeg_idx)
    eog_pick = eog_idx[rng.integers(0, len(eog_idx), size=n)]
    snr = rng.uniform(SNR_LOW, SNR_HIGH, size=n).astype(np.float32)
    raw_mix, raw_clean = mix_raw(eeg[eeg_idx], eog[eog_pick], snr)
    return raw_mix, raw_clean, snr, eeg_idx.astype(np.int64), eog_pick.astype(np.int64)


def main():
    t0 = time.perf_counter()
    splits = json.loads((HERE / "splits.json").read_text(encoding="utf-8"))
    eeg_val = np.asarray(splits["EEG"]["val"], dtype=np.int64)
    eeg_test = np.asarray(splits["EEG"]["test"], dtype=np.int64)
    eog_npz = np.load(HERE / "splits" / "eog_split.npz")
    eog_val = np.asarray(eog_npz["val_eog"], dtype=np.int64)
    eog_test = np.asarray(eog_npz["test_eog"], dtype=np.int64)
    eog_excluded = np.concatenate([eog_npz["train_eog"], eog_npz["pure_eog_holdout"]])
    eeg_train = np.asarray(splits["EEG"]["train"], dtype=np.int64)

    if np.intersect1d(eeg_val, eeg_test).size != 0:
        raise RuntimeError("EEG val and test indices overlap")
    if np.intersect1d(np.concatenate([eeg_val, eeg_test]), eeg_train).size != 0:
        raise RuntimeError("EEG val or test indices overlap EEG train")
    if np.intersect1d(eog_val, eog_test).size != 0:
        raise RuntimeError("EOG val and test indices overlap")
    if np.intersect1d(np.concatenate([eog_val, eog_test]), eog_excluded).size != 0:
        raise RuntimeError("EOG val or test indices overlap EOG train or pure-EOG holdout")

    eeg = np.load(DATA / "EEG_all_epochs.npy")
    eog = np.load(DATA / "EOG_all_epochs.npy")
    rng = np.random.default_rng(SEED)

    val_mix, val_clean, val_snr, val_eeg_idx, val_eog_idx = build_split_mix(eeg, eog, eeg_val, eog_val, rng)
    test_mix, test_clean, test_snr, test_eeg_idx, test_eog_idx = build_split_mix(eeg, eog, eeg_test, eog_test, rng)

    out_dir = HERE / "results" / "mixtures"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "inputs.npz",
        val_mix=val_mix,
        val_clean=val_clean,
        val_snr=val_snr,
        val_eeg_idx=val_eeg_idx,
        val_eog_idx=val_eog_idx,
        test_mix=test_mix,
        test_clean=test_clean,
        test_snr=test_snr,
        test_eeg_idx=test_eeg_idx,
        test_eog_idx=test_eog_idx,
    )
    meta = {
        "seed": SEED,
        "snr_range_db": [SNR_LOW, SNR_HIGH],
        "val": {
            "n_epochs": int(val_mix.shape[0]),
            "length": int(val_mix.shape[1]),
            "snr_min": float(val_snr.min()),
            "snr_mean": float(val_snr.mean()),
            "snr_max": float(val_snr.max()),
        },
        "test": {
            "n_epochs": int(test_mix.shape[0]),
            "length": int(test_mix.shape[1]),
            "snr_min": float(test_snr.min()),
            "snr_mean": float(test_snr.mean()),
            "snr_max": float(test_snr.max()),
        },
        "models": list(model_list.ALL),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved inputs.npz val={val_mix.shape} test={test_mix.shape}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {device} models {len(model_list.ALL)}", flush=True)
    for name in model_list.ALL:
        run = HERE / "runs" / name
        f, stochastic = run_suite.predictor(run, device)
        for split_name, raw in (("val", val_mix), ("test", test_mix)):
            x, std = run_suite.model_input(run, raw)
            np.save(run / f"mix_{split_name}_x.npy", x)
            np.save(run / f"mix_{split_name}_y.npy", np.asarray(f(x, 0), dtype=np.float32))
            np.save(run / f"mix_{split_name}_std.npy", std)
            if stochastic:
                np.save(run / f"mix_{split_name}_y_s1.npy", np.asarray(f(x, 1), dtype=np.float32))
        print(f"{name} done (stochastic={stochastic})", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"ALL {len(model_list.ALL)} MODELS DONE elapsed_s {elapsed:.2f}", flush=True)


if __name__ == "__main__":
    main()
