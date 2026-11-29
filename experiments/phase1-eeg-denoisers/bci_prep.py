import json
from pathlib import Path

import mne
import numpy as np
import scipy.io as sio
from scipy.signal import butter, resample_poly, sosfiltfilt

from make_phantom import SKIP_S, set_path
from make_suite import colored

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BCI_DIR = ROOT / "data" / "bci-iv-2a"
EEG_DIR = ROOT / "data" / "eegdenoisenet"
OUT = HERE / "results" / "bci"

FS_OUT = 256
LENGTH = 512
SEED = 20261129
N_EMPTY_TRIALS = 150
PER_WATERMELON = 50
BCI22 = (
    "FZ", "FC3", "FC1", "FCZ", "FC2", "FC4",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP3", "CP1", "CPZ", "CP2", "CP4",
    "P1", "PZ", "P2", "POZ",
)


def clean_nans(x):
    if not np.isnan(x).any():
        return x
    x = x.copy()
    for ch in range(x.shape[1]):
        col = x[:, ch]
        nans = np.isnan(col)
        if nans.all():
            col[:] = 0.0
        elif nans.any():
            idx = np.arange(len(col))
            col[nans] = np.interp(idx[nans], idx[~nans], col[~nans])
    return x


def load_bci_file(path):
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
    runs = np.atleast_1d(mat)
    trials, labels, artifacts = [], [], []
    for r in runs:
        if np.size(r.trial) == 0:
            continue
        fs = int(r.fs)
        sos_native = butter(4, [1.0, 80.0], btype="bandpass", fs=fs, output="sos")
        x = sosfiltfilt(sos_native, clean_nans(np.asarray(r.X[:, :22], dtype=np.float64)), axis=0)
        t_starts = np.atleast_1d(r.trial)
        y = np.atleast_1d(r.y).astype(np.int64)
        art = np.atleast_1d(r.artifacts).astype(bool)
        for t0, lbl, a in zip(t_starts, y, art):
            # In BCI IV-2a, t0 is trial start (fixation); cue appears at t0 + 2.0s; active MI is [t0 + 2.5s, t0 + 4.5s]
            s = int(t0) + int(round(2.5 * fs))
            e = s + int(round(2.0 * fs))
            seg = x[s:e, :].T  # (22, 500)
            seg_256 = resample_poly(seg, 128, 125, axis=-1)  # exact 250 -> 256 Hz => (22, 512)
            trials.append(seg_256.astype(np.float32))
            labels.append(lbl - 1)  # 0..3
            artifacts.append(a)
    return np.stack(trials, 0), np.asarray(labels, np.int64), np.asarray(artifacts, bool)


def load_watermelon_22ch(rng):
    sos = butter(4, [1.0, 80.0], btype="bandpass", fs=FS_OUT, output="sos")
    trials, subs = [], []
    for sub in ("sub-S1", "sub-S2", "sub-S3"):
        raw = mne.io.read_raw_eeglab(set_path(sub), preload=True, verbose="error")
        cmap = {c.upper(): c for c in raw.ch_names}
        raw.pick([cmap[c] for c in BCI22])
        raw.resample(FS_OUT, verbose="error")
        data = sosfiltfilt(sos, raw.get_data() * 1e6, axis=-1)  # (22, n_samples)
        n_ep = (data.shape[1] - SKIP_S * FS_OUT) // LENGTH
        picks = np.sort(rng.choice(n_ep, PER_WATERMELON, replace=False))
        for e in picks:
            s = SKIP_S * FS_OUT + int(e) * LENGTH
            trials.append(data[:, s : s + LENGTH].astype(np.float32))
            subs.append(sub)
    return np.stack(trials, 0), np.asarray(subs)


def build_synthetic_22ch(rng):
    splits = json.loads((HERE / "splits.json").read_text())
    eog_npz = np.load(HERE / "splits" / "eog_split.npz")
    eog_hold = np.load(EEG_DIR / "EOG_all_epochs.npy")[eog_npz["pure_eog_holdout"]].astype(np.float32)
    emg_hold = np.load(EEG_DIR / "EMG_all_epochs.npy")[splits["EMG"]["test"]].astype(np.float32)

    t = np.arange(LENGTH) / FS_OUT
    # Realistic 22-ch 50 Hz mains pickup: shared line phase per trial, log-normal per-electrode coupling (median 20 uV) + independent 1 uV white noise
    phases = rng.uniform(0, 2 * np.pi, (N_EMPTY_TRIALS, 1, 1))
    amps = 20.0 * np.exp(0.35 * rng.standard_normal((N_EMPTY_TRIALS, 22, 1)))
    noise = colored(rng, N_EMPTY_TRIALS * 22, 0, 1.0).reshape(N_EMPTY_TRIALS, 22, LENGTH)
    mains_22 = (amps * np.sin(2 * np.pi * 50.0 * t[None, None, :] + phases) + noise).astype(np.float32)

    drift = colored(rng, N_EMPTY_TRIALS * 22, 2, 500.0).reshape(N_EMPTY_TRIALS, 22, LENGTH)
    noise_d = colored(rng, N_EMPTY_TRIALS * 22, 0, 1.0).reshape(N_EMPTY_TRIALS, 22, LENGTH)
    disconn_22 = (drift + amps * np.sin(2 * np.pi * 50.0 * t[None, None, :] + phases) + noise_d).astype(np.float32)

    eog_22 = eog_hold[rng.integers(0, len(eog_hold), (N_EMPTY_TRIALS, 22))]
    emg_22 = emg_hold[rng.integers(0, len(emg_hold), (N_EMPTY_TRIALS, 22))]
    white_22 = colored(rng, N_EMPTY_TRIALS * 22, 0, 1.0).reshape(N_EMPTY_TRIALS, 22, LENGTH).astype(np.float32)
    return {
        "mains_50hz_22ch": mains_22,
        "disconnected_22ch": disconn_22,
        "pure_eog_22ch": eog_22,
        "pure_emg_22ch": emg_22,
        "white_noise_22ch": white_22,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    arrays = {}
    meta = {"subjects": {}, "bci22_channels": list(BCI22), "fs": FS_OUT, "length": LENGTH}
    for s in range(1, 10):
        sub = f"A0{s}"
        xt, yt, at = load_bci_file(BCI_DIR / f"{sub}T.mat")
        xe, ye, ae = load_bci_file(BCI_DIR / f"{sub}E.mat")
        arrays[f"{sub}_train_x"] = xt
        arrays[f"{sub}_train_y"] = yt
        arrays[f"{sub}_train_art"] = at
        arrays[f"{sub}_test_x"] = xe
        arrays[f"{sub}_test_y"] = ye
        arrays[f"{sub}_test_art"] = ae
        meta["subjects"][sub] = {
            "n_train": int(len(yt)),
            "n_test": int(len(ye)),
            "train_artifacts": int(at.sum()),
            "test_artifacts": int(ae.sum()),
            "median_std_uv": float(np.median(xt.std(-1))),
        }
        print(f"{sub}: train={xt.shape} test={xe.shape} med_std={meta['subjects'][sub]['median_std_uv']:.2f}", flush=True)

    existing = OUT / "bci_inputs.npz"
    if existing.exists() and "watermelon_22ch" in np.load(existing).files:
        old = np.load(existing)
        wm_x, wm_subs = old["watermelon_22ch"], old["watermelon_subs"]
        print("reused cached watermelon_22ch", wm_x.shape, flush=True)
    else:
        wm_x, wm_subs = load_watermelon_22ch(rng)
    arrays["watermelon_22ch"] = wm_x
    arrays["watermelon_subs"] = wm_subs
    synth = build_synthetic_22ch(rng)
    arrays.update(synth)
    meta["empty_sets"] = {k: int(len(v)) for k, v in ({"watermelon_22ch": wm_x} | synth).items()}
    np.savez(OUT / "bci_inputs.npz", **arrays)
    (OUT / "bci_meta.json").write_text(json.dumps(meta, indent=2))
    print("saved bci_inputs.npz", meta["empty_sets"], flush=True)


if __name__ == "__main__":
    main()
