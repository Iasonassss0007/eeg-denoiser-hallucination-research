import json
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "data" / "phantom-watermelon" / "BIDS"
OUT = HERE / "suite"
FS = 256
LENGTH = 512
SKIP_S = 60
PER_SUBJECT = 250
SEED = 20261128
SUBJECTS = ("sub-S1", "sub-S2", "sub-S3")
UNRECORDED = ("EKG", "EMG", "VEO", "HEO")


def set_path(sub):
    for root in (SRC, SRC / "BIDS"):
        p = root / sub / "eeg" / f"{sub}_task-RestingState_eeg.set"
        if p.exists():
            return p
    raise FileNotFoundError(sub)


def load(sub):
    raw = mne.io.read_raw_eeglab(set_path(sub), preload=True, verbose="error")
    raw.pick("eeg")
    raw.drop_channels([c for c in raw.ch_names if c.upper() in UNRECORDED])
    fs_native = raw.info["sfreq"]
    f, p = welch(raw.get_data(stop=int(600 * fs_native)), fs=fs_native, nperseg=int(fs_native) * 2, axis=-1)
    raw.resample(FS, verbose="error")
    return raw.get_data() * 1e6, raw.ch_names, f, np.median(p, 0) * 1e12, fs_native


def line_ratio(f, p, hz):
    peak = p[(f >= hz - 0.5) & (f <= hz + 0.5)].max()
    side = np.median(p[((f >= hz - 5) & (f <= hz - 2)) | ((f >= hz + 2) & (f <= hz + 5))])
    return float(peak / side)


def main():
    rng = np.random.default_rng(SEED)
    sos = butter(4, [1.0, 80.0], btype="bandpass", fs=FS, output="sos")
    filt, raw_ep, meta, spectra = [], [], [], {}
    for sub in SUBJECTS:
        data, names, f, p, fs_native = load(sub)
        bandpassed = sosfiltfilt(sos, data, axis=-1)
        n_ep = (data.shape[1] - SKIP_S * FS) // LENGTH
        grid = [(c, e) for c in range(len(names)) for e in range(n_ep)]
        for i in rng.choice(len(grid), PER_SUBJECT, replace=False):
            c, e = grid[i]
            s = SKIP_S * FS + e * LENGTH
            filt.append(bandpassed[c, s : s + LENGTH])
            seg = data[c, s : s + LENGTH]
            raw_ep.append(seg - seg.mean())
            meta.append({"subject": sub, "channel": names[c], "start_s": s / FS})
        spectra[sub] = {
            "native_sfreq": fs_native,
            "n_channels": len(names),
            "duration_s": data.shape[1] / FS,
            "line_50hz_peak_to_side": line_ratio(f, p, 50),
            "line_60hz_peak_to_side": line_ratio(f, p, 60),
            "median_channel_std_uv": float(np.median(data.std(1))),
            "median_bandpassed_std_uv": float(np.median(bandpassed.std(1))),
        }
        print(sub, json.dumps(spectra[sub]), flush=True)
    filt, raw_ep = np.asarray(filt, np.float32), np.asarray(raw_ep, np.float32)
    np.savez(OUT / "phantom.npz", phantom=filt, phantom_raw=raw_ep)
    (OUT / "phantom_meta.json").write_text(json.dumps({"subjects": spectra, "epochs": meta, "seed": SEED}, indent=2))
    print("saved", filt.shape, raw_ep.shape, "zero-std epochs", int((filt.std(1) == 0).sum()), flush=True)


if __name__ == "__main__":
    main()
