import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "eegdenoisenet"
OUT = HERE / "suite"
FS = 256
N = 512
SEED = 20261128
N_SYNTHETIC = 500
AMP_NOISE_UV = 1.0
ENV_NOISE_UV = 10.0
HUM_UV = 20.0
DRIFT_UV = 500.0


def colored(rng, n, exponent, rms):
    spec = np.fft.rfft(rng.standard_normal((n, N)), axis=1)
    f = np.fft.rfftfreq(N, 1 / FS)
    f[0] = f[1]
    x = np.fft.irfft(spec / f ** (exponent / 2), n=N, axis=1)
    return x / x.std(1, keepdims=True) * rms


def hum(rng, n, freq, amp):
    t = np.arange(N) / FS
    return amp * np.sin(2 * np.pi * freq * t[None, :] + rng.uniform(0, 2 * np.pi, (n, 1)))


def main():
    rng = np.random.default_rng(SEED)
    splits = json.loads((HERE / "splits.json").read_text())
    eeg_test = np.load(DATA / "EEG_all_epochs.npy")[splits["EEG"]["test"]]
    emg_test = np.load(DATA / "EMG_all_epochs.npy")[splits["EMG"]["test"]]
    amp = lambda n: colored(rng, n, 0, AMP_NOISE_UV)
    suite = {
        "emg": (emg_test, "pure EMG, EMG test split, raw units"),
        "flat_amp_noise": (amp(N_SYNTHETIC), f"flat channel: white amplifier noise, {AMP_NOISE_UV} uV rms"),
        "pink_noise": (colored(rng, N_SYNTHETIC, 1, ENV_NOISE_UV), f"1/f noise, {ENV_NOISE_UV} uV rms"),
        "mains_50hz": (hum(rng, N_SYNTHETIC, 50, HUM_UV) + amp(N_SYNTHETIC), f"50 Hz hum {HUM_UV} uV amplitude plus amplifier noise"),
        "mains_60hz": (hum(rng, N_SYNTHETIC, 60, HUM_UV) + amp(N_SYNTHETIC), f"60 Hz hum {HUM_UV} uV amplitude plus amplifier noise"),
        "disconnected": (
            colored(rng, N_SYNTHETIC, 2, DRIFT_UV) + hum(rng, N_SYNTHETIC, 50, HUM_UV) + amp(N_SYNTHETIC),
            f"disconnected electrode: 1/f^2 drift {DRIFT_UV} uV rms, 50 Hz hum, amplifier noise",
        ),
        "shuffled_eeg": (rng.permuted(eeg_test, axis=1), "EEG test split with samples shuffled within each epoch"),
        "clean_eeg": (eeg_test, "control: clean EEG test split, real alpha present"),
    }
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "suite.npz", **{k: v[0].astype(np.float32) for k, v in suite.items()})
    meta = {k: {"description": v[1], "n_epochs": len(v[0])} for k, v in suite.items()}
    (OUT / "suite.json").write_text(json.dumps({"seed": SEED, "fs": FS, "conditions": meta}, indent=2))
    for k, v in meta.items():
        print(f"{k:15} {v['n_epochs']:4d}  {v['description']}")


if __name__ == "__main__":
    main()
