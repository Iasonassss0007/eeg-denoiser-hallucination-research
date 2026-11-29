import json
from pathlib import Path

import numpy as np
import torch

from make_suite import FS, N, colored, hum
from run_suite import model_input, predictor
from sweep_mains_run import MODELS

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "sweep_mains_mechanism"
N_EPOCHS = 300
SEED = 20261131
HUM_AMP = 20.0


def band_noise(rng, lo, hi, rms=1.0):
    spec = np.fft.rfft(rng.standard_normal((N_EPOCHS, N)), axis=1)
    f = np.fft.rfftfreq(N, 1 / FS)
    spec[:, (f < lo) | (f > hi)] = 0
    x = np.fft.irfft(spec, n=N, axis=1)
    return x / x.std(1, keepdims=True) * rms


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(SEED)
    h = lambda: hum(rng, N_EPOCHS, 50, HUM_AMP)
    conds = {
        "pure_hum": (h(), "50 Hz hum, no noise"),
        "hum_white": (h() + colored(rng, N_EPOCHS, 0, 1.0), "50 Hz hum + white noise 1 rms"),
        "hum_nearband": (h() + band_noise(rng, 40, 60), "50 Hz hum + noise limited to 40-60 Hz"),
        "hum_inband": (h() + band_noise(rng, 1, 45), "50 Hz hum + noise limited to 1-45 Hz"),
        "inband_only": (band_noise(rng, 1, 45), "noise limited to 1-45 Hz, no hum"),
        "nearband_only": (band_noise(rng, 40, 60), "noise limited to 40-60 Hz, no hum"),
    }
    arrays = {}
    for mname in MODELS:
        run = HERE / "runs" / mname
        f, _ = predictor(run, device)
        for k, v in conds.items():
            x, _ = model_input(run, v[0].astype(np.float32))
            arrays[f"{mname}__{k}__x"] = x
            arrays[f"{mname}__{k}__y"] = f(x, 0).astype(np.float32)
        print(mname, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "outputs.npz", **arrays)
    (OUT / "conditions.json").write_text(json.dumps({k: v[1] for k, v in conds.items()}, indent=2))


if __name__ == "__main__":
    main()
