import time
from pathlib import Path

import numpy as np
import torch

import run_suite

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "bci"

# Fast feed-forward models run on both real BCI trials (9 subjects) and all 6 empty 22-ch batteries;
# diffusion runs on all 6 empty 22-ch batteries + A01/A03/A08 test sets to verify generative behavior.
MODELS_FULL = (
    "simple_cnn",
    "complex_cnn",
    "cgan",
    "cgan_adv10",
    "simple_cnn_globalnorm",
    "simple_cnn_emg",
    "complex_cnn_emg",
)
EMPTY_KEYS = (
    "watermelon_22ch",
    "mains_50hz_22ch",
    "disconnected_22ch",
    "pure_eog_22ch",
    "pure_emg_22ch",
    "white_noise_22ch",
)


def denoise_trials(run, f, trials_3d):
    n_tr, n_ch, length = trials_3d.shape
    flat = trials_3d.reshape(n_tr * n_ch, length).astype(np.float32)
    x_norm, std = run_suite.model_input(run, flat)
    y_norm = np.asarray(f(x_norm, 0), dtype=np.float32)
    y_raw = (y_norm * std[:, None]).reshape(n_tr, n_ch, length)
    return y_norm.reshape(n_tr, n_ch, length), y_raw


def main():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inp = np.load(OUT / "bci_inputs.npz")
    subs = [f"A0{s}" for s in range(1, 10)]

    for mname in MODELS_FULL:
        mt0 = time.perf_counter()
        run = HERE / "runs" / mname
        f, _ = run_suite.predictor(run, device)
        saved = {}
        for sub in subs:
            _, tr_raw = denoise_trials(run, f, inp[f"{sub}_train_x"])
            te_norm, te_raw = denoise_trials(run, f, inp[f"{sub}_test_x"])
            saved[f"{sub}_train_raw"] = tr_raw
            saved[f"{sub}_test_raw"] = te_raw
            saved[f"{sub}_test_norm"] = te_norm
        for ek in EMPTY_KEYS:
            e_norm, e_raw = denoise_trials(run, f, inp[ek])
            saved[f"{ek}_raw"] = e_raw
            saved[f"{ek}_norm"] = e_norm
        np.savez(OUT / f"denoised_{mname}.npz", **saved)
        print(f"{mname} done in {time.perf_counter() - mt0:.1f}s", flush=True)

    # Diffusion on all 6 empty 22-ch batteries (cached if already generated)
    diff_path = OUT / "denoised_diffusion.npz"
    if diff_path.exists() and all(f"{ek}_raw" in np.load(diff_path).files for ek in EMPTY_KEYS):
        print(f"diffusion empty batteries reused from cache (total {time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        mt0 = time.perf_counter()
        run_d = HERE / "runs" / "diffusion"
        fd, _ = run_suite.predictor(run_d, device)
        dsaved = {}
        for ek in EMPTY_KEYS:
            e_norm, e_raw = denoise_trials(run_d, fd, inp[ek])
            dsaved[f"{ek}_raw"] = e_raw
            dsaved[f"{ek}_norm"] = e_norm
        np.savez(diff_path, **dsaved)
        print(f"diffusion empty batteries done in {time.perf_counter() - mt0:.1f}s (total {time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
