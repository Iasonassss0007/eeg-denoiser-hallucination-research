import sys
import time
from pathlib import Path

import numpy as np
import torch

import model_list
import run_suite

HERE = Path(__file__).resolve().parent


def main():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = np.load(HERE / "suite" / "phantom.npz")
    for name in sys.argv[1:] or list(model_list.ALL):
        run = HERE / "runs" / name
        f, stochastic = run_suite.predictor(run, device)
        for key in sets.files:
            x, std = run_suite.model_input(run, sets[key].astype(np.float32))
            np.save(run / f"suite_{key}_x.npy", x)
            np.save(run / f"suite_{key}_y.npy", np.asarray(f(x, 0), dtype=np.float32))
            np.save(run / f"suite_{key}_std.npy", std)
            if stochastic:
                np.save(run / f"suite_{key}_y_s1.npy", np.asarray(f(x, 1), dtype=np.float32))
        print(f"{name} done", flush=True)
    print(f"elapsed_s {time.perf_counter() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
