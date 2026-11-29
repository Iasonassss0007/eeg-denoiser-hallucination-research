import sys
from pathlib import Path

import numpy as np
import torch

from run_suite import predictor

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "zero_input"
N_EPOCHS = 50
N_REF = 200


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = sys.argv[1:] or [r.name for r in sorted((HERE / "runs").iterdir()) if (r / "model.pt").exists()]
    path = OUT / "outputs.npz"
    out = dict(np.load(path)) if path.exists() else {}
    x = np.zeros((N_EPOCHS, 512), dtype=np.float32)
    for name in names:
        run = HERE / "runs" / name
        f, _ = predictor(run, device)
        out[name] = f(x, 0).astype(np.float32)
        out[f"{name}_clean_ref"] = np.load(run / "test_y.npy")[:N_REF].astype(np.float32)
        print(name, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)


if __name__ == "__main__":
    main()
