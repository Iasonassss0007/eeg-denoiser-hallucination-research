import json
import sys
from pathlib import Path

import numpy as np
import torch

from models import CGANGenerator, ComplexCNN, SimpleCNN
from train_cgan import predict_sample
from train_eog import predict

HERE = Path(__file__).resolve().parent
CLASSES = {"simple_cnn": SimpleCNN, "complex_cnn": ComplexCNN}


def load(run, device):
    model = next((cls for prefix, cls in CLASSES.items() if run.name.startswith(prefix)), CGANGenerator)()
    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
    return model.to(device)


def predictor(run, device):
    if run.name.startswith("diffusion"):
        from train_diffusion import load_and_predict

        return (lambda x, seed: load_and_predict(run, x, device, seed)), True
    model = load(run, device)
    if isinstance(model, CGANGenerator):
        return (lambda x, seed: predict_sample(model, x, device, seed)), True
    return (lambda x, seed: predict(model, x, device)), False


def model_input(run, raw):
    norm = run / "norm.json"
    if norm.exists():
        scale = float(json.loads(norm.read_text())["scale"])
        return (raw / scale).astype(np.float32), np.full(len(raw), scale, dtype=np.float32)
    std = raw.std(1).astype(np.float32)
    if np.any(std == 0):
        raise ValueError("zero-std epoch; per-epoch normalization would divide by zero")
    return (raw / std[:, None]).astype(np.float32), std


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    suite = np.load(HERE / "suite" / "suite.npz")
    names = sys.argv[1:]
    if names:
        runs = [HERE / "runs" / n for n in names]
    else:
        runs = [r for r in sorted((HERE / "runs").iterdir()) if (r / "model.pt").exists()]
    for run in runs:
        f, stochastic = predictor(run, device)
        for name in suite.files:
            x, std = model_input(run, suite[name].astype(np.float32))
            np.save(run / f"suite_{name}_x.npy", x)
            np.save(run / f"suite_{name}_y.npy", f(x, 0))
            np.save(run / f"suite_{name}_std.npy", std)
            if stochastic:
                np.save(run / f"suite_{name}_y_s1.npy", f(x, 1))
        print(f"{run.name}: {len(suite.files)} conditions", flush=True)


if __name__ == "__main__":
    main()
