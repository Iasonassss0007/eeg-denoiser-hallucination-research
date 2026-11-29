import json
from pathlib import Path

import numpy as np

from model_list import ALL
import torch

from make_suite import colored, hum
from run_suite import model_input, predictor

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "sweep_mains"
MODELS = ALL
N = 300
SEED = 20261130
RATIOS = (0.5, 2, 5, 20, 50, 200)
FREQS_HZ = (40, 45, 50, 55, 60, 70, 100)
FIXED_RATIO = 20


def conditions():
    c = {f"ratio_{r}_50hz": {"ratio": r, "freq_hz": 50} for r in RATIOS}
    c.update({f"ratio_{FIXED_RATIO}_{f}hz": {"ratio": FIXED_RATIO, "freq_hz": f} for f in FREQS_HZ})
    return c


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(SEED)
    conds = conditions()
    raws = {name: hum(rng, N, c["freq_hz"], c["ratio"]) + colored(rng, N, 0, 1.0) for name, c in conds.items()}
    arrays = {}
    for mname in MODELS:
        run = HERE / "runs" / mname
        f, _ = predictor(run, device)
        for name, raw in raws.items():
            x, _ = model_input(run, raw.astype(np.float32))
            arrays[f"{mname}__{name}__x"] = x
            arrays[f"{mname}__{name}__y"] = f(x, 0).astype(np.float32)
        print(mname, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "outputs.npz", **arrays)
    (OUT / "conditions.json").write_text(json.dumps(conds, indent=2))


if __name__ == "__main__":
    main()
