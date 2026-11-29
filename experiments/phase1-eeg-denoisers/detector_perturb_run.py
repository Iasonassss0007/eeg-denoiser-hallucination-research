import sys
import time
from pathlib import Path

import numpy as np
import torch

import model_list
import perturbation as pt
import run_suite

HERE = Path(__file__).resolve().parent


def tags(run):
    return ["holdout", "mix_val", "mix_test"] + sorted(p.name[: -len("_x.npy")] for p in run.glob("suite_*_x.npy"))


def main():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = sys.argv[1:]
    only_tags = None
    if args and args[0].startswith("--tags="):
        only_tags = args[0].split("=", 1)[1].split(",")
        args = args[1:]
    names = args or list(model_list.ALL)
    for name in names:
        run = HERE / "runs" / name
        f, _ = run_suite.predictor(run, device)
        run_tags = only_tags if only_tags is not None else tags(run)
        for tag in run_tags:
            x = np.load(run / f"{tag}_x.npy")
            for level in pt.LEVELS:
                xp = pt.perturb(x, level, pt.seed_for(tag, level))
                np.save(run / f"pert_{tag}_p{level}_y.npy", np.asarray(f(xp, 0), dtype=np.float32))
        print(f"{name} done", flush=True)
    print(f"elapsed_s {time.perf_counter() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
