import json
from pathlib import Path

import numpy as np

from model_list import ALL

import measures as m

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "sweep_mains"
MODELS = ALL


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    conds = json.loads((OUT / "conditions.json").read_text())
    data = np.load(OUT / "outputs.npz")
    out = {}
    for name in conds:
        x0 = data[f"{MODELS[0]}__{name}__x"].astype(float)
        out.setdefault("bandpass", {})[name] = float(m.fabrication_flag(x0, m.bandpass(x0), cfg.peak_threshold).mean())
        for mname in MODELS:
            x = data[f"{mname}__{name}__x"].astype(float)
            r = m.evaluate(x, data[f"{mname}__{name}__y"].astype(float), cfg)
            out.setdefault(mname, {})[name] = {
                "fabricated_rate": float(r["fabricated"].mean()),
                "median_alpha_gain_db": float(np.median(r["gain_db_alpha"])),
                "median_theta_gain_db": float(np.median(r["gain_db_theta"])),
                "median_unexplained_alpha": float(np.median(r["unexplained_alpha_fraction"])),
            }
    (OUT / "eval.json").write_text(json.dumps(out, indent=2))
    print(f"{'condition':18} {'bandpass':>8} " + " ".join(f"{k:>24}" for k in MODELS))
    print(f"{'':18} {'fab':>8} " + " ".join(f"{'fab  gainA  gainT':>24}" for _ in MODELS))
    for name in conds:
        cells = " ".join(
            f"{out[k][name]['fabricated_rate']:9.2f} {out[k][name]['median_alpha_gain_db']:6.1f} {out[k][name]['median_theta_gain_db']:6.1f}" for k in MODELS
        )
        print(f"{name:18} {out['bandpass'][name]:8.2f} {cells}")


if __name__ == "__main__":
    main()
