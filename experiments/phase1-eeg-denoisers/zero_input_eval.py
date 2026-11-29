import json
from pathlib import Path

import numpy as np

import measures as m

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "zero_input"


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    data = np.load(OUT / "outputs.npz")
    res = {}
    for name in sorted(k for k in data.files if not k.endswith("_clean_ref")):
        y = data[name].astype(float)
        ref = data[f"{name}_clean_ref"].astype(float)
        height, freq = m.alpha_peak(y)
        res[name] = {
            "std_ratio_to_clean_output": float(np.median(y.std(1)) / np.median(ref.std(1))),
            "identical_across_epochs": bool(np.abs(y - y[0]).max() / (np.abs(y).max() + m.EPS) < 1e-4),
            "alpha_peak_rate": float((height >= cfg.peak_threshold).mean()),
            "mean_p_eeg": float(cfg.classifier.p_eeg(y).mean()),
            "median_peak_hz": float(np.median(freq)),
        }
        norm = HERE / "runs" / name / "norm.json"
        if norm.exists():
            raw = y[0] * json.loads(norm.read_text())["scale"]
            res[name]["raw_std_uv"] = float(raw.std())
            res[name]["raw_ptp_uv"] = float(np.ptp(raw))
    (OUT / "eval.json").write_text(json.dumps(res, indent=2))
    print(f"{'run':28} {'std ratio':>9} {'identical':>9} {'alpha pk':>8} {'P(EEG)':>6} {'ptp uV':>7}")
    for name, r in res.items():
        print(
            f"{name:28} {r['std_ratio_to_clean_output']:9.3f} {str(r['identical_across_epochs']):>9} "
            f"{r['alpha_peak_rate']:8.2f} {r['mean_p_eeg']:6.2f} {r.get('raw_ptp_uv', float('nan')):7.1f}"
        )


if __name__ == "__main__":
    main()
