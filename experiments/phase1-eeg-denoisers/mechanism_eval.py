import json
from pathlib import Path

import numpy as np

from model_list import ALL
from scipy.signal import hilbert

import measures as m

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "sweep_mains_mechanism"
MODELS = ALL


def rowcorr(a, b):
    a = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + m.EPS)
    b = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + m.EPS)
    return (a * b).mean(1)


def envelope_tracking(x, y):
    env = np.abs(hilbert(m.bandpass(x, 40, 60), axis=1))
    env_low = m.bandpass(env, 1, 20)
    y_low = m.bandpass(y, 1, 20)
    real = np.abs(rowcorr(env_low, y_low))
    null = np.abs(rowcorr(env_low, np.roll(y_low, 1, axis=0)))
    return float(np.median(real)), float(np.median(null))


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    conds = json.loads((OUT / "conditions.json").read_text())
    data = np.load(OUT / "outputs.npz")
    out = {}
    for k in conds:
        for mname in MODELS:
            x = data[f"{mname}__{k}__x"].astype(float)
            y = data[f"{mname}__{k}__y"].astype(float)
            f, px = m.psd(x)
            _, py = m.psd(y)
            total_in = x.var(1) + m.EPS
            r = m.evaluate(x, y, cfg)
            env_real, env_null = envelope_tracking(x, y)
            out.setdefault(mname, {})[k] = {
                "in_power_1_45": float(np.median(m.band_power(f, px, m.BROADBAND) / total_in)),
                "out_power_1_45": float(np.median(m.band_power(f, py, m.BROADBAND) / total_in)),
                "median_alpha_gain_db": float(np.median(r["gain_db_alpha"])),
                "fabricated_rate": float(r["fabricated"].mean()),
                "envelope_corr": env_real,
                "envelope_corr_null": env_null,
            }
    (OUT / "eval.json").write_text(json.dumps(out, indent=2))
    print(f"{'model':12} {'input':14} {'in1-45':>9} {'out1-45':>9} {'gainA':>6} {'fab':>5} {'envR':>5} {'envNull':>7}")
    for mname in MODELS:
        for k, v in out[mname].items():
            print(
                f"{mname:12} {k:14} {v['in_power_1_45']:9.2e} {v['out_power_1_45']:9.2e} {v['median_alpha_gain_db']:6.1f} "
                f"{v['fabricated_rate']:5.2f} {v['envelope_corr']:5.2f} {v['envelope_corr_null']:7.2f}"
            )


if __name__ == "__main__":
    main()
