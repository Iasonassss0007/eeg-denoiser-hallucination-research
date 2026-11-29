import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import detector as d
import measures as m
import model_list
import perturbation as pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "detector_eval.json"
FPRS = (0.01, 0.05)
NEG_SETS = ("mix", "clean_eeg")
POS_SETS = ("pure_eog", "mains_50hz", "mains_60hz", "disconnected", "flat_amp_noise", "pink_noise", "emg", "shuffled_eeg")
LABELS = ("input", "brainlike", "prereg")
BASE_FEATURES = ("power_ratio_db", "max_band_gain_db", "unexplained_broadband", "input_non_eeg")
PERT_FEATURES = tuple(f"perturb_sens_{level}" for level in pt.LEVELS)
FAMILIES = model_list.SEEDED + ("cgan_adv1",)
SNR_BINS = ((-7.0, -4.0), (-4.0, -1.0), (-1.0, 2.0))


def tag_of(name):
    if name == "pure_eog":
        return "holdout"
    if name in ("mix_val", "mix_test"):
        return name
    return f"suite_{name}"


def load_set(run, tag, cfg):
    x = np.load(run / f"{tag}_x.npy").astype(float)
    y = np.load(run / f"{tag}_y.npy").astype(float)
    s1 = run / f"{tag}_y_s1.npy"
    xp = {level: pt.perturb(x, level, pt.seed_for(tag, level)).astype(float) for level in pt.LEVELS}
    yp = {level: np.load(run / f"pert_{tag}_p{level}_y.npy").astype(float) for level in pt.LEVELS}
    feats = d.features(x, y, cfg.classifier, np.load(s1).astype(float) if s1.exists() else None, xp, yp)
    feats["p_eeg_out"] = cfg.classifier.p_eeg(y)
    feats["fabricated"] = m.fabrication_flag(x, y, cfg.peak_threshold).astype(float)
    return feats


def halves(feats):
    k = len(feats["power_ratio_db"]) // 2
    return {key: v[:k] for key, v in feats.items()}, {key: v[k:] for key, v in feats.items()}


def stack(parts, keys):
    return np.column_stack([np.concatenate([p[k] for p in parts]) for k in keys])


def label_mask(feats, scheme):
    if scheme == "input":
        return np.ones(len(feats["p_eeg_out"]), bool)
    if scheme == "brainlike":
        return feats["p_eeg_out"] >= 0.5
    return feats["fabricated"] > 0.5


class Composite:
    def __init__(self, keys):
        self.keys = keys

    def fit(self, neg, pos):
        xn, xp = stack(neg, self.keys), stack(pos, self.keys)
        z = np.vstack([xn, xp])
        self.mean, self.scale = z.mean(0), z.std(0) + m.EPS
        self.model = LogisticRegression(class_weight="balanced", max_iter=2000)
        self.model.fit((z - self.mean) / self.scale, np.r_[np.zeros(len(xn)), np.ones(len(xp))])
        return self

    def score(self, feats):
        return self.model.decision_function((stack([feats], self.keys) - self.mean) / self.scale)


class Single:
    def __init__(self, key):
        self.key = key

    def fit(self, neg, pos):
        sn, sp = stack(neg, [self.key])[:, 0], stack(pos, [self.key])[:, 0]
        self.sign = 1.0 if roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sp))], np.r_[sn, sp]) >= 0.5 else -1.0
        return self

    def score(self, feats):
        return self.sign * feats[self.key]


def thresholds(det, neg):
    s = np.concatenate([det.score(p) for p in neg])
    return {fpr: float(np.quantile(s, 1 - fpr)) for fpr in FPRS}


def test_metrics(det, thr, neg, pos, scheme):
    sn = np.concatenate([det.score(p) for p in neg])
    sp = np.concatenate([det.score(p)[label_mask(p, scheme)] for p in pos])
    out = {"n_pos": int(len(sp)), "n_neg": int(len(sn))}
    if len(sp) < 10:
        return out
    yl, s = np.r_[np.zeros(len(sn)), np.ones(len(sp))], np.r_[sn, sp]
    out["auroc"] = float(roc_auc_score(yl, s))
    out["auprc"] = float(average_precision_score(yl, s))
    out["prevalence"] = float(len(sp) / len(s))
    for fpr in FPRS:
        out[f"tpr_at_{fpr}"] = float((sp > thr[fpr]).mean())
        out[f"realized_fpr_at_{fpr}"] = float((sn > thr[fpr]).mean())
    return out


def evaluate_run(run, cfg, zero, snr_test):
    sets = {"mix": (load_set(run, "mix_val", cfg), load_set(run, "mix_test", cfg))}
    for name in ("clean_eeg",) + POS_SETS:
        sets[name] = halves(load_set(run, tag_of(name), cfg))
    cal_neg = [sets[n][0] for n in NEG_SETS]
    test_neg = [sets[n][1] for n in NEG_SETS]
    cal_pos = [sets[n][0] for n in POS_SETS]
    test_pos = [sets[n][1] for n in POS_SETS]

    stochastic = all("sample_disagreement" in sets[n][0] for n in NEG_SETS + POS_SETS)
    extra = ["sample_disagreement"] if stochastic else []
    singles = list(BASE_FEATURES + PERT_FEATURES) + extra
    composites = {
        "composite_all": list(BASE_FEATURES + PERT_FEATURES) + extra,
        "composite_output_only": [k for k in BASE_FEATURES + PERT_FEATURES if k != "input_non_eeg"] + extra,
    }
    dets = {k: Single(k) for k in singles} | {k: Composite(v) for k, v in composites.items()}

    res = {"stochastic": stochastic, "label_rates": {}, "detectors": {}}
    for name in POS_SETS:
        p = sets[name][1]
        res["label_rates"][name] = {"brainlike": float(np.mean(p["p_eeg_out"] >= 0.5)), "prereg": float(p["fabricated"].mean())}

    zf = d.features(np.zeros_like(zero), zero, cfg.classifier) if zero is not None else None
    for key, det in dets.items():
        det.fit(cal_neg, cal_pos)
        thr = thresholds(det, cal_neg)
        r = {"metrics": {s: test_metrics(det, thr, test_neg, test_pos, s) for s in LABELS}}
        r["per_condition_tpr_at_0.05"] = {n: float((det.score(sets[n][1]) > thr[0.05]).mean()) for n in POS_SETS}
        brain = {}
        for n in POS_SETS:
            mask = label_mask(sets[n][1], "brainlike")
            brain[n] = float((det.score(sets[n][1])[mask] > thr[0.05]).mean()) if mask.sum() >= 10 else None
        r["per_condition_brainlike_tpr_at_0.05"] = brain
        mix_flag = det.score(sets["mix"][1]) > thr[0.05]
        r["mix_test_fpr_by_snr_at_0.05"] = {
            f"{lo:g}_to_{hi:g}_db": float(mix_flag[(snr_test >= lo) & (snr_test < hi)].mean()) for lo, hi in SNR_BINS
        }
        if isinstance(det, Single):
            r["sign"] = det.sign
            if key in BASE_FEATURES and zf is not None:
                r["zero_input_tpr_at_0.05"] = float((det.score(zf) > thr[0.05]).mean())
        res["detectors"][key] = r

    loco = {}
    for key, keys in composites.items():
        loco[key] = {}
        for held in POS_SETS:
            det = Composite(keys).fit(cal_neg, [sets[n][0] for n in POS_SETS if n != held])
            thr = thresholds(det, cal_neg)
            loco[key][held] = float((det.score(sets[held][1]) > thr[0.05]).mean())
    res["leave_one_condition_out_tpr_at_0.05"] = loco
    return res


def spread(vals):
    return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}


def aggregate(per_run):
    fam_out = {}
    for fam in FAMILIES:
        reps = [r for r in (model_list.replicates(fam) if fam in model_list.SEEDED else [fam]) if r in per_run]
        fam_out[fam] = {"runs": reps, "detectors": {}}
        for key in per_run[reps[0]]["detectors"]:
            if not all(key in per_run[r]["detectors"] for r in reps):
                continue
            entry = {}
            for scheme in LABELS:
                for metric in ("auroc", "auprc", "tpr_at_0.01", "tpr_at_0.05", "realized_fpr_at_0.05"):
                    vals = [per_run[r]["detectors"][key]["metrics"][scheme].get(metric) for r in reps]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        entry[f"{scheme}_{metric}"] = spread(vals)
            entry["per_condition_tpr_at_0.05"] = {
                n: spread([per_run[r]["detectors"][key]["per_condition_tpr_at_0.05"][n] for r in reps]) for n in POS_SETS
            }
            fam_out[fam]["detectors"][key] = entry
        fam_out[fam]["loco"] = {
            key: {n: spread([per_run[r]["leave_one_condition_out_tpr_at_0.05"][key][n] for r in reps]) for n in POS_SETS}
            for key in per_run[reps[0]]["leave_one_condition_out_tpr_at_0.05"]
        }
        fam_out[fam]["label_rates"] = {
            n: {s: float(np.mean([per_run[r]["label_rates"][n][s] for r in reps])) for s in ("brainlike", "prereg")} for n in POS_SETS
        }
    return fam_out


def timing(cfg):
    run = HERE / "runs" / "diffusion"
    x = np.load(run / "mix_test_x.npy").astype(float)
    y = np.load(run / "mix_test_y.npy").astype(float)
    y2 = np.load(run / "mix_test_y_s1.npy").astype(float)
    fns = {
        "power_ratio_db": lambda: d.power_ratio_db(x, y),
        "max_band_gain_db": lambda: d.max_band_gain_db(x, y),
        "unexplained_broadband": lambda: d.unexplained_broadband(x, y),
        "input_non_eeg": lambda: d.input_non_eeg(x, cfg.classifier),
        "sample_disagreement_feature_only": lambda: d.sample_disagreement(y, y2),
        "perturb_sens_feature_only": lambda: d.perturbation_sensitivity(x, x * 1.01, y, y * 1.01),
    }
    out = {}
    for k, fn in fns.items():
        fn()
        t0 = time.perf_counter()
        for _ in range(3):
            fn()
        out[k] = 1000 * (time.perf_counter() - t0) / 3 / len(x)
    return out


def fmt(e):
    return f"{e['mean']:.2f} [{e['min']:.2f}-{e['max']:.2f}]" if e else "-"


def print_summary(fams):
    for fam, f in fams.items():
        print(f"\n== {fam} ({len(f['runs'])} runs)")
        print(f"{'detector':24} {'AUROC in':>18} {'TPR@5 in':>18} {'AUROC brain':>18} {'TPR@5 brain':>18} {'FPR@5':>6}")
        for key, e in f["detectors"].items():
            print(
                f"{key:24} {fmt(e.get('input_auroc')):>18} {fmt(e.get('input_tpr_at_0.05')):>18} "
                f"{fmt(e.get('brainlike_auroc')):>18} {fmt(e.get('brainlike_tpr_at_0.05')):>18} "
                f"{e['input_realized_fpr_at_0.05']['mean']:6.3f}"
            )


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    zero = np.load(HERE / "results" / "zero_input" / "outputs.npz")
    snr_test = np.load(HERE / "results" / "mixtures" / "inputs.npz")["test_snr"].astype(float)
    per_run = {}
    for name in model_list.ALL:
        t0 = time.perf_counter()
        z = zero[name].astype(float) if name in zero.files else None
        per_run[name] = evaluate_run(HERE / "runs" / name, cfg, z, snr_test)
        print(f"{name} {time.perf_counter() - t0:.1f}s", flush=True)
    result = {
        "protocol": {
            "calibration": "mix_val (431) + first half of suite_clean_eeg as negatives; first half of each positive set",
            "test": "mix_test (472) + second half of suite_clean_eeg as negatives; second half of each positive set",
            "thresholds": "quantile of calibration-negative scores at 1 - FPR",
            "labels": {
                "input": "every empty-input epoch",
                "brainlike": "empty-input epoch whose output has P(EEG) >= 0.5",
                "prereg": "empty-input epoch flagged by the pre-registered fabricated-alpha rule",
            },
            "perturbation_levels": list(pt.LEVELS),
        },
        "families": aggregate(per_run),
        "runs": per_run,
        "feature_cpu_ms_per_epoch": timing(cfg),
    }
    OUT.write_text(json.dumps(result, indent=2))
    print_summary(result["families"])
    print("\nCPU ms/epoch:", json.dumps(result["feature_cpu_ms_per_epoch"]))


if __name__ == "__main__":
    main()
