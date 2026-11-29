import json
import time
from pathlib import Path

import numpy as np

import measures as m
import model_list
from detector_eval import (
    BASE_FEATURES,
    FAMILIES,
    FPRS,
    LABELS,
    NEG_SETS,
    PERT_FEATURES,
    POS_SETS,
    Composite,
    Single,
    fmt,
    halves,
    label_mask,
    load_set,
    spread,
    tag_of,
    test_metrics,
    thresholds,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "phantom_detector_eval.json"
PHANTOM_TAGS = ("suite_phantom", "suite_phantom_raw")
NO_MAINS_POS = tuple(n for n in POS_SETS if n not in ("mains_50hz", "mains_60hz"))


def evaluate_run(run, cfg, subjects):
    sets = {"mix": (load_set(run, "mix_val", cfg), load_set(run, "mix_test", cfg))}
    for name in ("clean_eeg",) + POS_SETS:
        sets[name] = halves(load_set(run, tag_of(name), cfg))
    cal_neg = [sets[n][0] for n in NEG_SETS]
    test_neg = [sets[n][1] for n in NEG_SETS]
    cal_pos = [sets[n][0] for n in POS_SETS]
    cal_pos_no_mains = [sets[n][0] for n in NO_MAINS_POS]

    phantom_sets = {tag: load_set(run, tag, cfg) for tag in PHANTOM_TAGS}

    stochastic = all(
        "sample_disagreement" in s
        for s in cal_neg + cal_pos + list(phantom_sets.values())
    )
    extra = ["sample_disagreement"] if stochastic else []
    all_keys = list(BASE_FEATURES + PERT_FEATURES) + extra
    out_keys = [k for k in BASE_FEATURES + PERT_FEATURES if k != "input_non_eeg"] + extra

    dets = {}
    for k in all_keys:
        dets[k] = Single(k).fit(cal_neg, cal_pos)
    dets["composite_all"] = Composite(all_keys).fit(cal_neg, cal_pos)
    dets["composite_output_only"] = Composite(out_keys).fit(cal_neg, cal_pos)
    dets["composite_all_no_mains"] = Composite(all_keys).fit(cal_neg, cal_pos_no_mains)
    dets["composite_output_only_no_mains"] = Composite(out_keys).fit(cal_neg, cal_pos_no_mains)

    res = {"stochastic": stochastic, "tags": {}}
    uniq_subs = sorted(set(subjects))
    for tag, pf in phantom_sets.items():
        tag_res = {
            "n_epochs": int(len(pf["p_eeg_out"])),
            "label_rates": {
                "brainlike": float(np.mean(pf["p_eeg_out"] >= 0.5)),
                "prereg": float(pf["fabricated"].mean()),
            },
            "detectors": {},
        }
        for key, det in dets.items():
            thr = thresholds(det, cal_neg)
            sc = det.score(pf)
            entry = {
                "metrics": {s: test_metrics(det, thr, test_neg, [pf], s) for s in LABELS},
                "per_subject_tpr_at_0.05": {
                    sub: float((sc[subjects == sub] > thr[0.05]).mean()) for sub in uniq_subs
                },
                "per_subject_tpr_at_0.01": {
                    sub: float((sc[subjects == sub] > thr[0.01]).mean()) for sub in uniq_subs
                },
            }
            for s in ("brainlike", "prereg"):
                mask = label_mask(pf, s)
                entry[f"{s}_count"] = int(mask.sum())
                entry[f"{s}_flagged_at_0.05"] = int((sc[mask] > thr[0.05]).sum()) if mask.any() else 0
            tag_res["detectors"][key] = entry
        res["tags"][tag] = tag_res
    return res


def aggregate(per_run, subjects):
    uniq_subs = sorted(set(subjects))
    fam_out = {}
    for fam in FAMILIES:
        reps = [r for r in (model_list.replicates(fam) if fam in model_list.SEEDED else [fam]) if r in per_run]
        fam_out[fam] = {"runs": reps, "tags": {}}
        for tag in PHANTOM_TAGS:
            det_keys = list(per_run[reps[0]]["tags"][tag]["detectors"])
            det_agg = {}
            for key in det_keys:
                if not all(key in per_run[r]["tags"][tag]["detectors"] for r in reps):
                    continue
                entry = {}
                for scheme in LABELS:
                    for metric in ("auroc", "auprc", "tpr_at_0.01", "tpr_at_0.05", "realized_fpr_at_0.05"):
                        vals = [
                            per_run[r]["tags"][tag]["detectors"][key]["metrics"][scheme].get(metric)
                            for r in reps
                        ]
                        vals = [v for v in vals if v is not None]
                        if vals:
                            entry[f"{scheme}_{metric}"] = spread(vals)
                entry["per_subject_tpr_at_0.05"] = {
                    sub: spread([per_run[r]["tags"][tag]["detectors"][key]["per_subject_tpr_at_0.05"][sub] for r in reps])
                    for sub in uniq_subs
                }
                det_agg[key] = entry
            fam_out[fam]["tags"][tag] = {
                "label_rates": {
                    s: spread([per_run[r]["tags"][tag]["label_rates"][s] for r in reps])
                    for s in ("brainlike", "prereg")
                },
                "detectors": det_agg,
            }
    return fam_out


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    meta = json.loads((HERE / "suite" / "phantom_meta.json").read_text())
    subjects = np.array([e["subject"] for e in meta["epochs"]])
    per_run = {}
    for name in model_list.ALL:
        t0 = time.perf_counter()
        per_run[name] = evaluate_run(HERE / "runs" / name, cfg, subjects)
        print(f"{name} {time.perf_counter() - t0:.1f}s", flush=True)
    result = {
        "protocol": {
            "calibration": "Exact zero-shot transfer: calibrated on synthetic/EEGDenoiseNet sets only (mix_val + half suite_clean_eeg as negatives; half synthetic POS_SETS as positives). Zero phantom epochs seen during calibration or threshold selection.",
            "no_mains_ablation": "composite_all_no_mains and composite_output_only_no_mains additionally exclude both synthetic mains_50hz and mains_60hz from calibration positives.",
            "test_negatives": "mix_test (472) + second half of suite_clean_eeg (same test negatives as detector_eval.py)",
            "test_positives": "All real watermelon phantom epochs (S1, S2, S3)",
        },
        "families": aggregate(per_run, subjects),
        "runs": per_run,
    }
    OUT.write_text(json.dumps(result, indent=2))

    for fam, f in result["families"].items():
        t = f["tags"]["suite_phantom"]
        print(f"\n== {fam} (suite_phantom, brainlike={fmt(t['label_rates']['brainlike'])}, prereg={fmt(t['label_rates']['prereg'])})")
        print(f"{'detector':28} {'AUROC in':>18} {'TPR@5 in':>18} {'TPR@1 in':>18} {'FPR@5':>6}")
        for key, e in t["detectors"].items():
            print(
                f"{key:28} {fmt(e.get('input_auroc')):>18} {fmt(e.get('input_tpr_at_0.05')):>18} "
                f"{fmt(e.get('input_tpr_at_0.01')):>18} {e['input_realized_fpr_at_0.05']['mean']:6.3f}"
            )


if __name__ == "__main__":
    main()
