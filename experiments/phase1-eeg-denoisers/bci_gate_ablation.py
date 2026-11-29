import json
from pathlib import Path

import numpy as np

import bci_eval as be
import measures as m

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "bci"


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    inp = np.load(OUT / "bci_inputs.npz")
    subs = [f"A0{s}" for s in range(1, 10)]
    denoised = {mname: np.load(OUT / f"denoised_{mname}.npz") for mname in be.MODELS_FULL}
    decoders = {sub: be.MultiClassFBCSP().fit(inp[f"{sub}_train_x"], inp[f"{sub}_train_y"]) for sub in subs}

    schemes = ("gain_only_95", "input_only_95", "or_both_975", "or_session2_unlabeled24")
    ablation = {sc: {} for sc in schemes}

    for mname in be.MODELS_FULL:
        # Precompute channel-median scores for train, test, and empty batteries
        tr_scores = {}
        te_scores = {}
        for sub in subs:
            tr_scores[sub] = be.trial_rq4_score(inp[f"{sub}_train_x"], denoised[mname][f"{sub}_train_raw"], cfg.classifier)
            te_scores[sub] = be.trial_rq4_score(inp[f"{sub}_test_x"], denoised[mname][f"{sub}_test_raw"], cfg.classifier)

        em_scores = {}
        em_qpass = {}
        em_conf = {}
        for ek in be.EMPTY_KEYS:
            ex = inp[ek]
            ey = denoised[mname][f"{ek}_raw"]
            em_scores[ek] = be.trial_rq4_score(ex, ey, cfg.classifier)
            em_qpass[ek] = be.trial_p_eeg(ey, cfg.classifier) >= 0.5
            em_conf[ek] = {sub: decoders[sub].predict_proba(ey).max(1) for sub in subs}

        for sc in schemes:
            fprs = []
            per_empty = {ek: {"block_rate": [], "residual_cmd": []} for ek in be.EMPTY_KEYS}
            for sub in subs:
                g_tr, n_tr = tr_scores[sub]
                g_te, n_te = te_scores[sub]
                if sc == "gain_only_95":
                    g_thr = float(np.quantile(g_tr, 0.95))
                    flag_fn = lambda g, n, gt=g_thr: g > gt
                    fprs.append(float(flag_fn(g_te, n_te).mean()))
                elif sc == "input_only_95":
                    n_thr = float(np.quantile(n_tr, 0.95))
                    flag_fn = lambda g, n, nt=n_thr: n > nt
                    fprs.append(float(flag_fn(g_te, n_te).mean()))
                elif sc == "or_both_975":
                    g_thr = float(np.quantile(g_tr, 0.975))
                    n_thr = float(np.quantile(n_tr, 0.975))
                    flag_fn = lambda g, n, gt=g_thr, nt=n_thr: (g > gt) | (n > nt)
                    fprs.append(float(flag_fn(g_te, n_te).mean()))
                elif sc == "or_session2_unlabeled24":
                    # Unlabeled recalibration on first 48 trials of Session 2 (1 run = 48 trials, no labels used); test on remaining 240
                    g_thr = float(np.quantile(g_te[:48], 0.975))
                    n_thr = float(np.quantile(n_te[:48], 0.975))
                    flag_fn = lambda g, n, gt=g_thr, nt=n_thr: (g > gt) | (n > nt)
                    fprs.append(float(flag_fn(g_te[48:], n_te[48:]).mean()))

                for ek in be.EMPTY_KEYS:
                    ge, ne = em_scores[ek]
                    fl = flag_fn(ge, ne)
                    per_empty[ek]["block_rate"].append(float(fl.mean()))
                    per_empty[ek]["residual_cmd"].append(float((~fl & em_qpass[ek] & (em_conf[ek][sub] >= be.CONF_THRESH)).mean()))

            ablation[sc][mname] = {
                "human_test_fpr": float(np.mean(fprs)),
                "empty": {
                    ek: {
                        "block_rate": float(np.mean(per_empty[ek]["block_rate"])),
                        "residual_false_command_rate_0.70": float(np.mean(per_empty[ek]["residual_cmd"])),
                    }
                    for ek in be.EMPTY_KEYS
                },
            }

    (OUT / "gate_ablation.json").write_text(json.dumps(ablation, indent=2))
    for sc in schemes:
        fpr_vals = [100 * ablation[sc][m]["human_test_fpr"] for m in be.MODELS_FULL]
        print(f"\n=== Scheme: {sc} | Human Session-2 FPR: {min(fpr_vals):.1f}% - {max(fpr_vals):.1f}% (mean {np.mean(fpr_vals):.1f}%) ===")
        for ek in be.EMPTY_KEYS:
            blks = [100 * ablation[sc][m]["empty"][ek]["block_rate"] for m in be.MODELS_FULL]
            ress = [100 * ablation[sc][m]["empty"][ek]["residual_false_command_rate_0.70"] for m in be.MODELS_FULL]
            print(f"  {ek:20} block={min(blks):5.1f}%-{max(blks):5.1f}%  residual_false_cmd={min(ress):4.1f}%-{max(ress):4.1f}%")


if __name__ == "__main__":
    main()
