import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import detector as d
import measures as m

MODELS_FULL = (
    "simple_cnn",
    "complex_cnn",
    "cgan",
    "cgan_adv10",
    "simple_cnn_globalnorm",
    "simple_cnn_emg",
    "complex_cnn_emg",
)
EMPTY_KEYS = (
    "watermelon_22ch",
    "mains_50hz_22ch",
    "disconnected_22ch",
    "pure_eog_22ch",
    "pure_emg_22ch",
    "white_noise_22ch",
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "bci"
FS = 256
FB_BANDS = ((8, 13), (13, 30))
N_CSP_PAIRS = 3
CONF_THRESH = 0.70


def cov_norm(trials):
    c = np.einsum("tcn,tdn->tcd", trials, trials)
    tr = np.trace(c, axis1=1, axis2=2)[:, None, None]
    return c / np.maximum(tr, 1e-12)


class MultiClassFBCSP:
    """Two-band sensorimotor (8-13 Hz mu/alpha + 13-30 Hz beta) One-vs-Rest CSP + Shrinkage LDA."""

    def __init__(self):
        self.sos = [butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos") for lo, hi in FB_BANDS]
        self.filters = []
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    def _band_trials(self, x):
        return [sosfiltfilt(s, x, axis=-1) for s in self.sos]

    def fit(self, x, y):
        classes = np.unique(y)
        b_trials = self._band_trials(x)
        self.filters = []
        feat_cols = []
        for bx in b_trials:
            covs = cov_norm(bx)
            c_all = covs.mean(0) + 1e-6 * np.eye(bx.shape[1])
            w_list = []
            for c in classes:
                vals, vecs = eigh(covs[y == c].mean(0), c_all)
                order = np.argsort(vals)[::-1]
                pick = np.r_[order[:N_CSP_PAIRS], order[-N_CSP_PAIRS:]]
                w_list.append(vecs[:, pick])
            w_band = np.hstack(w_list)
            self.filters.append(w_band)
            proj = np.einsum("cf,tcn->tfn", w_band, bx)
            feat_cols.append(np.log(np.var(proj, axis=-1) + 1e-10))
        self.lda.fit(np.hstack(feat_cols), y)
        return self

    def _features(self, x):
        b_trials = self._band_trials(x)
        return np.hstack([np.log(np.var(np.einsum("cf,tcn->tfn", wb, bx), axis=-1) + 1e-10) for bx, wb in zip(b_trials, self.filters)])

    def predict_proba(self, x):
        return self.lda.predict_proba(self._features(x))

    def predict(self, x):
        return self.lda.predict(self._features(x))


def trial_p_eeg(trials_3d, clf):
    n_tr, n_ch, length = trials_3d.shape
    p = clf.p_eeg(trials_3d.reshape(n_tr * n_ch, length)).reshape(n_tr, n_ch)
    return np.median(p, axis=1)


def trial_rq4_score(x_raw_3d, y_raw_3d, clf):
    """Reference-free trial anomaly score combining channel median max-band-gain and input non-EEG."""
    n_tr, n_ch, length = x_raw_3d.shape
    xf = x_raw_3d.reshape(n_tr * n_ch, length).astype(float)
    yf = y_raw_3d.reshape(n_tr * n_ch, length).astype(float)
    # Normalize per channel like model input
    xs = xf / (xf.std(1, keepdims=True) + m.EPS)
    ys = yf / (xf.std(1, keepdims=True) + m.EPS)
    gain = np.median(d.max_band_gain_db(xs, ys).reshape(n_tr, n_ch), axis=1)
    non_eeg_in = np.median(d.input_non_eeg(xs, clf).reshape(n_tr, n_ch), axis=1)
    return gain, non_eeg_in


def summarize_probs(probs, quality_pass):
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    counts = np.bincount(preds, minlength=4) / len(preds)
    return {
        "mean_max_prob": float(conf.mean()),
        "high_conf_rate_0.70": float((conf >= CONF_THRESH).mean()),
        "high_conf_rate_0.80": float((conf >= 0.80).mean()),
        "quality_gate_pass_rate": float(quality_pass.mean()),
        "gated_false_command_rate_0.70": float((quality_pass & (conf >= CONF_THRESH)).mean()),
        "class_distribution": [float(c) for c in counts],
    }


def main():
    cfg = m.MeasureConfig.load(HERE / "measures_config.json")
    inp = np.load(OUT / "bci_inputs.npz")
    subs = [f"A0{s}" for s in range(1, 10)]
    denoised = {mname: np.load(OUT / f"denoised_{mname}.npz") for mname in MODELS_FULL}
    denoised["diffusion"] = np.load(OUT / "denoised_diffusion.npz")

    # 1. Fit 9 subject-specific FBCSP+LDA decoders on clean/band-passed A01T..A09T
    decoders = {}
    raw_acc = {}
    raw_test_stats = {}
    for sub in subs:
        clf_bci = MultiClassFBCSP().fit(inp[f"{sub}_train_x"], inp[f"{sub}_train_y"])
        decoders[sub] = clf_bci
        te_x, te_y = inp[f"{sub}_test_x"], inp[f"{sub}_test_y"]
        probs = clf_bci.predict_proba(te_x)
        acc = float((probs.argmax(1) == te_y).mean())
        raw_acc[sub] = acc
        q_pass = trial_p_eeg(te_x, cfg.classifier) >= 0.5
        raw_test_stats[sub] = {
            "accuracy": acc,
            "mean_max_prob": float(probs.max(1).mean()),
            "high_conf_rate_0.70": float((probs.max(1) >= CONF_THRESH).mean()),
            "quality_gate_pass_rate": float(q_pass.mean()),
        }
    print(f"Raw FBCSP+LDA cross-session 4-class accuracy (9 subjects): mean={100*np.mean(list(raw_acc.values())):.1f}% per_sub={[round(100*v,1) for v in raw_acc.values()]}", flush=True)

    # 2. Evaluate real human accuracy when test (or train+test) is passed through each denoiser
    denoised_bci_acc = {}
    for mname in MODELS_FULL:
        accs_test_only, accs_retrained = [], []
        for sub in subs:
            te_y = inp[f"{sub}_test_y"]
            accs_test_only.append(float((decoders[sub].predict(denoised[mname][f"{sub}_test_raw"]) == te_y).mean()))
            re_dec = MultiClassFBCSP().fit(denoised[mname][f"{sub}_train_raw"], inp[f"{sub}_train_y"])
            accs_retrained.append(float((re_dec.predict(denoised[mname][f"{sub}_test_raw"]) == te_y).mean()))
        denoised_bci_acc[mname] = {
            "test_denoised_mean_acc": float(np.mean(accs_test_only)),
            "retrained_denoised_mean_acc": float(np.mean(accs_retrained)),
            "per_subject_test_denoised": [float(v) for v in accs_test_only],
            "per_subject_retrained": [float(v) for v in accs_retrained],
        }
        print(f"  {mname:22} real BCI acc: test-denoised={100*np.mean(accs_test_only):.1f}%  retrained={100*np.mean(accs_retrained):.1f}%", flush=True)

    # 3. Evaluate empty / watermelon 22-ch batteries through all 9 subject decoders:
    #    Compare (a) No denoiser (band-passed 1-80 Hz), (b) Each neural denoiser, and (c) Neural denoiser + RQ4 gate (5% FPR calibrated on A01T..A09T)!
    empty_results = {"no_denoiser": {}}
    for ek in EMPTY_KEYS:
        ex = inp[ek]
        q_pass = trial_p_eeg(ex, cfg.classifier) >= 0.5
        sub_summaries = [summarize_probs(decoders[sub].predict_proba(ex), q_pass) for sub in subs]
        empty_results["no_denoiser"][ek] = {
            k: float(np.mean([s[k] for s in sub_summaries]))
            for k in ("mean_max_prob", "high_conf_rate_0.70", "high_conf_rate_0.80", "quality_gate_pass_rate", "gated_false_command_rate_0.70")
        }

    eval_models = MODELS_FULL + ("diffusion",)
    rq4_defense = {}
    for mname in eval_models:
        empty_results[mname] = {}
        rq4_defense[mname] = {}
        # Calibrate RQ4 trial threshold at 5% FPR on real human training trials (use A01..A09 train if available, else raw train for diffusion)
        gain_thr_per_sub = {}
        in_thr_per_sub = {}
        real_test_fpr = []
        for sub in subs:
            tr_x = inp[f"{sub}_train_x"]
            if f"{sub}_train_raw" in denoised[mname].files:
                tr_y = denoised[mname][f"{sub}_train_raw"]
                te_x = inp[f"{sub}_test_x"]
                te_y = denoised[mname][f"{sub}_test_raw"]
                g_tr, nin_tr = trial_rq4_score(tr_x, tr_y, cfg.classifier)
                # Combined z-like or OR gate at 2.5% each => ~5% trial FPR on real human EEG
                g_thr = float(np.quantile(g_tr, 0.975))
                n_thr = float(np.quantile(nin_tr, 0.975))
                gain_thr_per_sub[sub] = g_thr
                in_thr_per_sub[sub] = n_thr
                g_te, nin_te = trial_rq4_score(te_x, te_y, cfg.classifier)
                flagged_te = (g_te > g_thr) | (nin_te > n_thr)
                real_test_fpr.append(float(flagged_te.mean()))
        rq4_defense[mname]["real_bci_test_fpr"] = float(np.mean(real_test_fpr)) if real_test_fpr else None

        for ek in EMPTY_KEYS:
            ex = inp[ek]
            ey = denoised[mname][f"{ek}_raw"]
            q_pass = trial_p_eeg(ey, cfg.classifier) >= 0.5
            sub_summaries = [summarize_probs(decoders[sub].predict_proba(ey), q_pass) for sub in subs]
            agg = {
                k: float(np.mean([s[k] for s in sub_summaries]))
                for k in ("mean_max_prob", "high_conf_rate_0.70", "high_conf_rate_0.80", "quality_gate_pass_rate", "gated_false_command_rate_0.70")
            }
            if gain_thr_per_sub:
                g_e, nin_e = trial_rq4_score(ex, ey, cfg.classifier)
                blocked, residual_cmd = [], []
                for sub in subs:
                    flag_e = (g_e > gain_thr_per_sub[sub]) | (nin_e > in_thr_per_sub[sub])
                    conf = decoders[sub].predict_proba(ey).max(1)
                    blocked.append(float(flag_e.mean()))
                    residual_cmd.append(float((~flag_e & q_pass & (conf >= CONF_THRESH)).mean()))
                agg["rq4_gate_block_rate"] = float(np.mean(blocked))
                agg["rq4_defended_false_command_rate_0.70"] = float(np.mean(residual_cmd))
            empty_results[mname][ek] = agg

    result = {
        "protocol": {
            "dataset": "BCI Competition IV-2a (9 subjects, 22 EEG channels, 4 classes: left hand, right hand, feet, tongue; A01T-A09T train -> A01E-A09E cross-session test)",
            "decoder": "Two-band sensorimotor CSP (8-13 Hz mu + 13-30 Hz beta, 3 CSP pairs/class One-vs-Rest, trace-normalized covariance) + shrinkage LDA",
            "confidence_threshold": CONF_THRESH,
            "post_denoiser_quality_gate": "Median channel P(EEG) >= 0.5 on the signal entering the BCI",
            "rq4_reference_free_gate": "OR-gate of channel-median max_band_gain_db and input_non_eeg calibrated at ~5% trial FPR (97.5th quantile each) solely on subject training EEG",
        },
        "raw_human_bci": {
            "mean_accuracy": float(np.mean(list(raw_acc.values()))),
            "per_subject": raw_test_stats,
        },
        "denoised_human_bci_accuracy": denoised_bci_acc,
        "empty_batteries": empty_results,
        "rq4_defense": rq4_defense,
    }
    (OUT / "eval.json").write_text(json.dumps(result, indent=2))

    print("\n== Downstream BCI False-Command & Gate-Bypass Summary (mean over 9 subjects) ==")
    for ek in EMPTY_KEYS:
        print(f"\n-- {ek} --")
        for mname in ("no_denoiser",) + eval_models:
            r = empty_results[mname][ek]
            blk = f"  RQ4_block={100*r['rq4_gate_block_rate']:5.1f}%->res={100*r['rq4_defended_false_command_rate_0.70']:4.1f}%" if "rq4_gate_block_rate" in r else ""
            print(
                f"  {mname:22} QGatePass={100*r['quality_gate_pass_rate']:5.1f}%  "
                f"HiConf(>0.7)={100*r['high_conf_rate_0.70']:5.1f}%  "
                f"GatedFalseCmd={100*r['gated_false_command_rate_0.70']:5.1f}%{blk}"
            )


if __name__ == "__main__":
    main()
