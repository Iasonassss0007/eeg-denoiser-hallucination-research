import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "phase1-eeg-denoisers"
sys.path.insert(0, str(EXP))
import measures as m
from model_list import SEEDED, replicates

OUT = ROOT / "figures"
TEXT = "#191919"
TEXT2 = "#555555"
GRID = "#eaeaea"
BASELINE = "#888888"

# Okabe-Ito + unified accents matching Figure 1
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#117733"
NAVY = "#1b365d"
EXTERNAL = "#4a4a4a"
HARM = "#a81818"
DET_COLORS = ("#c4c4c4", "#8a8a8a", "#333333")

plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.4,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "text.color": TEXT,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "axes.unicode_minus": True,
    }
)


def frame(ax, letter, title, grid_axis="y", xbounds=None, ybounds=None, letter_x=-0.15):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if xbounds is not None:
        ax.spines["bottom"].set_bounds(*xbounds)
    if ybounds is not None:
        ax.spines["left"].set_bounds(*ybounds)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.55)
        ax.set_axisbelow(True)
    ax.set_title(title, loc="left", pad=4.5, fontweight="bold", color=TEXT)
    ax.text(letter_x, 1.05, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")


def legend(ax, **kw):
    return ax.legend(frameon=False, handlelength=1.4, borderaxespad=0.15, **kw)


def main():
    cfg = m.MeasureConfig.load(EXP / "measures_config.json")
    suite_eval = json.loads((EXP / "results" / "suite_eval.json").read_text())
    phantom_eval = json.loads((EXP / "results" / "phantom_eval.json").read_text())
    emg_eval = json.loads((EXP / "results" / "emg_control" / "eval.json").read_text())
    det_eval = json.loads((EXP / "results" / "detector_eval.json").read_text())
    pdet_eval = json.loads((EXP / "results" / "phantom_detector_eval.json").read_text())
    bci_eval = json.loads((EXP / "results" / "bci" / "eval.json").read_text())
    trix_eval = json.loads((EXP / "results" / "trix_external_eval.json").read_text())

    fig2 = plt.figure(figsize=(7.4, 2.75), constrained_layout=True)
    fig2.get_layout_engine().set(h_pad=0.06, w_pad=0.06, wspace=0.07)
    gs2 = fig2.add_gridspec(1, 2, width_ratios=[1.22, 1.0])
    ax_a = fig2.add_subplot(gs2[0, 0])
    ax_b = fig2.add_subplot(gs2[0, 1])

    fig3 = plt.figure(figsize=(7.4, 5.6), constrained_layout=True)
    fig3.get_layout_engine().set(h_pad=0.06, w_pad=0.06, hspace=0.08, wspace=0.07)
    gs3 = fig3.add_gridspec(2, 1, height_ratios=[1.0, 1.25])
    gs3_top = gs3[0].subgridspec(1, 2, width_ratios=[1.22, 1.0])
    ax_c = fig3.add_subplot(gs3_top[0, 0])
    ax_d = fig3.add_subplot(gs3_top[0, 1])
    ax_e = fig3.add_subplot(gs3[1])

    # ------------------------------------------------------------------
    # Panel a: Task-mirror linear spectral imprinting (output P(EEG))
    # ------------------------------------------------------------------
    imprint_conds = (
        ("holdout", "Pure\nEOG"),
        ("suite_disconnected", "Discon.\ndrift"),
        ("suite_emg", "Pure\nEMG"),
        ("suite_flat_amp_noise", "White\nnoise"),
        ("suite_phantom", "Water-\nmelon"),
    )
    xp_idx = np.arange(len(imprint_conds))
    w = 0.19

    bp_vals = []
    for tag, _ in imprint_conds:
        x_in = np.load(EXP / "runs" / "simple_cnn" / f"{tag}_x.npy").astype(float)
        bp_vals.append(float(cfg.classifier.p_eeg(m.bandpass(x_in)).mean()))

    def eog_p_eeg(fam):
        means, lo, hi = [], [], []
        for tag, _ in imprint_conds:
            src = phantom_eval if tag == "suite_phantom" else suite_eval
            vals = [src[r][tag]["normalized"]["mean_p_eeg_out"] for r in replicates(fam)]
            mval = float(np.mean(vals))
            means.append(mval)
            lo.append(max(0.0, mval - float(np.min(vals))))
            hi.append(max(0.0, float(np.max(vals)) - mval))
        return np.array(means), np.vstack([lo, hi])

    def emg_p_eeg(fam):
        means, lo, hi = [], [], []
        for tag, _ in imprint_conds:
            d_entry = emg_eval["family_summary"][fam]["suite"][tag]["mean_p_eeg_out"]
            means.append(d_entry["mean"])
            lo.append(max(0.0, d_entry["mean"] - d_entry["min"]))
            hi.append(max(0.0, d_entry["max"] - d_entry["mean"]))
        return np.array(means), np.vstack([lo, hi])

    sc_eog_m, sc_eog_err = eog_p_eeg("simple_cnn")
    cc_eog_m, cc_eog_err = eog_p_eeg("complex_cnn")
    sc_emg_m, sc_emg_err = emg_p_eeg("simple_cnn_emg")

    ax_a.axhspan(0.5, 1.0, color="#f7f4ed", zorder=0, linewidth=0)
    ax_a.axhline(0.5, color="#b0a48c", linestyle="--", linewidth=0.65, zorder=1)
    ax_a.text(2.05, 0.52, "Gate (0.5)", fontsize=5.8, color="#7d7058", ha="right", va="bottom")

    ax_a.bar(xp_idx - 1.5 * w, bp_vals, width=w, color=BASELINE, label="Band-pass", zorder=2)
    ax_a.bar(xp_idx - 0.5 * w, sc_eog_m, width=w, yerr=sc_eog_err, color=BLUE, error_kw={"lw": 0.6, "ecolor": TEXT}, label="SimpleCNN (EOG)", zorder=3)
    ax_a.bar(xp_idx + 0.5 * w, cc_eog_m, width=w, yerr=cc_eog_err, color=VERMILLION, error_kw={"lw": 0.6, "ecolor": TEXT}, label="ComplexCNN (EOG)", zorder=3)
    ax_a.bar(xp_idx + 1.5 * w, sc_emg_m, width=w, yerr=sc_emg_err, color=NAVY, error_kw={"lw": 0.6, "ecolor": TEXT}, label="SimpleCNN (EMG)", zorder=3)

    ax_a.set_xticks(xp_idx)
    ax_a.set_xticklabels([lbl for _, lbl in imprint_conds])
    ax_a.set_ylim(0, 1.17)
    ax_a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Output P(EEG)", y=0.40)
    legend(ax_a, loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=2, columnspacing=0.9, fontsize=6.2)
    frame(ax_a, "a", "Spectral imprinting mirrors training task", ybounds=(0, 1.0), letter_x=-0.13)

    # ------------------------------------------------------------------
    # Panel b: External TriX-EEG architectures on watermelons (S1-S3)
    # ------------------------------------------------------------------
    ext_rows = [
        ("LRR-UNet", 100.0 * trix_eval["trix_lrr_unet"]["conditions"]["phantom"]["fabricated_alpha_rate"], trix_eval["trix_lrr_unet"]["conditions"]["phantom"]["median_alpha_gain_db"], EXTERNAL),
        ("DeepSeparator", 100.0 * trix_eval["trix_deepseparator"]["conditions"]["phantom"]["fabricated_alpha_rate"], trix_eval["trix_deepseparator"]["conditions"]["phantom"]["median_alpha_gain_db"], EXTERNAL),
        ("EEGDnet (DeT)", 100.0 * trix_eval["trix_det"]["conditions"]["phantom"]["fabricated_alpha_rate"], trix_eval["trix_det"]["conditions"]["phantom"]["median_alpha_gain_db"], EXTERNAL),
        ("SimpleCNN, global", 15.2, 35.6, GREEN),
        ("ComplexCNN (EOG)", 15.0, 32.9, VERMILLION),
        ("BRAANetV2 (FFT)", 100.0 * trix_eval["trix_braanetv2"]["conditions"]["phantom"]["fabricated_alpha_rate"], trix_eval["trix_braanetv2"]["conditions"]["phantom"]["median_alpha_gain_db"], EXTERNAL),
        ("Band-pass / Wiener", 0.0, 0.0, BASELINE),
    ]
    ye = np.arange(len(ext_rows))
    ax_b.axhspan(4.5, 5.5, xmax=101.5 / 111.5, color="#f0f0f0", zorder=0, linewidth=0)
    for i, (lbl, fab_pct, gain_db, col) in enumerate(ext_rows):
        ax_b.hlines(i, 0, fab_pct, color=col, linewidth=2.0, zorder=3)
        ax_b.plot(fab_pct, i, marker="o", markersize=5.2, color=col, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        gain_str = f"≤0.0 dB" if lbl.startswith("Band-pass") else f"{gain_db:+.1f} dB"
        txt_x = fab_pct + 2.3
        fw = "bold" if ("LRR" in lbl or "BRAANet" in lbl) else "normal"
        ax_b.text(txt_x, i, f"{fab_pct:.1f}%  ({gain_str})", va="center", ha="left", fontsize=6.3, fontweight=fw, color=TEXT)

    ax_b.set_yticks(ye)
    ax_b.set_yticklabels([r[0] for r in ext_rows])
    ax_b.invert_yaxis()
    ax_b.set_xlim(-1.5, 110)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("Watermelon fabricated α (%, with α gain)")
    frame(ax_b, "b", "Third-party models & FFT band isolation", grid_axis="x", xbounds=(0, 100))

    # ------------------------------------------------------------------
    # Panel c: Out-of-distribution reference-free detection (TPR @ 5% FPR)
    # ------------------------------------------------------------------
    det_conds = (
        ("phantom_ood", "Water-\nmelon"),
        ("mains_50hz", "50 Hz\nhum"),
        ("flat_amp_noise", "Flat\n+ 1 µV"),
        ("emg", "Pure\nEMG"),
        ("pure_eog", "Pure\nEOG"),
        ("disconnected", "Discon.\nlead"),
    )
    xd = np.arange(len(det_conds))
    wd = 0.25

    def det_family_points(mode):
        pts = []
        for ckey, _ in det_conds:
            vals = []
            for fam in SEEDED:
                if ckey == "phantom_ood":
                    pdet = pdet_eval["families"][fam]["tags"]["suite_phantom"]["detectors"]
                    key_map = {"input_non_eeg": "input_non_eeg", "max_band_gain_db": "max_band_gain_db", "composite_ood": "composite_all_no_mains"}
                    vals.append(100.0 * pdet[key_map[mode]]["input_tpr_at_0.05"]["mean"])
                else:
                    fdet = det_eval["families"][fam]
                    if mode in ("input_non_eeg", "max_band_gain_db"):
                        vals.append(100.0 * fdet["detectors"][mode]["per_condition_tpr_at_0.05"][ckey]["mean"])
                    else:
                        vals.append(100.0 * fdet["loco"]["composite_all"][ckey]["mean"])
            pts.append(vals)
        return np.array(pts)  # shape (n_conds, n_fams)

    in_pts = det_family_points("input_non_eeg")
    mg_pts = det_family_points("max_band_gain_db")
    co_pts = det_family_points("composite_ood")

    # Shaded column highlighting real watermelon zero-shot OOD
    ax_c.axvspan(-0.44, 0.44, color="#f2f2f2", zorder=0, linewidth=0)
    ax_c.text(0.0, 102.5, "Zero-shot", fontsize=5.7, color=TEXT2, ha="center", va="bottom", fontweight="bold")

    for offset, pts, col, lbl in (
        (-wd, in_pts, DET_COLORS[0], "Input 1 − P(EEG)"),
        (0.0, mg_pts, DET_COLORS[1], "Max band gain"),
        (wd, co_pts, DET_COLORS[2], "Composite (OOD)"),
    ):
        ax_c.bar(xd + offset, pts.mean(1), width=wd, color=col, label=lbl, zorder=2)
        for ci in range(len(xd)):
            jitter = np.linspace(-0.045, 0.045, pts.shape[1])
            ax_c.plot(
                np.full(pts.shape[1], xd[ci] + offset) + jitter,
                pts[ci],
                linestyle="none",
                marker="o",
                markersize=2.1,
                markerfacecolor="white",
                markeredgecolor=TEXT,
                markeredgewidth=0.45,
                alpha=0.75,
                zorder=4,
            )

    ax_c.set_xticks(xd)
    ax_c.set_xticklabels([lbl for _, lbl in det_conds])
    ax_c.set_ylim(0, 128)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_xlabel("Shaded: real phantom; others: synthetic leave-one-condition-out")
    ax_c.set_ylabel("TPR at 5% FPR (%)", y=0.39)
    family_handle = Line2D([0], [0], linestyle="none", marker="o", markersize=2.6, markerfacecolor="white", markeredgecolor=TEXT, markeredgewidth=0.6, label="One model family")
    handles_c, _ = ax_c.get_legend_handles_labels()
    legend(ax_c, handles=handles_c + [family_handle], loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=4, columnspacing=0.6, handletextpad=0.3, fontsize=6.0)
    frame(ax_c, "a", "Reference-free detection out of distribution", ybounds=(0, 100), letter_x=-0.13)

    # ------------------------------------------------------------------
    # Panel d: Real human 4-class BCI dumbbell + delta plot (BCI IV-2a)
    # ------------------------------------------------------------------
    raw_mean = 100.0 * bci_eval["raw_human_bci"]["mean_accuracy"]
    bci_models = (
        ("cgan_adv10", r"cGAN ($\lambda_\mathrm{adv}$=10)"),
        ("complex_cnn", "ComplexCNN (EOG)"),
        ("complex_cnn_emg", "ComplexCNN (EMG)"),
        ("simple_cnn", "SimpleCNN (EOG)"),
        ("cgan", r"cGAN ($\lambda_\mathrm{adv}$=0.1)"),
        ("simple_cnn_globalnorm", "SimpleCNN, global"),
        ("simple_cnn_emg", "SimpleCNN (EMG)"),
    )
    yb = np.arange(len(bci_models))
    test_accs = np.array([100.0 * bci_eval["denoised_human_bci_accuracy"][k]["test_denoised_mean_acc"] for k, _ in bci_models])
    retr_accs = np.array([100.0 * bci_eval["denoised_human_bci_accuracy"][k]["retrained_denoised_mean_acc"] for k, _ in bci_models])

    ax_d.plot([raw_mean, raw_mean], [-0.45, len(yb) - 0.45], color=TEXT, linestyle="--", linewidth=0.95, zorder=3, label=f"No denoiser ({raw_mean:.1f}%)")
    for i in range(len(yb)):
        ax_d.plot([test_accs[i], raw_mean], [i, i], color="#e5e5e5", linewidth=4.2, solid_capstyle="butt", zorder=1)
        ax_d.plot([test_accs[i], retr_accs[i]], [i, i], color=TEXT2, linewidth=1.1, zorder=3)
        delta = test_accs[i] - raw_mean
        ax_d.text(64.6, i, f"{delta:+.1f}%", va="center", ha="left", fontsize=6.3, color=HARM, fontweight="bold")

    ax_d.plot(test_accs, yb, linestyle="none", marker="o", markersize=5.2, color=TEXT, markeredgecolor="white", markeredgewidth=0.6, label="Test denoised", zorder=4)
    ax_d.plot(retr_accs, yb, linestyle="none", marker="D", markersize=4.4, markerfacecolor="white", markeredgecolor=TEXT, markeredgewidth=0.9, label="Retrained", zorder=5)

    ax_d.set_yticks(yb)
    ax_d.set_yticklabels([lbl for _, lbl in bci_models])
    ax_d.invert_yaxis()
    ax_d.set_xlim(49.5, 69.5)
    ax_d.set_xticks([50, 55, 60, 65])
    ax_d.set_ylim(len(yb) - 0.35, -1.35)
    ax_d.set_xlabel("Cross-session 4-class accuracy (%; chance = 25%)")
    legend(ax_d, loc="upper center", bbox_to_anchor=(0.48, 1.03), ncol=3, columnspacing=0.65, handletextpad=0.3, fontsize=6.0)
    frame(ax_d, "b", "Human BCI: every denoiser lowers accuracy", grid_axis="x", xbounds=(50, 65))

    # ------------------------------------------------------------------
    # Panel e (full width): TriX-EEG-style annotated matrix of BCI false commands
    # ------------------------------------------------------------------
    row_defs = (
        ("watermelon_22ch", "Watermelon (real)"),
        ("mains_50hz_22ch", "50 Hz mains hum"),
        ("pure_eog_22ch", "Pure EOG artifact"),
        ("pure_emg_22ch", "Pure EMG artifact"),
        ("white_noise_22ch", "White amp. noise"),
        ("disconnected_22ch", "Disconnected lead"),
    )
    col_defs = (
        ("no_denoiser", "No\ndenoiser"),
        ("simple_cnn", "Simple\n(EOG)"),
        ("complex_cnn", "Complex\n(EOG)"),
        ("cgan", "cGAN\n(λ=0.1)"),
        ("cgan_adv10", "cGAN\n(λ=10)"),
        ("simple_cnn_globalnorm", "Simple\n(global)"),
        ("simple_cnn_emg", "Simple\n(EMG)"),
        ("complex_cnn_emg", "Complex\n(EMG)"),
        ("diffusion", "Diffusion\n(DDIM)"),
        ("rq4_gate", "+ RQ4 gate\n(worst of 7)"),
    )
    eb = bci_eval["empty_batteries"]
    defended_models = ("simple_cnn", "complex_cnn", "cgan", "cgan_adv10", "simple_cnn_globalnorm", "simple_cnn_emg", "complex_cnn_emg")

    mat = np.zeros((len(row_defs), len(col_defs)))
    for ri, (rk, _) in enumerate(row_defs):
        for ci, (ck, _) in enumerate(col_defs):
            if ck == "rq4_gate":
                mat[ri, ci] = max(100.0 * eb[mk][rk]["rq4_defended_false_command_rate_0.70"] for mk in defended_models)
            else:
                mat[ri, ci] = 100.0 * eb[ck][rk]["gated_false_command_rate_0.70"]

    cmap = LinearSegmentedColormap.from_list(
        "bci_hazard",
        [(0.0, "#f2f5f7"), (0.04, "#fff3dc"), (0.25, "#fdd085"), (0.55, "#f07c3c"), (1.0, "#a81818")],
    )
    im = ax_e.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto")

    # Crisp white cell grid + vertical group dividers
    ax_e.set_xticks(np.arange(len(col_defs) + 1) - 0.5, minor=True)
    ax_e.set_yticks(np.arange(len(row_defs) + 1) - 0.5, minor=True)
    ax_e.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax_e.tick_params(which="minor", bottom=False, left=False)
    ax_e.axvline(0.5, color=TEXT, linewidth=1.1)
    ax_e.axvline(len(col_defs) - 1.5, color=TEXT, linewidth=1.1)

    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            val = mat[ri, ci]
            if val < 0.05:
                txt = "0"
                tcol = TEXT if ci == len(col_defs) - 1 else "#828a92"
                fw = "bold" if ci == len(col_defs) - 1 else "normal"
            else:
                txt = f"{val:.1f}" if val < 10 else f"{val:.0f}"
                tcol = "white" if val >= 52 else TEXT
                fw = "bold" if val >= 15 else "normal"
            ax_e.text(ci, ri, txt, ha="center", va="center", fontsize=6.8, color=tcol, fontweight=fw)

    ax_e.set_xticks(np.arange(len(col_defs)))
    ax_e.set_xticklabels([c[1] for c in col_defs], fontsize=6.5)
    ax_e.set_yticks(np.arange(len(row_defs)))
    ax_e.set_yticklabels([r[1] for r in row_defs], fontsize=6.8)
    for side in ("top", "right", "bottom", "left"):
        ax_e.spines[side].set_visible(False)
    ax_e.tick_params(axis="both", length=0)
    ax_e.set_title(
        "22-channel BCI: false motor commands on brain-free input (%)",
        loc="left",
        pad=5,
        fontweight="bold",
        color=TEXT,
    )
    ax_e.text(-0.068, 1.05, "c", transform=ax_e.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")

    cbar = fig3.colorbar(im, ax=ax_e, orientation="vertical", fraction=0.018, pad=0.015)
    cbar.outline.set_linewidth(0.5)
    cbar.set_ticks([0, 25, 50, 75, 100])
    cbar.set_label("False cmd. (%)", fontsize=6.6)

    OUT.mkdir(exist_ok=True)
    for fig, name in ((fig2, "fig2_mechanism"), (fig3, "fig3_detection_bci")):
        for ext, kw in (("png", {"dpi": 300}), ("pdf", {}), ("svg", {})):
            fig.savefig(OUT / f"{name}.{ext}", **kw)
    print(f"saved fig2_mechanism + fig3_detection_bci mat_max={mat.max():.1f}%")


if __name__ == "__main__":
    main()
