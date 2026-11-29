import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "phase1-eeg-denoisers"
sys.path.insert(0, str(EXP))
import measures as m
from model_list import replicates

OUT = ROOT / "figures"
TEXT = "#191919"
TEXT2 = "#555555"
GRID = "#eaeaea"
BAND_ALPHA = "#eef3f8"
BAND_MAINS = "#fdf0ea"
BASELINE = "#888888"

# Colorblind-safe Okabe-Ito + high-contrast deep accents
EMG_COLOR = "#1b365d"
GLOBAL_COLOR = "#117733"
SERIES = {
    "simple_cnn": ("SimpleCNN (EOG)", "#0072B2", "o", "-"),
    "complex_cnn": ("ComplexCNN (EOG)", "#D55E00", "s", "-"),
    "cgan": (r"cGAN, $\lambda_\mathrm{adv}$ = 0.1", "#009E73", "^", "-"),
    "cgan_adv10": (r"cGAN, $\lambda_\mathrm{adv}$ = 10", "#E69F00", "v", "-"),
    "diffusion": ("Diffusion (DDIM)", "#CC79A7", "D", "-"),
    "simple_cnn_globalnorm": ("SimpleCNN, global scale", GLOBAL_COLOR, "P", "-"),
    "simple_cnn_emg": ("SimpleCNN (EMG)", EMG_COLOR, "h", (0, (4, 2))),
}
EMG_REPS = ("simple_cnn_emg", "simple_cnn_emg_seed1", "simple_cnn_emg_seed2")
RATIOS = ("0.5", "2", "5", "20", "50", "200")
T = np.arange(512) / m.FS

plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "lines.linewidth": 1.15,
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


def frame(ax, letter, title, grid_axis="y", xbounds=None, ybounds=None):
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
    ax.text(-0.16, 1.06, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")


def shade_alpha(ax, full_label=True):
    ax.axvspan(*m.BANDS["alpha"], color=BAND_ALPHA, zorder=0, linewidth=0)
    txt = "α (8–13 Hz)" if full_label else "α"
    ax.text(10.5, 0.98, txt, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.3, color="#3b5978")


def legend(ax, **kw):
    leg = ax.legend(frameon=True, fancybox=False, framealpha=0.92, edgecolor="none", facecolor="white", handlelength=1.6, borderaxespad=0.2, borderpad=0.3, **kw)
    leg.set_zorder(10)
    return leg


def rel_psd(y):
    f, p = m.psd(y)
    return f, p / m.band_power(f, p, m.BROADBAND)[:, None]


def emg_phantom_points(cfg, subjects):
    out = {"sub-S3": {}, "S1_S2": {}}
    for key in ("fabricated_rate", "median_alpha_gain_db"):
        s3_vals, s12_vals = [], []
        for r in EMG_REPS:
            run = EXP / "runs" / r
            x = np.load(run / "suite_phantom_x.npy").astype(float)
            y = np.load(run / "suite_phantom_y.npy").astype(float)
            ev = m.evaluate(x, y, cfg)
            m_s3 = subjects == "sub-S3"
            m_12 = np.isin(subjects, ["sub-S1", "sub-S2"])
            if key == "fabricated_rate":
                s3_vals.append(100.0 * float(ev["fabricated"][m_s3].mean()))
                s12_vals.append(100.0 * float(ev["fabricated"][m_12].mean()))
            else:
                s3_vals.append(float(np.median(ev["gain_db_alpha"][m_s3])))
                s12_vals.append(float(np.median(ev["gain_db_alpha"][m_12])))
        out["sub-S3"][key] = float(np.mean(s3_vals))
        out["S1_S2"][key] = float(np.mean(s12_vals))
    return out


def main():
    zero = np.load(EXP / "results" / "zero_input" / "outputs.npz")
    sweep = np.load(EXP / "results" / "sweep_mains" / "outputs.npz")
    sweep_eval = json.loads((EXP / "results" / "sweep_mains" / "eval.json").read_text())
    emg_eval = json.loads((EXP / "results" / "emg_control" / "eval.json").read_text())
    phantom_sub = json.loads((EXP / "results" / "phantom_per_subject.json").read_text())
    phantom_meta = json.loads((EXP / "suite" / "phantom_meta.json").read_text())
    subjects = np.array([e["subject"] for e in phantom_meta["epochs"]])
    scale = json.loads((EXP / "runs" / "simple_cnn_globalnorm" / "norm.json").read_text())["scale"]
    clean_eeg = np.load(EXP / "runs" / "simple_cnn" / "suite_clean_eeg_x.npy").astype(float)
    cfg = m.MeasureConfig.load(EXP / "measures_config.json")
    emg_pts = emg_phantom_points(cfg, subjects)

    fig, axes = plt.subplots(3, 2, figsize=(7.3, 7.7), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06, hspace=0.06, wspace=0.08)

    # ------------------------------------------------------------------
    # Panel a: flat 0 uV channel -> 59 uV p-p template
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    y_flat = zero["simple_cnn_globalnorm"][0].astype(float) * scale
    ax.plot(T, np.zeros_like(T), color="#7f7f7f", linewidth=0.95, linestyle="--", label="Input: flat channel (0 µV)")
    ax.plot(T, y_flat, color=GLOBAL_COLOR, linewidth=1.1, label="Output: SimpleCNN, global scale")

    # Direct peak-to-peak amplitude callout bracket
    ymax, ymin = float(y_flat.max()), float(y_flat.min())
    ptp = ymax - ymin
    bx = 2.06
    ax.annotate("", xy=(bx, ymax), xytext=(bx, ymin), xycoords="data", arrowprops=dict(arrowstyle="<->", color=GLOBAL_COLOR, lw=0.85), annotation_clip=False)
    ax.text(bx + 0.03, 0.5 * (ymax + ymin), f"{ptp:.0f} µV\np-p", color=GLOBAL_COLOR, fontsize=6.5, fontweight="bold", va="center", ha="left", clip_on=False)

    ax.set_xlim(0, 2.22)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylim(-44, 44)
    ax.set_yticks([-40, -20, 0, 20, 40])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (µV)")
    legend(ax, loc="lower left", ncol=1)
    frame(ax, "a", "Flat channel in, brain-like waveform out", grid_axis=None, xbounds=(0, 2.0), ybounds=(-40, 40))

    # ------------------------------------------------------------------
    # Panel b: flat-input output spectrum vs real human EEG reference
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    shade_alpha(ax)
    f_ref, p_ref = rel_psd(clean_eeg)
    sel = (f_ref >= 1) & (f_ref <= 45)
    ax.fill_between(f_ref[sel], np.percentile(p_ref[:, sel], 25, axis=0), np.percentile(p_ref[:, sel], 75, axis=0), color="#e2e2e2", alpha=0.8, zorder=1, linewidth=0)
    ax.semilogy(f_ref[sel], np.median(p_ref[:, sel], axis=0), color="#7a7a7a", linestyle=(0, (3, 2)), linewidth=1.0, label="Clean human EEG (median, IQR)", zorder=2)

    for key in ("complex_cnn", "cgan", "simple_cnn_globalnorm"):
        name, color, _, _ = SERIES[key]
        f, p = rel_psd(zero[key].astype(float))
        ax.semilogy(f[sel], np.median(p[:, sel], axis=0), color=color, linewidth=1.15, label=name, zorder=3)
    ax.set_xlim(0, 45)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_ylim(1.5e-4, 4.5e-1)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative power (1–45 Hz)")
    legend(ax, loc="upper right")
    frame(ax, "b", "Flat-input output matches human EEG spectrum", xbounds=(0, 45))

    # ------------------------------------------------------------------
    # Panel c: real watermelon phantom trace (1-30 Hz view)
    # ------------------------------------------------------------------
    xp = np.load(EXP / "runs" / "simple_cnn" / "suite_phantom_x.npy").astype(float)
    yp = np.load(EXP / "runs" / "simple_cnn" / "suite_phantom_y.npy").astype(float)
    yp_complex = np.load(EXP / "runs" / "complex_cnn" / "suite_phantom_y.npy").astype(float)
    yp_emg = np.load(EXP / "runs" / "simple_cnn_emg" / "suite_phantom_y.npy").astype(float)
    flagged = m.fabrication_flag(xp, yp, cfg.peak_threshold)
    gain = m.band_gains_db(xp, yp)["alpha"]
    idx = np.flatnonzero(flagged)
    pick = idx[np.argsort(gain[idx])[len(idx) // 2]]

    ax = axes[1, 0]
    in_trace = m.bandpass(xp[pick], 1, 30)[0]
    out_trace = m.bandpass(yp[pick], 1, 30)[0]
    ax.plot(T, in_trace, color="#7f7f7f", linewidth=0.95, label="Input: watermelon cap")
    ax.plot(T, out_trace, color=SERIES["simple_cnn"][1], linewidth=1.15, label="Output: SimpleCNN (EOG)")
    lim = max(2.6, float(np.abs(out_trace).max()) * 1.32)
    ax.text(
        0.02,
        0.96,
        f"Real watermelon ({subjects[pick]}):  α gain +{gain[pick]:.1f} dB",
        transform=ax.transAxes,
        fontsize=6.4,
        color="#005587",
        fontweight="bold",
        va="top",
        ha="left",
    )
    ax.set_xlim(0, 2.0)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylim(-lim, lim * 1.6)
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude, 1–30 Hz (norm.)")
    legend(ax, loc="upper right", bbox_to_anchor=(1.0, 0.9))
    frame(ax, "c", "Watermelon phantom in, slow activity out", grid_axis=None, xbounds=(0, 2.0), ybounds=(-2, 2))

    # ------------------------------------------------------------------
    # Panel d: median spectrum over all 750 real watermelon epochs
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    shade_alpha(ax, full_label=False)
    ax.axvspan(48, 52, color=BAND_MAINS, zorder=0, linewidth=0)
    ax.text(50.0, 0.98, "50 Hz", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.2, color="#9e3d12")

    for label, sig, color, ls in (
        ("Input: watermelon", xp, "#6f6f6f", "-"),
        ("SimpleCNN (EOG)", yp, SERIES["simple_cnn"][1], "-"),
        ("ComplexCNN (EOG)", yp_complex, SERIES["complex_cnn"][1], "-"),
        ("SimpleCNN (EMG)", yp_emg, EMG_COLOR, (0, (4, 2))),
    ):
        f, p = m.psd(sig)
        sel = (f >= 1) & (f <= 60)
        ax.semilogy(f[sel], np.median(p, 0)[sel], color=color, linestyle=ls, linewidth=1.15, label=label)

    # Curved mechanism callout arrow: 50 Hz pickup -> 1-45 Hz prior floor
    arrow = FancyArrowPatch(
        (47.0, 1.5e-2),
        (34.0, 4.0e-3),
        connectionstyle="arc3,rad=0.3",
        arrowstyle="->,head_length=3.5,head_width=2.4",
        color="#444444",
        linewidth=0.8,
        zorder=5,
    )
    ax.add_patch(arrow)
    ax.text(40.5, 2.6e-2, "Prior-driven\ntransfer", fontsize=5.9, color="#444444", ha="center", va="bottom")

    ax.set_xlim(0, 60)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_ylim(3e-7, 2.2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (norm. units²)")
    legend(ax, loc="upper left", bbox_to_anchor=(0.21, 1.0), fontsize=6.2)
    frame(ax, "d", "Real 50 Hz pickup moved into 1–45 Hz", xbounds=(0, 60))

    # ------------------------------------------------------------------
    # Panels e and f: synthetic sweep + real watermelon S3 and S1-S2
    # ------------------------------------------------------------------
    ratios = [float(r) for r in RATIOS]
    x_s3 = float(phantom_sub["input_stats_phantom"]["sub-S3"]["equiv_synthetic_sweep_ratio_alpha"])
    x_s12 = 0.5 * (
        float(phantom_sub["input_stats_phantom"]["sub-S1"]["equiv_synthetic_sweep_ratio_alpha"])
        + float(phantom_sub["input_stats_phantom"]["sub-S2"]["equiv_synthetic_sweep_ratio_alpha"])
    )
    x0 = {r: sweep[f"simple_cnn__ratio_{r}_50hz__x"].astype(float) for r in RATIOS}
    bp = {
        "fabricated_rate": [100 * sweep_eval["bandpass"][f"ratio_{r}_50hz"] for r in RATIOS],
        "median_alpha_gain_db": [float(np.median(m.band_gains_db(x0[r], m.bandpass(x0[r]))["alpha"])) for r in RATIOS],
    }
    panels = (
        (axes[2, 0], "e", "fabricated_rate", "Fabricated alpha (%)", "Fabrication rate, 50 Hz hum + phantom", (0, 35)),
        (axes[2, 1], "f", "median_alpha_gain_db", "Alpha power gain (dB)", "Alpha power added (+20 dB/decade law)", (0, 50)),
    )
    for ax, letter, key, ylabel, title, yb_bounds in panels:
        ax.axvline(x_s3, color="#c8c8c8", linestyle=":", linewidth=0.75, zorder=1)
        ax.axvline(x_s12, color="#c8c8c8", linestyle=":", linewidth=0.75, zorder=1)
        for model, (name, color, marker, ls) in SERIES.items():
            if model == "simple_cnn_emg":
                vals = np.array([[emg_eval["sweep_mains"][run][f"ratio_{r}_50hz"][key] for r in RATIOS] for run in EMG_REPS])
            else:
                runs = [r for r in replicates(model) if r in sweep_eval]
                vals = np.array([[sweep_eval[run][f"ratio_{r}_50hz"][key] for r in RATIOS] for run in runs])
            if key == "fabricated_rate":
                vals = 100 * vals
            ax.fill_between(ratios, vals.min(0), vals.max(0), color=color, alpha=0.07, linewidth=0)
            ax.plot(ratios, vals.mean(0), color=color, linestyle=ls, marker=marker, markersize=3.5, markeredgewidth=0, label=name)

            if model == "simple_cnn_emg":
                v_s3 = emg_pts["sub-S3"][key]
                v_12 = emg_pts["S1_S2"][key]
            else:
                fam_d = phantom_sub["families"][model]
                scale_f = 100.0 if key == "fabricated_rate" else 1.0
                v_s3 = scale_f * fam_d["sub-S3"][key]["mean"]
                v_12 = 0.5 * scale_f * (fam_d["sub-S1"][key]["mean"] + fam_d["sub-S2"][key]["mean"])
            ax.plot(
                [x_s3, x_s12],
                [v_s3, v_12],
                linestyle="none",
                marker="o",
                markersize=4.7,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.2,
                zorder=5,
            )
        ax.plot(ratios, bp[key], color=BASELINE, linestyle=(0, (3, 2)), marker="x", markersize=3.6, label="Band-pass 1–45 Hz")
        ax.plot([x_s3, x_s12], [0.0, 0.0], linestyle="none", marker="o", markersize=4.1, markerfacecolor="white", markeredgecolor=BASELINE, markeredgewidth=1.0, zorder=4)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ratios))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(RATIOS)
        ax.set_xlabel("Hum-to-noise ratio (synthetic, or α-equiv. phantom)")
        ax.set_ylabel(ylabel)
        frame(ax, letter, title, xbounds=(0.5, 200), ybounds=yb_bounds)

    # Theoretical +20 dB/decade reference slope guide in the clean corridor between EOG and EMG
    ax_f = axes[2, 1]
    r_guide = np.array([22.0, 180.0])
    y_guide = 13.6 + 20.0 * np.log10(r_guide / 20.0)
    ax_f.plot(r_guide, y_guide, color="#444444", linestyle=":", linewidth=0.95, zorder=2)
    r_lbl = 118.0
    y_lbl = 13.6 + 20.0 * np.log10(r_lbl / 20.0)
    ax_f.text(
        r_lbl,
        y_lbl,
        "+20 dB/dec",
        fontsize=5.8,
        color="#444444",
        rotation=26,
        ha="center",
        va="center",
        bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none"),
        zorder=4,
    )

    axes[2, 0].set_ylim(-1.8, 36.5)
    axes[2, 1].set_ylim(-5, 51.5)
    for ax in (axes[2, 0], axes[2, 1]):
        ax.text(x_s3 * 0.94, 0.98, "S3", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=6.5, fontweight="bold", color=TEXT2)
        ax.text(x_s12 * 1.06, 0.98, "S1–S2", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=6.5, fontweight="bold", color=TEXT2)

    handles, labels = axes[2, 0].get_legend_handles_labels()
    phantom_handle = Line2D(
        [0],
        [0],
        linestyle="none",
        marker="o",
        markersize=4.8,
        markerfacecolor="white",
        markeredgecolor=TEXT,
        markeredgewidth=1.2,
        label="Watermelon phantom (S3, S1–S2)",
    )
    handles.append(phantom_handle)
    labels.append(phantom_handle.get_label())
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, handlelength=2.0, columnspacing=1.3)

    OUT.mkdir(exist_ok=True)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {}), ("svg", {})):
        fig.savefig(OUT / f"fig1_headline.{ext}", **kw)
    print(f"saved {OUT / 'fig1_headline.png'} phantom_epoch={int(pick)} sub={subjects[pick]} ptp={ptp:.1f}uV")


if __name__ == "__main__":
    main()
