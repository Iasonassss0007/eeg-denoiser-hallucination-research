# Phase 1: EEG Denoiser Empty-Input & Phantom Fabrication Audit

Do trained deep-learning EEG artifact-removal models invent brain-band activity when given input with **no neural source**?

This directory holds the frozen pre-registration (`measures.md`), leak-corrected benchmark splits (`splits.json`), synthetic and real watermelon phantom empty-input suites (`suite/`), model training and evaluation scripts, reference-free runtime detectors (`detector.py`), downstream motor-imagery BCI evaluation (`bci_eval.py`), and a single-command audit CLI (`audit_model.py`) that you can run on your own model.

---

## Quick Start: Audit Your Own EEG Denoiser

Any Python function `denoise(x) -> y` accepting a `(N, 512)` array of 2-second segments at `256 Hz` can be audited in one command:

```powershell
# 1. Verify the passive 1-45 Hz Butterworth baseline (scores 0% fabrication everywhere):
..\..\.venv\Scripts\python.exe audit_model.py --baseline bandpass

# 2. Score any saved checkpoint run in runs/:
..\..\.venv\Scripts\python.exe audit_model.py --saved-run simple_cnn
..\..\.venv\Scripts\python.exe audit_model.py --saved-run simple_cnn_emg

# 3. Audit your own Python callable (module:fn or path/to/file.py:fn):
..\..\.venv\Scripts\python.exe audit_model.py --callable my_denoiser.py:denoise --norm per-epoch --json my_report.json
```

`audit_model.py` tests:
1. **Identically zero input (`x = 0`):** checks whether network biases/priors emit a non-zero 8–12 Hz template waveform (`58–72 µV` peak-to-peak in global-scale CNNs).
2. **Synthetic empty-input suite (`suite/suite.npz`):** 50 Hz & 60 Hz mains hum, `1/f²` disconnected-electrode drift, white amplifier noise, pink `1/f` noise, held-out pure EMG, and sample-shuffled EEG.
3. **Real non-neural hardware phantom (`suite/phantom.npz`):** 750 2-second epochs from three watermelons (`sub-S1`, `sub-S2`, `sub-S3`) recorded with a 64-channel NeuroScan SynAmps2 cap inside a shielded room.
4. **Reference-free runtime detector:** flags nonlinear band-power synthesis (`max_band_gain_db`) calibrated strictly against real EEG negatives at 5% FPR.

---

## Key Files

| File | Purpose |
| --- | --- |
| `measures.md`, `measures.py`, `measures_config.json` | Six frozen spectral/explainability/memorization measures (`M1–M6`) and pre-registered thresholds (frozen 2026-11-27 before running any model). |
| `make_splits.py`, `splits.json` | Leak-corrected connected-component EEG split (`|r| ≥ 0.7`, 826 groups; drops cross-split twin match from `r = 0.964` to `0.442`). |
| `models.py`, `train_eog.py`, `train_cgan.py`, `train_diffusion.py`, `train_eog_globalnorm.py`, `train_seeds.py` | 19 EOG-task runs across SimpleCNN, ComplexCNN, cGAN (`λ_adv ∈ {0.1, 1, 10}`), conditional DDPM (50-step DDIM), and global-scale SimpleCNN (3 seeds per main family). |
| `train_emg.py`, `emg_eval.py` | 6 EMG-task control runs (`SimpleCNN`, `ComplexCNN`, 3 seeds each) testing models explicitly trained to suppress 45–120 Hz artifact. |
| `make_suite.py`, `run_suite.py`, `evaluate_holdout.py` | Synthetic empty-input suite generation, inference, and pre-registered evaluation (`results/suite_eval.json`). |
| `make_phantom.py`, `phantom_run.py`, `phantom_eval.py` | Three-watermelon real hardware phantom extraction (`S1–S3`, 750 epochs) and evaluation (`results/phantom_eval.json`, `results/phantom_per_subject.json`). |
| `detector.py`, `detector_eval.py`, `phantom_detector_eval.py` | Reference-free fabrication detectors on synthetic suites (`results/detector_eval.json`) and zero-shot watermelon transfer (`results/phantom_detector_eval.json`). |
| `bci_prep.py`, `bci_denoise_run.py`, `bci_eval.py` | Downstream 4-class motor-imagery BCI evaluation (`BCI Competition IV-2a`, 9 subjects, 22 channels) on real human sessions vs. synchronous 22-channel watermelon and failure inputs (`results/bci/eval.json`). |
| `audit_model.py` | Standalone CLI and Python API to audit any 256 Hz EEG denoiser. |
| `results/findings-2026-11-27.md` | Full narrative log of pre-registered and exploratory results. |

---

## Running Unit Tests

```powershell
..\..\.venv\Scripts\python.exe -m pytest tests -q
```
