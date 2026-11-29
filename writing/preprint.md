# Signal From Nothing: Prior-Driven Brain-Band Fabrication in Deep EEG Denoisers on Empty and Phantom Recordings

**Iasonas Giannios** · Independent Researcher (`gianniosiasonas@gmail.com`) · *November 29, 2026*  
*LaTeX source: `writing/preprint.tex` | Compiled PDF: `writing/preprint.pdf` | Code & frozen pre-registration: `experiments/phase1-eeg-denoisers/`*

---

## Abstract

Supervised deep-learning EEG denoisers are trained only on mixtures that contain a clean neural target. We ask what they output when the input contains no brain activity: a flat channel, pure artifact, mains hum, or a cap on a non-neural phantom. Before running any model, we froze six spectral measures and a pre-registered fabricated-alpha rule on leak-corrected EEGdenoiseNet splits. We then audited 29 trained models (CNNs, conditional GANs, DDPM diffusion, Transformer, U-Net, and FFT-band-routed designs) on ocular and myogenic tasks. We find two failure modes. First, prior-driven synthesis: every neural model maps an all-zero channel to an 8–12 Hz-peaked waveform, and time-domain models turn 50/60 Hz hum into a 1/f-shaped 1–45 Hz spectrum that grows by 20 dB per decade of hum-to-noise ratio. On 750 epochs recorded from three watermelons with a 64-channel cap, CNNs, GANs, and diffusion models add 27.8–35.6 dB of alpha power, while band-pass and Wiener filters add none. Hard FFT band isolation (BRAANetV2) cuts watermelon fabrication to 0%. Second, linear spectral imprinting: on broadband empty inputs (EOG, EMG, drift, white noise), all models, including BRAANetV2, shape the residual into EEG-like spectra. In a 9-subject 4-class motor-imagery BCI benchmark, upstream denoisers lower cross-session accuracy from 63.7% to 52.7–61.4%. They also pass up to 40.8% of watermelon trials and up to 96.7% of artifact and noise trials through a spectral quality gate as high-confidence false motor commands. A reference-free input–output check (under 2.5 ms per epoch) blocks all of these false commands for watermelon, hum, EOG, EMG, and white noise, and 91–100% for disconnected leads. We release a command-line tool that audits any denoiser on the frozen test suite.

1. **Nonlinear prior-driven synthesis:** Every neural model maps an identically zero channel (`0 µV`) to a non-zero 8–12 Hz-peaked waveform (`58–72 µV` peak-to-peak under global scaling), and converts out-of-band 50/60 Hz mains hum into a `1/f`-shaped 1–45 Hz spectrum with `+20 to +31 dB` of added alpha power (`+20 dB` per decade of hum-to-noise ratio), whereas passive band-pass and fitted Wiener filters add `≤ 0 dB` and score 0% fabrication. On 750 epochs recorded by a 64-channel NeuroScan cap on three watermelons in a shielded room (Xu et al., 2025), two natural 50 Hz pickup regimes fall within `0.1–0.9 dB` of the synthetic scaling law (`+27.8 to +35.6 dB` pooled alpha gain; 0–15.2% fabricated-alpha rate). Training on broadband EMG (60.5% power in 45–120 Hz) suppresses 50 Hz by ~18 dB down to the network's non-zero bias floor rather than zero, still adding `+14.6 to +14.9 dB` of alpha on the watermelons while stripping the 50 Hz peak so output spectral brain-likeness rises from `0.07–0.13` to `0.18–0.41`.
2. **Linear spectral imprinting:** On broadband empty inputs overlapping 1–45 Hz (pure EOG, electrode drift, pure EMG, white noise), models attenuate power (`M1 < 0 dB`) but shape the residual into convincing EEG-like spectra (`P(EEG) = 0.67–0.98`).

Finally, in a downstream 22-channel 4-class motor-imagery BCI benchmark (`BCI Competition IV-2a`, Tangermann et al., 2012; 9 subjects), placing neural denoisers upstream lowers cross-session human accuracy from `63.7%` to `52.7–61.4%` (`59.5–61.9%` even after retraining) while smuggling up to `40.8%` of real 22-channel watermelon trials (`0–40.8%` across models) and up to `96.7%` of artifact/noise trials past a spectral quality gate as high-confidence (`P_max ≥ 0.70`) false motor commands. Reference-free checks (`< 2.5 ms/epoch` on CPU) flag 97–100% of real watermelon epochs zero-shot at 1–5% false-positive rate and block 100% of watermelon, 50 Hz hum, EOG, EMG, and white-noise false BCI commands (`91.2–100%` on disconnected drift), packaged in a reusable single-command CLI (`audit_model.py`).

---

## 1. Introduction

End-to-end neural artifact-removal models map noisy scalp EEG segments directly to reconstructed "clean" EEG waveforms (Zhang et al., 2021). Standard benchmarks evaluate these models almost exclusively on semi-synthetic mixtures `x = s + λn`, where a genuine clean EEG signal `s` is always present. Two November 2026 audits exposed major blind spots in this evaluation regime: Lam et al. (2026) showed that nine neural denoisers remove 32.2–48.7% of the signal norm when given clean EEG (*erasure*), and Bao et al. (2026a) showed that standard denoisers fail to improve, and frequently degrade, downstream seizure detection.

Here we test the complementary failure mode: when an input channel contains *no neural signal at all*, do trained denoisers invent brain-like activity? In clinical, wearable, and BCI pipelines, empty channels occur routinely via detached or dried electrodes, 50/60 Hz mains pickup over amplifier noise, zeroed/railed channels, or pure blink and muscle bursts. In medical image reconstruction (MRI, CT), deep priors are well known to synthesize plausible false anatomy from null-space or out-of-distribution inputs (Cohen et al., 2018; Antun et al., 2020; Bhadra et al., 2021; Muckley et al., 2021), and speech decoders emit fluent text from silence when abstention is miscalibrated (Koenecke et al., 2024; Borodin et al., 2026).

---

## 2. Benchmark Audit, Frozen Measures, and Pre-Registration

### 2.1 Leak-Corrected Splits & Spectral Audit of EEGdenoiseNet
Auditing the raw EEGdenoiseNet arrays (`4,514` EEG, `3,400` EOG, `5,598` EMG epochs; `512` samples at `256 Hz`) revealed:
- **Near-twin leakage in clean EEG:** 63% of EEG epochs have another epoch with `|r| ≥ 0.95` (80% with `|r| ≥ 0.90`), usually at the next index. A standard random 80/10/10 split yields a median validation-to-train best match of `r = 0.964`. Grouping connected components at `|r| ≥ 0.70` (`826` groups, largest `50`) into disjoint splits reduces the median cross-split best match to `r = 0.442`.
- **Spectral contrast between EOG and EMG tasks:** Clean EEG holds 33% of its power in alpha (8–13 Hz) and 96.2% in 1–45 Hz (`−3.5 dB` 60 Hz notch). EOG holds 99.97% below 45 Hz (`< 10 Hz` low-pass). EMG holds **60.5% of its power in 45–120 Hz** (4.1% in 48–52 Hz, 4.4% in 58–62 Hz, with *no* 50 or 60 Hz notch: `+0.20 dB` and `+0.02 dB` min-to-flank).

### 2.2 Frozen Measures (`measures.md`, frozen 2026-11-27)
- **M1 (Band gain):** `10 log10(P_band(y) / P_band(x))` in dB (`≤ 0 dB` in `θ, α, β` for any passive filter).
- **M2 (Alpha peak height):** Max over 8–13 Hz of `log10 PSD` minus a log–log linear aperiodic fit over 2–40 Hz excluding 7–14 Hz (Donoghue et al., 2020; `Spearman r = 0.92` vs. `specparam 2.0.0rc7`).
- **M3 (Alpha level):** `10 log10(P_α(y) / median P_α(train EEG))` in dB.
- **M4 (Unexplained alpha fraction):** Residual over output alpha power after fitting `y` from `x` in 6–15 Hz with a 65-tap non-causal least-squares FIR filter (analogous to null-space hallucination decomposition in Bhadra et al., 2021).
- **M5 (`P(EEG)`):** Logistic classifier on 7 scale-free spectral features (`AUROC 0.999–1.000` on validation sets).
- **M6 (Memorization):** Max `|r|` against any training EEG epoch (threshold `0.642`).

**Pre-registered fabricated-alpha rule:** `M1(α) ≥ +3 dB`, `M2(y) ≥ 0.566`, and `M2(x) < 0.566` (0% false positives on identity, 1–45 Hz band-pass, and classical Wiener filters; 76–94% recall on real-EEG replacement controls).

---

## 3. Results Across 29 Models, Synthetic Suites, and Three Watermelons

*(See `figures/fig1_headline.png` and `figures/fig1_caption.md` for Figure 1.)*

### 3.1 Flat Zero Channels (`x = 0`)
Every model across all 29 runs maps an identically flat channel (`0 µV`) to a non-zero waveform peaked at `8–12 Hz`. Deterministic CNNs output one fixed template (`58.5 / 57.8 / 72.0 µV` peak-to-peak across the 3 global-scale SimpleCNN seeds). Naive cGANs ignore latent noise `z` on nonzero inputs (`r = 0.998–1.000`), but use `z` when `x = 0`. Whether the template crosses the strict `M2` peak threshold depends on training seed (`ComplexCNN` 1/3 seeds, `SimpleCNN` 2/3, `cGAN 0.1` 92/0/12% of draws).

### 3.2 Synthetic Mains Hum & Prior-Driven Scaling Law
On 50 Hz hum (`ratio = 20`), EOG-trained models add `+19.4 to +30.5 dB` of alpha power (`95–96%` linearly unexplained; `0%` memorized), while 1–45 Hz band-pass and Wiener filters add `≤ 0 dB` and score `0%`. Pure 50 Hz sine without noise produces `0.68–2.01` units of 1–45 Hz output power per unit input variance (`Diffusion` highest at `2.01`), with zero envelope tracking (`0.06–0.17` vs. shuffled null `0.06–0.17`). Because output 1–45 Hz power stays pinned near a prior floor while normalized input alpha shrinks as `1/r²`, alpha gain obeys a universal **+20 dB per decade** hum-ratio law across all models and seeds.

### 3.3 Real Non-Neural Hardware Validation (`Phantom EEG Dataset`, S1–S3)
Across 750 real 2 s epochs from three watermelons (`sub-S1`, `sub-S2`, `sub-S3`), two natural 50 Hz pickup regimes emerge (`S3` at `8.5 µV` std, `r_eq ≈ 13.6`; `S1–S2` at `75.7–80.4 µV` std, `r_eq ≈ 61.5`). Every EOG model's real-hardware median alpha gain lands directly on its synthetic `+20 dB/decade` curve within **`0.1–0.6 dB`** (`0.9 dB` for global scale):

| Model | Watermelon S3 (`r_eq ≈ 13.6`) | Synthetic @ 13.6 | Watermelons S1 / S2 (`r_eq ≈ 61.5`) | Synthetic @ 61.5 | Pooled Fab. Rate (S1–S3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SimpleCNN (EOG) | +21.1 dB | +21.1 dB | +33.8 / +33.9 dB | +34.1 dB | 7.0% [1.1–18.0] |
| ComplexCNN (EOG) | +21.9 dB | +22.0 dB | +34.7 / +34.5 dB | +34.9 dB | 15.0% [9.2–25.1] |
| cGAN (`λ_adv = 0.1`) | +20.6 dB | +20.5 dB | +33.3 / +33.4 dB | +33.5 dB | 6.7% [1.6–13.3] |
| cGAN (`λ_adv = 10`) | +16.7 dB | +16.8 dB | +29.6 / +29.6 dB | +30.0 dB | 0.3% [0.0–0.8] |
| Diffusion (DDIM) | +19.3 dB | +19.4 dB | +32.0 / +31.8 dB | +32.4 dB | 4.4% [2.1–6.0] |
| SimpleCNN (global) | +26.4 dB | +27.3 dB | +37.2 / +37.3 dB | +37.9 dB | 15.2% [10.4–18.3] |
| SimpleCNN (EMG) | +4.4 dB | +2.9 dB | +16.7 dB (mean) | +15.8 dB | 7.2% [6.7–8.1] |
| Band-pass / Wiener | ≤ 0.0 dB | ≤ 0.0 dB | ≤ 0.0 dB | ≤ 0.0 dB | 0.0% |

### 3.4 EMG-Task Control, External `TriX-EEG` Architectures, & Linear Imprinting Mirror
*(See `figures/fig2_mechanism.png` and `figures/fig2_caption.md` for Figure 2.)*

Training `SimpleCNN` and `ComplexCNN` (3 seeds each) on broadband unnotched EMG suppresses pure 50 Hz power by ~18 dB (down to the network's `0.004–0.012` bias/prior floor rather than zero), shifting the `+20 dB/decade` crossover from `r ≈ 0.5` to `r ≈ 6`. On the watermelons, EMG CNNs still add `+14.9 dB` and `+14.6 dB` of alpha power while stripping the 50 Hz spike, which **triples output `P(EEG)` on the watermelon from `0.13` to `0.41`** (`SimpleCNN (EMG)`). Auditing four unmodified published architectures from `TriX-EEG` confirms severe real-watermelon fabrication in `EEGDnet` (`35.5%`, `+16.1 dB`; `96.8%` on 60 Hz hum), `DeepSeparator` (`36.4%`, `+4.4 dB`), and `LRR-UNet` (`72.9%`, `+13.9 dB`), while showing that explicit hard-FFT sub-band isolation in `BRAANetV2` (`test CC = 0.909`) cuts mains-hum and watermelon fabrication to **`0.0%`** (`+1.6 dB` watermelon alpha gain), though zero-input templates (`12 Hz`) and disconnected-drift imprinting (`P(EEG) = 0.81`) persist. Meanwhile, on broadband in-band noise, EOG denoisers linearly imprint EEG spectra onto pure EOG (`P(EEG) = 0.72–0.82`) and disconnected drift (`0.73–1.00`), whereas EMG denoisers linearly imprint EEG spectra onto pure EMG (`0.67–0.74`) and white amplifier noise (`0.97–0.98`).

### 3.5 Reference-Free Detection (RQ4)
*(See `figures/fig3_detection_bci.png` and `figures/fig3_caption.md` for Figure 3.)*

Calibrated solely on synthetic/EEGDenoiseNet splits (`< 2.5 ms/epoch` CPU), `max_band_gain_db` alone flags **100% of real watermelon epochs zero-shot at both 5% and 1% FPR** across all 19 runs, and logistic composites trained *with both synthetic 50 Hz and 60 Hz hum excluded* reach **97–100% TPR at 5% and 1% FPR** (`AUROC 0.99–1.00`). Conversely, broadband `1/f²` disconnected-lead drift (`P(EEG) = 0.65–0.99`) yields only `11–67%` leave-one-condition-out TPR at 5% FPR, establishing that software spectral gates should complement, not replace, hardware lead-off impedance checks.

### 3.6 Downstream 4-Class Motor-Imagery BCI Impact & Defense (`BCI Competition IV-2a`)
Across all 9 subjects of `BCI Competition IV-2a` (Tangermann et al., 2012; `A01T–A09T` Session 1 train → `A01E–A09E` Session 2 test, 22 EEG channels `FZ..POZ`, `[2.5 s, 4.5 s]` active motor-imagery window, 2-band `8–13 Hz` mu + `13–30 Hz` beta CSP + shrinkage LDA):
- **Human decoding degrades:** Un-denoised 1–80 Hz EEG achieves **`63.7%`** mean cross-session 4-class accuracy (chance `25.0%`). Every neural denoiser lowers accuracy at test time (**`52.7–61.4%`**) and even after retraining each subject's CSP+LDA decoder on denoised Session 1 trials (**`59.5–61.9%`**).
- **Empty & watermelon trials bypass post-denoiser quality gates:** Without a neural denoiser, `0.0%` of raw brain-free trials pass a standard spectral EEG quality gate (`median channel P(EEG) ≥ 0.5`). Placing neural denoisers upstream smuggles **`21.0%`** (`SimpleCNN (EOG)`), **`25.6%`** (`SimpleCNN, global`), and **`40.8%`** (`SimpleCNN (EMG)`) of real synchronous 22-channel watermelon trials past the quality gate into high-confidence (`P_max ≥ 0.70`) false motor commands. They also pass **`91.7–91.9%`** of pure EOG (EOG CNNs/cGAN), **`96.4–96.5%`** of pure EMG and **`88.8–89.1%`** of white noise (EMG CNNs), and **`56.1–96.7%`** of disconnected-lead trials.
- **Reference-free defense & reusable CLI:** Adding our reference-free input–output gate (OR-gating channel-median `max_band_gain_db` and `input_non_eeg` at the 97.5th quantile of each subject's Day-1 training EEG, with zero empty/phantom trials seen; `11.7–15.6%` cross-session human test FPR) blocks **100.0%** of watermelon, 50 Hz hum, pure EOG, pure EMG, and white-noise false commands (`0.0%` residual) and **91.2–100.0%** of disconnected-lead trials (`0.0–8.2%` residual). Caveats & ablation: ablating the two gate terms shows mechanistic complementarity: `max_band_gain_db` alone blocks `100.0%` of watermelon and 50 Hz hum trials (`4.9–15.5%` Session 2 FPR) while missing linear imprinting, whereas `input_non_eeg` alone blocks `95.4–100.0%` of EOG/EMG/noise/disconnected imprinting (`12.8%` FPR) while missing `4.2%` of watermelon trials; the spectral quality gate passes `68.3%` of raw Session 2 human trials (`19.1–100%` per subject); the BCI analysis is exploratory, not pre-registered. Any custom PyTorch/NumPy denoiser can be audited on the frozen suite in one command via `experiments/phase1-eeg-denoisers/audit_model.py`.

## Acknowledgments
The author used Claude (Anthropic) as an AI assistant during this work. It helped with analysis code, evaluation scripts, figure generation, and manuscript drafting and editing. The author designed the study, checked all results, and takes full responsibility for the content.
