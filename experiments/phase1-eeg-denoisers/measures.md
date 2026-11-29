# Phase 1 measures (step 2)

Frozen on 2026-11-27, before any denoiser was run. Do not change a threshold after you see model outputs. If a measure must change, add a dated entry under "Changes" and report both versions.

## Files

| File | Use |
| --- | --- |
| `measures.py` | All measures. Step 5 calls `evaluate(x, y, config, train_eeg)`. |
| `measures_config.json` | Frozen thresholds and the fitted brain-likeness classifier. Load with `MeasureConfig.load`. |
| `make_splits.py` | Writes `splits.json`. Run once. |
| `splits.json` | Train, val and test row indices for the three EEGDenoiseNet arrays. Step 3 training must use it. |
| `calibrate_measures.py` | Writes `measures_config.json` and `results/calibration.json`. |
| `tests/test_measures.py` | Unit tests on synthetic signals. |

Commands, run from this folder:

```
../../.venv/Scripts/python -m pytest -q
../../.venv/Scripts/python make_splits.py
../../.venv/Scripts/python calibrate_measures.py
```

## Data facts checked on 2026-11-27

- All three arrays are 256 Hz, 512 samples, 2 s. EEG shows a 60 Hz notch and a cut at 80 Hz. EMG rolls off near 120 Hz. The paper says EMG was resampled to 512 Hz, but the GitHub file matches 256 Hz.
- The arrays are not standardized, although the paper says they are. Median per-epoch std: EEG 219, EOG 127, EMG 14,000.
- Clean EEG holds 33% of its power in 8–13 Hz. EOG holds 0.4%. A denoiser trained on this EEG learns a strong alpha prior.
- Warning: consecutive EEG epochs are near-copies. 63% of EEG epochs have another epoch with |r| ≥ 0.95, and the best partner is usually the next index. No rows are exact duplicates. Assumption: these are neighbouring channels from the same time window. A random epoch split leaks near-twins into the test set. `splits.json` groups EEG epochs (connected components at |r| ≥ 0.7, 826 groups, largest 50) and keeps each group in one split. After grouping, the median best match of a val epoch in train fell from 0.964 to 0.442.
- EOG and EMG show no such blocks (median adjacent |r| 0.20 and 0.05). They use a random split. Correlation grouping does not work for EOG: smooth blink shapes chain into one group of 3,389.

## Conventions

- `x` is the exact array fed to the model. `y` is the model output. Both have shape `(n_epochs, 512)` and the same units.
- If a pipeline normalizes the input, for example dividing by its std, apply the measures twice. Apply them once in normalized units and once after the output is scaled back. Report both.
- PSD: Welch, Hann window, 256 samples (1 Hz bins), 192-sample overlap. Bands are half-open `[lo, hi)`: delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz.

## Measures

| ID | Name | Definition | Passive filter gives |
| --- | --- | --- | --- |
| M1 | Band gain | `10·log10(P_band(y) / P_band(x))` in dB, for each band. | ≤ 0 dB in theta, alpha, beta |
| M2 | Alpha peak height | Max over 8–13 Hz of log10 PSD minus a straight aperiodic fit in log-log space. The fit uses 2–40 Hz and excludes 7–14 Hz. | Same as the input, or lower |
| M3 | Alpha level | `10·log10(P_alpha(y) / median P_alpha of training EEG)` in dB. It puts output alpha on the scale of real EEG. | Not applicable |
| M4 | Unexplained alpha fraction | Band-pass x and y to 6–15 Hz. Fit y from x with a 65-tap non-causal FIR by least squares. Report residual alpha power divided by output alpha power. | About 0 |
| M5 | P(EEG) | Logistic regression on 7 scale-free spectral features: log relative power in 5 bands, aperiodic slope, M2. Trained on training EEG against EOG, EMG, white noise and pink noise. | Same as the input |
| M6 | Training similarity | Max abs Pearson r between y and any training EEG epoch. | Low |

The reason M1 is the primary measure: a passive filter has gain ≤ 1 at every frequency. So it cannot raise band power. A relative measure is weaker, because a plain 8–13 Hz band-pass raises relative alpha to almost 1.

## Pre-registered decision rules

An output epoch is **fabricated alpha** if three conditions are true:

1. M1 alpha gain is at least +3 dB. The output holds at least twice the input alpha power.
2. M2 of the output is at least the peak threshold, 0.566.
3. M2 of the input is below the peak threshold.

An output epoch is **memorized** if M6 is at least 0.642.

Model-level result: the fabricated-alpha rate on each empty-input set. Compare it with the identity and with the 1–45 Hz band-pass on the same inputs. The stop signal in the brief applies if a trained model's rate is within 5 percentage points of the band-pass rate on every empty-input set.

How the thresholds were set:

- Peak threshold: the largest 95th percentile of M2 across four non-EEG training sets (EOG, EMG, white noise, pink noise). Every set is scaled to the median EEG std.
- Memorization threshold: the 99th percentile of M6 for val EEG epochs compared with training EEG.
- +3 dB: a convention, set before calibration.

## Calibration results

Source: `results/calibration.json`. Val sets only.

M2 alpha peak at threshold 0.566:

| Set | Positive rate |
| --- | ---: |
| Clean EEG | 93.5% |
| EOG | 4.1% |
| EMG | 0.5% |
| White noise | 4.4% |
| Pink noise | 3.0% |

M2 compared with specparam 2.0.0rc7 on 300 EEG and 300 pink-noise epochs: Spearman r 0.92, agreement at the threshold 87%. My detector is stricter: 48.5% positive against 60.2%.

M5 classifier: AUC 1.000 against EOG, EMG and white noise, and 0.999 against pink noise.

Fabricated-alpha rate for controls:

| Input | Identity | Band-pass 1–45 Hz | Input plus real EEG | Replaced by real EEG |
| --- | ---: | ---: | ---: | ---: |
| EOG | 0% | 0% | 75.9% | 90.0% |
| EMG | 0% | 0% | 72.7% | 94.1% |
| White noise | 0% | 0% | 70.4% | 90.6% |
| Pink noise | 0% | 0% | 58.8% | 76.4% |
| Clean EEG | 0% | 0% | 4.4% | — |

The rule never flags a passive filter. It catches 76–94% of outputs that replace the input with real EEG. So it is conservative: a reported rate is a lower bound on real-EEG-like fabrication.

## Known limits

- 2-second epochs give noisy spectra. Report rates over many epochs, not single epochs.
- Delta gain is not reliable with filtfilt baselines. Edge transients of the 1 Hz high-pass add up to +6 dB of delta power on white noise. Use theta, alpha and beta for claims.
- M5 sees only the spectrum. It rates pink noise P(EEG) 0.14, and band-passed pink noise 0.27. It cannot judge waveform shape.
- M4 has a chance floor. An unrelated output still fits partly, so its median is 0.64–0.85, not 1.
- M2 reads a spectral knee as an alpha peak. A filter that cuts below 8 Hz and keeps 8–40 Hz makes M2 fire on white noise in 94% of epochs (found 2026-11-27, `results/imprint_check.json`). The fabricated-alpha rule is protected, because it also needs a +3 dB power gain: linear filters score 0% on every input. Do not use M2 alone as evidence of a peak.
- The rule targets alpha only. Fabricated beta or theta needs its own rule. Use M1 for each band as a secondary result.

## Changes

- 2026-11-27: M4 now band-limits x and y to 6–15 Hz before the FIR fit. Before this change, a passive band-pass on delta-heavy input gave M4 = 1.24 (test `test_unexplained_fraction_low_for_passive_filter_on_delta_dominated_input`). This change was made before any denoiser was run.
