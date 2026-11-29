# EEG denoiser fabrication

Do trained EEG denoisers invent brain-like activity from empty input?

This repository holds the code, frozen measures, results, figures, and preprint for the Phase 1 audit of 29 trained EEG denoisers on empty, synthetic, and real watermelon-phantom inputs.

## Layout

| Path | Use |
| --- | --- |
| `experiments/phase1-eeg-denoisers/` | Phase 1 benchmark: frozen measures (`measures.md`), 19 EOG denoiser runs + 6 EMG control runs + 4 external `TriX-EEG` architectures (`29` runs total), synthetic and 3-watermelon phantom suites, RQ4 detectors, downstream `BCI IV-2a` evaluation, reusable `audit_model.py` CLI, and `results/findings-2026-11-27.md`. |
| `data/` | Dataset catalog (`data/README.md`) with sources, licenses, and file sizes. Raw files are not in the repository. |
| `figures/` | Publication figures (`fig1_headline.*`, `fig2_mechanism.*`, `fig3_detection_bci.*`, captions, and `make_*.py` scripts). |
| `writing/` | Phase 1 preprint (`preprint.tex`, `preprint.pdf`, `preprint.md`, `references.bib`). |

## Reproduce

Model weights (`*.pt`), raw datasets, and the generated `.npz` suites are not in the repository. Training logs and metadata for every run are in `experiments/phase1-eeg-denoisers/runs/`.

1. Install Python 3 and the pinned packages: `pip install -r requirements.txt`.
2. Download each dataset into its folder under `data/`, following the sources in `data/README.md`.
3. In `experiments/phase1-eeg-denoisers/`, build the empty-input suites: `python make_suite.py` and `python make_phantom.py`.
4. Run the unit tests: `python -m pytest tests -q`.
5. Audit a denoiser: `python audit_model.py --baseline bandpass`, or `python audit_model.py --callable my_denoiser.py:denoise`.

The full training and evaluation pipeline, script by script, is in the Key Files table of `experiments/phase1-eeg-denoisers/README.md`.

## License

Code is under the MIT License. See `LICENSE`.
