# Data

Retrieved 2026-11-26. Each dataset has its own folder. Raw files stay here. They are not source code.

The measures calibration (2026-11-27) and Phase 1 denoiser runs (2026-11-27 to 2026-11-28) read the EEGDenoiseNet arrays (`EEG`, `EOG`, `EMG`) and the three Phantom EEG Dataset watermelon recordings (`sub-S1`, `sub-S2`, `sub-S3`). See `experiments/phase1-eeg-denoisers/measures.md` and `experiments/phase1-eeg-denoisers/results/findings-2026-11-27.md`.

Warning: consecutive EEGDenoiseNet EEG epochs are near-copies (63% have a partner with |r| ≥ 0.95). Do not split EEG epochs at random. Use `experiments/phase1-eeg-denoisers/splits.json`, which keeps correlated groups in one split.

## eegdenoisenet

Source: https://github.com/ncclabsustech/EEGdenoiseNet, branch `master`, folder `data/`.

The repository `LICENSE` file is the MIT License. Copyright 2020 ncclabsustech.

| File | Bytes | Shape | dtype |
| --- | ---: | --- | --- |
| `EEG_all_epochs.npy` | 18,489,424 | (4514, 512) | float64 |
| `EOG_all_epochs.npy` | 13,926,480 | (3400, 512) | float64 |
| `EMG_all_epochs.npy` | 22,929,488 | (5598, 512) | float64 |

The `.mat` copies of the same epochs were not downloaded.

The 512 Hz EEG and EMG copies at https://gin.g-node.org/NCClab/EEGdenoiseNet were not downloaded. The GitHub epochs are the benchmark set.

## physionet-motion-artifact

Source: https://physionet.org/content/motion-artifact/1.0.0/, version 1.0.0.

License: Open Data Commons Attribution License v1.0.

`EEG-csv.zip` is 152,414,032 bytes. SHA-256 `beffc3b2eb094b1b57462681231ce5213363eaea2eae3563788fb78cdc2cad64`. That hash matches `SHA256SUMS.txt`.

`csv/` holds the extracted archive: `Trial1.csv` through `Trial23.csv`, plus `README.txt` and `RECORDS.txt`.

The fNIRS files in the same PhysioNet project were not downloaded. The WFDB `.dat` and `.hea` files were not downloaded. Those WFDB files are derived from this CSV archive.

## bci-iv-2a

Source: BNCI Horizon 2020 dataset 001-2014. This is BCI Competition IV dataset 2a.

Page: https://bnci-horizon-2020.eu/database/data-sets

License stated on that page: Creative Commons Attribution-NoDerivatives 4.0. Licensor: Institute for Knowledge Discovery, Graz University of Technology.

Eighteen files, `A01T.mat` through `A09E.mat`. Total size 779,873,919 bytes. Each file size matched the server `Content-Length` at download.

## phantom-watermelon

Source: The Phantom EEG Dataset, Zenodo record 13341214, version v2. DOI 10.5281/zenodo.13341214. Retrieved 2026-11-28.

License: Creative Commons Attribution 4.0 International.

Content: NeuroScan SynAmps2, 64-channel Ag/AgCl cap on watermelons in a shielded room. There is no neural source. 1000 Hz. More than 1 hour per watermelon. The authors have not yet published the physical units.

`fetch_phantom.py` reads the `BIDS.tar` index with HTTP range requests (cached in `members.json`). It then downloads only the selected files. The full tar is 15.1 GB, md5 `d6e10fc7d108139c1ea8533c193f418f`. That md5 covers the whole tar, so it cannot check single members.

Downloaded: `BIDS/sub-S1` (`eeg.set` 1,183,829,240 bytes) and `BIDS/sub-S2` (`eeg.set` 1,158,558,680 bytes), plus the top-level BIDS files. Each file size matched its tar header.

`BIDS/BIDS/sub-S3/eeg/sub-S3_task-RestingState_eeg.set` (1,386,600,920 bytes, matches its tar header) came from a first, streaming download attempt. Only the `.set` file was saved, without its BIDS sidecars; MNE reads it directly, and `make_phantom.py` includes `sub-S3` alongside `sub-S1` and `sub-S2` (750 epochs total).

## Not downloaded

- Brain-to-Text '25. The brief keeps Phase 2 closed until Phase 1 shows fabrication.
- TriX-EEG code. The repository is https://github.com/Analytics-Everywhere-Lab/TriX-EEG. On 2026-11-26 the `main` git tree had 83 files, all text. It contained no weight files. The tree was not cloned.
