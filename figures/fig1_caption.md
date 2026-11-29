**Figure 1 | Trained EEG denoisers invent brain-band activity from inputs with no neural source.**
Models were trained on EEGdenoiseNet (leak-free grouped EEG split; three seeds per architecture on the EOG task plus a three-seed `SimpleCNN` control on the broadband EMG task). Panels **a–d** show seed 0; **e–f** show three-seed means with min–max bands and open circles marking real watermelon recordings (`sub-S1`, `sub-S2`, `sub-S3`).
**a,** Flat `0 µV` channel passed through global-scale `SimpleCNN` yields a fixed `59 µV` peak-to-peak waveform (`58–72 µV` across seeds) from learned biases alone.
**b,** Relative `1–45 Hz` spectra of flat-input outputs follow the `1/f` slope and `8–12 Hz` alpha peak of held-out clean human EEG (`median` and `25th–75th` interquartile ribbon).
**c,** Real `2 s` watermelon epoch (per-epoch normalized, band-limited to `1–30 Hz` for display) vs. `SimpleCNN (EOG)` output (`+32.2 dB` alpha gain).
**d,** Median PSD over all `750` watermelon epochs (`S1–S3`): EOG CNNs transfer `50 Hz` mains pickup into a `1/f` `1–45 Hz` spectrum; EMG-trained `SimpleCNN` (dashed) suppresses `50 Hz` as trained yet still synthesizes a `1/f` floor `~15 dB` above input alpha.
**e,** Pre-registered fabricated-alpha rate across synthetic `50 Hz` hum ratios and real watermelons (`S3 ≈ 13.6`, `S1–S2 ≈ 61.5`); `1–45 Hz` band-pass and Wiener filters score `0%`.
**f,** Median alpha power gain follows the theoretical `+20 dB/decade` scaling guide across all models, matching both natural watermelon pickup regimes within `0.1–0.9 dB`.
