# Replication: does the OpenBMI result replicate on BCI Competition IV-2a? (written 25 Dec 2026, 05:56 CET, before any of these EEG data were prepared or modelled; only run lengths and trial counts were listed)

> Record kept as written at the time. For publication, the names of the authors of a third-party method, internal experiment numbers and local file paths were removed or replaced; no design choice, number or time stamp was changed.

## Why
The main study (OpenBMI) found: (1) a transformer trained from scratch beats classical decoders on new people and new days;
(2) one minute of rest does not help it; (3) Euclidean alignment on the first 20 *unlabelled* task trials of the session does.
The main study's locked set is spent, so a second dataset is the only honest test of (2) and (3).

## Data
BCI Competition IV-2a (BNCI 2014-001): 9 people, 2 sessions on different days, 22 EEG channels at 250 Hz, 4-class motor imagery.
Only left vs right hand trials are used (144 per session). Each session starts with EOG runs; **run 0**, documented as eyes open
with a fixation cross, gives the rest block (first 60 s; every run 0 is at least 80 s). Preparation is the same as in the main study: 0.5–40 Hz,
125 Hz, trials 0–4 s after the cue (2–6 s after trial start).

## Design (frozen from the main study, nothing tuned here)
Leave one person out: train on 7 people, stop early on 1 (chosen by rng(person)), test on both sessions of the held-out person
(18 test sessions in total). Code: the main study's `train_tf.run` and `classical.evaluate`, imported unchanged (hashes in TEST_OPENED-style
header of LOG.md). Transformer seeds 0, 1, 2, with per-session accuracy averaged over seeds.
Calibrations: none, ea_rest, ea_task20, ea_task. Classical: CSP+LDA and TS+LR with the same four.

## Hypotheses (one-sided Wilcoxon over the 18 sessions, paired)
- **H1 (main):** transformer ea_task20 > transformer none.
- **H2:** transformer ea_task > transformer none.
- **H3:** transformer ea_rest > transformer none is **not** expected; it is reported with its p-value. The main study predicts no gain.
- **H4:** transformer none > TS+LR ea_rest.

Small sample: 9 people only. This is a replication check, not a new discovery set.
