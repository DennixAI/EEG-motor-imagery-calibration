# Main study (OpenBMI) lab log (all times CET, 25 Dec 2026)

> Record kept as written at the time. For publication, the names of the authors of a third-party method, internal experiment numbers and local file paths were removed or replaced; no design choice, number or time stamp was changed.

- 02:14 Kaggle CPU job `obmi-prep` started: downloads 108 OpenBMI MI sessions (54 people x 2 days, ~66 GB) on Kaggle, filters 0.5-40 Hz, downsamples to 125 Hz, cuts 0-4 s trials and the pre/post rest blocks.
- 02:42 Job complete (1679 s). Every session has 200 trials, 100 right / 100 left. Rest std median 21.5 uV (range 7.9-116; s30 day 2 the noisiest). Trial max |x| median 388 uV, max 5939 uV. No session dropped.
- 02:47 3.3 GB of npz on the Mac. Dev runs started: classical baselines on CPU (`logs/classical_dev.log`), transformer runs on MPS (`logs/tf_dev.log`, `run_dev.sh`).
- Side reading: ResTL (An et al. 2024, arXiv 2405.19346) also calls itself rest-calibrated on OpenBMI (LOSO 86.1 % Conformer). But its "rest" is the 0-3 s pre-cue part of each trial, and it fine-tunes all weights on the target before predicting. Our setting is stricter: a separate 60 s rest block, no test-time weight updates, and a different day as well as a new person.
- 03:00 Classical dev (40 people, 5 folds, 80 unseen sessions; accuracy per session, mean):
  CSP+LDA none 0.584, ea_rest 0.571, ea_task 0.709. TS+LR none 0.685, ea_rest 0.705, ea_task 0.716.
  The best rest-only classical baseline is TS+LR ea_rest at 0.705.
  Cross-day shift, measured as the median Riemannian distance between day-1 and day-2 mean task covariances: none 6.38, ea_rest 5.98 (-6 %), ea_task 3.32 (-48 %).
  So whitening by 60 s of rest removes very little of the day-to-day shift in *task* covariances, while whitening by the task trials themselves removes half. P-Sub's reported 54-74 % cut was measured on rest data, so this result does not carry over to task data.
- 02:57 Transformer, no calibration: 0.767 over 80 sessions. It beats every classical baseline, including ea_task (which sees the test trials).
- Timestamps above corrected at 03:28 to true file times (they had been estimated, not read from the clock).
- 03:41 Transformer dev complete (80 sessions each, one seed): none 0.767, ea_rest 0.758, RC 0.757, psub_rest 0.760, ea_task 0.805.
  Paired against none: RC -1.0 pt (wins 37/80, one-sided p 0.85), ea_rest -0.9 pt (33/80). The rest-conditioned transformer adds nothing over the rest-whitened one (RC - ea_rest = 0.000).
  So the primary hypothesis fails on dev. Rest calibration, in any form (whitening, P-Sub, or context tokens), does not help a transformer on a new person on a new day. Aligning on the session's own unlabelled task trials adds +3.8 pt.
- 03:44 Added one exploratory calibration before freezing: `ea_task20`, Euclidean alignment on only the first 20 unlabelled trials of the session (80 s of task data, about as much data as the 60 s rest). It asks whether the problem is the reference *state* (rest vs task) or the amount of data. Dev runs started for the transformer and, after another job frees the CPU, for the classical models.
- 03:55 FROZEN.md written (its header says 03:57, an estimate; the true time is just before the TEST_OPENED stamp, 03:55:27). Locked test started via run_test.sh, once. FROZEN.md is hashed in TEST_OPENED and is not edited again.
- 03:54 ea_task20 transformer dev: 0.781. Paired: vs none +1.4 pt (47/80, p 0.003); vs ea_rest +2.3 pt (45/80, p 0.006); full ea_task beats it by a further +2.4 pt (55/80).
  psub_rest vs none -0.7 pt (35/80, p 0.88). With about the same amount of data, task trials are a far better reference than rest. The problem is the reference *state*, not the amount of data.
- 04:12 Classical dev rerun with ea_task20 added (the earlier numbers reproduced exactly): CSP+LDA ea_task20 0.637, TS+LR ea_task20 0.699.
  Cross-day shift with ea_task20: 4.60, i.e. -28 % against none (ea_rest -6 %, full ea_task -48 %).
- 04:59 Locked test done (14 people, 28 sessions; transformer accuracies averaged over 3 seeds where stated in FROZEN.md). 95 % bootstrap CIs over sessions:
  Classical: CSP+LDA none 0.573, ea_rest 0.561, ea_task 0.728, ea_task20 0.659; TS+LR none 0.667, ea_rest 0.694 [0.648, 0.739], ea_task 0.715, ea_task20 0.710.
  Transformer: none 0.817 [0.785, 0.848], ea_rest 0.820, RC 0.797 [0.766, 0.829], psub_rest 0.794, ea_task20 0.825, ea_task 0.836 [0.803, 0.869].
  **Primary claim: FAILS.** (a) RC > transformer none: -1.9 pt, RC wins 5/28, p = 0.996. (b) RC > TS+LR ea_rest: +10.4 pt, 25/28, p = 1e-5 (passes, but both were required).
  Secondary: RC < transformer ea_rest (-2.3 pt, 5/28); RC < ea_task (-3.9 pt, 3/28).
  Frozen best zero-calibration model (transformer none) vs the best rest-only classical: +12.3 pt, 26/28, p = 3e-6. It also beats classical task-EA by +10.2 pt (26/28).
  Task-trial alignment helps the transformer on locked people too: ea_task +1.9 pt (21/28, p = 0.003), ea_task20 +0.9 pt (18/28, p = 0.03); ea_task20 vs ea_rest +0.5 pt (p = 0.085).
