# Main study (OpenBMI): can a transformer use one minute of rest to decode a new person on a new day? (written 25 Dec 2026, 02:10–02:18 CET by file time, before any OpenBMI data was prepared or read; only one file of person 1 was opened to check the format)

> Record kept as written at the time. For publication, the names of the authors of a third-party method, internal experiment numbers and local file paths were removed or replaced; no design choice, number or time stamp was changed.

## Background

P-Sub, a recently proposed rest-only calibration, calibrates each new session with 12–20 s of eyes-open rest and zero task
labels (a population subspace of k = 16 spatial modes, then per-band whitening by the session's own rest covariance). It was
reported to cut cross-day shift by 54–74 %. But on its only decoding test (eyes open vs closed), full-channel Euclidean alignment
was better (AUROC 0.854–0.857 vs 0.826–0.837), so it is open whether rest calibration helps a decoder at all.

## Question

On a real task, in people the model has never seen, on any day: does calibrating with the session's own rest help
a decoder? And can a transformer that *reads* the rest recording (as context tokens, not only as a whitening matrix)
do better than fixed calibration? No labels from the new person, no weight updates at test time.

## Data

OpenBMI (Lee et al. 2019, GigaScience; GigaDB 100542): 54 people, 2 sessions on different days, 62 channels at
1000 Hz, left vs right hand motor imagery. Per session: two runs of 100 trials (offline, then online with feedback),
60 s of rest before and after each run. Prepared by `prep_openbmi.py`: 0.5–40 Hz, 125 Hz, trials 0–4 s after the cue.

**Calibration data:** only the rest block recorded before the first run of the session (60 s), cut into fifteen
4-s segments. Nothing else from the test session is used for calibration, except by the transductive reference
EA-task (below), which is reported separately.

**Split** (`split.json`, seed 12, written before reading data): 14 locked people (opened once, at the end), 40
development people in 5 folds of 8. In each development fold, 4 training people are held out for early stopping.

## Calibrations (all per session, no labels)

| Name | What | Uses |
|---|---|---|
| none | raw µV | nothing |
| ea_rest | Euclidean alignment: whiten by the mean covariance of the rest segments (EA-62, on rest) | rest |
| psub_rest | P-Sub: per band (1–4, 4–8, 8–13, 13–30, 30–40 Hz), project on the top 16 eigenvectors of the training sessions' mean trace-normalised rest covariance, then whiten by the session's rest covariance in that subspace (80 virtual channels) | rest |
| ea_task | Euclidean alignment with the mean covariance of the session's own task trials (He & Wu 2019) | unlabeled task trials: a transductive reference, not zero-calibration |

## Models

1. **Classical baselines:** CSP (6 filters, 8–30 Hz) + LDA; Riemannian tangent space (8–30 Hz covariances) + logistic
   regression. Each with none, ea_rest, ea_task.
2. **Transformer** (trained from scratch, no foundation model): a convolutional patch embedding (spatial conv
   over all channels, a 25-tap temporal conv per feature, pointwise conv, pooling into 29 time tokens; changed at 02:18
   from temporal-then-spatial order, before any result, because it is 38x faster on the Apple GPU), a CLS token, 4 transformer layers (d = 64, 4 heads),
   classification from CLS. Run with none, ea_rest, psub_rest, ea_task inputs.
3. **Rest-conditioned transformer (RC):** the same transformer on ea_rest input, plus 10 context tokens computed from
   the session's rest: for each of the 5 bands, the per-channel log-variance of the rest after ea_rest (spatial
   profile) and before it (absolute level), each 62-vector embedded by a learned linear map. Trial tokens attend to
   the context tokens. Rationale: resting mu/beta power predicts motor-imagery performance (Blankertz et al. 2010),
   so the rest says more about a session than a whitening matrix can.

Training: AdamW, cosine schedule, label smoothing 0.1, amplitude and noise augmentation, 30 epochs, epoch chosen on the
4 held-out training people. One seed in development; final models as stated in FROZEN.md.

## Scores

Accuracy per test session (200 trials, classes balanced), averaged over sessions. Folds and people never mix.

**Secondary (P-Sub shift check):** cross-day shift, i.e. the Riemannian distance between a person's day-1 and day-2
mean task covariances, after each calibration.

## Rules

- The development results choose one RC configuration at most among those listed here; everything is logged in
  LOG.md, failures included.
- **Primary claim (tested once on the locked 14 people, 28 sessions):** RC beats (a) the transformer with no
  calibration and (b) the best classical baseline that uses rest only, in accuracy, paired by session, one-sided
  Wilcoxon p < 0.05 for each.
- **Secondary:** RC vs the transformer on ea_rest (does reading the rest add to whitening by it?), and RC vs ea_task.
- If the primary claim fails on the development folds, the locked test is still run once for the frozen best model,
  and the result is reported as it comes.
