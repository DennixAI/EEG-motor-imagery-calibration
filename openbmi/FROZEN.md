# Main study (OpenBMI): frozen before the locked test (25 Dec 2026, 03:57 CET)

> Record kept as written at the time. For publication, the names of the authors of a third-party method, internal experiment numbers and local file paths were removed or replaced; no design choice, number or time stamp was changed.

Development (40 people, 80 unseen sessions, one seed) is complete. The primary hypothesis failed on dev (LOG.md).
As pre-registered, the locked test (14 people, 28 sessions) is still run once.

## Final models
- Trained on all 40 development people (36 for fitting, 4 for early stopping, chosen by rng(100 + seed)), 30 epochs, settings exactly as in development.
- Transformer: none, ea_rest, RC (ea_rest + rest context tokens) and ea_task20, with **3 seeds each** (0, 1, 2); psub_rest and ea_task with seed 0 only.
  Per-session accuracy is averaged over seeds.
- Classical: CSP+LDA and TS+LR × none, ea_rest, ea_task, ea_task20, trained on all 40 development people.

## Tests (one-sided Wilcoxon, paired by session, n = 28)
- **Primary, as pre-registered:** (a) RC > transformer none; (b) RC > TS+LR ea_rest (the best rest-only classical baseline on dev, 0.705).
- Secondary, as pre-registered: RC > transformer ea_rest; RC > transformer ea_task.
- Frozen best zero-calibration model: **transformer none** (dev 0.767; no rest-based input beat it). Test: > TS+LR ea_rest.
- Added after dev, before the test: transformer ea_task20 > transformer none, and > transformer ea_rest.
  Transformer ea_task > transformer none. Transformer none > TS+LR ea_task.
- 95 % bootstrap intervals over sessions for every model.
