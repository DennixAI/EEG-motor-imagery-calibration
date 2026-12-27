# Replication (BCI IV-2a) lab log (CET, 25 Dec 2026)

> Record kept as written at the time. For publication, the names of the authors of a third-party method, internal experiment numbers and local file paths were removed or replaced; no design choice, number or time stamp was changed.

- 05:57 PROTOCOL.md written; then data downloaded (752 MB in about a minute) and prepared by prep_bnci.py: 18 sessions, 144 L/R trials each, 72 right; rest = first 60 s of run 0.
- Main-study code used unchanged (sha256 prefixes of the files as run: cdlib.py 6dac217a088e, train_tf.py b260625a00d0, classical.py aac94243a4e4).
- 05:58 Runs started: classical (30 s), transformer (9 people x 4 calibrations x 3 seeds, about 30 min on the Apple GPU).
- 06:31 Done. Transformer (3-seed mean, 18 sessions): none 0.748, ea_rest 0.746, ea_task20 0.770, ea_task 0.780.
  Classical: CSP+LDA none 0.658, ea_rest 0.684, ea_task20 0.702, ea_task 0.721; TS+LR none 0.666, ea_rest 0.676, ea_task20 0.685, ea_task 0.697.
  H1 ea_task20 > none: +2.1 pt, 15/18, p = 0.002 (replicates). H2 ea_task > none: +3.1 pt, p = 0.006 (replicates).
  H3 ea_rest vs none: -0.3 pt, 8/18, p = 0.72 (no gain, as the main study predicted). H4 transformer none > TS+LR ea_rest: +7.2 pt, 12/18, p = 0.004.
  Extra: ea_task20 > ea_rest +2.4 pt, p = 0.005. Transformer none vs CSP+LDA ea_task +2.8 pt, p = 0.17 (not significant here).
  Unlike OpenBMI, rest does help the *classical* models a little here (CSP+LDA +2.6 pt), but not the transformer.
- 06:40-06:57 EXPLORATORY (not pre-registered; `dose.py`): EA on the first k unlabelled trials, 3 seeds, gain over transformer none (18 sessions):
  k = 5: +2.4 pt (14/18, p 0.007); k = 10: +2.2 (14/18, p 0.004); k = 20: +2.1 (15/18, p 0.002); k = 40: +2.3 (14/18, p 0.004); all 144: +3.1 (p 0.006); 60 s rest: -0.3.
  About 20 s of task EEG is already enough. The gain comes from the reference being in the task state, not from its length.
