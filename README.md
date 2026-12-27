# EEG motor imagery calibration: rest vs task trials

A motor imagery decoder trained on other people has to be adjusted to each new user, on each new day. This repository tests whether
that adjustment can be made **without any labels**. The main question is whether **one minute of rest EEG** is enough, as rest-based
calibration methods assume. The comparison is with the **first unlabelled trials of the task itself**. All decoders, including a
small transformer trained from scratch, are tested on people they have never seen, recorded on a different day.

Every hypothesis was written down before the data were analysed ([openbmi/PROTOCOL.md](openbmi/PROTOCOL.md)). The final models
were frozen ([openbmi/FROZEN.md](openbmi/FROZEN.md)) and tested once on 14 locked people. The findings were then checked on a second
dataset with the code unchanged ([bci_iv_2a/PROTOCOL.md](bci_iv_2a/PROTOCOL.md)).

## Findings

| | OpenBMI, 14 locked people (28 sessions) | BCI IV-2a, 9 people (18 sessions) |
|---|---|---|
| **1. One minute of rest does not help the decoder**, whether it is used to whiten the signal, through P-Sub, or as tokens the transformer reads | rest tokens −1.9 points vs no calibration (better in 5 of 28 sessions, p = 0.996); **main hypothesis rejected** | rest −0.3 points (p = 0.72) |
| **2. A few unlabelled task trials do help** (Euclidean alignment on the session's first trials) | first 20 trials +0.9 (p = 0.03); all trials +1.9 (p = 0.003) | first 20 trials +2.1 (p = 0.002); all trials +3.1 (p = 0.006); 5 trials already +2.4 (exploratory) |
| **3. A transformer trained from scratch beats classical decoders on new people**, even when it gets no calibration and they do | +12.3 points over tangent space + LR with rest alignment (better in 26 of 28, p = 3 × 10⁻⁶) | +7.2 points (p = 0.004) |

Why rest fails: rest whitening removes only **6 %** of the day-to-day shift in task EEG. Twenty task trials remove **28 %**, and all
trials **48 %**. During imagery, mu and beta power over the motor cortex drop well below their resting level. A reference recorded
at rest therefore describes a different brain state from the one being decoded.

<p align="center"><img src="figures/1_locked_results.png" width="760"></p>

## Background

Motor imagery decoders tell, from EEG, which body part a person imagines moving. They rely on event-related desynchronisation:
mu (8–13 Hz) and beta (13–30 Hz) power falls over the motor cortex opposite the imagined hand [Pfurtscheller & Lopes da Silva 1999].
The signal differs a lot between people and between days, because of head anatomy, cap placement and the person's state. Most
systems therefore record a labelled calibration session for each user.

Two ways to avoid that session:
- **Re-centre each session without labels.** Euclidean alignment (EA) whitens a session by the mean covariance of its own trials, so
  every session looks alike to the decoder [He & Wu 2020]. Riemannian re-centring does the same on the covariance manifold
  [Zanini et al. 2018]. EA also helps deep networks [Xu et al. 2020; Junqueira et al. 2024].
- **Calibrate with rest.** A short rest recording costs the user almost nothing. Resting mu power predicts how well a person will
  control a motor imagery BCI [Blankertz et al. 2010]. P-Sub, a recently proposed rest-only method, projects each session on a
  population subspace and whitens it by the session's rest. It was reported to cut cross-day shift by 54–74 % on rest data.

Rest calibration had not been tested head to head against task-trial alignment on a real decoding task, for new people on a new
day. That comparison is what this repository does.

## Design

```mermaid
flowchart LR
    subgraph D["OpenBMI: 54 people, 2 days each"]
        DEV["40 development people<br/>5-fold cross-validation"]
        LOCK["14 locked people<br/>opened once, at the end"]
    end
    subgraph S["Each new session (no labels)"]
        REST["60 s eyes-open rest<br/>before the first trial"]
        TRIALS["200 trials<br/>imagine left or right hand"]
    end
    REST -->|"EA on rest / P-Sub /<br/>rest context tokens"| CAL["Session calibration"]
    TRIALS -->|"EA on first 20 trials /<br/>on all trials"| CAL
    CAL --> M["Decoder trained on other people<br/>(CSP + LDA, tangent space + LR, transformer)"]
    DEV --> M
    M --> ACC["Accuracy per session<br/>on locked people"]
    LOCK --> ACC
    ACC --> REP["Replication:<br/>BCI IV-2a, same code"]
```

**Data**
- **OpenBMI** [Lee et al. 2019]: 54 people, 2 sessions on different days, 62 channels at 1000 Hz. Each session has 200 trials of
  left vs right hand imagery and 60 s of eyes-open rest before the first run. Split by seed 12, written before any data were read
  ([openbmi/split.json](openbmi/split.json)): 40 development people, 14 locked.
- **BCI Competition IV-2a** [Tangermann et al. 2012]: 9 people, 2 days, 22 channels. Only the left and right hand trials are used
  (144 per session). The rest block is the first 60 s of the eyes-open recording at the start of each session. Tested leave one
  person out.
- Both: 0.5–40 Hz zero-phase band-pass, 125 Hz, trials 0–4 s after the cue.

**Calibrations** (per session, no labels, no weight updates at test time)

| Name | What it does | Data from the new session |
|---|---|---|
| `none` | raw signal | nothing |
| `ea_rest` | Euclidean alignment: whiten by the mean covariance of fifteen 4-s rest segments | 60 s rest |
| `psub_rest` | P-Sub: per band, project on the top 16 eigenvectors of the training sessions' mean rest covariance, then whiten by the session's rest in that subspace | 60 s rest |
| `ea_rest` + rest tokens | the transformer also reads 10 tokens summarising the rest (per-band log-variance per channel, before and after whitening) | 60 s rest |
| `ea_task20` | EA on the first 20 unlabelled trials (80 s of task) | 20 trials |
| `ea_task` | EA on all 200 unlabelled trials (offline upper bound) | 200 trials |

**Classical decoders**
- CSP (6 filters) + LDA [Ramoser et al. 2000].
- Riemannian tangent space + logistic regression [Barachant et al. 2012, 2013], on 8–30 Hz OAS covariances [Chen et al. 2010],
  with [pyRiemann](https://github.com/pyRiemann/pyRiemann).

**Transformer** (144 k parameters, trained from scratch; no pretrained or foundation model)

```mermaid
flowchart LR
    X["EEG trial<br/>62 ch × 500 samples"] --> SP["1×1 conv<br/>62 → 40 spatial filters"]
    SP --> TC["25-tap depthwise<br/>temporal conv"] --> PW["1×1 conv, BatchNorm, ELU"]
    PW --> POOL["avg pool 75, stride 15<br/>→ 29 time tokens"] --> PR["linear → d = 64"]
    CLS["CLS token"] --> ENC
    CTX["optional: 10 rest<br/>context tokens"] -.-> ENC
    PR --> ENC["4 transformer layers<br/>4 heads, pre-norm, dropout 0.3"]
    ENC --> HEAD["CLS → LayerNorm → linear<br/>left / right"]
```

The convolutional front end follows ShallowConvNet [Schirrmeister et al. 2017] and EEG Conformer [Song et al. 2023], with the spatial
step first because it is 38 times faster on an Apple GPU. The attention layers follow Vaswani et al. [2017].
- Training: AdamW [Loshchilov & Hutter 2019], one-cycle learning rate 5 × 10⁻⁴, batch 64, 30 epochs, label smoothing 0.1, random
  amplitude scaling and noise.
- The epoch is chosen on 4 held-out training people, never on test people. One model takes about 3 minutes on an M2 Max.

**Evaluation**
- Score: accuracy per test session (classes are balanced, chance 0.5).
- Development: 5 folds of 8 people.
- Locked test: train on all 40 development people (3 seeds for the main transformer configurations, averaged per session), then test
  once on the 14 locked people.
- Statistics: one-sided Wilcoxon signed-rank tests, paired by session, as pre-registered, with 95 % bootstrap intervals over sessions.

## Results

### Main study: OpenBMI, locked test (14 new people, 28 sessions)

| Decoder | no calibration | EA on 60 s rest | P-Sub on rest | rest tokens | EA on first 20 trials | EA on all trials |
|---|---|---|---|---|---|---|
| CSP + LDA | 0.573 | 0.561 | | | 0.659 | 0.728 |
| Tangent space + LR | 0.667 | 0.694 | | | 0.710 | 0.715 |
| **Transformer** | **0.817** | 0.820 | 0.794 | 0.797 | 0.825 | **0.836** |

Pre-registered tests ([openbmi/results/final_stats.json](openbmi/results/final_stats.json)):

| Test | Difference | Sessions better | p (one-sided) | Result |
|---|---|---|---|---|
| **Main (a):** rest tokens > transformer, no calibration | −1.9 points | 5 of 28 | 0.996 | rejected |
| **Main (b):** rest tokens > tangent space + LR on rest | +10.4 | 25 of 28 | 1 × 10⁻⁵ | passes; the claim needed both |
| Frozen best (transformer, no calibration) > tangent space + LR on rest | +12.3 | 26 of 28 | 3 × 10⁻⁶ | passes |
| Transformer, no calibration > tangent space + LR on all trials | +10.2 | 26 of 28 | 7 × 10⁻⁸ | passes |
| Transformer: EA on all trials > no calibration | +1.9 | 21 of 28 | 0.003 | passes |
| Transformer: EA on first 20 trials > no calibration | +0.9 | 18 of 28 | 0.03 | passes |
| Transformer: EA on first 20 trials > EA on rest | +0.5 | 15 of 28 | 0.085 | not significant |

<p align="center"><img src="figures/2_paired_sessions.png" width="760"></p>

The development folds gave the same picture before the locked test was opened: rest tokens 0.757, no calibration 0.767, EA on the
first 20 trials 0.781, EA on all trials 0.805 (80 sessions, [openbmi/LOG.md](openbmi/LOG.md)).

### Why rest does not help

<p align="center"><img src="figures/3_cross_day_shift.png" width="640"></p>

A calibration helps a decoder to the extent that it makes day 1 and day 2 look alike. On task EEG, rest whitening barely does this.
The task trials themselves do. With about the same amount of data (60 s of rest vs 80 s of task), the task reference removes almost
five times more of the shift.

The EEG shows why. During imagery, 8–30 Hz power over both motor cortices is well below its level at rest (left map). Imagining one
hand lowers mu and beta power mostly over the opposite hemisphere (middle and right maps; C3 sits over the left motor cortex, C4
over the right). That lateral difference is what every decoder here reads.

<p align="center"><img src="figures/6_eeg_maps.png" width="760"></p>
<p align="center"><img src="figures/7_spectra_c3_c4.png" width="720"></p>

The rest block was recorded before the session, with eyes open, so the rest-to-task difference also includes the visual cue,
attention and time. Either way, it is not the state the decoder has to work in.

### Training

<p align="center"><img src="figures/4_training_curves.png" width="760"></p>

All configurations converge within about 15 epochs. The rest-token model reaches the lowest training loss but the lowest accuracy on
the held-out people. That pattern is consistent with it fitting session-specific rest details that do not carry over to new people.
It is an observation, not a tested claim.

### Replication: BCI Competition IV-2a (9 people, 18 sessions, leave one person out)

The four predictions were written before these data were prepared. The main study's code was imported unchanged.

| Prediction | Result | Sessions better | p (one-sided) | |
|---|---|---|---|---|
| H1: EA on first 20 trials > no calibration (transformer) | +2.1 points | 15 of 18 | 0.002 | confirmed |
| H2: EA on all trials > no calibration | +3.1 | 13 of 18 | 0.006 | confirmed |
| H3: EA on rest gives no gain | −0.3 | 8 of 18 | 0.72 | confirmed |
| H4: transformer, no calibration > tangent space + LR on rest | +7.2 (0.748 vs 0.676) | 12 of 18 | 0.004 | confirmed |

<p align="center"><img src="figures/5_replication_bci_iv_2a.png" width="780"></p>

Exploratory, after the replication: aligning on only the first 5 unlabelled trials (about 20 s) gives +2.4 points (p = 0.007). The
gain comes from the reference being in the task state, not from its length. One difference from OpenBMI: here rest alignment gives
the classical models a small gain (CSP + LDA +2.6 points), but still not the transformer.

## What this does and does not show

- **Shown:** for cross-person, cross-day motor imagery, a short rest block is the wrong calibration reference, in every form tested.
  A few unlabelled task trials are a better one, and this replicates across two datasets.
- **Not new:** Euclidean alignment on task trials [He & Wu 2020], its use with deep networks [Xu et al. 2020; Junqueira et al. 2024],
  and deep networks beating CSP-type decoders have all been reported before. The contribution here is the direct, pre-registered
  test of rest calibration against them, on new people and new days, with a replication.
- **Limits.**
  - Two datasets, both with healthy adults in a lab.
  - The OpenBMI locked people happened to be easier than the development people (0.82 vs 0.77 with no calibration); all
    comparisons are paired by session.
  - `ea_task` uses all of a session's trials, which is an offline upper bound; `ea_task20` is the realistic online version.
  - The transformer is compared with classical decoders, not with other deep networks.
  - The rest tokens used a simple per-band summary; a richer rest encoder might do better, but it would have to beat 20
    unlabelled trials.
  - BCI IV-2a has only 9 people.

## Repository layout

```
openbmi/                      main study
  PROTOCOL.md                 hypotheses and design, written before any data were analysed
  FROZEN.md                   final models and tests, fixed before the locked test was opened
  LOG.md                      time-stamped lab log, failures included
  split.json                  development / locked people (seed 12)
  prep_openbmi.py             download and preprocessing (ran as a Kaggle CPU job; about 66 GB of raw files streamed)
  cdlib.py                    data loading, calibrations (EA, P-Sub), rest tokens, the transformer
  classical.py                CSP + LDA and tangent space + LR, and the cross-day shift measure
  train_tf.py                 transformer training and evaluation
  run_dev.sh, run_test.sh     development runs; the one-time locked test
  final_stats.py              pre-registered statistics
  results/                    every development and locked result, with per-epoch training history
bci_iv_2a/                    replication
  PROTOCOL.md, LOG.md
  prep_bnci.py, run.py, stats.py, dose.py (exploratory)
  results/
make_figures.py               draws everything in figures/
figures/
```

The protocols and logs are kept as written at the time. For publication, the names of a third-party method's authors, internal
experiment numbers and local paths were removed; no design choice, number or time stamp changed. Code comments and file paths were
edited the same way, with the logic unchanged, so the code hashes recorded in the logs refer to the files as originally run.

## Reproducing

```bash
pip install -r requirements.txt

# OpenBMI: about 66 GB of raw .mat files are streamed and reduced to about 3.3 GB of trials
cd openbmi && PREP_OUT=data python prep_openbmi.py            # all 54 people, both sessions
bash run_dev.sh                                               # development folds (transformer); python classical.py for the baselines
# the locked test was run once with run_test.sh; it refuses to run again once TEST_OPENED exists

# BCI IV-2a: put A01T.mat ... A09E.mat from http://bnci-horizon-2020.eu/database/data-sets (001-2014) in bci_iv_2a/data/raw
cd ../bci_iv_2a && python prep_bnci.py && python run.py all && python stats.py

# figures (add --eeg to recompute the EEG maps from openbmi/data)
cd .. && python make_figures.py --eeg
```

Hardware: everything except the OpenBMI download ran on a MacBook Pro (M2 Max, Apple GPU through PyTorch MPS). The full OpenBMI
development and locked runs take about 2 hours, and the BCI IV-2a replication about 30 minutes.

## References

- Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920–928.
- Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2013). Classification of covariance matrices using a Riemannian-based kernel for BCI applications. *Neurocomputing*, 112, 172–178.
- Blankertz, B., Sannelli, C., Halder, S., et al. (2010). Neurophysiological predictor of SMR-based BCI performance. *NeuroImage*, 51(4), 1303–1309.
- Chen, Y., Wiesel, A., Eldar, Y. C., & Hero, A. O. (2010). Shrinkage algorithms for MMSE covariance estimation. *IEEE Transactions on Signal Processing*, 58(10), 5016–5029.
- He, H., & Wu, D. (2020). Transfer learning for brain–computer interfaces: A Euclidean space data alignment approach. *IEEE Transactions on Biomedical Engineering*, 67(2), 399–410. doi:10.1109/TBME.2019.2913914
- Junqueira, B., Aristimunha, B., Chevallier, S., & de Camargo, R. Y. (2024). A systematic evaluation of Euclidean alignment with deep learning for EEG decoding. *Journal of Neural Engineering*, 21(3), 036038. doi:10.1088/1741-2552/ad4f18
- Lee, M.-H., Kwon, O.-Y., Kim, Y.-J., et al. (2019). EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy. *GigaScience*, 8(5), giz002.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Pfurtscheller, G., & Lopes da Silva, F. H. (1999). Event-related EEG/MEG synchronization and desynchronization: basic principles. *Clinical Neurophysiology*, 110(11), 1842–1857.
- Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). Optimal spatial filtering of single trial EEG during imagined hand movement. *IEEE Transactions on Rehabilitation Engineering*, 8(4), 441–446.
- Schirrmeister, R. T., Springenberg, J. T., Fiederer, L. D. J., et al. (2017). Deep learning with convolutional neural networks for EEG decoding and visualization. *Human Brain Mapping*, 38(11), 5391–5420.
- Song, Y., Zheng, Q., Liu, B., & Gao, X. (2023). EEG Conformer: convolutional transformer for EEG decoding and visualization. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 31, 710–719.
- Tangermann, M., Müller, K.-R., Aertsen, A., et al. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55.
- Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30.
- Xu, L., Xu, M., Ke, Y., An, X., Liu, S., & Ming, D. (2020). Cross-dataset variability problem in EEG decoding with deep learning. *Frontiers in Human Neuroscience*, 14, 103. doi:10.3389/fnhum.2020.00103
- Zanini, P., Congedo, M., Jutten, C., Said, S., & Berthoumieu, Y. (2018). Transfer learning: a Riemannian geometry framework with applications to brain–computer interfaces. *IEEE Transactions on Biomedical Engineering*, 65(5), 1107–1116.

Software: PyTorch, scikit-learn, pyRiemann, SciPy, MNE-Python [Gramfort et al. 2013, *Frontiers in Neuroscience*, 7, 267] for the
scalp maps. The datasets are not included; download them from their original sources and cite the papers above.
