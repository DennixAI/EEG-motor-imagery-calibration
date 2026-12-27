"""Draws every figure in figures/ from the stored results (and, for the EEG maps, from the prepared OpenBMI data).

python make_figures.py          # result figures, from openbmi/results and bci_iv_2a/results only
python make_figures.py --eeg    # also the EEG figures; needs the prepared OpenBMI files (env OBMI, default openbmi/data)
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OB, BC, FIG = f'{HERE}/openbmi/results', f'{HERE}/bci_iv_2a/results', f'{HERE}/figures'
os.makedirs(FIG, exist_ok=True)
GREY, REST, TASK, INK, SOFT = '#8a8f98', '#e07b39', '#2a6fdb', '#1d1f24', '#6b7078'
COL = {'none': GREY, 'ea_rest': REST, 'psub_rest': REST, 'ea_rest_rc': REST, 'ea_task20': TASK, 'ea_task': TASK}
NAME = {'none': 'no calibration', 'ea_rest': 'EA on 60 s rest', 'psub_rest': 'P-Sub on 60 s rest',
        'ea_rest_rc': 'rest context tokens (claim)', 'ea_task20': 'EA on first 20 task trials', 'ea_task': 'EA on all task trials'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': SOFT,
                     'axes.labelcolor': INK, 'xtick.color': SOFT, 'ytick.color': SOFT, 'axes.titleweight': 'bold',
                     'axes.titlesize': 11, 'axes.titlelocation': 'left', 'figure.dpi': 110, 'savefig.dpi': 180,
                     'savefig.bbox': 'tight', 'legend.frameon': False})
J = lambda f: json.load(open(f))

def tf_final(name):
    """Per-session locked accuracy of a transformer configuration, mean over its seeds."""
    R = [J(f) for f in sorted(glob.glob(f'{OB}/final_{name}_s*.json'))]
    return np.mean([r['test_acc'] for r in R], 0), R

def boot(v, n=5000, seed=0):
    rng = np.random.default_rng(seed); b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])

# ---------------------------------------------------------------- 1. locked results (OpenBMI)
def fig_locked():
    C = J(f'{OB}/classical_final.json')
    rows = [('Transformer', c, tf_final(c)[0]) for c in ['ea_task', 'ea_task20', 'none', 'ea_rest', 'psub_rest', 'ea_rest_rc']]
    rows += [('Tangent space + LR', c, np.array(C[f'TS+LR {c}']['test_acc'])) for c in ['ea_task', 'ea_task20', 'none', 'ea_rest']]
    rows += [('CSP + LDA', c, np.array(C[f'CSP+LDA {c}']['test_acc'])) for c in ['ea_task', 'ea_task20', 'none', 'ea_rest']]
    fig, ax = plt.subplots(figsize=(8, 6.2)); y, ticks, labels, prev = 0, [], [], None
    for model, c, v in rows:
        if model != prev:
            if prev is not None: y += 0.8
            ax.text(0.452, y - 0.05, model, fontweight='bold', color=INK, va='bottom'); y += 0.55; prev = model
        lo, hi = boot(v); m = v.mean()
        ax.plot([lo, hi], [y, y], color=COL[c], lw=2.2, solid_capstyle='round')
        ax.plot(m, y, 'o', ms=8 if c == 'ea_rest_rc' else 6.5, color=COL[c], mec='white', mew=1.5, zorder=3)
        ax.text(hi + 0.006, y, f'{m:.3f}', va='center', fontsize=9, color=INK, fontweight='bold' if c in ('ea_rest_rc', 'none') and model == 'Transformer' else None)
        ticks.append(y); labels.append(NAME[c]); y += 1
    ax.axvline(0.5, color=SOFT, lw=0.8, ls=':'); ax.text(0.503, y - 0.3, 'chance', color=SOFT, fontsize=8.5)
    ax.set_yticks(ticks, labels); ax.invert_yaxis(); ax.set_xlim(0.45, 0.9); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Accuracy per session, left vs right hand (mean and 95 % bootstrap CI over 28 sessions)')
    ax.set_title('OpenBMI locked test: 14 new people, 2 days each', pad=22)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=k, lw=3) for k in (GREY, REST, TASK)], ['nothing from the new session', 'uses the 60 s rest', 'uses unlabelled task trials'],
              loc='lower right', fontsize=9)
    fig.savefig(f'{FIG}/1_locked_results.png'); plt.close(fig)

# ---------------------------------------------------------------- 2. per-session pairs (OpenBMI)
def fig_pairs():
    C = J(f'{OB}/classical_final.json'); none, _ = tf_final('none'); rc, _ = tf_final('ea_rest_rc'); ts = np.array(C['TS+LR ea_rest']['test_acc'])
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.4))
    for ax, (x, y, xl, yl, t) in zip(axs, [(none, rc, 'Transformer, no calibration', 'Transformer + rest context tokens',
                                            'Rest tokens vs nothing: better in only 5 of 28'),
                                           (ts, none, 'Tangent space + LR, EA on rest', 'Transformer, no calibration',
                                            'Transformer vs classical: better in 26 of 28')]):
        ax.plot([0.4, 1], [0.4, 1], color=SOFT, lw=0.8, ls='--'); win = y > x
        ax.scatter(x[win], y[win], s=34, color=TASK, edgecolor='white', lw=0.8, zorder=3, label=f'y-axis model better ({win.sum()})')
        ax.scatter(x[~win], y[~win], s=34, color=REST, edgecolor='white', lw=0.8, zorder=3, label=f'not better ({(~win).sum()})')
        ax.set_xlim(0.4, 1); ax.set_ylim(0.4, 1); ax.set_aspect('equal'); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(t)
        d = (y - x).mean() * 100; ax.text(0.97, 0.43, f'mean difference {d:+.1f} points', ha='right', fontsize=9, color=INK); ax.legend(loc='upper left', fontsize=8.5)
    fig.suptitle('Each dot is one locked session (accuracy over 200 trials)', x=0.01, ha='left', fontsize=9.5, color=SOFT, y=0.995)
    fig.tight_layout(); fig.savefig(f'{FIG}/2_paired_sessions.png'); plt.close(fig)

# ---------------------------------------------------------------- 3. why rest fails: cross-day shift (OpenBMI dev)
def fig_shift():
    S = J(f'{OB}/classical_dev.json')['shift']; order = ['none', 'ea_rest', 'ea_task20', 'ea_task']
    lab = ['no calibration', 'EA on 60 s rest', 'EA on first 20\ntask trials (80 s)', 'EA on all\n200 task trials']
    fig, ax = plt.subplots(figsize=(7.4, 3.6)); base = S['none']['median']
    for i, c in enumerate(order):
        m, q1, q3 = S[c]['median'], S[c]['q25'], S[c]['q75']
        ax.bar(i, m, width=0.58, color=COL[c], edgecolor='white'); ax.plot([i, i], [q1, q3], color=INK, lw=1.2)
        ax.text(i, q3 + 0.15, f'{m:.2f}' + ('' if c == 'none' else f'\n({(m / base - 1) * 100:+.0f} %)'), ha='center', va='bottom', fontsize=9, color=INK)
    ax.set_xticks(range(4), lab); ax.set_ylim(0, 9.5); ax.set_ylabel('Day-1 to day-2 distance\n(Riemannian, median and IQR)')
    ax.set_title('Rest barely reduces the day-to-day shift of task EEG; task trials do')
    ax.text(0, -0.27, '40 development people. Distance between each person\'s mean 8-30 Hz task covariance on day 1 and on day 2.',
            transform=ax.transAxes, fontsize=8.5, color=SOFT)
    fig.savefig(f'{FIG}/3_cross_day_shift.png'); plt.close(fig)

# ---------------------------------------------------------------- 4. training curves (OpenBMI final models)
def fig_training():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    styles = {'none': (GREY, '-'), 'ea_rest': (REST, '--'), 'ea_rest_rc': (REST, '-'), 'ea_task20': (TASK, '-')}
    for c, (col, ls) in styles.items():
        _, R = tf_final(c); L = np.array([[h['loss'] for h in r['hist']] for r in R]); V = np.array([[h['val'] for h in r['hist']] for r in R]); ep = np.arange(1, L.shape[1] + 1)
        for ax, M in zip(axs, (L, V)):
            ax.fill_between(ep, M.min(0), M.max(0), color=col, alpha=0.15, lw=0); ax.plot(ep, M.mean(0), color=col, ls=ls, lw=1.8, label=NAME[c])
        be = np.mean([r['best_ep'] + 1 for r in R]); axs[1].plot(be, np.interp(be, ep, V.mean(0)), 'o', color=col, mec='white', ms=6)
    axs[0].set_title('Training loss (cross-entropy, label smoothing 0.1)'); axs[0].set_xlabel('Epoch'); axs[0].set_ylabel('Loss')
    axs[1].set_title('Accuracy on 4 held-out training people'); axs[1].set_xlabel('Epoch'); axs[1].set_ylabel('Accuracy'); axs[1].axhline(0.5, color=SOFT, ls=':', lw=0.8)
    axs[1].legend(loc='lower right', bbox_to_anchor=(1, 0.06), fontsize=8.5)
    fig.text(0.01, -0.04, 'Final OpenBMI models, trained on 36 development people. Line = mean of 3 seeds, band = min to max. '
             'Dots = mean epoch chosen on the held-out people (the locked people were never used for this).', fontsize=8.5, color=SOFT)
    fig.tight_layout(); fig.savefig(f'{FIG}/4_training_curves.png'); plt.close(fig)

# ---------------------------------------------------------------- 5. replication (BCI IV-2a)
def fig_replication():
    S = J(f'{BC}/stats.json'); D = J(f'{BC}/dose_stats.json'); cal = ['none', 'ea_rest', 'ea_task20', 'ea_task']
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4), gridspec_kw={'width_ratios': [1.25, 1]})
    ax = axs[0]; w = 0.2
    for j, c in enumerate(cal):
        vals = [S[f'TF {c}'], S[f'TS+LR {c}'], S[f'CSP+LDA {c}']]
        b = ax.bar(np.arange(3) + (j - 1.5) * w, vals, w * 0.92, color=COL[c], alpha=1 if c != 'ea_task' else 0.6, label=NAME[c], edgecolor='white')
        for x, v in zip(np.arange(3) + (j - 1.5) * w, vals): ax.text(x, v + 0.004, f'{v:.2f}', ha='center', fontsize=7.5, color=INK, rotation=90, va='bottom')
    ax.set_xticks(range(3), ['Transformer', 'Tangent space + LR', 'CSP + LDA']); ax.set_ylim(0.5, 0.86); ax.set_ylabel('Accuracy (18 test sessions)')
    ax.set_title('Same code, second dataset'); ax.legend(fontsize=8, loc='upper right', ncol=2)
    ax = axs[1]; ks = [5, 10, 20, 40, 144]; keys = ['ea_first5', 'ea_first10', 'ea_task20', 'ea_first40', 'ea_task']
    g = [D[k]['gain'] for k in keys]; ax.plot(ks, g, '-o', color=TASK, mec='white', ms=7, lw=2)
    for k, v in zip(ks, g): ax.text(k, v + 0.18, f'{v:+.1f}', ha='center', fontsize=8.5, color=INK)
    ax.axhline(0, color=SOFT, lw=0.8); ax.axhline(D['ea_rest']['gain'], color=REST, lw=1.8, ls='--')
    ax.text(5, D['ea_rest']['gain'] - 0.45, f'EA on 60 s rest: {D["ea_rest"]["gain"]:+.1f}', color=REST, fontsize=9)
    ax.set_xscale('log'); ax.set_xticks(ks, ['5', '10', '20', '40', 'all\n144']); ax.minorticks_off(); ax.set_ylim(-1.2, 4)
    ax.set_xlabel('Unlabelled task trials used for alignment'); ax.set_ylabel('Gain over no calibration (points)')
    ax.set_title('How many task trials? About 5 are enough')
    fig.text(0.01, -0.05, 'BCI Competition IV-2a, 9 people x 2 days, leave one person out; transformer = mean of 3 seeds. '
             'Right panel is exploratory (decided after the pre-registered test).', fontsize=8.5, color=SOFT)
    fig.tight_layout(); fig.savefig(f'{FIG}/5_replication_bci_iv_2a.png'); plt.close(fig)

# ---------------------------------------------------------------- 6-7. what the EEG looks like (OpenBMI, all people)
def eeg_summary():
    from scipy.signal import welch
    data = os.environ.get('OBMI', f'{HERE}/openbmi/data'); cache = f'{data}/eeg_summary.npz'
    if os.path.exists(cache): return dict(np.load(cache))
    L_, R_, Rs, ch = [], [], [], None
    for f in sorted(glob.glob(f'{data}/obmi_s*_d*.npz')):
        z = np.load(f); X, y = z['X'].astype(np.float64), z['y']; ch = [str(c) for c in z['ch']]
        fr, P = welch(X, fs=125, nperseg=250, axis=-1)                                # trials (200, 62, F)
        seg = z['rest'][0].astype(np.float64).reshape(62, 15, 500).transpose(1, 0, 2)  # pre-session rest, fifteen 4-s pieces
        _, Pr = welch(seg, fs=125, nperseg=250, axis=-1)
        L_.append(np.log10(P[y == 0]).mean(0)); R_.append(np.log10(P[y == 1]).mean(0)); Rs.append(np.log10(Pr).mean(0)); print(os.path.basename(f), flush=True)
    out = dict(f=fr, left=np.array(L_), right=np.array(R_), rest=np.array(Rs), ch=np.array(ch)); np.savez(cache, **out); return out

def fig_eeg():
    import mne
    S = eeg_summary(); f, ch = S['f'], [str(c) for c in S['ch']]
    info = mne.create_info(ch, 125, 'eeg'); info.set_montage(mne.channels.make_standard_montage('standard_1005'))  # all 62 OpenBMI sites are in it
    band = lambda A, lo, hi: A[..., (f >= lo) & (f < hi)].mean(-1)                    # mean log10 power in a band
    task = (S['left'] + S['right']) / 2
    maps = [(10 * (band(task, 8, 30) - band(S['rest'], 8, 30)).mean(0), 'Imagery minus rest\n8-30 Hz (dB)', 'RdBu_r'),
            (10 * (band(S['left'], 8, 13) - band(S['right'], 8, 13)).mean(0), 'Left minus right hand\nmu, 8-13 Hz (dB)', 'RdBu_r'),
            (10 * (band(S['left'], 13, 30) - band(S['right'], 13, 30)).mean(0), 'Left minus right hand\nbeta, 13-30 Hz (dB)', 'RdBu_r')]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1))
    for ax, (v, t, cm) in zip(axs, maps):
        lim = np.abs(v).max(); im, _ = mne.viz.plot_topomap(v, info, axes=ax, show=False, cmap=cm, vlim=(-lim, lim), contours=4,
                                                           names=[c if c in ('C3', 'C4', 'Cz') else '' for c in ch], sensors=True)
        ax.set_title(t, fontsize=10, loc='center'); cb = fig.colorbar(im, ax=ax, shrink=0.65, pad=0.02); cb.ax.tick_params(labelsize=8)
    fig.text(0.01, 0.08, f'OpenBMI, all {len(S["left"])} sessions (54 people x 2 days); 0-4 s after the cue vs the 60 s rest before the session. '
             'Blue = less power in the first condition named. Head seen from above, nose up.', fontsize=8.5, color=SOFT)
    fig.savefig(f'{FIG}/6_eeg_maps.png'); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True); m = (f >= 2) & (f <= 40)
    for ax, c in zip(axs, ['C3', 'C4']):
        i = ch.index(c)
        for A, col, lab in [(S['rest'], GREY, 'rest (before the session)'), (S['left'], REST, 'left hand imagery'), (S['right'], TASK, 'right hand imagery')]:
            ax.plot(f[m], 10 * A[:, i, m].mean(0), color=col, lw=1.8, label=lab)
        ax.axvspan(8, 13, color='#f1f2f4', zorder=0)
        side = 'left' if c == 'C3' else 'right'
        ax.set_title(f'{c}, over the {side} motor cortex'); ax.set_xlabel('Frequency (Hz)')
    axs[0].set_ylabel('Power (dB re 1 µV²/Hz)'); axs[1].legend(fontsize=8.5, loc='upper right')
    for ax in axs: ax.text(10.5, ax.get_ylim()[0] + 0.6, 'mu', ha='center', fontsize=8.5, color=SOFT)
    fig.text(0.01, -0.04, 'Mean spectrum over all 108 sessions. Imagining one hand lowers mu/beta power mostly over the opposite hemisphere; '
             'rest has far more mu power than either task condition.', fontsize=8.5, color=SOFT)
    fig.tight_layout(); fig.savefig(f'{FIG}/7_spectra_c3_c4.png'); plt.close(fig)

if __name__ == '__main__':
    fig_locked(); fig_pairs(); fig_shift(); fig_training(); fig_replication()
    if '--eeg' in sys.argv: fig_eeg()
    print('figures written to', FIG)
