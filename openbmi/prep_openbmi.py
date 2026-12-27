"""OpenBMI motor imagery (Lee et al. 2019, GigaDB 100542): 54 people x 2 sessions (different days).
Per session file: two runs (offline 'train', online 'test'), 100 trials each, left/right hand imagery, plus 60 s of rest
before and after each run. Kaggle CPU kernel with internet (each file is ~609 MB; streamed and deleted).
Signal: 62 EEG channels, 0.5-40 Hz zero-phase Butterworth (order 4) at 1000 Hz, then every 8th sample -> 125 Hz.
Trials: 0-4 s after the cue (500 samples). Stored float32 (no overflow).
Output per person and session: obmi_s{SS}_d{D}.npz with
  X (200, 62, 500) trials (run 1 then run 2), y (200,) 0=left 1=right, run (200,) 1/2,
  rest (4, 62, 7500): [run1 pre, run1 post, run2 pre, run2 post], ch (62,).
Usage: python prep_openbmi.py [subject ...] [--sessions=1,2]   (env PREP_OUT, PREP_WORKERS)"""
import os, sys, tempfile, time, urllib.request, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
URL = 'https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542/'
OUT = os.environ.get('PREP_OUT', '/kaggle/working' if os.path.isdir('/kaggle/working') else 'data')
SOS = butter(4, [0.5, 40], btype='band', fs=1000, output='sos'); DEC = 8; WIN = 500

def fetch(url, dest):
    for a in range(5):
        try:
            urllib.request.urlretrieve(url, dest); return dest
        except Exception:
            if a == 4: raise
            time.sleep(2 ** a)

def filt(x):            # (T, C) at 1000 Hz -> (C, T/8) at 125 Hz, float32
    return sosfiltfilt(SOS, x, axis=0)[::DEC].T.astype(np.float32)

def one(arg):
    sub, ses = arg
    try:
        with tempfile.TemporaryDirectory() as d:
            f = fetch(f'{URL}session{ses}/s{sub}/sess{ses:02d}_subj{sub:02d}_EEG_MI.mat', f'{d}/x.mat')
            m = loadmat(f)
        X, y, run, rest, ch = [], [], [], [], None
        for r, key in enumerate(['EEG_MI_train', 'EEG_MI_test'], 1):
            D = m[key][0, 0]; assert int(D['fs'].item()) == 1000
            ch = [c.item() for c in D['chan'][0]]
            x = filt(D['x']); on = D['t'][0].astype(int) // DEC
            lab = {int(np.asarray(v).item()): str(np.asarray(c).item()) for v, c in D['class']}
            yy = np.array([1 if lab[int(v)] == 'right' else 0 for v in D['y_dec'][0]])
            keep = on + WIN <= x.shape[1]
            X.append(np.stack([x[:, o:o + WIN] for o in on[keep]])); y.append(yy[keep]); run.append(np.full(keep.sum(), r))
            for k in ('pre_rest', 'post_rest'):
                rr = filt(D[k]); rest.append(rr[:, :7500] if rr.shape[1] >= 7500 else np.pad(rr, ((0, 0), (0, 7500 - rr.shape[1])), mode='edge'))
        X = np.concatenate(X); assert np.isfinite(X).all()
        np.savez(f'{OUT}/obmi_s{sub:02d}_d{ses}.npz', X=X, y=np.concatenate(y), run=np.concatenate(run), rest=np.stack(rest), ch=np.array(ch))
        return dict(sub=sub, ses=ses, n=len(X), right=int(np.concatenate(y).sum()), max_abs=float(np.abs(X).max()), rest_std=float(np.stack(rest).std()))
    except Exception as e:
        return dict(sub=sub, ses=ses, error=repr(e)[:300])

if __name__ == '__main__':
    subs = [int(a) for a in sys.argv[1:] if not a.startswith('--')] or list(range(1, 55))
    sess = [int(s) for a in sys.argv[1:] if a.startswith('--sessions=') for s in a[11:].split(',')] or [1, 2]
    os.makedirs(OUT, exist_ok=True); jobs = [(s, d) for s in subs for d in sess]; info, t = [], time.time()
    with ProcessPoolExecutor(int(os.environ.get('PREP_WORKERS', 3))) as ex:
        for k, i in enumerate(ex.map(one, jobs)):
            info.append(i); print(f'{k + 1}/{len(jobs)} {time.time() - t:6.0f}s', i, flush=True)
    json.dump(info, open(f'{OUT}/info_obmi.json', 'w'), indent=1)
    bad = [i for i in info if 'error' in i]; print(f'done: {len(info) - len(bad)} ok, {len(bad)} failed', flush=True)
