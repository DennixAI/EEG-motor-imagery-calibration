"""BCI IV-2a (BNCI 2014-001) -> npz in the OpenBMI study format: obmi_s{SS}_d{D}.npz with X (144, 22, 500), y (1 = right, 0 = left), rest (1, 22, 7500)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
SRC = os.environ.get('BNCI_RAW', f'{HERE}/data/raw'); OUT = os.environ.get('OBMI', f'{HERE}/data/npz'); os.makedirs(OUT, exist_ok=True)
SOS = butter(4, [0.5, 40], 'band', fs=250, output='sos'); info = []
for s in range(1, 10):
    for d, t in [(1, 'T'), (2, 'E')]:
        runs = loadmat(f'{SRC}/A0{s}{t}.mat', squeeze_me=True, struct_as_record=False)['data']; X, y = [], []; rest = None
        for r in runs:
            x = np.nan_to_num(r.X[:, :22].astype(np.float64)).T; x = sosfiltfilt(SOS, x - x.mean(1, keepdims=True), axis=1)[:, ::2]
            if not np.size(r.trial):
                if rest is None: rest = x[:, :7500]          # run 0: eyes open
                continue
            for on, lab in zip(np.atleast_1d(r.trial), np.atleast_1d(r.y)):
                if lab in (1, 2):
                    i0 = int(on) // 2 + 250; X.append(x[:, i0:i0 + 500]); y.append(int(lab == 2))
        X = np.stack(X).astype(np.float32); y = np.array(y)
        assert rest is not None and rest.shape == (22, 7500), (s, t)
        np.savez(f'{OUT}/obmi_s{s:02d}_d{d}.npz', X=X, y=y, rest=rest[None].astype(np.float32), ch=np.arange(22))
        info.append(dict(sub=s, ses=d, n=len(y), right=int(y.sum()), max_abs=float(np.abs(X).max()), rest_std=float(rest.std()))); print(info[-1], flush=True)
json.dump(info, open(f'{OUT}/info.json', 'w'), indent=1)
