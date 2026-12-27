"""Classical baselines (PROTOCOL.md): CSP + LDA and Riemannian tangent space + logistic regression on 8-30 Hz
covariances, each with calibration none / ea_rest / ea_task; plus the cross-day shift metric.
python classical.py [--final]   -> results/classical_dev.json (or results/classical_final.json)"""
import json, os, sys, time, warnings
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from pyriemann.estimation import Covariances
from pyriemann.spatialfilters import CSP
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.distance import distance_riemann
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cdlib as L
warnings.filterwarnings('ignore')
MODELS = {'CSP+LDA': lambda: make_pipeline(CSP(nfilter=6, log=True), LDA()),
          'TS+LR': lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000))}
CALIBS = ['none', 'ea_rest', 'ea_task', 'ea_task20']

def session_covs(data, calib):
    out = {}
    for k, s in data.items():
        x = L.bandpass(L.calibrate(s, calib), (8, 30))
        out[k] = Covariances('oas').transform(x.astype(np.float64))
    return out

def evaluate(train_p, test_p, data, Ccache):
    R = {}
    for calib in CALIBS:
        Cv = Ccache[calib]; ktr = [k for k in data if k[0] in train_p]; kte = sorted(k for k in data if k[0] in test_p)
        Xtr = np.concatenate([Cv[k] for k in ktr]); ytr = np.concatenate([data[k]['y'] for k in ktr])
        for m, mk in MODELS.items():
            mdl = mk().fit(Xtr, ytr)
            R[f'{m} {calib}'] = dict(sessions=[list(map(int, k)) for k in kte], test_acc=[float((mdl.predict(Cv[k]) == data[k]['y']).mean()) for k in kte])
    return R

def shift(data, Ccache):
    """Riemannian distance between each person's day-1 and day-2 mean task covariance (trace-normalised)"""
    from pyriemann.utils.mean import mean_riemann
    out = {}
    for calib in CALIBS:
        d = []
        for s in sorted({k[0] for k in data}):
            if (s, 1) in data and (s, 2) in data:
                A, B = [mean_riemann(Ccache[calib][(s, dd)]) for dd in (1, 2)]
                d.append(distance_riemann(A / np.trace(A), B / np.trace(B)))
        out[calib] = dict(median=float(np.median(d)), q25=float(np.percentile(d, 25)), q75=float(np.percentile(d, 75)), n=len(d))
    return out

if __name__ == '__main__':
    sp = L.split(); t0 = time.time()
    if '--final' in sys.argv:
        assert os.path.exists(f'{L.HERE}/TEST_OPENED'), 'run via run_test.sh'
        data = L.load(sp['dev'] + sp['locked']); Cc = {c: session_covs(data, c) for c in CALIBS}
        R = evaluate(sp['dev'], sp['locked'], data, Cc); json.dump(R, open(f'{L.HERE}/results/classical_final.json', 'w'), indent=1)
    else:
        data = L.load(sp['dev']); Cc = {c: session_covs(data, c) for c in CALIBS}; print(f'covariances {time.time() - t0:.0f}s', flush=True)
        R = {'shift': shift(data, Cc), 'folds': {}}
        for f, test in enumerate(sp['dev_folds']):
            R['folds'][str(f)] = evaluate([p for p in sp['dev'] if p not in test], test, data, Cc); print(f'fold {f} done {time.time() - t0:.0f}s', flush=True)
        os.makedirs(f'{L.HERE}/results', exist_ok=True); json.dump(R, open(f'{L.HERE}/results/classical_dev.json', 'w'), indent=1)
        print('cross-day shift (median distance):', {k: round(v['median'], 3) for k, v in R['shift'].items()})
        for key in R['folds']['0']:
            acc = [a for f in R['folds'].values() for a in f[key]['test_acc']]; print(f'{key:20s} {np.mean(acc):.3f} ({len(acc)} sessions)')
    print(f'{time.time() - t0:.0f}s')
