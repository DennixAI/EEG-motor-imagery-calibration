"""Replication: leave-one-person-out on BCI IV-2a with the OpenBMI study's frozen code (imported unchanged).
python run.py [classical|tf|all]"""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('OBMI', f'{HERE}/data/npz')
sys.path.insert(0, os.path.join(HERE, '..', 'openbmi'))
import cdlib as L, train_tf as TT, classical as CL
from scipy.stats import wilcoxon
os.makedirs(f'{HERE}/results', exist_ok=True)
P = list(range(1, 10)); CALIBS = ['none', 'ea_rest', 'ea_task20', 'ea_task']
if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('classical', 'all'):
        t0 = time.time(); data = L.load(P); Cc = {c: CL.session_covs(data, c) for c in CL.CALIBS}; R = {}
        for p in P: R[str(p)] = CL.evaluate([q for q in P if q != p], [p], data, Cc)
        json.dump(R, open(f'{HERE}/results/classical.json', 'w'), indent=1); print(f'classical done {time.time() - t0:.0f}s', flush=True)
        for k in R['1']: print(f'{k:20s} {np.mean([a for p in R for a in R[p][k]["test_acc"]]):.3f}')
    if what in ('tf', 'all'):
        out_f = f'{HERE}/results/tf.json'; R = json.load(open(out_f)) if os.path.exists(out_f) else {}
        for seed in (0, 1, 2):
            for calib in CALIBS:
                for p in P:
                    key = f'{calib}|{seed}|{p}'
                    if key in R: continue
                    others = [q for q in P if q != p]; val = [int(np.random.default_rng(p).choice(others))]
                    R[key] = TT.run([q for q in others if q not in val], val, [p], calib, False, 30, seed, f'2a {calib} s{seed} p{p}')
                    json.dump(R, open(out_f, 'w'))
                print(f'{calib} seed {seed}: {np.mean([a for p in P for a in R[f"{calib}|{seed}|{p}"]["test_acc"]]):.3f}', flush=True)
