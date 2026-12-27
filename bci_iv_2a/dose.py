"""EXPLORATORY (not pre-registered, added 06:40 after the replication): EA on the first k unlabelled trials, k = 5, 10, 40.
The OpenBMI study code is imported unchanged; only cdlib.calibrate is wrapped here at run time."""
import os, sys, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('OBMI', f'{H}/data/npz'); sys.path.insert(0, os.path.join(H, '..', 'openbmi'))
import cdlib as L, train_tf as TT
_orig = L.calibrate
def calib(sess, how, psub=None):
    if how.startswith('ea_first'): k = int(how[8:]); return L.apply(L.ea_matrix(sess['X'][:k]), sess['X'])
    return _orig(sess, how, psub)
L.calibrate = calib
out_f = f'{H}/results/dose.json'; R = json.load(open(out_f)) if os.path.exists(out_f) else {}
P = list(range(1, 10))
for seed in (0, 1, 2):
    for k in (5, 10, 40):
        c = f'ea_first{k}'
        for p in P:
            key = f'{c}|{seed}|{p}'
            if key in R: continue
            others = [q for q in P if q != p]; val = [int(np.random.default_rng(p).choice(others))]
            R[key] = TT.run([q for q in others if q not in val], val, [p], c, False, 30, seed, f'dose {c} s{seed} p{p}'); json.dump(R, open(out_f, 'w'))
        print(c, seed, np.mean([a for p in P for a in R[f'{c}|{seed}|{p}']['test_acc']]), flush=True)
