"""Locked-test statistics, as pre-registered in PROTOCOL.md / FROZEN.md."""
import json, glob, os, numpy as np
from scipy.stats import wilcoxon
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
def tf(name):
    fs = sorted(glob.glob(f'{H}/final_{name}_s*.json')); R = [json.load(open(f)) for f in fs]
    assert all(r['sessions'] == R[0]['sessions'] for r in R); return np.mean([r['test_acc'] for r in R], 0), R[0]['sessions'], len(fs)
C = json.load(open(f'{H}/classical_final.json')); out = {}
A = {k: np.array(v['test_acc']) for k, v in C.items()}
for n in ['none', 'ea_rest', 'ea_rest_rc', 'psub_rest', 'ea_task', 'ea_task20']:
    a, sess, k = tf(n); A['TF ' + n] = a; out['seeds ' + n] = k
    assert [list(s) for s in C['TS+LR ea_rest']['sessions']] == [list(s) for s in sess]
rng = np.random.default_rng(0)
for k, v in A.items():
    bs = [rng.choice(v, len(v)).mean() for _ in range(5000)]; out[k] = dict(mean=round(v.mean(), 4), ci95=[round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)])
best_rest = 'TS+LR ea_rest'  # best rest-only classical baseline on dev (0.705), fixed in FROZEN.md
def cmp(a, b):
    d = A[a] - A[b]; return dict(diff=round(d.mean(), 4), wins=int((d > 0).sum()), ties=int((d == 0).sum()), n=len(d), p_one_sided=float(wilcoxon(d, alternative='greater').pvalue) if np.any(d) else 1.0)
out['best_rest_classical_on_dev'] = best_rest
out['PRIMARY a: RC > TF none'] = cmp('TF ea_rest_rc', 'TF none')
out['PRIMARY b: RC > best rest classical'] = cmp('TF ea_rest_rc', best_rest)
out['secondary: RC > TF ea_rest'] = cmp('TF ea_rest_rc', 'TF ea_rest')
out['secondary: RC > TF ea_task'] = cmp('TF ea_rest_rc', 'TF ea_task')
out['frozen best: TF none > best rest classical'] = cmp('TF none', best_rest)
out['TF none > TS+LR ea_task'] = cmp('TF none', 'TS+LR ea_task')
out['TF ea_task > TF none'] = cmp('TF ea_task', 'TF none')
out['TF ea_task20 > TF none'] = cmp('TF ea_task20', 'TF none')
out['TF ea_task20 > TF ea_rest'] = cmp('TF ea_task20', 'TF ea_rest')
json.dump(out, open(f'{H}/final_stats.json', 'w'), indent=1); print(json.dumps(out, indent=1))
