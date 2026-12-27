"""Replication statistics, as pre-registered in PROTOCOL.md (one-sided Wilcoxon over the 18 sessions)."""
import json, os, numpy as np
from scipy.stats import wilcoxon
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'); R = json.load(open(f'{H}/tf.json')); C = json.load(open(f'{H}/classical.json'))
P = range(1, 10); A = {}
for c in ['none', 'ea_rest', 'ea_task20', 'ea_task']:
    seeds = sorted({int(k.split('|')[1]) for k in R if k.startswith(c + '|')})
    A['TF ' + c] = np.mean([[a for p in P for a in R[f'{c}|{s}|{p}']['test_acc']] for s in seeds], 0); A['TF ' + c + ' seeds'] = len(seeds)
for k in C['1']: A[k] = np.array([a for p in P for a in C[str(p)][k]['test_acc']])
out = {k: (round(float(v.mean()), 4) if hasattr(v, 'mean') else v) for k, v in A.items()}
def cmp(a, b):
    d = A[a] - A[b]; return dict(diff=round(float(d.mean()), 4), wins=int((d > 0).sum()), ties=int((d == 0).sum()), n=len(d), p_one_sided=float(wilcoxon(d, alternative='greater').pvalue))
out['H1 TF ea_task20 > TF none'] = cmp('TF ea_task20', 'TF none'); out['H2 TF ea_task > TF none'] = cmp('TF ea_task', 'TF none')
out['H3 TF ea_rest > TF none'] = cmp('TF ea_rest', 'TF none'); out['H4 TF none > TS+LR ea_rest'] = cmp('TF none', 'TS+LR ea_rest')
out['extra TF ea_task20 > TF ea_rest'] = cmp('TF ea_task20', 'TF ea_rest'); out['extra TF none > CSP+LDA ea_task'] = cmp('TF none', 'CSP+LDA ea_task')
json.dump(out, open(f'{H}/stats.json', 'w'), indent=1); print(json.dumps(out, indent=1))
