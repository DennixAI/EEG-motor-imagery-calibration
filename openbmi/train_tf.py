"""Transformer runs (PROTOCOL.md). Runs on the Mac (Apple GPU) or a CUDA GPU.
python train_tf.py --calib=ea_rest [--rc] [--folds=0,1,2,3,4] [--epochs=30] [--seed=0] [--final]
--final: train on all 40 development people (4 held out for the epoch), test on the 14 locked people (once, via run_test.sh)."""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cdlib as L
DEV = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
arg = lambda k, d: next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith(f'--{k}=')), d)

def build(data, keys, calib, rc, psub):
    X, y, C, sid = [], [], [], []
    for i, k in enumerate(keys):
        s = data[k]; x = L.calibrate(s, calib, psub); X.append(x); y.append(s['y']); sid.append(np.full(len(x), i))
        if rc: C.append(np.repeat(L.rest_context(s)[None], len(x), 0))
    return np.concatenate(X), np.concatenate(y), (np.concatenate(C) if rc else None), np.concatenate(sid)

def run(train_p, val_p, test_p, calib, rc, epochs, seed, tag):
    torch.manual_seed(seed); np.random.seed(seed); t0 = time.time()
    data = L.load(train_p + val_p + test_p)
    ktr = [k for k in data if k[0] in train_p]; kva = [k for k in data if k[0] in val_p]; kte = sorted(k for k in data if k[0] in test_p)
    psub = L.PSub().fit([data[k]['rest'] for k in ktr]) if calib == 'psub_rest' else None
    Xtr, ytr, Ctr, _ = build(data, ktr, calib, rc, psub); Xva, yva, Cva, _ = build(data, kva, calib, rc, psub); Xte, yte, Cte, ste = build(data, kte, calib, rc, psub)
    sc = float(Xtr.std()); Xtr, Xva, Xte = Xtr / sc, Xva / sc, Xte / sc
    print(f'[{tag}] train {len(Xtr)} val {len(Xva)} test {len(Xte)} trials, {Xtr.shape[1]} ch, prep {time.time() - t0:.0f}s', flush=True)
    net = Net = L.Net(Xtr.shape[1], n_ctx=10 if rc else 0).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-2); steps = epochs * int(np.ceil(len(Xtr) / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=.1); lossf = nn.CrossEntropyLoss(label_smoothing=.1)
    T = lambda a: torch.tensor(a, device=DEV)
    def predict(X, Cx):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 512): out.append(net(T(X[i:i + 512]), T(Cx[i:i + 512]) if rc else None).argmax(1).cpu().numpy())
        return np.concatenate(out)
    hist, best = [], (-1, None, None)
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(len(Xtr)); tl = 0
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]; xb = T(Xtr[b]); xb = xb * (0.8 + 0.4 * torch.rand(len(b), 1, 1, device=DEV)) + 0.05 * torch.randn_like(xb)
            loss = lossf(net(xb, T(Ctr[b]) if rc else None), T(ytr[b])); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(b)
        va = float((predict(Xva, Cva) == yva).mean()); pte = predict(Xte, Cte)
        per = [float((pte[ste == i] == yte[ste == i]).mean()) for i in range(len(kte))]
        hist.append(dict(ep=ep, loss=tl / len(Xtr), val=va, test=float(np.mean(per))))
        if va > best[0]: best = (va, ep, per)
        print(f'[{tag}] ep {ep:2d} loss {tl / len(Xtr):.4f} val {va:.3f} test {np.mean(per):.3f} ({time.time() - t0:.0f}s)', flush=True)
    return dict(sessions=[list(map(int, k)) for k in kte], test_acc=best[2], best_ep=best[1], best_val=best[0], hist=hist, scale=sc)

if __name__ == '__main__':
    calib, rc = arg('calib', 'ea_rest'), '--rc' in sys.argv; epochs, seed = int(arg('epochs', 30)), int(arg('seed', 0))
    sp = L.split(); name = f'{calib}{"_rc" if rc else ""}_s{seed}'; os.makedirs(f'{L.HERE}/results', exist_ok=True)
    if '--final' in sys.argv:
        assert os.path.exists(f'{L.HERE}/TEST_OPENED'), 'run via run_test.sh'
        rng = np.random.default_rng(100 + seed); dev = list(sp['dev']); val = sorted(rng.choice(dev, 4, replace=False).tolist())
        R = run([p for p in dev if p not in val], val, sp['locked'], calib, rc, epochs, seed, f'{name} FINAL')
        json.dump(R, open(f'{L.HERE}/results/final_{name}.json', 'w'), indent=1); print('final mean', np.mean(R['test_acc']))
    else:
        out_f = f'{L.HERE}/results/dev_{name}.json'; res = json.load(open(out_f)) if os.path.exists(out_f) else {}
        for f in [int(x) for x in arg('folds', '0,1,2,3,4').split(',')]:
            test = sp['dev_folds'][f]; pool = [p for p in sp['dev'] if p not in test]
            val = sorted(np.random.default_rng(f).choice(pool, 4, replace=False).tolist())
            res[str(f)] = run([p for p in pool if p not in val], val, test, calib, rc, epochs, seed, f'{name} fold {f}')
            json.dump(res, open(out_f, 'w'), indent=1)
        acc = [a for f in res.values() for a in f['test_acc']]; print(f'{name}: mean session accuracy {np.mean(acc):.3f} over {len(acc)} sessions')
