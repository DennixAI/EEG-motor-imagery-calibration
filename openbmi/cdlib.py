"""Shared code for the OpenBMI study (PROTOCOL.md): data, label-free session calibrations, rest context, the transformer."""
import glob, json, os
import numpy as np
from scipy.signal import butter, sosfiltfilt
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('OBMI', f'{HERE}/data')   # folder of obmi_s{SS}_d{D}.npz files (prep_openbmi.py)
FS = 125
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
_SOS = {b: butter(4, b, btype='band', fs=FS, output='sos') for b in BANDS + [(8, 30)]}

def split(): return json.load(open(f'{HERE}/split.json'))

def load(people):
    """{(sub, day): dict(X (200,62,500) f32, y, rest (62, 7500) pre-session rest)}"""
    out = {}
    for s in people:
        for d in (1, 2):
            f = f'{DATA}/obmi_s{s:02d}_d{d}.npz'
            if not os.path.exists(f): continue
            z = np.load(f); out[(s, d)] = dict(X=z['X'].astype(np.float32), y=z['y'].astype(np.int64), rest=z['rest'][0].astype(np.float32))
    return out

def bandpass(x, b): return sosfiltfilt(_SOS[b], x, axis=-1).astype(np.float32)

def segments(rest, n=15, T=500): return np.stack([rest[:, i * T:(i + 1) * T] for i in range(n)])

def covs(X):
    X = X - X.mean(-1, keepdims=True); return np.einsum('nct,ndt->ncd', X, X) / X.shape[-1]

def invsqrt(R, reg=1e-3):
    C = R.shape[0]; R = R + reg * np.trace(R) / C * np.eye(C); w, V = np.linalg.eigh(R)
    return (V / np.sqrt(w)) @ V.T

def ea_matrix(seg_or_trials): return invsqrt(covs(seg_or_trials).mean(0))

def apply(W, X): return np.einsum('cd,ndt->nct', W, X).astype(np.float32)

class PSub:
    """P-Sub (population-subspace rest whitening): per band, population basis of the top-k eigenvectors of the training sessions' mean
    trace-normalised rest covariance; each session whitened by its own rest covariance in that subspace."""
    def __init__(self, k=16): self.k = k
    def fit(self, rests):
        self.W = {}
        for b in BANDS:
            M = np.mean([(lambda C: C / np.trace(C))(covs(bandpass(segments(r), b)).mean(0)) for r in rests], 0)
            w, V = np.linalg.eigh(M); self.W[b] = V[:, ::-1][:, :self.k]
        return self
    def transform(self, X, rest):
        out = []
        for b in BANDS:
            Wb = self.W[b]; seg = bandpass(segments(rest), b)
            M = invsqrt(Wb.T @ covs(seg).mean(0) @ Wb)
            out.append(np.einsum('kc,nct->nkt', M @ Wb.T, bandpass(X, b)))
        return np.concatenate(out, 1).astype(np.float32)          # (n, 5k, T)

def calibrate(sess, how, psub=None):
    """sess: dict(X, rest) -> calibrated trials"""
    X, rest = sess['X'], sess['rest']
    if how == 'none': return X
    if how == 'ea_rest': return apply(ea_matrix(segments(rest)), X)
    if how == 'ea_task': return apply(ea_matrix(X), X)
    if how == 'ea_task20': return apply(ea_matrix(X[:20]), X)  # added 03:44 after dev: first 20 unlabelled trials only (online case)
    if how == 'psub_rest': return psub.transform(X, rest)
    raise ValueError(how)

def rest_context(sess):
    """(10, 62): per band, log-variance per channel of the rest after ea_rest, and before it"""
    seg = segments(sess['rest']); W = ea_matrix(seg); f = []
    for b in BANDS:
        sb = bandpass(seg, b); f.append(np.log(apply(W, sb).var(-1).mean(0) + 1e-6)); f.append(np.log(sb.var(-1).mean(0) + 1e-6))
    return np.stack(f).astype(np.float32)

# ---------------- transformer ----------------
import torch, torch.nn as nn

class Net(nn.Module):
    def __init__(self, C, T=500, n_ctx=0, ctx_dim=62, d=64, F=40, layers=4, heads=4, drop=0.3):
        super().__init__()
        # spatial mixing over all channels, then a 25-tap temporal filter per feature, then pointwise mixing
        # (same family as Conformer's temporal-then-spatial conv, 38x faster on the Apple GPU)
        self.embed = nn.Sequential(nn.Conv1d(C, F, 1), nn.Conv1d(F, F, 25, padding=12, groups=F), nn.Conv1d(F, F, 1), nn.BatchNorm1d(F), nn.ELU(),
                                   nn.AvgPool1d(75, 15), nn.Dropout(drop))
        n_tok = (T - 75) // 15 + 1; self.proj = nn.Linear(F, d); self.n_ctx = n_ctx
        self.cls = nn.Parameter(torch.zeros(1, 1, d)); self.pos = nn.Parameter(torch.randn(1, 1 + n_ctx + n_tok, d) * .02)
        if n_ctx: self.ctx = nn.Sequential(nn.LayerNorm(ctx_dim), nn.Linear(ctx_dim, d)); self.ctx_type = nn.Parameter(torch.randn(1, n_ctx, d) * .02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True), layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
    def forward(self, x, ctx=None):
        t = self.embed(x).transpose(1, 2); t = self.proj(t)
        parts = [self.cls.expand(len(x), -1, -1)]
        if self.n_ctx: parts.append(self.ctx(ctx) + self.ctx_type)
        z = torch.cat(parts + [t], 1) + self.pos
        return self.head(self.enc(z)[:, 0])
