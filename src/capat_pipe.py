"""Nested pipeline: training-fold min-max normalization -> NCA feature weights (fscnca-style, mini-batch Adam)
-> ranking -> inner-fold choice of feature count -> distance-weighted kNN (k=10, city-block).
Usage: python capat_pipe.py job.json   (writes the npz named in job['out'])"""
import sys, json, time, os
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

EPS = 1e-12

def minmax_fit(X):
    lo = X.min(0); hi = X.max(0); rng = np.where(hi - lo > 0, hi - lo, 1.0)
    return lo, rng
def minmax_apply(X, lo, rng):
    return ((X - lo) / rng).astype(np.float32)

def nca_weights(X, y, seed=0, steps=120, n_anchor=32, n_ref=768, lr=0.02, sigma=1.0):
    """Feature weights maximizing the regularized leave-one-out NCA objective (Yang et al. 2012), lambda = 1/n."""
    rs = np.random.RandomState(seed); n, d = X.shape; lam = 1.0 / n
    w = np.ones(d, np.float64); m = np.zeros(d); v = np.zeros(d); b1, b2 = 0.9, 0.999
    for t in range(1, steps + 1):
        ia = rs.choice(n, n_anchor, replace=False); ir = rs.choice(n, min(n_ref, n), replace=False)
        A = X[ia]; R = X[ir]; w2 = (w ** 2).astype(np.float32)
        G = np.zeros(d)
        for c0 in range(0, n_anchor, 8):
            a = A[c0:c0 + 8]
            ad = np.abs(a[:, None, :] - R[None, :, :])
            D = ad @ w2
            same = (ia[c0:c0 + 8][:, None] == ir[None, :]); D = np.where(same, np.inf, D)
            z = -D / sigma; z -= z.max(1, keepdims=True); P = np.exp(z); P /= P.sum(1, keepdims=True)
            Y = (y[ia[c0:c0 + 8]][:, None] == y[ir][None, :]).astype(np.float32)
            PY = P * Y; pi = PY.sum(1)
            S1 = np.matmul(P.astype(np.float32)[:, None, :], ad)[:, 0, :]; S2 = np.matmul(PY.astype(np.float32)[:, None, :], ad)[:, 0, :]
            G += ((pi[:, None] * S1 - S2) / sigma).sum(0)
        grad = 2 * w * (G / n_anchor - lam)
        m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad ** 2
        w = w + lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + 1e-8)
    return w

def knn_post(D, ytr, classes, k=10):
    idx = np.argpartition(D, k, axis=1)[:, :k]
    dk = np.take_along_axis(D, idx, 1); wk = 1.0 / (dk + EPS)
    lab = ytr[idx]; P = np.zeros((D.shape[0], len(classes)))
    for ci, c in enumerate(classes): P[:, ci] = (wk * (lab == c)).sum(1)
    return P / P.sum(1, keepdims=True)

def grid_eval(Xtr, ytr, Xte, order, grid, classes, k=10, chunk=40):
    D = np.zeros((Xte.shape[0], Xtr.shape[0]), np.float64); done = 0; out = {}
    for g in grid:
        cols = order[done:g]
        for c0 in range(0, len(cols), chunk):
            cc = cols[c0:c0 + chunk]
            D += cdist(Xte[:, cc].astype(np.float64), Xtr[:, cc].astype(np.float64), 'cityblock')
        done = g; out[g] = knn_post(D, ytr, classes, k)
    return out

def make_folds(y, groups, n_splits, mode, seed):
    if mode == 'group':
        return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))

def undersample(idx, y, seed):
    rs = np.random.RandomState(seed); cls, cnt = np.unique(y[idx], return_counts=True); m = cnt.min()
    keep = np.concatenate([rs.choice(idx[y[idx] == c], m, replace=False) for c in cls]); return np.sort(keep)

def run_outer(X, y, groups, tr, te, grid, mode, inner_k=5, seed=0, balance_train=False):
    classes = np.unique(y)
    if balance_train: tr = undersample(tr, y, seed + 7)
    inner = make_folds(y[tr], groups[tr], inner_k, mode, seed)
    err = np.zeros(len(grid))
    for j, (itr, iva) in enumerate(inner):
        a, b = tr[itr], tr[iva]
        lo, rg = minmax_fit(X[a]); Xa = minmax_apply(X[a], lo, rg); Xb = minmax_apply(X[b], lo, rg)
        w = nca_weights(Xa, y[a], seed=seed + 11 * j); order = np.argsort(-w)
        post = grid_eval(Xa, y[a], Xb, order, grid, classes)
        err += np.array([np.mean(classes[post[g].argmax(1)] != y[b]) for g in grid]) / inner_k
    gbest = grid[int(np.argmin(err))]
    lo, rg = minmax_fit(X[tr]); Xa = minmax_apply(X[tr], lo, rg); Xb = minmax_apply(X[te], lo, rg)
    w = nca_weights(Xa, y[tr], seed=seed + 999); order = np.argsort(-w)
    post = grid_eval(Xa, y[tr], Xb, order, [gbest], classes)[gbest]
    return post, gbest, err, w, classes

if __name__ == '__main__':
    job = json.load(open(sys.argv[1]))
    t0 = time.time()
    F = np.load(job['features'])
    X = np.concatenate([F[k] for k in job['blocks']], axis=1)
    sel = np.array(job['seg_idx']); X = X[sel].astype(np.float32)
    y = np.array(job['y']); groups = np.array(job['groups'])
    tr = np.array(job['train']); te = np.array(job['test'])
    post, g, err, w, classes = run_outer(X, y, groups, tr, te, job['grid'], job['inner_mode'], seed=job.get('seed', 0),
                                         balance_train=job.get('balance_train', False))
    np.savez_compressed(job['out'] + '.tmp.npz', post=post, test=te, g=g, err=err, w=w, classes=classes, secs=time.time() - t0)
    os.replace(job['out'] + '.tmp.npz', job['out'])
