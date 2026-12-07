import os, json, glob, numpy as np, pandas as pd
from scipy.stats import beta, binomtest

def cp_ci(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return 100 * lo, 100 * hi

def mcc(yt, yp, classes):
    M = pd.crosstab(pd.Categorical(yt, classes), pd.Categorical(yp, classes), dropna=False).values.astype(float)
    t = M.sum(1); p = M.sum(0); c = np.trace(M); s = M.sum()
    den = np.sqrt((s ** 2 - p @ p) * (s ** 2 - t @ t)); return (c * s - t @ p) / den if den > 0 else 0.0

def metrics(yt, yp, classes):
    yt = np.asarray(yt); yp = np.asarray(yp)
    rec = np.array([np.mean(yp[yt == c] == c) if np.any(yt == c) else np.nan for c in classes])
    prec = np.array([np.mean(yt[yp == c] == c) if np.any(yp == c) else 0.0 for c in classes])
    f1 = np.where(rec + prec > 0, 2 * rec * prec / np.where(rec + prec > 0, rec + prec, 1), 0)
    return dict(acc=100 * np.mean(yt == yp), ba=100 * np.nanmean(rec), mf1=100 * np.mean(f1), mcc=mcc(yt, yp, classes),
                rec=dict(zip(classes, 100 * rec)), n=len(yt))

def load_exp(exp, tag, jobsdir='jobs', resdir='res'):
    """Pool out-of-fold posteriors of one experiment/tag. Returns DataFrame with segment index, label, group, posteriors."""
    rows = []; classes = None
    for jf in sorted(glob.glob(f'{jobsdir}/{exp}__{tag}__f*.json')):
        j = json.load(open(jf)); rf = j['out']
        if not os.path.exists(rf): return None
        r = np.load(rf, allow_pickle=True)
        if 'skipped' in r.files: return None
        classes = list(r['classes']); te = r['test']; seg = np.array(j['seg_idx'])[te]
        y = np.array(j['y'])[te]; g = np.array(j['groups'])[te]
        for i in range(len(te)): rows.append((int(seg[i]), y[i], g[i], j['fold'], int(r['g']), *r['post'][i]))
    if not rows: return None
    df = pd.DataFrame(rows, columns=['seg', 'y', 'group', 'fold', 'nsel'] + [f'p_{c}' for c in classes])
    df.attrs['classes'] = classes; return df

def fused(df, SM, level):
    classes = df.attrs['classes']; pc = [f'p_{c}' for c in classes]
    d = df.copy(); d['recording'] = SM.recording.values[d.seg]
    if level == 'segment': out = d
    else:
        r = d.groupby('recording').agg({**{c: 'mean' for c in pc}, 'y': 'first', 'group': 'first'}).reset_index()
        out = r if level == 'recording' else r.groupby('group').agg({**{c: 'mean' for c in pc}, 'y': 'first'}).reset_index()
    yp = np.array(classes)[out[pc].values.argmax(1)]
    return out['y'].values, yp, out

def cluster_boot_ba(df, classes, B=1000, seed=0):
    rs = np.random.RandomState(seed); pc = [f'p_{c}' for c in classes]
    yp = np.array(classes)[df[pc].values.argmax(1)]; yt = df.y.values; g = df.group.values
    ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; vals = []
    for _ in range(B):
        s = np.concatenate([idx[u] for u in rs.choice(ug, len(ug), replace=True)])
        rec = [np.mean(yp[s][yt[s] == c] == c) for c in classes if np.any(yt[s] == c)]
        vals.append(100 * np.mean(rec))
    return np.percentile(vals, [2.5, 97.5])

def mcnemar_exact(a_correct, b_correct):
    b = int(np.sum(a_correct & ~b_correct)); c = int(np.sum(~a_correct & b_correct))
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0)
