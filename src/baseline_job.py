"""Standard baselines on the outer folds of an existing CAPat job.
usage: python baseline_job.py <capat job json> <B1|B2> <out npz>
B1: 200 DWT statistics, z-score, L2 logistic regression (class_weight balanced), C in {0.01, 0.1, 1}.
B2: 52 MFCC statistics, z-score, RBF SVM (gamma 'scale', class_weight balanced), C in {0.1, 1, 10}.
C is chosen by mean inner balanced accuracy over 5 inner folds formed with the same split unit as the outer folds.
Scores: LR class probabilities; SVM one-versus-rest decision values passed through a softmax.
"""
import sys, os, json, time, numpy as np
sys.path.insert(0, '.')
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score
import capat_pipe as cp

j = json.load(open(sys.argv[1])); kind = sys.argv[2]; out = sys.argv[3]
idx = np.array(j['seg_idx']); y = np.array(j['y']); g = np.array(j['groups'])
tr = np.array(j['train']); te = np.array(j['test'])
if kind == 'B1':
    X = np.load('bmdhs_features_py.npz')['ST'][idx].astype(np.float64); grid = [0.01, 0.1, 1.0]
else:
    X = np.load('bmdhs_mfcc52.npy')[idx].astype(np.float64); grid = [0.1, 1.0, 10.0]

def fit(Xa, ya, C):
    mu = Xa.mean(0); sd = Xa.std(0); sd[sd == 0] = 1
    if kind == 'B1':
        m = LogisticRegression(C=C, class_weight='balanced', max_iter=3000)
    else:
        m = SVC(C=C, kernel='rbf', gamma='scale', class_weight='balanced', decision_function_shape='ovr')
    m.fit((Xa - mu) / sd, ya); return m, mu, sd

def scores(model, Xb):
    m, mu, sd = model; Z = (Xb - mu) / sd
    if kind == 'B1': return m.predict_proba(Z)
    D = m.decision_function(Z)
    if D.ndim == 1: D = np.stack([-D, D], 1)
    E = np.exp(D - D.max(1, keepdims=True)); return E / E.sum(1, keepdims=True)

t0 = time.time(); classes = np.unique(y)
inner = cp.make_folds(y[tr], g[tr], 5, j['inner_mode'], j['seed'])
ba = np.zeros(len(grid))
for a_, b_ in inner:
    A, B = tr[a_], tr[b_]
    for k, C in enumerate(grid):
        mdl = fit(X[A], y[A], C); pr = classes[scores(mdl, X[B]).argmax(1)]
        ba[k] += balanced_accuracy_score(y[B], pr) / len(inner)
Cb = grid[int(np.argmax(ba))]
mdl = fit(X[tr], y[tr], Cb); post = scores(mdl, X[te])
assert list(mdl[0].classes_) == list(classes)
np.savez_compressed(out + '.tmp.npz', post=post, test=te, g=Cb, err=1 - ba, w=np.zeros(1), classes=classes, secs=time.time() - t0)
os.replace(out + '.tmp.npz', out)
