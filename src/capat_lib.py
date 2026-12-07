"""Python reimplementation of the CAPat PCG feature extractor (DWT db4 + citric acid pattern + statistics).

Reimplementation conventions (the original MATLAB code was not available):
- grid node (X, Y) -> matrix row rho = 10 - Y (Y = 9 is the top row), column gamma = X;
  window offset = 9*(gamma-1) + (rho-1)  (column-major, MATLAB reshape).
- edge e12 is (6,5) -> (7,3); block 1 = edges e1..e6, block 2 = e7..e12; bit weight 2^(e-1) within a block.
- threshold theta_s = std(s, ddof=1)/2 per component.
- histograms are raw counts (all segments have equal length, so per-feature normalization removes any scaling).
- four statistical measures not named in the thesis: range, interquartile range, crest factor, mean Teager-Kaiser energy;
  entropy parameters: threshold and SURE p = 0.2, norm entropy power 1.1.
"""
import numpy as np, pywt
from numpy.lib.stride_tricks import sliding_window_view as swv
from scipy.stats import skew, kurtosis

NODES_C = [(6, 5), (5, 7), (3, 7), (4, 4), (4, 2), (8, 6)]
NODES_O = [(1, 9), (1, 5), (2, 1), (6, 1), (8, 8), (9, 5), (7, 3)]
EDGES = [((1, 9), (3, 7)), ((1, 5), (3, 7)), ((5, 7), (3, 7)), ((6, 5), (5, 7)), ((6, 5), (4, 4)), ((4, 4), (4, 2)),
         ((2, 1), (4, 2)), ((6, 1), (4, 2)), ((6, 5), (8, 6)), ((8, 8), (8, 6)), ((9, 5), (8, 6)), ((6, 5), (7, 3))]

def node_offset(n):
    X, Y = n; rho = 10 - Y; gamma = X
    return 9 * (gamma - 1) + (rho - 1)

CAPAT_PAIRS = [(node_offset(a), node_offset(b)) for a, b in EDGES]

def components(x):
    comps = [x]; a = x
    for _ in range(4):
        a, _d = pywt.dwt(a, 'db4', mode='symmetric'); comps.append(a)
    return comps

def capat(s, pairs=CAPAT_PAIRS):
    thr = np.std(s, ddof=1) / 2.0
    W = swv(s, 81)
    a = W[:, [p[0] for p in pairs]]; b = W[:, [p[1] for p in pairs]]
    d = a - b
    bits = {'SG': d >= 0, 'UT': d >= thr, 'LT': d < -thr}
    w6 = (1 << np.arange(6))
    out = []
    for k in ('SG', 'UT', 'LT'):
        B = bits[k].astype(np.int64)
        for blk in (0, 1):
            code = B[:, 6 * blk:6 * blk + 6] @ w6
            out.append(np.bincount(code, minlength=64))
    return np.concatenate(out).astype(np.float64)

def _entropies(s):
    e = s ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        shannon = -np.sum(np.where(e > 0, e * np.log(e), 0.0))
        logen = np.sum(np.log(e[e > 0]))
    p = 0.2
    thr_ent = np.sum(np.abs(s) > p)
    n = len(s); sure = n - np.sum(np.abs(s) <= p) + np.sum(np.minimum(s ** 2, p ** 2))
    norm = np.sum(np.abs(s) ** 1.1)
    return [shannon, sure, logen, thr_ent, norm]

def stat20(s):
    rms = np.sqrt(np.mean(s ** 2)); q75, q25 = np.percentile(s, [75, 25])
    basic = [np.max(s), np.min(s), np.mean(s), np.median(s), np.var(s, ddof=1), np.std(s, ddof=1)]
    energy = [rms, np.sum(s ** 2)]
    dist = [skew(s), kurtosis(s, fisher=False), np.mean(np.abs(s - np.mean(s)))]
    extra = [np.max(s) - np.min(s), q75 - q25, np.max(np.abs(s)) / (rms + 1e-12), np.mean(s[1:-1] ** 2 - s[:-2] * s[2:])]
    return basic + energy + _entropies(s) + dist + extra

def stats40(s):
    return np.array(stat20(s) + stat20(np.abs(s)), dtype=np.float64)

def segment_features(x, pairs=CAPAT_PAIRS, with_stats=True):
    cs = components(x)
    ca = np.concatenate([capat(c, pairs) for c in cs])
    st = np.concatenate([stats40(c) for c in cs]) if with_stats else None
    return ca, st
