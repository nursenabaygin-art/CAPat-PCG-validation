"""52 MFCC statistics per 2-s segment (baseline B2), NumPy/SciPy only.
Pre-emphasis 0.97; 25-ms Hamming frames (100 samples) with 10-ms hop (40); 256-point FFT power / 256;
26 triangular mel filters 20-2000 Hz; log(energy + 1e-10); DCT-II (orthonormal), first 13 coefficients;
first differences (central); features = mean and std of the 13 coefficients and of their differences."""
import numpy as np
from scipy.fft import dct, rfft
FS = 4000; NFFT = 256; NF = 26
def _mel(f): return 2595 * np.log10(1 + f / 700)
def _imel(m): return 700 * (10 ** (m / 2595) - 1)
_pts = _imel(np.linspace(_mel(20), _mel(2000), NF + 2)); _bins = np.floor((NFFT + 1) * _pts / FS).astype(int)
FB = np.zeros((NF, NFFT // 2 + 1))
for m in range(1, NF + 1):
    l, c, r = _bins[m - 1], _bins[m], _bins[m + 1]
    FB[m - 1, l:c] = (np.arange(l, c) - l) / max(c - l, 1); FB[m - 1, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
WIN = np.hamming(100)
def mfcc52(x):
    x = x.astype(np.float64); x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    nfr = 1 + (len(x) - 100) // 40; idx = np.arange(100)[None, :] + 40 * np.arange(nfr)[:, None]
    P = np.abs(rfft(x[idx] * WIN, NFFT)) ** 2 / NFFT
    E = np.log(P @ FB.T + 1e-10); C = dct(E, type=2, norm='ortho', axis=1)[:, :13]
    D = np.zeros_like(C); D[1:-1] = (C[2:] - C[:-2]) / 2
    return np.concatenate([C.mean(0), C.std(0), D.mean(0), D.std(0)])
