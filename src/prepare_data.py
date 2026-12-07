"""Prepare BMD-HS segments and features for the CAPat experiments.

Usage (run from the src/ folder):
    python prepare_data.py --bmdhs-dir PATH_TO_BMD-HS-Dataset [--workers 8]
    python prepare_data.py --download [--workers 8]

PATH_TO_BMD-HS-Dataset is a local clone of https://github.com/sani002/BMD-HS-Dataset
(it must contain train.csv, additional_metadata.csv and the train/ folder with the 872 WAV files).
--download fetches the same files from GitHub instead.

Outputs (in the current folder):
    bmdhs_train_labels.csv, bmdhs_additional_metadata.csv  copies of the label and metadata files
    bmdhs_segments_meta.csv  one row per 2-s segment: recording, patient_id, prefix, position, site, seg
    bmdhs_segments.npy       8,716 x 8,000 16-bit sample values stored as float32 (no filtering or normalization)
    bmdhs_features_py.npz    CA (8,716 x 1,920 CAPat features) and ST (8,716 x 200 statistical features)
    bmdhs_mfcc52.npy         8,716 x 52 MFCC statistics (baseline B2)
Segments are ordered by sorted recording name and, within a recording, by time.
"""
import argparse, os, shutil
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.io import wavfile
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capat_lib as cl
import mfcc_features as mf

RAW = 'https://raw.githubusercontent.com/sani002/BMD-HS-Dataset/main/'
SEG = 8000  # 2 s at 4 kHz

def fetch(url):
    import requests
    r = requests.get(url, timeout=120); r.raise_for_status(); return r.content

def feats(x):
    ca, st = cl.segment_features(x.astype(np.float64))
    return ca.astype(np.float32), st.astype(np.float32), mf.mfcc52(x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bmdhs-dir'); ap.add_argument('--download', action='store_true'); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if not a.bmdhs_dir and not a.download: ap.error('give --bmdhs-dir or --download')
    if a.download:
        os.makedirs('bmdhs_download/train', exist_ok=True)
        for f in ['train.csv', 'additional_metadata.csv']:
            open(f'bmdhs_download/{f}', 'wb').write(fetch(RAW + f))
        a.bmdhs_dir = 'bmdhs_download'
    shutil.copy(os.path.join(a.bmdhs_dir, 'train.csv'), 'bmdhs_train_labels.csv')
    shutil.copy(os.path.join(a.bmdhs_dir, 'additional_metadata.csv'), 'bmdhs_additional_metadata.csv')
    lab = pd.read_csv('bmdhs_train_labels.csv')
    recs = sorted({r for c in lab.columns if c.startswith('recording') for r in lab[c] if isinstance(r, str)})
    rows, segs = [], []
    for r in recs:
        p = os.path.join(a.bmdhs_dir, 'train', r + '.wav')
        if a.download and not os.path.exists(p): open(p, 'wb').write(fetch(RAW + 'train/' + r + '.wav'))
        fs, x = wavfile.read(p); assert fs == 4000, (r, fs)
        prefix, num, pos, site = r.split('_')
        for k in range(len(x) // SEG):
            rows.append(dict(recording=r, patient_id=f'patient_{num}', prefix=prefix, position=pos, site=site, seg=k))
            segs.append(x[k * SEG:(k + 1) * SEG])
    meta = pd.DataFrame(rows); S = np.array(segs, dtype=np.float32)
    meta.to_csv('bmdhs_segments_meta.csv', index=False); np.save('bmdhs_segments.npy', S)
    print(len(recs), 'recordings,', len(S), 'segments')
    if a.workers > 1:
        with Pool(a.workers) as pool: out = pool.map(feats, list(S), chunksize=64)
    else:
        out = [feats(x) for x in S]
    CA = np.stack([o[0] for o in out]); ST = np.stack([o[1] for o in out]); MF = np.stack([o[2] for o in out])
    np.savez('bmdhs_features_py.npz', CA=CA, ST=ST); np.save('bmdhs_mfcc52.npy', MF)
    print('features', CA.shape, ST.shape, MF.shape)

if __name__ == '__main__':
    main()
