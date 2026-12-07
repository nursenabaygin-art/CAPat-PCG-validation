import sys, json, os, numpy as np
sys.path.insert(0, '.')
import capat_lib as cl
j = json.load(open(sys.argv[1])); S = np.load('bmdhs_segments.npy', mmap_mode='r'); F = np.load('bmdhs_features_py.npz')
idx = np.array(j['seg_idx']); pairs = [tuple(p) for p in j['pairs']]
CAs = np.array([np.concatenate([cl.capat(c, pairs) for c in cl.components(S[i].astype(np.float64))]) for i in idx], np.float32)
CA = np.zeros((F['ST'].shape[0], CAs.shape[1]), np.float32); CA[idx] = CAs   # full-size array indexed by global segment index
np.savez(j['out'] + '.tmp.npz', CA=CA, ST=F['ST']); os.replace(j['out'] + '.tmp.npz', j['out'])
