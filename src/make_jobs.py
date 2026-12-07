"""Write the job definitions of all reimplementation experiments (run from src/ after prepare_data.py).

Creates jobs/*.json (one nested outer fit each) and three run lists:
    joblist_graphs.txt    CAPat features of the 20 control graphs (P5; only lag0-4 and rnd0-4 are used)
    joblist_capat.txt     all CAPat-NCA-kNN outer fits (E0, P1, P4, P5, P6, P7, seeds 2 and 3)
    baseline_list.json    baseline fits B1 and B2 on the outer folds of P1 and of the patients-only AS/MS tasks
Experiment codes follow Section 2.7.3 of the manuscript. Seed 1 is the fold assignment of the main text.
"""
import os, json
import numpy as np, pandas as pd
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capat_lib as cl, capat_pipe as cp

SM = pd.read_csv('bmdhs_segments_meta.csv'); tr = pd.read_csv('bmdhs_train_labels.csv')
lesion = tr.set_index('patient_id')[['AS', 'AR', 'MR', 'MS']]
L108 = (SM.patient_id != 'patient_022').values
GRID_FULL = list(range(100, 501, 10)); GRID_ST = list(range(20, 201, 10))
TASKS = ['T1', 'T2', 'T3', 'T5_AS', 'T5_AR', 'T5_MR', 'T5_MS', 'T5_MD']

def task_def(name, cohort='108'):
    base = L108 if cohort == '108' else np.ones(len(SM), bool); p = SM.prefix.values
    if name == 'T1': m = base; y = np.where(p == 'N', 'N', 'Abnormal')
    elif name == 'T2': m = base & (p != 'N'); y = p
    elif name == 'T3': m = base; y = p
    elif name.startswith('T5'): les = name.split('_')[1]; m = base & np.isin(p, [les, 'N']); y = p
    elif name.startswith('P7'):
        _, les, coh = name.split('_'); m = L108.copy()
        if coh == 'pat': m &= (p != 'N')
        lv = SM.patient_id.map(lesion[les]).values; y = np.where(lv == 1, 'pos', 'neg')
    idx = np.where(m)[0]; return idx, y[idx], SM.patient_id.values[idx]

jobs = []
def add_jobs(exp, task, mode, n_outer, blocks, grid, feat='bmdhs_features_py.npz', cohort='108', balance=False, seed=1, tag=None):
    idx, y, g = task_def(task, cohort)
    for f, (trn, tst) in enumerate(cp.make_folds(y, g, n_outer, mode, seed)):
        nm = f"{exp}__{tag or task}__f{f}"
        jobs.append(dict(name=nm, exp=exp, task=task, tag=tag or task, fold=f, features=feat, blocks=blocks, seg_idx=idx.tolist(),
                         y=y.tolist(), groups=g.tolist(), train=trn.tolist(), test=tst.tolist(), grid=grid, inner_mode=mode,
                         seed=seed, balance_train=balance, out=f"res/{nm}.npz"))

for t in ['T1', 'T2', 'T3']: add_jobs('E0', t, 'segment', 10, ['CA', 'ST'], GRID_FULL, cohort='109')
for t in TASKS:
    add_jobs('P1seg', t, 'segment', 7, ['CA', 'ST'], GRID_FULL); add_jobs('P1part', t, 'group', 7, ['CA', 'ST'], GRID_FULL)
    add_jobs('P4stat', t, 'group', 7, ['ST'], GRID_ST); add_jobs('P4capat', t, 'group', 7, ['CA'], GRID_FULL)
add_jobs('P6bal', 'T3', 'group', 7, ['CA', 'ST'], GRID_FULL, balance=True)
for les in ['AS', 'AR', 'MR', 'MS']:
    for coh in ['all', 'pat']: add_jobs('P7', f'P7_{les}_{coh}', 'group', 7, ['CA', 'ST'], GRID_FULL)
GRAPHS = json.load(open('random_graphs.json'))
for les in ['AS', 'MS']:
    add_jobs('P4stat', f'P7_{les}_pat', 'group', 7, ['ST'], GRID_ST); add_jobs('P4capat', f'P7_{les}_pat', 'group', 7, ['CA'], GRID_FULL)
    for kind in ['lag', 'rnd']:
        for i in range(5):
            add_jobs('P5', f'P7_{les}_pat', 'group', 7, ['CA', 'ST'], GRID_FULL, feat=f'gfeat/{kind}{i}.npz', tag=f'{les}pat_{kind}{i}')
for s in [2, 3]:
    for t in ['T1', 'T2', 'T3']:
        add_jobs(f'P1seg_s{s}', t, 'segment', 7, ['CA', 'ST'], GRID_FULL, seed=s); add_jobs(f'P1part_s{s}', t, 'group', 7, ['CA', 'ST'], GRID_FULL, seed=s)
    add_jobs(f'P6bal_s{s}', 'T3', 'group', 7, ['CA', 'ST'], GRID_FULL, balance=True, seed=s)
    for les in ['AS', 'MS']: add_jobs(f'P7_s{s}', f'P7_{les}_pat', 'group', 7, ['CA', 'ST'], GRID_FULL, seed=s)

idx_pat, _, _ = task_def('P7_AS_pat')
gjobs = [dict(name=f'G_{k}', graph=k, pairs=GRAPHS[k], seg_idx=idx_pat.tolist(), out=f'gfeat/{k}.npz')
         for i in range(5) for k in (f'lag{i}', f'rnd{i}')]
for d in ['jobs', 'res', 'resb', 'gfeat']: os.makedirs(d, exist_ok=True)
for j in jobs + gjobs: json.dump(j, open(f"jobs/{j['name']}.json", 'w'))
open('joblist_graphs.txt', 'w').write('\n'.join(j['name'] for j in gjobs))
open('joblist_capat.txt', 'w').write('\n'.join(j['name'] for j in sorted(jobs, key=lambda j: -len(j['train']))))
src = ([f'P1seg__{t}__f{f}' for t in TASKS for f in range(7)] + [f'P1part__{t}__f{f}' for t in TASKS for f in range(7)]
       + [f'P7__P7_{l}_pat__f{f}' for l in ['AS', 'MS'] for f in range(7)])
json.dump([(s, k, f'resb/{k}__{s}.npz') for k in ['B2', 'B1'] for s in src], open('baseline_list.json', 'w'))
print(len(jobs), 'CAPat jobs;', len(gjobs), 'graph jobs;', 2 * len(src), 'baseline fits')
