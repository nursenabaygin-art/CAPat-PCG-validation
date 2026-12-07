"""Recompute the metrics reported in the manuscript from res/ (CAPat fits) and resb/ (baseline fits).

usage (from src/): python reproduce_results.py [--boot 1000] [--out results_reproduced.json]
--boot sets the number of participant bootstrap resamples (0 = point estimates only, a few minutes;
1000 = the intervals of the manuscript, considerably slower).
Writes a JSON file and prints the key values of Tables 8-13 and Appendix Table A4.
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import capat_analysis as ca

SM = pd.read_csv('bmdhs_segments_meta.csv')
TASKS = ['T1', 'T2', 'T3', 'T5_AS', 'T5_AR', 'T5_MR', 'T5_MS', 'T5_MD']

def load_base(kind, exp, task):
    rows, classes = [], None
    for f in range(7):
        j = json.load(open(f'jobs/{exp}__{task}__f{f}.json')); r = np.load(f'resb/{kind}__{exp}__{task}__f{f}.npz', allow_pickle=True)
        classes = [str(c) for c in r['classes']]; te = r['test']
        seg = np.array(j['seg_idx'])[te]; y = np.array(j['y'])[te]; g = np.array(j['groups'])[te]
        for i in range(len(te)): rows.append((int(seg[i]), y[i], g[i], j['fold'], 0, *r['post'][i]))
    df = pd.DataFrame(rows, columns=['seg', 'y', 'group', 'fold', 'nsel'] + [f'p_{c}' for c in classes]); df.attrs['classes'] = classes
    return df

def seg_m(df):
    cls = df.attrs['classes']; yp = np.array(cls)[df[[f'p_{c}' for c in cls]].values.argmax(1)]
    return ca.metrics(df.y.values, yp, cls)

def lev(df, level):
    cls = df.attrs['classes']; yt, yp, _ = ca.fused(df, SM, level); m = ca.metrics(yt, yp, cls)
    m['counts'] = {str(c): [int(((yt == c) & (yp == c)).sum()), int((yt == c).sum())] for c in cls}
    return m

def summ(m, keys=('acc', 'ba', 'mf1', 'mcc')):
    out = {k: round(float(m[k]), 4) for k in keys}
    if 'counts' in m: out['counts'] = m['counts']
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--boot', type=int, default=0); ap.add_argument('--out', default='results_reproduced.json')
    a = ap.parse_args(); R = {}
    def boot(df): return [round(float(x), 2) for x in ca.cluster_boot_ba(df, df.attrs['classes'], B=a.boot)] if a.boot else None
    for t in ['T1', 'T2', 'T3']:
        df = ca.load_exp('E0', t)
        if df is not None: R[f'E0|{t}'] = summ(seg_m(df))
    for s, suf in [(1, ''), (2, '_s2'), (3, '_s3')]:
        for t in (TASKS if s == 1 else ['T1', 'T2', 'T3']):
            S_, P_ = ca.load_exp('P1seg' + suf, t), ca.load_exp('P1part' + suf, t)
            R[f'P1|seed{s}|{t}'] = dict(seg_folds=summ(seg_m(S_)), part_folds=summ(seg_m(P_)), seg_folds_ba_ci=boot(S_), part_folds_ba_ci=boot(P_),
                                       recording=summ(lev(P_, 'recording')), participant=summ(lev(P_, 'participant')))
    for s, suf in [(1, ''), (2, '_s2'), (3, '_s3')]:
        R[f'P6|seed{s}|T3'] = dict(segment=summ(seg_m(ca.load_exp('P6bal' + suf, 'T3'))), participant=summ(lev(ca.load_exp('P6bal' + suf, 'T3'), 'participant')))
    for les in ['AS', 'AR', 'MR', 'MS']:
        for coh in ['all', 'pat']:
            df = ca.load_exp('P7', f'P7_{les}_{coh}')
            R[f'P7|seed1|{les}_{coh}'] = dict(segment=summ(seg_m(df)), segment_ba_ci=boot(df), participant=summ(lev(df, 'participant')))
    for s, suf in [(2, '_s2'), (3, '_s3')]:
        for les in ['AS', 'MS']: R[f'P7|seed{s}|{les}_pat'] = dict(participant=summ(lev(ca.load_exp('P7' + suf, f'P7_{les}_pat'), 'participant')))
    for t in TASKS + ['P7_AS_pat', 'P7_MS_pat']:
        full = ca.load_exp('P1part', t) if t in TASKS else ca.load_exp('P7', t)
        e = {'full': dict(segment_ba=round(seg_m(full)['ba'], 4), participant_ba=round(lev(full, 'participant')['ba'], 4))}
        _, _, ofull = ca.fused(full, SM, 'participant'); yt_f, yp_f, _ = ca.fused(full, SM, 'participant')
        cf = pd.Series(yt_f == yp_f, index=ofull['group'].values)
        for fs in ['stat', 'capat']:
            df = ca.load_exp(f'P4{fs}', t); yt, yp, o = ca.fused(df, SM, 'participant'); cs = pd.Series(yt == yp, index=o['group'].values).reindex(cf.index)
            b, c, p = ca.mcnemar_exact(cf.values, cs.values)
            e[fs] = dict(segment_ba=round(seg_m(df)['ba'], 4), participant_ba=round(lev(df, 'participant')['ba'], 4), mcnemar_full_only=b, mcnemar_other_only=c, mcnemar_p=round(float(p), 4))
        R[f'P4|{t}'] = e
    for les in ['AS', 'MS']:
        for kind in ['lag', 'rnd']:
            for i in range(5):
                df = ca.load_exp('P5', f'{les}pat_{kind}{i}')
                R[f'P5|{les}_pat|{kind}{i}'] = dict(segment_ba=round(seg_m(df)['ba'], 4), participant=summ(lev(df, 'participant')))
    for k in ['B1', 'B2']:
        for t in TASKS:
            S_, P_ = load_base(k, 'P1seg', t), load_base(k, 'P1part', t)
            R[f'{k}|{t}'] = dict(seg_folds_ba=round(seg_m(S_)['ba'], 4), part_folds_ba=round(seg_m(P_)['ba'], 4), participant=summ(lev(P_, 'participant')))
        for les in ['AS', 'MS']:
            df = load_base(k, 'P7', f'P7_{les}_pat')
            R[f'{k}|P7_{les}_pat'] = dict(part_folds_ba=round(seg_m(df)['ba'], 4), participant=summ(lev(df, 'participant')))
    json.dump(R, open(a.out, 'w'), indent=1)
    show = [('E0 T2 accuracy', R['E0|T2']['acc']), ('P1 T2 BA, segment folds', R['P1|seed1|T2']['seg_folds']['ba']),
            ('P1 T2 BA, participant folds', R['P1|seed1|T2']['part_folds']['ba']), ('P7 AS patients, participant BA', R['P7|seed1|AS_pat']['participant']['ba']),
            ('B2 T2 BA, participant folds', R['B2|T2']['part_folds_ba']), ('B2 AS patients, participant BA', R['B2|P7_AS_pat']['participant']['ba'])]
    for k, v in show: print(f'{k}: {v:.2f}')
    print('written', a.out)

if __name__ == '__main__':
    main()
