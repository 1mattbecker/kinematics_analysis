import os, sys, numpy as np, pandas as pd, pickle
sys.path.insert(0, '/root/capsule/.claude/worktrees/agent-a160221f012eef892/code/dane')
from shared import fip_sessions as fsn
from shared.selection import session_table_from_asset
OUT = '/root/capsule/scratch/dane/r_check_stage4_supp'
DD = '/root/capsule/data/DANE_bilateral'
s5 = pd.read_parquet('/root/capsule/scratch/dane/reorg/precue_state/s5_rows.parquet')
s5 = s5[s5.region.isin(['latNAcc', 'PL'])].copy()
s5['subject'] = s5['subject'].astype(str)
table = session_table_from_asset(DD)
print(table.columns.tolist(), len(table))
sess = sorted(s5.ses_idx.unique()); print(len(sess))
lags = np.round(np.arange(0, 2, 0.05), 3)
traces = {}; sessinfo = []
for i, ses in enumerate(sess):
    sel = table[table.ses_idx == ses][['ses_idx', 'subject_id', 'channel']]
    rec = fsn.load_sessions(sel, [DD], fs=20.0, window='stored', me_root=None, onset_fs=None, verbose=False)[0]
    g = s5[s5.ses_idx == ses]
    for sig, gg in g.groupby('signal'):
        if sig not in rec['z']:
            print('missing', ses, sig, list(rec['z'])); continue
        for kind in ('z', 'dff'):
            x = np.asarray(rec[kind][sig], float)
            tt = gg['outcome'].to_numpy(float)[:, None] + lags[None, :]
            idx = np.round((tt - rec['t0']) * rec['fs']).astype(int)
            ok = (idx >= 0) & (idx < len(x)) & (tt < gg['next_cue'].to_numpy(float)[:, None])
            M = np.full(idx.shape, np.nan); M[ok] = x[np.clip(idx, 0, len(x) - 1)][ok]
            traces[(ses, sig, kind)] = (gg['trial'].to_numpy(), M.astype(np.float32))
        xz = np.asarray(rec['z'][sig], float); xd = np.asarray(rec['dff'][sig], float)
        f = np.isfinite(xz)
        sessinfo.append(dict(ses_idx=ses, signal=sig, subject=gg.subject.iloc[0], region=gg.region.iloc[0],
                             n=int(f.sum()), dff_mean=np.nanmean(xd), dff_sd=np.nanstd(xd),
                             dff_p1=np.nanpercentile(xd, 1), dff_p5=np.nanpercentile(xd, 5), dff_p50=np.nanpercentile(xd, 50),
                             z_p1=np.nanpercentile(xz, 1), z_p5=np.nanpercentile(xz, 5), z_p50=np.nanpercentile(xz, 50)))
        traces[(ses, sig, 'sortz')] = np.sort(xz[f]).astype(np.float32)
        traces[(ses, sig, 'sortd')] = np.sort(xd[np.isfinite(xd)]).astype(np.float32)
    if i % 10 == 0: print(i, flush=True)
pickle.dump(dict(traces=traces, sessinfo=pd.DataFrame(sessinfo), lags=lags), open(OUT + '/traces.pkl', 'wb'))
print('done')
