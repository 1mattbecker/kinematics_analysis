"""Check 2: is the DA switch x reward deficit a mis-specified value? DA, 0-2 s, rewarded trials of the switch cells."""
from common import *
from scipy.stats import wilcoxon

d = pd.read_parquet(OUT + 'd.parquet')
cells = cells_ok(d)
da = restrict(d[d.region == 'latNAcc'], cells).copy()
print('DA rows', len(da), 'sessions', da.ses_idx.nunique(), 'mice', da.subject.nunique())

# ---- (a) matching on Q_chosen bins x previous outcome, rewarded trials, within site x session
EDGES = [-1, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5, 2]
rw = da[da.rewarded].copy()
rw['qb'] = pd.cut(rw.Q_chosen, EDGES, labels=False)
rows = []
for (site, ses), g in rw.groupby(['site', 'ses_idx']):
    out = dict(site=site, ses_idx=ses, subject=g.subject.iloc[0])
    for keyname, keys in (('q', ['qb']), ('q_prev', ['qb', 'prev_rew'])):
        num = {'post': 0.0, 'change': 0.0}; w = 0; nsw = int(g.sw.sum()); nm = 0
        for _, c in g.groupby(keys):
            s, t = c[c.sw == 1], c[c.sw == 0]
            if len(s) and len(t):
                for conv in num:
                    resp = 'full_0_2'
                    ys = s[resp] - (s.pre if conv == 'change' else 0); yt = t[resp] - (t.pre if conv == 'change' else 0)
                    num[conv] += (ys.mean() - yt.mean()) * len(s)
                w += len(s)
        out[keyname + '_n_sw_matched'] = w; out[keyname + '_n_sw'] = nsw
        for conv in num:
            out[f'{keyname}_{conv}'] = num[conv] / w if w >= 3 else np.nan
    rows.append(out)
ma = pd.DataFrame(rows)
print('--- (a) matched ATT switch - stay (rewarded), session->site->mouse')
print('switch rewarded trials total', int(ma.q_n_sw.sum()), 'matched on Q', int(ma.q_n_sw_matched.sum()), 'matched on Q+prev', int(ma.q_prev_n_sw_matched.sum()))
for k in ['q_post', 'q_change', 'q_prev_post', 'q_prev_change']:
    print(k, fmt(summ(ma, [k])), 'cells', ma[k].notna().sum())
# raw unmatched contrast for reference
rows = []
for (site, ses), g in rw.groupby(['site', 'ses_idx']):
    if g.sw.sum() >= 2 and (g.sw == 0).sum() >= 2:
        rows.append(dict(site=site, subject=g.subject.iloc[0], raw=g[g.sw == 1].full_0_2.mean() - g[g.sw == 0].full_0_2.mean(),
                         raw_change=(g[g.sw == 1].full_0_2 - g[g.sw == 1].pre).mean() - (g[g.sw == 0].full_0_2 - g[g.sw == 0].pre).mean(),
                         q_sw=g[g.sw == 1].Q_chosen.mean(), q_st=g[g.sw == 0].Q_chosen.mean()))
raw = pd.DataFrame(rows)
print('raw unmatched', fmt(summ(raw, ['raw', 'raw_change', 'q_sw', 'q_st'])))
# also matched on Q bins finer: Q < 0.15 only region of overlap
lo = rw[rw.Q_chosen < 0.15]
print('Q<0.15 rewarded: switch', int(lo.sw.sum()), 'stay', int((lo.sw == 0).sum()), ' mean Q sw/stay', lo[lo.sw == 1].Q_chosen.mean(), lo[lo.sw == 0].Q_chosen.mean())

# ---- (b) trials since the switch, rewarded x run, model with RPE slopes (conditional on RPE)
da['r1'] = (da.run == 1).astype(float); da['r2'] = (da.run == 2).astype(float); da['r3'] = (da.run == 3).astype(float)
for k in ['r1', 'r2', 'r3']:
    da[k + 'r'] = da[k] * da.rew
print('--- (b) trials since switch (run 1 = first trial on the new side; reference run >= 4)')
print(da.groupby('run').agg(n=('trial', 'size'), q=('Q_chosen', 'mean'), rew=('rew', 'mean')).head(5).round(3).T.to_string())
rwx = da[da.rewarded]
print(rwx.assign(runc=rwx.run.clip(upper=4)).groupby('runc').agg(n=('trial', 'size'), q=('Q_chosen', 'mean'), rpe=('RPE_earned', 'mean'), resp=('full_0_2', 'mean')).round(3).to_string())
for conv in ['post', 'change']:
    f = ols_cells(da, 'full_0_2', ['r1', 'r2', 'r3', 'r1r', 'r2r', 'r3r'], conv)
    print(conv, 'cells', len(f), fmt(summ(f, ['r1r', 'r2r', 'r3r', 'r1', 'r2', 'r3', 'rpe_rew'])))
# does run>=2 deficit remain where Q is still low? restrict rewarded trials with Q_chosen<0.3
low = da[(da.Q_chosen < 0.3) | (da.rew == 0)]
for conv in ['post']:
    f = ols_cells(low, 'full_0_2', ['r1', 'r2', 'r3', 'r1r', 'r2r', 'r3r'], conv)
    print('Q<0.3 rewarded only', conv, len(f), fmt(summ(f, ['r1r', 'r2r', 'r3r', 'rpe_rew'])))
low_rw = rwx[rwx.Q_chosen < 0.3]
print('rewarded Q<0.3 by run: n, mean Q', low_rw.assign(runc=low_rw.run.clip(upper=4)).groupby('runc').agg(n=('trial', 'size'), q=('Q_chosen', 'mean')).round(3).T.to_string())

# ---- (c) switch back to a side left 1 or 2 trials ago
da['back1'] = ((da.sw == 1) & (da.ch2 == da.ch_own)).astype(float)
# back2: A B B A -> ch_own == ch3 and ch2 != ch_own (ch2 == side just left)
da['back2'] = ((da.sw == 1) & (da.ch2 != da.ch_own) & (da.ch3 == da.ch_own)).astype(float)
da['other'] = ((da.sw == 1) & (da.back1 == 0) & (da.back2 == 0)).astype(float)
for k in ['back1', 'back2', 'other']:
    da[k + 'r'] = da[k] * da.rew
print('--- (c) switch types: n, rewarded n, mean Q (rewarded)')
for k in ['back1', 'back2', 'other']:
    s = da[(da[k] == 1)]
    print(k, len(s), int(s.rewarded.sum()), round(s[s.rewarded].Q_chosen.mean(), 3), 'RPE', round(s[s.rewarded].RPE_earned.mean(), 3))
for conv in ['post', 'change']:
    f = ols_cells(da, 'full_0_2', ['back1', 'back2', 'other', 'back1r', 'back2r', 'otherr'], conv)
    print(conv, 'cells', len(f), fmt(summ(f, ['back1r', 'back2r', 'otherr', 'back1', 'back2', 'other'])))
# combined back (1 or 2): single term
da['back'] = ((da.back1 + da.back2) > 0).astype(float); da['backr'] = da.back * da.rew
da['nback'] = ((da.sw == 1) & (da.back == 0)).astype(float); da['nbackr'] = da.nback * da.rew
for conv in ['post', 'change']:
    f = ols_cells(da, 'full_0_2', ['back', 'nback', 'backr', 'nbackr'], conv)
    print('back vs not', conv, len(f), fmt(summ(f, ['backr', 'nbackr', 'back', 'nback'])))
# also within back switches: both sides in cells with enough back switches only
