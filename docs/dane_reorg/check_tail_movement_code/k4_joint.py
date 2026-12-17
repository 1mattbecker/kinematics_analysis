"""K4 supplement: joint fit with own outcome tent-sum reward terms (stage's basis helper) + reward-free movement lags, as in
C1, to see whether the gap to the pred_fir-covariate version is the treatment of the reward terms. Also the double counting
split: movement within 15 s after a reward vs movement further away."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k4.py')).read().split("rows_an = pd.read_parquet")[0])
sys.path.insert(0, '/root/capsule/.claude/worktrees/agent-a03c998ffb0e257df/code/dane')
from shared import impulse_basis as ib
from analysis import precue_state_supp as ps
s = ps.Settings()
# R design per session
Rdes = {}
for ses, ix in own.groupby('session').indices.items():
    o = own.outcome.to_numpy()[ix]; cue = own.go_cue.to_numpy()[ix]; resp = own.resp.to_numpy()[ix]; rw = own.rewarded.to_numpy()[ix] & resp
    ev_t = np.where(resp, o, cue); ev_c = np.where(rw, 0, np.where(resp, 1, 2))
    Rdes[ses] = dict(trial=own.trial.to_numpy()[ix], R=ib.event_tent_sums(cue - 0.5, cue - 1.0, ev_t, ev_c, s.knots, s.lmax, 3))
def blockR(sess, trial):
    nbk = 3 * len(s.knots)
    out = np.zeros((len(sess), nbk))
    df = pd.DataFrame(dict(s=sess, t=trial))
    for ss, ix in df.groupby('s').indices.items():
        dd = Rdes[ss]
        pos = pd.Series(np.arange(len(dd['trial'])), index=dd['trial']).reindex(trial[ix]).to_numpy()
        ok = np.isfinite(pos)
        out[ix[ok]] = dd['R'][pos[ok].astype(int)]
    return out

rows_an = pd.read_parquet(f'{OUT}/rows.parquet')[['subject', 'session', 'site', 'trial', 'tbin', 'R', 'uid', 'pre']].rename(columns={'pre': 'pre_an'})
rows_an = rows_an[rows_an.tbin.isin(ck.OV)]
store = []
for subj, d in ip.groupby('subject'):
    d = d.sort_values(['session', 'site', 'trial']).reset_index(drop=True)
    ses = np.sort(d.session.unique()); fold_of = dict(zip(ses, np.random.default_rng(0).permutation(len(ses)) % 5)); fold = d.session.map(fold_of).to_numpy()
    codes = pd.factorize(d.site + '|' + d.session)[0]
    sess, trial = d.session.to_numpy(), d.trial.to_numpy()
    MA, MF = block(sess, trial, 'A'), block(sess, trial, 'F')
    Rm = blockR(sess, trial)
    y = demean(d.pre.to_numpy(), codes)[:, 0]; tr = demean(d.trial.to_numpy(float), codes)[:, 0]
    Rd, MAd, MFd = demean(Rm, codes), demean(MA, codes), demean(MF, codes)
    nR = Rd.shape[1]
    for name, Xfit, Xapp_cols in (('J1 joint (R + reward-free movement)', MFd, None), ('J0 reward terms only', None, None)):
        A = np.hstack([Rd] + ([Xfit] if Xfit is not None else []) + [tr[:, None]])
        pm = np.full(len(d), np.nan); prw = np.full(len(d), np.nan); pfree = np.full(len(d), np.nan)
        for f in range(5):
            trm, te = fold != f, fold == f
            At = A[trm]; G = At.T @ At; dg = np.diag(G).copy(); dg[dg <= 0] = 1e-12
            b = np.linalg.solve(G + 1e-4 * np.diag(dg) + 1e-12 * np.eye(len(dg)), At.T @ y[trm])
            prw[te] = Rd[te] @ b[:nR]
            if Xfit is not None:
                pm[te] = MAd[te] @ b[nR:nR + 16]
                pfree[te] = MFd[te] @ b[nR:nR + 16]
        d2 = d[['subject', 'session', 'site', 'trial']].copy()
        d2['mov'] = pm; d2['mov_free'] = pfree; d2['rew'] = prw; d2['spec'] = name
        store.append(d2)
P = pd.concat(store, ignore_index=True)
X = rows_an.merge(P, on=['subject', 'session', 'site', 'trial'])
for name in ['J1 joint (R + reward-free movement)', 'J0 reward terms only']:
    x = X[X.spec == name]
    out = {}
    for c in ['pre_an', 'rew', 'mov', 'mov_free']:
        xx = x.dropna(subset=[c])
        if len(xx) == 0:
            continue
        t = ck.tail_mouse(xx, col=c); sm = ck.summ(t).loc['5-20 s']
        out[c] = (round(sm['mean'], 4), int(sm['pos']), int(sm['mice']))
    print(name, out)
x = X[X.spec == 'J1 joint (R + reward-free movement)']
o = ck.tail_mouse(x, col='pre_an'); m = ck.tail_mouse(x, col='mov'); r = ck.tail_mouse(x, col='rew')
j = m.merge(o, on=['subject', 'tbin'], suffixes=('_m', '_o')).merge(r.rename(columns={'diff': 'diff_r'}), on=['subject', 'tbin'])
g = j[j.tbin == '5-20 s']
print('J1 share movement', round(g.diff_m.mean() / g.diff_o.mean(), 4), 'median', round((g.diff_m / g.diff_o).median(), 4),
      '| reward part', round(g.diff_r.mean(), 4), 'sum', round((g.diff_r + g.diff_m).mean(), 4), 'obs', round(g.diff_o.mean(), 4))
