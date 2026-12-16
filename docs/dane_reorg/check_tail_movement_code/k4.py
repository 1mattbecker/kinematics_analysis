"""K4: independent refit of the movement-transfer test (C). Own ridge/OLS, own folds rule (sorted sessions,
default_rng(0) permutation mod 5, as stage 6), reward part from the stage's held-out reward-model prediction (pred_fir)
as covariate or offset."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import ck

OUT = ck.OUT
des = pickle.load(open(f'{OUT}/designs.pkl', 'rb'))
own = pd.read_parquet(f'{OUT}/own_trials.parquet').sort_values(['session', 'trial']).reset_index(drop=True)
g = own.groupby('session')
own['rew_prev'] = g['rewarded'].shift(1).fillna(False).astype(bool) & g['resp'].shift(1).fillna(False).astype(bool)
# time since the last reward outcome before this go cue (rewarded trial outcome times)
tsr = np.full(len(own), np.inf)
for ses, ix in own.groupby('session').indices.items():
    o = own.outcome.to_numpy()[ix]; rw = own.rewarded.to_numpy()[ix] & own.resp.to_numpy()[ix]
    rt = np.sort(o[rw & np.isfinite(o)])
    cue = own.go_cue.to_numpy()[ix]
    j = np.searchsorted(rt, cue, 'left') - 1
    tsr[ix] = np.where(j >= 0, cue - rt[np.clip(j, 0, None)], np.inf)
own['since_reward'] = tsr
ip = pd.read_parquet(f'{ck.STAGE}/impulse_preds.parquet', columns=['subject', 'session', 'site', 'trial', 'region', 'obs', 'pred_fir'])
ip = ip[ip.region == 'latNAcc'].copy(); ip['subject'] = ip.subject.astype(str)
site = pd.read_parquet(f'{ck.STAGE}/site_trials.parquet', columns=['session', 'site', 'trial', 'region', 'pre'])
site = site[site.region == 'latNAcc'][['session', 'site', 'trial', 'pre']]
ip = ip.merge(site, on=['session', 'site', 'trial']).merge(own[['session', 'trial', 'rew_prev', 'since_reward']], on=['session', 'trial'])
ip = ip[ip.session.isin(des) & np.isfinite(ip.pre) & np.isfinite(ip.pred_fir)].reset_index(drop=True)
print('impulse rows (DA, ME+licks sessions, finite pre and held-out prediction):', len(ip), 'sessions', ip.session.nunique(), 'mice', ip.subject.nunique())
nb = 8
def block(sess, trial, key):
    out = np.zeros((len(sess), 2 * nb))
    df = pd.DataFrame(dict(s=sess, t=trial))
    for s, ix in df.groupby('s').indices.items():
        dd = des[s]
        pos = pd.Series(np.arange(len(dd['trial'])), index=dd['trial']).reindex(trial[ix]).to_numpy()
        ok = np.isfinite(pos)
        arr = np.hstack([dd['L' + key], dd['M' + key]])
        out[ix[ok]] = arr[pos[ok].astype(int)]
    return out


def demean(M, codes):
    df = pd.DataFrame(np.asarray(M, float).reshape(len(codes), -1))
    return (df - df.groupby(codes).transform('mean')).to_numpy()


rows_an = pd.read_parquet(f'{OUT}/rows.parquet')[['subject', 'session', 'site', 'trial', 'tbin', 'R', 'uid', 'pre']].rename(columns={'pre': 'pre_an'})
rows_an = rows_an[rows_an.tbin.isin(ck.OV)]
cols_all = list(range(2 * nb))
# lick columns 0..7 (L), ME columns 8..15 (M)
drop01 = [c for c in cols_all if c not in (0, 1, nb, nb + 1)]
specs = {
    'V1 free15 + pred covariate': dict(fit='free15', cols=cols_all, pred='cov'),
    'V1o free15, pred as offset': dict(fit='free15', cols=cols_all, pred='off'),
    'V1x free15, no reward term': dict(fit='free15', cols=cols_all, pred=None),
    'a: drop 0-2 s bins (free15 + cov)': dict(fit='free15', cols=drop01, pred='cov'),
    'a: drop 0-2 s bins (free15, offset)': dict(fit='free15', cols=drop01, pred='off'),
    'b: prev outcome not rewarded (+cov)': dict(fit='prevnot', cols=cols_all, pred='cov'),
    'b: prev not rewarded, drop 0-2 s (+cov)': dict(fit='prevnot', cols=drop01, pred='cov'),
    'b2: no reward in 30 s, MA, no reward term': dict(fit='nor30', cols=cols_all, pred=None),
    'b2: no reward in 20 s, MA, no reward term': dict(fit='nor20', cols=cols_all, pred=None),
    'b2: no reward in 30 s, drop 0-2 s': dict(fit='nor30', cols=drop01, pred=None),
    'b2: no reward in 20 s, drop 0-2 s': dict(fit='nor20', cols=drop01, pred=None),
}
preds = {}  # name -> arrays of movement prediction (all movement), reward-free-only, within-15s part, reward coef
store = []
for subj, d in ip.groupby('subject'):
    d = d.sort_values(['session', 'site', 'trial']).reset_index(drop=True)
    ses = np.sort(d.session.unique())
    fold_of = dict(zip(ses, np.random.default_rng(0).permutation(len(ses)) % 5))
    fold = d.session.map(fold_of).to_numpy()
    codes = pd.factorize(d.site + '|' + d.session)[0]
    sess, trial = d.session.to_numpy(), d.trial.to_numpy()
    MA, MF = block(sess, trial, 'A'), block(sess, trial, 'F')
    y = demean(d.pre.to_numpy(), codes)[:, 0]
    pf = demean(d.pred_fir.to_numpy(), codes)[:, 0]
    tr = demean(d.trial.to_numpy(float), codes)[:, 0]
    MAd, MFd = demean(MA, codes), demean(MF, codes)
    fitmask = dict(free15=np.ones(len(d), bool), prevnot=~d.rew_prev.to_numpy(), nor30=d.since_reward.to_numpy() > 30, nor20=d.since_reward.to_numpy() > 20)
    for name, sp in specs.items():
        cols = sp['cols']
        fm = fitmask[sp['fit']]
        X_raw = MF if sp['fit'] == 'free15' else MA
        # training design demeaned within site x session over the FIT rows only (intercept per site x session in the
        # fit subset); the prediction uses movement demeaned over all the mouse's rows
        codes_f = np.where(fm, codes, -1)
        def dm_fit(M):
            M = np.asarray(M, float).reshape(len(codes), -1)
            df = pd.DataFrame(M)
            mean = df[fm].groupby(codes[fm]).mean()
            sub = df - mean.reindex(codes).to_numpy()
            return sub.to_numpy()
        Xf = dm_fit(X_raw)
        yf = dm_fit(d.pre.to_numpy())[:, 0]
        pff = dm_fit(d.pred_fir.to_numpy())[:, 0]
        trf = dm_fit(d.trial.to_numpy(float))[:, 0]
        yy = yf - pff if sp['pred'] == 'off' else yf
        parts = [Xf[:, cols], trf[:, None]]
        if sp['pred'] == 'cov':
            parts.append(pff[:, None])
        A = np.hstack(parts)
        pm = np.full(len(d), np.nan); pfree = np.full(len(d), np.nan); coef_r = []
        for f in range(5):
            trm = (fold != f) & fm; te = fold == f
            if trm.sum() < 50 or te.sum() == 0:
                continue
            At = A[trm]
            G = At.T @ At; dg = np.diag(G).copy(); dg[dg <= 0] = 1e-12
            b = np.linalg.solve(G + 1e-4 * np.diag(dg) + 1e-12 * np.eye(len(dg)), At.T @ yy[trm])   # stage's lsq rule
            w = b[:len(cols)]
            pm[te] = MAd[te][:, cols] @ w
            pfree[te] = MFd[te][:, cols] @ w
            if sp['pred'] == 'cov':
                coef_r.append(b[-1])
        d2 = d[['subject', 'session', 'site', 'trial']].copy()
        d2['mov'] = pm; d2['mov_free'] = pfree
        d2['spec'] = name
        d2['rcoef'] = np.mean(coef_r) if coef_r else np.nan
        d2['predfir_dm'] = pf
        store.append(d2)
P = pd.concat(store, ignore_index=True)
# shifted control for V1: roll design rows by 150 trials within session
print('fits done')
X = rows_an.merge(P, on=['subject', 'session', 'site', 'trial'])
res = []
base = None
for name in specs:
    x = X[X.spec == name].dropna(subset=['mov'])
    t = ck.tail_mouse(x, col='mov')
    s = ck.summ(t)
    obs = ck.tail_mouse(x, col='pre_an')
    j = t.merge(obs.rename(columns={'diff': 'o'}), on=['subject', 'tbin'])
    for tb in ['5-8 s', '8-13 s', '13-20 s', '5-20 s']:
        gg = j[j.tbin == tb]
        r = dict(spec=name, tbin=tb, move_tail=s.loc[tb, 'mean'], mice=int(s.loc[tb, 'mice']), pos=int(s.loc[tb, 'pos']), p=s.loc[tb, 'p'],
                 obs_tail=gg.o.mean(), share_ratio=gg['diff'].mean() / gg.o.mean(), share_median=(gg['diff'] / gg.o).median(),
                 pos_share_mice=int((gg['diff'] > 0).sum()), rcoef=x.rcoef.mean())
        if tb == '5-20 s':
            tf = ck.tail_mouse(x, col='mov_free')
            r['move_free_only_tail'] = ck.summ(tf).loc['5-20 s', 'mean']
            tp = ck.tail_mouse(x, col='predfir_dm')
            r['predfir_tail_dm'] = ck.summ(tp).loc['5-20 s', 'mean']
        res.append(r)
R = pd.DataFrame(res)
pd.set_option('display.width', 250)
print(R[R.tbin == '5-20 s'].round(4).to_string())
R.to_csv(f'{OUT}/k4_results.csv', index=False)
# non-additivity pieces on the analysis rows (V1)
x = X[X.spec == 'V1 free15 + pred covariate'].dropna(subset=['mov'])
x = x.assign(pred_raw=x.merge(ip[['session', 'site', 'trial', 'pred_fir']], on=['session', 'site', 'trial']).pred_fir.to_numpy())
pieces = {}
for c in ['pre_an', 'predfir_dm', 'pred_raw', 'mov']:
    pieces[c] = ck.summ(ck.tail_mouse(x, col=c)).loc['5-20 s', 'mean']
a = x.rcoef.mean()
print('pieces', {k: round(v, 4) for k, v in pieces.items()}, 'reward coef (held-out fit mean)', round(a, 3),
      'a*pred_dm tail', round(a * pieces['predfir_dm'], 4), 'sum a*pred+mov', round(a * pieces['predfir_dm'] + pieces['mov'], 4))
# observed tail of demeaned pre vs raw pre (demeaning within site x session over ALL rows, as stage)
dm = ip.copy(); codes = pd.factorize(dm.site + '|' + dm.session)[0]
dm['pre_dm'] = demean(dm.pre.to_numpy(), codes)[:, 0]
xx = rows_an.merge(dm[['subject', 'session', 'site', 'trial', 'pre_dm']], on=['subject', 'session', 'site', 'trial'])
print('observed tail raw', round(ck.summ(ck.tail_mouse(xx, col='pre_an')).loc['5-20 s', 'mean'], 4), 'demeaned', round(ck.summ(ck.tail_mouse(xx, col='pre_dm')).loc['5-20 s', 'mean'], 4))
# decomposition of mov: licks vs ME by lag bin (V1): weights
pd.Series(pieces).to_csv(f'{OUT}/k4_pieces.csv')
