import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import ck

OUT = ck.OUT
d = pd.read_parquet(f'{OUT}/rows.parquet')
d = d[d.tbin.isin(ck.OV)].copy()
tri = d.drop_duplicates('uid').copy()
obs = ck.tail_mouse(d)
obs_ov = obs.set_index(['subject', 'tbin'])['diff']
res = []


def report(name, x, w=None, base=None):
    t = ck.tail_mouse(x, w=w)
    s = ck.summ(t)
    j = t.merge(obs.rename(columns={'diff': 'd0'}), on=['subject', 'tbin'])
    rw = x[x.R == 1]; nr = x[x.R == 0]
    for tb in ['5-8 s', '8-13 s', '13-20 s', '5-20 s']:
        g = j[j.tbin == tb]
        res.append(dict(variant=name, tbin=tb, tail=s.loc[tb, 'mean'], mice=int(s.loc[tb, 'mice']), pos=int(s.loc[tb, 'pos']), p=s.loc[tb, 'p'],
                        share_ratio=g['diff'].mean() / g.d0.mean(), share_median=(g['diff'] / g.d0).median(),
                        n_rows_after_reward=int(len(rw[rw.tbin == tb])) if tb != '5-20 s' else len(rw), n_rows_after_noreward=int(len(nr[nr.tbin == tb])) if tb != '5-20 s' else len(nr)))
    print(name, res[-1])
    return t


# restricted comparison as builder: no late lick + lowest third of pre-cue ME 3 s within session
nolate = d.late_licks_p == 0
tri['r_sess'] = tri.groupby('session').me_pre3.rank(method='first', pct=True)
tri['r_grp'] = tri.groupby(['session', 'R']).me_pre3.rank(method='first', pct=True)
d = d.merge(tri[['uid', 'r_sess', 'r_grp']], on='uid').reset_index(drop=True)
nolate = d.late_licks_p == 0
low_s = d.r_sess <= 1 / 3
low_g = d.r_grp <= 1 / 3
report('A session thirds (builder rule)', d[nolate & low_s])
report('K3a thirds within session x previous outcome', d[nolate & low_g])
report('K3a low ME within prev outcome only (no late-lick rule off)', d[low_g])

# residual ME difference
for nm, m in (('session thirds', nolate & low_s), ('thirds within previous-outcome group', nolate & low_g)):
    x = d[m]
    for c in ['me_pre3', 'me_pre1']:
        t = ck.tail_mouse(x, col=c)
        s = ck.summ(t).loc['5-20 s']
        print('residual', nm, c, round(s['mean'], 4), int(s['pos']), '/', int(s['mice']), 'p', round(s['p'], 4))
        res.append(dict(variant=f'resid {c} diff, {nm}', tbin='5-20 s', tail=s['mean'], mice=int(s['mice']), pos=int(s['pos']), p=s['p']))
    print(' kept share after reward / after no reward:', round(((m) & (d.R == 1)).sum() / (d.R == 1).sum(), 3), round(((m) & (d.R == 0)).sum() / (d.R == 0).sum(), 3))

# K3b: weight unrewarded-previous rows to the rewarded-previous distribution of pre-cue ME (5 quantile bins), within mouse x time bin
def match_weights(x, col, nq=5):
    x = x.copy(); x['w'] = np.nan
    x['uid_ok'] = True
    for (subj, tb), g in x.groupby(['subject', 'tbin']):
        r = g[g.R == 1]; u = g[g.R == 0]
        if r.uid.nunique() < 20 or u.uid.nunique() < 20:
            continue
        edges = np.unique(np.quantile(r[col].dropna(), np.linspace(0, 1, nq + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        br = pd.cut(r[col], edges, labels=False); bu = pd.cut(u[col], edges, labels=False)
        pr = br.value_counts(normalize=True); pu = bu.value_counts(normalize=True)
        wu = bu.map(lambda q: pr.get(q, 0) / pu.get(q, np.nan))
        x.loc[u.index, 'w'] = wu.to_numpy(); x.loc[r.index, 'w'] = 1.0
    return x.dropna(subset=['w'])


for col, nm in (('me_pre3', 'ME 3 s raw'), ('r_sess', 'ME 3 s percentile in session')):
    for rule, m in (('no late lick both', nolate), ('all rows (no late-lick rule)', pd.Series(True, index=d.index))):
        x = match_weights(d[m], col)
        # effective n of weights
        t = report(f'K3b match on {nm}; {rule}', x, w='w')
        t.to_csv(f'{OUT}/k3b_{col}_{"nl" if m is nolate else "all"}.csv', index=False)
        bal = []
        for R in (1.0, 0.0):
            g = x[x.R == R]
            bal.append(np.average(g[col], weights=g.w))
        print('   weighted mean', col, 'rew', round(bal[0], 4), 'unrew', round(bal[1], 4))
# (note) 
# also 10 bins and match on ME + ME 5 s window together via bins of me_pre3 within no-late-lick
x = match_weights(d[nolate], 'me_pre3', nq=10); report('K3b match 10 quantile bins (ME 3 s); no late lick', x, w='w')
x = match_weights(d[nolate], 'me_pre5', nq=5); report('K3b match ME 5 s; no late lick', x, w='w')

# K3c: do still trials differ in Q_chosen, trial position, RT?
still = d[nolate & low_s].copy()
print('K3c still rows', len(still))
cmp_ = []
for c in ['Q_chosen', 'trial_rel', 'rt', 'trial']:
    t = ck.tail_mouse(still.drop_duplicates('uid').assign(**{c: still.drop_duplicates('uid')[c].astype(float)}), col=c) if False else None
    m = still.drop_duplicates('uid').groupby(['subject', 'R'])[c].mean().unstack()
    dd = (m[1.0] - m[0.0]).dropna()
    m2 = d.drop_duplicates('uid').groupby(['subject', 'R'])[c].mean().unstack(); d2 = (m2[1.0] - m2[0.0]).dropna()
    cmp_.append(dict(var=c, still_rew=m[1.0].mean(), still_unrew=m[0.0].mean(), still_diff=dd.mean(), still_pos=int((dd > 0).sum()), still_p=ck.wil(dd),
                     all_diff=d2.mean(), all_pos=int((d2 > 0).sum()), all_p=ck.wil(d2)))
cmp_ = pd.DataFrame(cmp_); print(cmp_.round(4).to_string()); cmp_.to_csv(f'{OUT}/k3c_balance.csv', index=False)


def adj_tail(x, covs, fe=False):
    """per mouse OLS pre ~ bin dummies + R x bin + covariates; tail = mean of the 3 R x bin coefficients (5-20 s) ."""
    out = []
    for subj, g in x.groupby('subject'):
        g = g.dropna(subset=['pre'] + covs)
        ok = True
        cols = []; names = []
        for tb in ck.OV:
            gg = g[g.tbin == tb]
            if gg[gg.R == 1].uid.nunique() < 20 or gg[gg.R == 0].uid.nunique() < 20:
                ok = False
        if not ok:
            continue
        D = pd.get_dummies(g.tbin)[ck.OV].to_numpy(float)
        RX = D * g.R.to_numpy(float)[:, None]
        Cv = np.column_stack([g[c].to_numpy(float) for c in covs]) if covs else np.empty((len(g), 0))
        A = np.column_stack([D, RX, Cv])
        y = g.pre.to_numpy(float)
        if fe:
            codes = pd.factorize(g.site + '|' + g.session)[0]
            df = pd.DataFrame(np.column_stack([A, y])); df = df - df.groupby(codes).transform('mean'); M = df.to_numpy(); A, y = M[:, :-1], M[:, -1]
            A = A[:, 3:]  # drop bin dummies (collinear after demeaning is fine but keep simple)
            b = np.linalg.lstsq(A, y, rcond=None)[0]
            out.append(dict(subject=subj, diff=b[:3].mean()))
        else:
            b = np.linalg.lstsq(A, y, rcond=None)[0]
            out.append(dict(subject=subj, diff=b[3:6].mean()))
    o = pd.DataFrame(out)
    return o


rows = []
for nm, x in (('unrestricted', d), ('still (A)', still)):
    for cv_name, covs in (('none', []), ('Q_chosen', ['Q_chosen']), ('trial_rel', ['trial_rel']), ('Q_chosen + trial_rel', ['Q_chosen', 'trial_rel']),
                          ('Q + trial + me_pre3', ['Q_chosen', 'trial_rel', 'me_pre3'])):
        for fe in (False, True):
            o = adj_tail(x, covs, fe)
            rows.append(dict(sample=nm, covariates=cv_name, fe_site_session=fe, tail=o['diff'].mean(), mice=len(o), pos=int((o['diff'] > 0).sum()), p=ck.wil(o['diff'])))
A = pd.DataFrame(rows)
# shares: still / unrestricted, same covariates, same mice
sh = []
for cv_name in A.covariates.unique():
    for fe in (False, True):
        a = A[(A.covariates == cv_name) & (A.fe_site_session == fe)].set_index('sample')
        sh.append(dict(covariates=cv_name, fe=fe, unrestricted=a.loc['unrestricted', 'tail'], still=a.loc['still (A)', 'tail'],
                       share=a.loc['still (A)', 'tail'] / a.loc['unrestricted', 'tail'], mice_still=a.loc['still (A)', 'mice'], pos_still=a.loc['still (A)', 'pos']))
sh = pd.DataFrame(sh); print(sh.round(4).to_string()); sh.to_csv(f'{OUT}/k3c_adjusted_share.csv', index=False)
pd.DataFrame(res).to_csv(f'{OUT}/k3_results.csv', index=False)
