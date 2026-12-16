import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import ck

OUT = ck.OUT
own = pd.read_parquet(f'{OUT}/own_trials.parquet').sort_values(['session', 'trial']).reset_index(drop=True)
da = pd.read_parquet(f'{OUT}/da_win.parquet')
site = pd.read_parquet(f'{ck.STAGE}/site_trials.parquet', columns=['subject', 'session', 'trial', 'region', 'site', 'pre', 'include'])
site['subject'] = site.subject.astype(str)
site = site[site.region == 'latNAcc']
# previous trial outcome category
own['prev_cat'] = 'none'
g = own.groupby('session')
pr = g['resp'].shift(1); prw = g['rewarded'].shift(1)
own['prev_cat'] = np.where(pr.isna(), 'none', np.where(pr == False, 'prev no response', np.where(prw == True, 'prev rewarded', 'prev unrewarded')))
own['prev_load_trial_ok'] = g['trial'].diff() == 1
x = own[own.kept & own.resp].copy()
x['nlick'] = x.lick_post
x['grp'] = np.where(x.rewarded, 'rewarded', np.where(x.nlick.between(1, 2), 'U1-2', np.where(x.nlick >= 6, 'U6+', np.where(x.nlick.between(3, 5), 'U3-5', 'U0'))))
n0 = len(x)
x = x[(x.nc - x.outcome) >= 10.0]            # a full 5-10 s window before the next go cue
print('kept responded trials', n0, '-> with 10 s to next cue', len(x))
x = x.merge(da, on=['session', 'trial'])
subj = site[['session', 'site', 'subject']].drop_duplicates()
x = x.merge(subj, on=['session', 'site'])
x = x[np.isfinite(x.da_5_10)]
print('DA site-trials', len(x), 'trials', x[['session', 'trial']].drop_duplicates().shape[0])
print(x.groupby('grp').agg(rows=('da_5_10', 'size'), mice=('subject', 'nunique')))
print('share of groups by prev category'); print(pd.crosstab(x.grp, x.prev_cat, normalize='index').round(3))
x.to_parquet(f'{OUT}/k2_rows.parquet')


def demean(M, codes):
    df = pd.DataFrame(np.asarray(M, float).reshape(len(codes), -1))
    return (df - df.groupby(codes).transform('mean')).to_numpy()


def fit_diff(g, grp_a, grp_b, covs=(), strata=None, fe=True, y='da_5_10'):
    """coefficient of 1[grp_a] vs grp_b within one mouse, FE site x session, covariates."""
    g = g[g.grp.isin([grp_a, grp_b])].dropna(subset=[y] + list(covs))
    if g.grp.nunique() < 2:
        return np.nan
    codes = pd.factorize(g.site + '|' + g.session)[0] if fe else np.zeros(len(g), int)
    cols = [(g.grp == grp_a).astype(float).to_numpy()] + [g[c].to_numpy(float) for c in covs]
    if strata is not None:
        D = pd.get_dummies(g[strata]).to_numpy(float)[:, 1:]
        cols += [D[:, i] for i in range(D.shape[1])]
    A = demean(np.column_stack(cols), codes)
    yy = demean(g[y].to_numpy(float), codes)[:, 0]
    return np.linalg.lstsq(A, yy, rcond=None)[0][0]


def over_mice(fn):
    v = pd.Series({s: fn(g) for s, g in x.groupby('subject')}).dropna()
    return dict(mean=v.mean(), sem=v.sem(), mice=len(v), pos=int((v > 0).sum()), p=ck.wil(v))


rows = []
def add(name, d):
    rows.append(dict(analysis=name, **d)); print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()})

x['load'] = x.reward_load_7p5
x['one'] = 0.0
for tag, (a, b) in {'6+ vs 1-2': ('U6+', 'U1-2'), 'rewarded vs 1-2': ('rewarded', 'U1-2'), 'rewarded vs 6+': ('rewarded', 'U6+')}.items():
    add(f'{tag}: raw mouse means', over_mice(lambda g: g[g.grp == a].da_5_10.mean() - g[g.grp == b].da_5_10.mean() if (g.grp == a).any() and (g.grp == b).any() else np.nan))
    add(f'{tag}: FE site x session', over_mice(lambda g: fit_diff(g, a, b)))
    add(f'{tag}: FE + prev outcome dummies', over_mice(lambda g: fit_diff(g, a, b, strata='prev_cat')))
    add(f'{tag}: FE + reward-kernel load', over_mice(lambda g: fit_diff(g, a, b, covs=['load'])))
    add(f'{tag}: FE + prev outcome + load', over_mice(lambda g: fit_diff(g, a, b, covs=['load'], strata='prev_cat')))
    add(f'{tag}: FE + prev + load + Q_chosen + trial_rel', over_mice(lambda g: fit_diff(g, a, b, covs=['load', 'Q_chosen', 'trial_rel'], strata='prev_cat')))
    for pc in ['prev rewarded', 'prev unrewarded']:
        add(f'{tag}: within {pc}, FE', over_mice(lambda g: fit_diff(g[g.prev_cat == pc], a, b)))
        add(f'{tag}: within {pc}, FE + load', over_mice(lambda g: fit_diff(g[g.prev_cat == pc], a, b, covs=['load'])))
R = pd.DataFrame(rows)
R.to_csv(f'{OUT}/k2_da_5_10.csv', index=False)

# does the load differ between groups?  (the confound's size)
lm = x.groupby(['subject', 'grp']).load.mean().unstack()
print('mean reward-kernel load by group (mouse mean):\n', lm.mean().round(3))
print('6+ minus 1-2 load', (lm['U6+'] - lm['U1-2']).mean().round(4), 'rewarded minus 1-2', (lm['rewarded'] - lm['U1-2']).mean().round(4))
# slope of DA on load among all trials (FE), to translate load difference to DA
sl = []
for s, g in x.groupby('subject'):
    gg = g[g.grp.isin(['U1-2', 'U6+', 'rewarded'])]
    codes = pd.factorize(gg.site + '|' + gg.session)[0]
    A = demean(np.column_stack([gg.load, (gg.grp == 'rewarded').astype(float), (gg.grp == 'U6+').astype(float)]), codes)
    yy = demean(gg.da_5_10.to_numpy(), codes)[:, 0]
    sl.append(np.linalg.lstsq(A, yy, rcond=None)[0][0])
print('DA per unit load (FE, group dummies)', np.mean(sl).round(3), 'load-implied 6+ minus 1-2', (np.mean(sl) * (lm['U6+'] - lm['U1-2']).mean()).round(4))

# ME and lick rate 2-10 s: rewarded vs 6+ within prev-outcome subsets (mouse means then mean over mice)
mm = []
for pc in ['all', 'prev rewarded', 'prev unrewarded']:
    xx = x if pc == 'all' else x[x.prev_cat == pc]
    xx = xx.drop_duplicates(['session', 'trial'])
    for var in ['lick_rate_2_10', 'me_2_10', 'lick_rate_5_10', 'me_5_10', 'lick_rate_2_5', 'me_2_5']:
        m = xx.groupby(['subject', 'grp'])[var].mean().unstack()
        row = dict(subset=pc, var=var, n_trials=len(xx))
        for gname in ['rewarded', 'U6+', 'U1-2']:
            row[gname] = m[gname].mean() if gname in m else np.nan
        dd = (m['U6+'] - m['rewarded']).dropna()
        row['6+ minus rewarded'] = dd.mean(); row['mice'] = len(dd); row['p'] = ck.wil(dd)
        mm.append(row)
mm = pd.DataFrame(mm); print(mm.round(3).to_string()); mm.to_csv(f'{OUT}/k2_me_lick_match.csv', index=False)
cnts = x.drop_duplicates(['session', 'trial']).groupby(['prev_cat', 'grp']).size().unstack(); print(cnts); cnts.to_csv(f'{OUT}/k2_trial_counts.csv')

# DA at the next go cue (tail) for these trials: next trial's pre, with stage held-out reward prediction as covariate
ip = pd.read_parquet(f'{ck.STAGE}/impulse_preds.parquet', columns=['session', 'site', 'trial', 'region', 'obs', 'pred_fir'])
ip = ip[ip.region == 'latNAcc'].drop(columns='region')
nxt = x[['subject', 'session', 'site', 'trial', 'grp', 'prev_cat', 'nc', 'outcome', 'Q_chosen']].copy()
nxt['trial'] = nxt.trial + 1
nxt = nxt.merge(site[['session', 'site', 'trial', 'pre', 'include']], on=['session', 'site', 'trial']).merge(ip, on=['session', 'site', 'trial'], how='left')
nxt = nxt[nxt.include & np.isfinite(nxt.pre)]
nxt['dt'] = nxt.nc - nxt.outcome
print('next-cue rows', len(nxt))
rows = []
for lo, hi in ((5, 20), (10, 20), (5, 10)):
    z = nxt[(nxt.dt > lo) & (nxt.dt <= hi)]
    def f(g, a, b, cov=()):
        return fit_diff(g.assign(da_5_10=g.pre), a, b, covs=cov)
    xs = x
    x = z.assign(da_5_10=z.pre)  # reuse over_mice on 'x'
    for a, b in (('U6+', 'U1-2'), ('rewarded', 'U1-2')):
        for nm, cov, st in (('FE', (), None), ('FE + held-out reward-tail pred', ('pred_fir',), None), ('FE + pred + prev', ('pred_fir',), 'prev_cat')):
            rows.append(dict(window=f'dt {lo}-{hi}', contrast=f'{a} vs {b}', adj=nm, n=len(z), **over_mice(lambda g: fit_diff(g, a, b, covs=cov, strata=st, y='pre'))))
    x = xs
N = pd.DataFrame(rows); print(N.round(4).to_string()); N.to_csv(f'{OUT}/k2_next_cue.csv', index=False)
