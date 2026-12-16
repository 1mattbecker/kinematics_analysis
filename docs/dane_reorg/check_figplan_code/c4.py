"""Check 4: S3 (pre-cue switch term, + ME as covariate) and S4 (next switch ~ response within outcome)."""
from common import *
import statsmodels.api as sm
d = pd.read_parquet(OUT + 'd.parquet')
cells = cells_ok(d)
dc = restrict(d, cells)
x = dc[dc.s5_ok].dropna(subset=['pre', 'Q_chosen', 'trial_frac', 'tail_cue'])
print('S3 rows', x.groupby('region').agg(n=('trial', 'size'), sess=('ses_idx', 'nunique'), mice=('subject', 'nunique')).to_string())
def pre_fit(x, covs):
    out = []
    for (reg, subj, site, ses), g in x.groupby(['region', 'subject', 'site', 'ses_idx']):
        if len(g) < 50: continue
        y = g.pre.to_numpy(float)
        X = np.column_stack([np.ones(len(g)), g.Q_chosen, g.trial_frac] + [g[c] for c in covs])
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        if ok.sum() < 50: continue
        b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
        out.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, **dict(zip(['icpt', 'Q', 'tf'] + covs, b))))
    return pd.DataFrame(out)
for reg in ['latNAcc', 'PL']:
    xr = x[x.region == reg]
    print('==', reg, 'me_pre finite', xr.me_pre.notna().mean().round(3))
    for nm, covs in [('switch', ['sw']), ('tail+switch', ['tail_cue', 'sw']), ('switch+prev', ['sw', 'prev_rew']),
                     ('switch+ME', ['sw', 'me_pre']), ('tail+switch+ME', ['tail_cue', 'sw', 'me_pre'])]:
        xx = xr.dropna(subset=covs)
        f = pre_fit(xx, covs)
        print(nm, len(f), 'rows', len(xx), 'sessions', xx.ses_idx.nunique(), 'mice', xx.subject.nunique(), fmt(summ(f, ['Q', 'sw', 'tail_cue', 'me_pre', 'prev_rew'])))
    # also the same rows without ME to see if rows lost
    xx = xr.dropna(subset=['me_pre']); f = pre_fit(xx, ['tail_cue', 'sw']); print('same ME rows, tail+switch no ME', len(xx), fmt(summ(f, ['Q', 'sw'])))

# ---------- S4
recs_trials = d[['ses_idx', 'trial', 'sw']]  # sw only defined on s5 rows; need the next responded trial's switch from the s5 sequence
# next responded trial (any, from records) -> recompute via the records order
import pickle
recs = pickle.load(open(RECS, 'rb'))
nxt = []
for r in recs:
    t = r['trials'].sort_values('trial')
    resp = t.animal_response.isin([0, 1]).to_numpy()
    ch = t.animal_response.where(resp).to_numpy(float)
    idx = np.where(resp)[0]
    c = ch[idx]
    sw = np.r_[np.nan, (c[1:] != c[:-1]).astype(float)]
    swn = np.r_[sw[1:], np.nan]
    nxt.append(pd.DataFrame(dict(ses_idx=r['ses_idx'], trial=t.trial.to_numpy()[idx].astype(int), sw_next=swn)))
nxt = pd.concat(nxt)
y = d.merge(nxt, on=['ses_idx', 'trial'], how='left')
y = y[y.sw_next.notna()].copy()
for w in ['full_0_2']:
    y['z'] = y.groupby(['site', 'ses_idx'])[w].transform(lambda v: (v - v.mean()) / v.std())
    y['zme'] = y.groupby(['site', 'ses_idx']).me_full_0_2.transform(lambda v: (v - v.mean()) / v.std())
    y['zlk'] = y.groupby(['site', 'ses_idx']).licks_full_0_2.transform(lambda v: (v - v.mean()) / v.std())
    y['zmp'] = y.groupby(['site', 'ses_idx']).me_pre.transform(lambda v: (v - v.mean()) / v.std())
print('S4 rows', y.groupby('region').agg(n=('trial', 'size'), sess=('ses_idx', 'nunique')).to_string())
# one row per mouse x trial: average the z of the sites of a mouse in a session-trial
res = []
for reg in ['latNAcc', 'PL']:
    yr = y[y.region == reg]
    g = yr.groupby(['subject', 'ses_idx', 'trial']).agg(z=('z', 'mean'), zme=('zme', 'mean'), zlk=('zlk', 'mean'), zmp=('zmp', 'mean'),
        sw_next=('sw_next', 'first'), rewarded=('rewarded', 'first'), Q=('Q_chosen', 'first'), R1=('R1', 'first'), R2=('R2', 'first'),
        tf=('trial_frac', 'first'), rew_prev=('prev_rew', 'first')).reset_index()
    for outc in [True, False]:
        for mv in [False, True]:
            vals = []
            for subj, m in g[g.rewarded == outc].groupby('subject'):
                if m.sw_next.sum() < 15: continue
                cols = ['Q', 'R1', 'R2', 'tf', 'z'] + (['zme', 'zmp', 'zlk'] if mv else [])
                mm = m.dropna(subset=cols)
                X = sm.add_constant(mm[cols].astype(float))
                try:
                    fit = sm.Logit(mm.sw_next.astype(float), X).fit(disp=0, maxiter=100)
                    vals.append(dict(subject=subj, b=fit.params['z']))
                except Exception as e:
                    print('fail', subj, e)
            v = pd.DataFrame(vals)
            p = wilcoxon(v.b).pvalue
            print(reg, 'after', 'reward' if outc else 'no reward', '+movement' if mv else '', f"{v.b.mean():+.3f} ({(v.b>0).sum()}/{len(v)}, p {p:.1e})")
    # without Q/R1/R2 covariates ("raw" within-outcome)
    # direction pooled across outcomes (not split) for comparison
    vals = []
    for subj, m in g.groupby('subject'):
        mm = m.dropna(subset=['Q', 'R1', 'R2', 'tf', 'z']); X = sm.add_constant(mm[['Q', 'R1', 'R2', 'tf', 'z']].astype(float))
        vals.append(sm.Logit(mm.sw_next.astype(float), X).fit(disp=0).params['z'])
    print(reg, 'pooled over outcomes (not split)', f"{np.mean(vals):+.3f} ({(np.array(vals)>0).sum()}/{len(vals)})")
    # with rewarded as a covariate too
    vals = []
    for subj, m in g.groupby('subject'):
        mm = m.assign(rw=m.rewarded.astype(float)).dropna(subset=['Q', 'R1', 'R2', 'tf', 'z']); X = sm.add_constant(mm[['Q', 'R1', 'R2', 'tf', 'z', 'rw']].astype(float))
        vals.append(sm.Logit(mm.sw_next.astype(float), X).fit(disp=0).params['z'])
    print(reg, 'pooled, + outcome as covariate', f"{np.mean(vals):+.3f} ({(np.array(vals)>0).sum()}/{len(vals)})")
