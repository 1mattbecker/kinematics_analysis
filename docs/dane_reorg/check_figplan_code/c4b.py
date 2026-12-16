"""Check 4b: NE pre-cue switch term with pre-cue ME in other forms; why ME takes it."""
from common import *
d = pd.read_parquet(OUT + 'd.parquet')
cells = cells_ok(d); dc = restrict(d, cells)
x = dc[dc.s5_ok].dropna(subset=['pre', 'Q_chosen', 'trial_frac', 'tail_cue', 'me_pre'])
ne = x[x.region == 'PL'].copy()
print('ME pre: quantiles', ne.me_pre.quantile([.01, .5, .9, .99, 1]).round(2).to_dict())
print('mean me_pre on switch vs stay', ne.groupby('sw').me_pre.mean().round(3).to_dict(), ' pre:', ne.groupby('sw').pre.mean().round(3).to_dict())
print('trial-level corr(pre, me_pre) NE', ne[['pre', 'me_pre']].corr().iloc[0, 1].round(3), ' DA', x[x.region=='latNAcc'][['pre','me_pre']].corr().iloc[0,1].round(3))
ne['me_log'] = np.log1p(ne.me_pre.clip(lower=0)); ne['me_clip'] = ne.me_pre.clip(upper=ne.me_pre.quantile(.99))
ne['me_rank'] = ne.groupby(['site', 'ses_idx']).me_pre.rank(pct=True)
ne['me_bin'] = (ne.me_pre > 0.5).astype(float)
def pre_fit(x, covs):
    out = []
    for (reg, subj, site, ses), g in x.groupby(['region', 'subject', 'site', 'ses_idx']):
        if len(g) < 50: continue
        X = np.column_stack([np.ones(len(g)), g.Q_chosen, g.trial_frac] + [g[c] for c in covs])
        b = np.linalg.lstsq(X, g.pre.to_numpy(float), rcond=None)[0]
        out.append(dict(subject=subj, site=site, **dict(zip(['icpt', 'Q', 'tf'] + covs, b))))
    return pd.DataFrame(out)
for nm, covs in [('tail+sw', ['tail_cue', 'sw']), ('tail+sw+me_clip', ['tail_cue', 'sw', 'me_clip']), ('tail+sw+me_log', ['tail_cue', 'sw', 'me_log']),
                 ('tail+sw+me_rank', ['tail_cue', 'sw', 'me_rank']), ('tail+sw+me>0.5', ['tail_cue', 'sw', 'me_bin'])]:
    print(nm, fmt(summ(pre_fit(ne, covs), ['Q', 'sw', 'me_clip', 'me_log', 'me_rank', 'me_bin'])))
print('share of NE trials with me_pre > 0.5:', ne.me_bin.mean().round(3), 'switch trials', ne[ne.sw == 1].me_bin.mean().round(3), 'stay', ne[ne.sw == 0].me_bin.mean().round(3))
