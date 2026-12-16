import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import ck

d, cnt = ck.load_rows()
print(cnt.to_string())
cnt.to_csv(f'{ck.OUT}/k1_counts.csv', index=False)
print(d.groupby('R').agg(rows=('pre', 'size'), trials=('uid', 'nunique')))
d.to_parquet(f'{ck.OUT}/rows.parquet')

obs = ck.tail_mouse(d)
so = ck.summ(obs); print('OBSERVED\n', so.round(4))
so.to_csv(f'{ck.OUT}/k1_observed.csv')

# thirds of pre-cue ME over the session's unique analysis trials
tri = d.drop_duplicates('uid').copy()
for w in (2, 3, 5):
    r = tri.groupby('session')[f'me_pre{w}'].rank(method='first', pct=True)
    tri[f'low{w}'] = (r <= 1 / 3) & tri[f'me_pre{w}'].notna()
d = d.merge(tri[['uid', 'low2', 'low3', 'low5']], on='uid')
nolate = (d.late_licks_p == 0)
variants = {'both ME3': nolate & d.low3, 'both ME2': nolate & d.low2, 'both ME5': nolate & d.low5,
            'no late lick only': nolate, 'low ME3 only': d.low3}
res = []
for vn, m in variants.items():
    x = d[m]
    t = ck.tail_mouse(x)
    s = ck.summ(t)
    base = obs.rename(columns={'diff': 'diff0'})
    j = t.merge(base, on=['subject', 'tbin'])
    share = {}
    for tb, g in j.groupby('tbin'):
        share[tb] = (g['diff'].mean() / g.diff0.mean(), (g['diff'] / g.diff0).median())
    nR = x[x.tbin.isin(ck.OV)].groupby('R').size()
    for tb in ['5-8 s', '8-13 s', '13-20 s', '5-20 s']:
        if tb in s.index:
            res.append(dict(variant=vn, tbin=tb, **s.loc[tb].to_dict(), share_ratio=share[tb][0], share_median=share[tb][1],
                            n_after_reward=int(nR.get(1.0, 0)), n_after_noreward=int(nR.get(0.0, 0))))
res = pd.DataFrame(res)
print(res.round(3).to_string())
res.to_csv(f'{ck.OUT}/k1_a_summary.csv', index=False)
u = d[d.tbin.isin(ck.OV)]
print('unrestricted rows after R/noR', u.groupby('R').size().to_dict())
# balance on still rows (5-20 s): pre-cue ME 3 s difference, per mouse
x = d[variants['both ME3'] & d.tbin.isin(ck.OV)]
for c in ['me_pre3', 'me_pre1', 'pre_licks']:
    t = ck.tail_mouse(x.assign(**{c: x[c].astype(float)}), col=c)
    print('balance', c, ck.summ(t).loc['5-20 s'].round(4).to_dict())
tu = ck.tail_mouse(u, col='me_pre3'); print('unrestricted me_pre3 diff', ck.summ(tu).loc['5-20 s'].round(4).to_dict())

# B: dose within rewarded
rew = d[(d.R == 1)].copy()
tri = rew.drop_duplicates('uid').copy()
doses = {'lick_post': 'lick_post_p', 'me_post': 'me_post_p'}
for k, c in doses.items():
    g = tri.groupby('session')[c]
    tri[f'z_{k}'] = (tri[c] - g.transform('mean')) / g.transform('std')
    r = tri.groupby('session')[c].rank(method='first', pct=True)
    tri[f'third_{k}'] = np.where(tri[c].notna(), np.ceil(r * 3 - 1e-12).clip(1, 3), np.nan)
rew = rew.merge(tri[['uid'] + [f'z_{k}' for k in doses] + [f'third_{k}' for k in doses]], on='uid')


def demean(M, codes):
    M = np.asarray(M, float)
    if M.ndim == 1:
        M = M[:, None]
    df = pd.DataFrame(M)
    return (df - df.groupby(codes).transform('mean')).to_numpy()


bs = []
for k in doses:
    x = rew.dropna(subset=[f'z_{k}', 'pre'])
    for subj, g in x.groupby('subject'):
        codes = pd.factorize(g.site + '|' + g.session)[0]
        dm = pd.get_dummies(g.tbin).to_numpy(float)[:, 1:]
        A = demean(np.column_stack([g[f'z_{k}'], g.trial, dm]), codes)
        y = demean(g.pre.to_numpy(), codes)[:, 0]
        b = np.linalg.lstsq(A, y, rcond=None)[0]
        bs.append(dict(dose=k, subject=subj, slope=b[0], rows=len(g)))
bs = pd.DataFrame(bs)
bsum = bs.groupby('dose').slope.agg(mean='mean', sem='sem', mice='size', pos=lambda v: int((v > 0).sum()), p=ck.wil)
print('B slopes\n', bsum.round(4))
bs.to_csv(f'{ck.OUT}/k1_b_slopes_mouse.csv', index=False); bsum.to_csv(f'{ck.OUT}/k1_b_slopes.csv')
# thirds: tail of third vs after-no-reward cells of same bin (all no-reward rows)
nor = d[d.R == 0]
th = []
for k in doses:
    for t3 in (1, 2, 3):
        x = pd.concat([rew[rew[f'third_{k}'] == t3], nor])
        t = ck.tail_mouse(x)
        s = ck.summ(t).loc['5-20 s']
        th.append(dict(dose=k, third=t3, **s.to_dict(), dose_value=rew[rew[f'third_{k}'] == t3].drop_duplicates('uid')['lick_post_p' if k == 'lick_post' else 'me_post_p'].mean()))
th = pd.DataFrame(th); print(th.round(3).to_string()); th.to_csv(f'{ck.OUT}/k1_b_thirds.csv', index=False)
