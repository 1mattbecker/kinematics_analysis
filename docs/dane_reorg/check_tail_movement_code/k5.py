import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import ck

OUT = ck.OUT
d = pd.read_parquet(f'{OUT}/rows.parquet')
d = d[d.tbin.isin(ck.OV)].copy()
tri = d.drop_duplicates('uid').copy()
# thirds of pre-cue ME 3 s within session x previous outcome (over unique trials of the after-reward set) AND within session (all trials)
tri['r_sess'] = tri.groupby('session').me_pre3.rank(method='first', pct=True)
tri['r_rew'] = np.nan
m = tri.R == 1
tri.loc[m, 'r_rew'] = tri[m].groupby('session').me_pre3.rank(method='first', pct=True)
d = d.merge(tri[['uid', 'r_sess', 'r_rew']], on='uid').reset_index(drop=True)
nolate = d.late_licks_p == 0
nor = d[d.R == 0]
rew = d[d.R == 1]
obs = ck.tail_mouse(d)


def tail_with(rew_sub, nor_sub, min_cell=20):
    # rows counted by site-trials for the cell rule to match the stage's mouse counts
    x = pd.concat([rew_sub, nor_sub])
    x = x.assign(uid=x.uid + '|' + x.site)
    return ck.tail_mouse(x, min_cell=min_cell)


cases = {
    'after-reward still (no late lick & lowest third ME, session thirds); no-reward side unrestricted': (rew[(rew.late_licks_p == 0) & (rew.r_sess <= 1 / 3)], nor),
    'after-reward no late lick only; no-reward side unrestricted': (rew[rew.late_licks_p == 0], nor),
    'after-reward lowest third ME (session thirds) only; no-reward side unrestricted': (rew[rew.r_sess <= 1 / 3], nor),
    'after-reward highest third ME (session thirds); no-reward side unrestricted': (rew[rew.r_sess > 2 / 3], nor),
    'after-reward still, lowest third ME among after-reward trials; no-reward unrestricted': (rew[(rew.late_licks_p == 0) & (rew.r_rew <= 1 / 3)], nor),
    'after-reward top third ME among after-reward trials; no-reward unrestricted': (rew[rew.r_rew > 2 / 3], nor),
    'after-reward top third ME, still (no late lick); no-reward unrestricted': (rew[(rew.late_licks_p == 0) & (rew.r_sess > 2 / 3)], nor),
    'both sides still (A)': (rew[(rew.late_licks_p == 0) & (rew.r_sess <= 1 / 3)], nor[(nor.late_licks_p == 0) & (nor.r_sess <= 1 / 3)]),
}
res = []
for nm, (a, b) in cases.items():
    t = tail_with(a, b)
    j = t.merge(obs.rename(columns={'diff': 'o'}), on=['subject', 'tbin'])
    for tb in ['5-8 s', '8-13 s', '13-20 s', '5-20 s']:
        g = j[j.tbin == tb]
        ratio = g['diff'] / g.o
        res.append(dict(case=nm, tbin=tb, tail=g['diff'].mean(), mice=len(g), pos=int((g['diff'] > 0).sum()), p=ck.wil(g['diff']), unrestricted_same_mice=g.o.mean(),
                        ratio_of_means=g['diff'].mean() / g.o.mean(), per_mouse_ratio_mean=ratio.mean(), per_mouse_ratio_median=ratio.median(),
                        ratio_lt1_mice=int((ratio < 1).sum()), ratio_p_vs_1=ck.wil(ratio - 1),
                        n_rew_rows=int(len(a[a.tbin == tb])) if tb != '5-20 s' else len(a), n_nor_rows=int(len(b[b.tbin == tb])) if tb != '5-20 s' else len(b)))
R = pd.DataFrame(res)
pd.set_option('display.width', 300); pd.set_option('display.max_colwidth', 90)
print(R[R.tbin == '5-20 s'].drop(columns='tbin').round(3).to_string())
R.to_csv(f'{OUT}/k5_results.csv', index=False)
print(R[R.tbin != '5-20 s'][['case', 'tbin', 'tail', 'unrestricted_same_mice', 'ratio_of_means', 'per_mouse_ratio_median']].round(3).to_string())

# dose within after-reward rows: DA vs concurrent ME (3 s pre-cue), z within session, bin + site x session FE, trial trend
def demean(M, codes):
    df = pd.DataFrame(np.asarray(M, float).reshape(len(codes), -1))
    return (df - df.groupby(codes).transform('mean')).to_numpy()
tri = rew.drop_duplicates('uid').copy()
for c in ['me_pre3', 'me_post_p', 'lick_post_p']:
    gg = tri.groupby('session')[c]
    tri['z_' + c] = (tri[c] - gg.transform('mean')) / gg.transform('std')
x = rew.merge(tri[['uid'] + [c for c in tri if c.startswith('z_')]], on='uid')
sl = []
for subj, g in x.groupby('subject'):
    g = g.dropna(subset=['z_me_pre3', 'z_me_post_p', 'z_lick_post_p', 'pre'])
    codes = pd.factorize(g.site + '|' + g.session)[0]
    dm = pd.get_dummies(g.tbin).to_numpy(float)[:, 1:]
    for nm, cols in (('pre-cue ME 3 s alone', ['z_me_pre3']), ('post-reward licks alone', ['z_lick_post_p']), ('both', ['z_me_pre3', 'z_lick_post_p']), ('three', ['z_me_pre3', 'z_lick_post_p', 'z_me_post_p'])):
        A = demean(np.column_stack([g[c] for c in cols] + [g.trial, dm]), codes)
        yv = demean(g.pre.to_numpy(), codes)[:, 0]
        b = np.linalg.lstsq(A, yv, rcond=None)[0]
        for i, c in enumerate(cols):
            sl.append(dict(subject=subj, model=nm, term=c, slope=b[i]))
S = pd.DataFrame(sl).groupby(['model', 'term']).slope.agg(mean='mean', sem='sem', mice='size', pos=lambda v: int((v > 0).sum()), p=ck.wil)
print('within after-reward trials, DA pre-cue level per SD of ...'); print(S.round(4))
S.to_csv(f'{OUT}/k5_dose.csv')
