"""Check 5: laterality, own code, from stored s5_rows (DA latNAcc, s5_ok rows with a left/right choice)."""
import pickle
from common import *

s5 = pd.read_parquet(S5)
x = s5[(s5.region == 'latNAcc') & s5.s5_ok & s5.choice.isin([0.0, 1.0])].copy()
x['side'] = x.site.str.extract(r'\((L|R)\)')[0]
x['right'] = (x.choice == 1.0)
x['contra'] = np.where(x.side == 'L', x.right, ~x.right)
nsides = x.groupby('subject').side.nunique()
x['two'] = x.subject.map(nsides) == 2
print('mice', x.subject.nunique(), 'two-site', int((nsides == 2).sum()), 'one-site', int((nsides == 1).sum()),
      'sites', x.site.nunique(), 'sessions', x.ses_idx.nunique(), 'rows', len(x))
print('one-site mice and their side:', x[~x.two].groupby('subject').side.first().value_counts().to_dict())

# ---- agreement (two-site mice, sessions with both sides)
rows = []
for ses, g in x[x.two].groupby('ses_idx'):
    if g.side.nunique() < 2:
        continue
    for col in ['pre', 'full_0_2']:
        w = g.pivot(index='trial', columns='side', values=col).dropna()
        if len(w) >= 20:
            rows.append(dict(subject=g.subject.iloc[0], ses=ses, m=col, r=np.corrcoef(w.L, w.R)[0, 1]))
    w = g.assign(ch=g.full_0_2 - g.pre).pivot(index='trial', columns='side', values='ch').dropna()
    if len(w) >= 20:
        rows.append(dict(subject=g.subject.iloc[0], ses=ses, m='change', r=np.corrcoef(w.L, w.R)[0, 1]))
ag = pd.DataFrame(rows)
for m, g in ag.groupby('m'):
    print('agreement', m, 'r', round(g.groupby('subject').r.mean().mean(), 3), 'mice', g.subject.nunique(), 'sessions', g.ses.nunique())
recs = {r['ses_idx']: r for r in pickle.load(open(RECS, 'rb'))}
rs = []
for ses, g in x[x.two].groupby('ses_idx'):
    if g.side.nunique() < 2:
        continue
    zs = {sd: np.asarray(recs[ses]['z'][g[g.side == sd].signal.iloc[0]], float) for sd in ['L', 'R']}
    ok = np.isfinite(zs['L']) & np.isfinite(zs['R'])
    rs.append(dict(subject=g.subject.iloc[0], r=np.corrcoef(zs['L'][ok], zs['R'][ok])[0, 1]))
rs = pd.DataFrame(rs)
print('trace r', round(rs.groupby('subject').r.mean().mean(), 3), 'mice', rs.subject.nunique(), 'sessions', len(rs))


# ---- slope differences L - R per mouse (two-site mice)
def slopes(g):
    out = {}
    X = np.column_stack([np.ones(len(g)), g.Q_chosen, g.trial_frac])
    out['q'] = np.linalg.lstsq(X, g.pre.to_numpy(float), rcond=None)[0][1]
    r = g.rewarded.to_numpy(float)
    e = g.RPE_earned.to_numpy(float)
    if min(r.sum(), (1 - r).sum()) >= 20:
        X = np.column_stack([np.ones(len(g)), r, e * r, e * (1 - r), g.trial_frac])
        b = np.linalg.lstsq(X, g.full_0_2.to_numpy(float), rcond=None)[0]
        out['rpe_rew'], out['rpe_unrew'] = b[2], b[3]
    return out


rows = []
for (subj, site, side, ses), g in x[x.two].groupby(['subject', 'site', 'side', 'ses_idx']):
    if len(g) < 50:
        continue
    rows.append(dict(subject=subj, site=site, side=side, ses=ses, **slopes(g)))
sl = pd.DataFrame(rows)
for m in ['q', 'rpe_rew', 'rpe_unrew']:
    p = sl.pivot_table(index=['subject', 'ses'], columns='side', values=m).dropna()
    diff = (p.L - p.R).groupby('subject').mean()
    print(m, 'L-R', f"{diff.mean():+.3f} ({(diff > 0).sum()}/{len(diff)}, p {wilcoxon(diff).pvalue:.2f})",
          'L', round(p.L.groupby('subject').mean().mean(), 3), 'R', round(p.R.groupby('subject').mean().mean(), 3))


# ---- contra - ipsi, rewarded, per site x session (>= 5 rewarded trials of each kind)
def ci(df, col, rewarded=True, mn=5):
    rows = []
    for (subj, site, side, two, ses), g in df[df.rewarded == rewarded].groupby(['subject', 'site', 'side', 'two', 'ses_idx']):
        a = g[g.contra][col]
        b = g[~g.contra][col]
        r_ = g[g.right][col]
        l_ = g[~g.right][col]
        if min(len(a), len(b)) >= mn:
            rows.append(dict(subject=subj, site=site, side=side, two=two, ses=ses, ci=a.mean() - b.mean(), rl=r_.mean() - l_.mean(), n=len(g)))
    return pd.DataFrame(rows)


def mouse(df, col):
    return df.groupby(['subject', 'site'])[col].mean().groupby('subject').mean()


def line(lab, m):
    return f"  {lab}: {m.mean():+.3f} ({(m > 0).sum()}/{len(m)}" + (f", p {wilcoxon(m).pvalue:.3f})" if len(m) > 5 else ")")


for col in ['late_0.5_2', 'early_0_0.5', 'full_0_2']:
    r = ci(x, col)
    print('==', col, 'rewarded; site-sessions', len(r), 'sessions', r.ses.nunique())
    for lab, sub in [('all', r), ('two-site', r[r.two]), ('one-site', r[~r.two])]:
        print(line('contra-ipsi ' + lab, mouse(sub, 'ci')))
    for lab, sub in [('two-site, L sites', r[r.two & (r.side == 'L')]), ('two-site, R sites', r[r.two & (r.side == 'R')]),
                     ('one-site, L site', r[~r.two & (r.side == 'L')]), ('one-site, R site', r[~r.two & (r.side == 'R')])]:
        print(line('right-left at ' + lab, mouse(sub, 'rl')), '| contra-ipsi', round(mouse(sub, 'ci').mean(), 3))
    t = r[r.two].groupby(['subject', 'ses']).filter(lambda g: g.side.nunique() == 2)
    sp = t.groupby(['subject', 'ses']).rl.mean().groupby('subject').mean()
    co = t.groupby(['subject', 'ses']).ci.mean().groupby('subject').mean()
    print(line('two-site, sessions with both sides: spout right-left (mean of both sites)', sp))
    print(line('two-site, sessions with both sides: contra-ipsi (mean of both sites)', co))
r = ci(x, 'late_0.5_2')
print(r.groupby(['subject', 'side', 'two']).agg(ci=('ci', 'mean'), rl=('rl', 'mean'), n=('ses', 'nunique')).round(3).to_string())
