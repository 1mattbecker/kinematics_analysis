"""Check 5b: in two-site mice split the late reward response difference into a spout term (same sign at both sites) and
a contra term (opposite sign), and ask how large the between-mouse spread of the spout term is."""
from common import *
exec(open('c5.py').read().split("# ---- agreement")[0])  # x with side/right/contra/two


def late(df, col='late_0.5_2', mn=5):
    rows = []
    for (subj, site, side, ses), g in df[df.rewarded].groupby(['subject', 'site', 'side', 'ses_idx']):
        r_, l_ = g[g.right][col], g[~g.right][col]
        if min(len(r_), len(l_)) >= mn:
            rows.append(dict(subject=subj, side=side, ses=ses, rl=r_.mean() - l_.mean()))
    return pd.DataFrame(rows)


t = late(x[x.two])
p = t.pivot_table(index=['subject', 'ses'], columns='side', values='rl').dropna()
p['s'] = (p.L + p.R) / 2     # spout term: right minus left, same at both sites
p['c'] = (p.L - p.R) / 2     # contra term: contra minus ipsi, opposite sign at the two sites (L site: right = contra)
m = p.groupby('subject')[['L', 'R', 's', 'c']].mean()
print(m.round(3).to_string())
print('spout term s: mean %+.3f, SD across mice %.3f;  contra term c: mean %+.3f, SD across mice %.3f' % (m.s.mean(), m.s.std(), m.c.mean(), m.c.std()))
print('corr over mice of right-left at the L site and at the R site: %.2f (spout -> +1, contra -> -1); same sign in %d of %d' % (
    np.corrcoef(m.L, m.R)[0, 1], int((np.sign(m.L) == np.sign(m.R)).sum()), len(m)))
print('per-mouse SD of s / sqrt(6) = %.3f : the one-site group (6 mice) mean of a pure spout preference would have SE about this' % (m.s.std() / np.sqrt(6)))
