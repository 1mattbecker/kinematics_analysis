"""Check 7: raw descriptives of switching, own numbers (trials pooled within mouse, then mean over mice)."""
from common import *
d = pd.read_parquet(OUT + 'd.parquet')
t = d.drop_duplicates(['ses_idx', 'trial'])
print('unique session x trial', len(t), 'mice', t.subject.nunique())
print('pooled over trials: switch rate %.4f, after reward %.4f, after no reward %.4f, Q stay %.3f, Q switch %.3f' % (
    t.sw.mean(), t[t.prev_rew == 1].sw.mean(), t[t.prev_rew == 0].sw.mean(), t[t.sw == 0].Q_chosen.mean(), t[t.sw == 1].Q_chosen.mean()))
m = t.groupby('subject').apply(lambda g: pd.Series(dict(rate=g.sw.mean(), ar=g[g.prev_rew == 1].sw.mean(), an=g[g.prev_rew == 0].sw.mean(),
                                                         qst=g[g.sw == 0].Q_chosen.mean(), qsw=g[g.sw == 1].Q_chosen.mean())))
print('per mouse then mean (all 15 mice)', m.mean().round(4).to_dict(), 'range rate', m.rate.min().round(3), m.rate.max().round(3))
da = t[t.region == 'latNAcc']
m = da.groupby('subject').apply(lambda g: pd.Series(dict(rate=g.sw.mean(), ar=g[g.prev_rew == 1].sw.mean(), an=g[g.prev_rew == 0].sw.mean(),
                                                          qst=g[g.sw == 0].Q_chosen.mean(), qsw=g[g.sw == 1].Q_chosen.mean())))
print('DA mice', m.mean().round(4).to_dict(), 'range', m.rate.min().round(3), m.rate.max().round(3))
ne = t[t.region == 'PL']; print('NE mice rate', ne.groupby('subject').sw.mean().mean().round(4))
# DA rewarded response by switch, site-trials pooled within mouse
x = d[(d.region == 'latNAcc') & d.rewarded]
print('DA 0-2 s after reward: stay %.3f, switch %.3f' % (x[x.sw == 0].groupby('subject').full_0_2.mean().mean(), x[x.sw == 1].groupby('subject').full_0_2.mean().mean()))
x = d[(d.region == 'PL') & d.rewarded]
print('NE 0-2 s after reward: stay %.3f, switch %.3f' % (x[x.sw == 0].groupby('subject').full_0_2.mean().mean(), x[x.sw == 1].groupby('subject').full_0_2.mean().mean()))
r = t[t.rewarded]
print('r(switch, RPE) rewarded, per mouse mean', r.groupby('subject').apply(lambda g: np.corrcoef(g.sw, g.RPE_earned)[0, 1]).mean().round(3))
s5 = pd.read_parquet(S5)
ne5 = s5[(s5.region == 'PL')]
print('NE sites:', ne5.site.nunique(), sorted(ne5.site.unique()))
print('NE mice with both sides', int((ne5.assign(side=ne5.site.str.extract(r'\((L|R)\)')[0]).groupby('subject').side.nunique() == 2).sum()))
