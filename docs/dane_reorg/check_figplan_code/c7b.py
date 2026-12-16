"""Check 7b: switch rates per region (each region's unique session x trial), per mouse then mean."""
import warnings
warnings.filterwarnings('ignore')
from common import *
d = pd.read_parquet(OUT + 'd.parquet')
for reg in ['latNAcc', 'PL']:
    t = d[d.region == reg].drop_duplicates(['ses_idx', 'trial'])
    m = t.groupby('subject').apply(lambda g: pd.Series(dict(
        rate=g.sw.mean(), ar=g[g.prev_rew == 1].sw.mean(), an=g[g.prev_rew == 0].sw.mean(),
        qst=g[g.sw == 0].Q_chosen.mean(), qsw=g[g.sw == 1].Q_chosen.mean())))
    print(reg, len(t), m.mean().round(4).to_dict(), 'range', m.rate.min().round(3), m.rate.max().round(3))
