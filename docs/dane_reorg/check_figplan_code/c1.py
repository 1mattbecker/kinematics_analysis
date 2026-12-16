"""Check 1: switch x reward, own code, DA, 0-2 s."""
from common import *
d = load()
print(d.groupby('region').agg(n=('trial', 'size'), sess=('ses_idx', 'nunique'), mice=('subject', 'nunique')))
d.to_parquet(OUT + 'd.parquet')
cells = cells_ok(d); dd = restrict(d, cells)
print(dd.groupby('region').agg(n=('trial', 'size'), sess=('ses_idx', 'nunique')))
for reg in ['latNAcc', 'PL']:
    x = dd[dd.region == reg]
    print('==', reg)
    for nm, covs in [('none', []), ('sw', ['sw', 'swr']), ('sw+prev', ['sw', 'swr', 'prev_rew']),
                     ('sw+tail', ['sw', 'swr', 'tail_cue']), ('both', ['sw', 'swr', 'prev_rew', 'tail_cue']),
                     ('tail only', ['tail_cue'])]:
        for conv in ['post', 'change']:
            f = ols_cells(x, 'full_0_2', covs, conv)
            print(nm, conv, len(f), fmt(summ(f, ['rpe_rew', 'rpe_unrew', 'swr', 'sw', 'prev_rew', 'tail_cue'])))
