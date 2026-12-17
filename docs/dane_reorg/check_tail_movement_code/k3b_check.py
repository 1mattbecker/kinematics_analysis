"""K1/K3 supplement: (1) which mice drop out of the still comparison and whether counting cells by site-trial rows
(not unique trials) gives the builder's 15; (2) weighted ME balance after matching; (3) matching the ME 3 s level
as a continuous covariate."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import ck

d = pd.read_parquet(f'{ck.OUT}/rows.parquet')
d = d[d.tbin.isin(ck.OV)].copy()
tri = d.drop_duplicates('uid').copy()
tri['r'] = tri.groupby('session').me_pre3.rank(method='first', pct=True)
d = d.merge(tri[['uid', 'r']], on='uid').reset_index(drop=True)
still = d[(d.late_licks_p == 0) & (d.r <= 1 / 3)]
cells = still.groupby(['subject', 'tbin', 'R']).agg(trials=('uid', 'nunique'), rows=('uid', 'size')).reset_index()
bad = cells[(cells.trials < 20)]
print('cells < 20 unique trials:\n', bad.to_string())
print('cells < 20 rows:', int((cells.rows < 20).sum()))
obs = ck.tail_mouse(d)
for mc, lab in ((20, 'cells by unique trials'),):
    t = ck.tail_mouse(still, min_cell=20)
    print(lab, ck.summ(t).loc['5-20 s'].round(4).to_dict())
# rows-based cell count
d2 = still.copy(); d2['uid'] = d2.uid + '|' + d2.site
t = ck.tail_mouse(d2, min_cell=20)
j = t.merge(obs.rename(columns={'diff': 'd0'}), on=['subject', 'tbin'])
g = j[j.tbin == '5-20 s']
print('cells by site-trial rows:', ck.summ(t).loc['5-20 s'].round(4).to_dict(), 'share', round(g['diff'].mean() / g.d0.mean(), 4), 'median', round((g['diff'] / g.d0).median(), 4))
# also min_cell = 10
t = ck.tail_mouse(still, min_cell=10); j = t.merge(obs.rename(columns={'diff': 'd0'}), on=['subject', 'tbin']); g = j[j.tbin == '5-20 s']
print('min_cell 10:', ck.summ(t).loc['5-20 s'].round(4).to_dict(), 'share', round(g['diff'].mean() / g.d0.mean(), 4))
# paired same-mice share for 13 mice and tail on the 13
print('same-mouse unrestricted tail on the 13 mice', obs[(obs.tbin == '5-20 s') & obs.subject.isin(g.subject)]['diff'].mean())
