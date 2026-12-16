"""Check 3: rewarded RPE slope with the tail, with and without switch terms; all cells vs switch cells."""
from common import *
d = pd.read_parquet(OUT + 'd.parquet')
cells = cells_ok(d)
for lab, x in [('all DA rows with a switch value', d[d.region == 'latNAcc']), ('switch cells', restrict(d[d.region == 'latNAcc'], cells))]:
    print('==', lab, x.ses_idx.nunique(), 'sessions', len(x))
    for nm, covs in [('none', []), ('tail', ['tail_cue']), ('switch', ['sw', 'swr']), ('switch+tail', ['sw', 'swr', 'tail_cue']),
                     ('switch(no x reward)+tail', ['sw', 'tail_cue'])]:
        for conv in ['post', 'change']:
            f = ols_cells(x, 'full_0_2', covs, conv)
            print(nm, conv, len(f), fmt(summ(f, ['rpe_rew', 'rpe_unrew'])))
# switch+tail model: is it the cell restriction (switch terms need switches), or the covariates? same cells, covs 'tail' vs 'sw + tail' printed above.
# collinearity: corr of swr with tail_cue and with RPE within rewarded
x = restrict(d[d.region == 'latNAcc'], cells)
r = x[x.rewarded]
print('rewarded rows corr(sw, tail_cue)', r[['sw', 'tail_cue', 'RPE_earned', 'Q_chosen']].corr().round(2).to_string())
