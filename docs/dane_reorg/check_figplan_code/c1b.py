"""Check 1b: switch x reward with movement covariates (window ME, pre-cue ME, window licks), own code; which one takes it."""
import warnings
warnings.filterwarnings('ignore')
from common import *
d = pd.read_parquet(OUT + 'd.parquet')
cells = cells_ok(d)
da = restrict(d[d.region == 'latNAcc'], cells)
da = da.dropna(subset=['me_full_0_2', 'me_pre', 'licks_full_0_2'])
print('DA rows with ME and licks', len(da), 'sessions', da.ses_idx.nunique())
r = da[da.rewarded]
print('rewarded: licks 0-2 s switch %.2f stay %.2f ; ME 0-2 s switch %.3f stay %.3f' % (
    r[r.sw == 1].licks_full_0_2.mean(), r[r.sw == 0].licks_full_0_2.mean(), r[r.sw == 1].me_full_0_2.mean(), r[r.sw == 0].me_full_0_2.mean()))
for nm, covs in [('sw', ['sw', 'swr']), ('sw + me window', ['sw', 'swr', 'me_full_0_2']), ('sw + me pre', ['sw', 'swr', 'me_pre']),
                 ('sw + licks', ['sw', 'swr', 'licks_full_0_2']), ('sw + me, me pre, licks', ['sw', 'swr', 'me_full_0_2', 'me_pre', 'licks_full_0_2']),
                 ('sw + movement + tail', ['sw', 'swr', 'me_full_0_2', 'me_pre', 'licks_full_0_2', 'tail_cue'])]:
    for conv in ['post', 'change']:
        f = ols_cells(da, 'full_0_2', covs, conv)
        print(nm, conv, len(f), fmt(summ(f, ['swr', 'sw', 'rpe_rew', 'licks_full_0_2', 'me_full_0_2'])))
