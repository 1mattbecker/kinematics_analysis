"""Checker's own code (check_figplan_analyses): trial table with own switch, per site-session OLS, mouse summary.

Inputs: stage 6 ``s5_rows.parquet`` (stored, read only) and M-9's session records (for the choice sequence).
Outputs go to /root/capsule/scratch/dane/r_check_figplan/.
"""
import pickle, numpy as np, pandas as pd
from scipy.stats import wilcoxon
S5 = '/root/capsule/scratch/dane/reorg/precue_state/s5_rows.parquet'
RECS = '/root/capsule/scratch/dane/m9/cache/records.pkl'
OUT = '/root/capsule/scratch/dane/r_check_figplan/'


def load(regions=('latNAcc', 'PL')):
    s5 = pd.read_parquet(S5)
    s5 = s5[s5.region.isin(regions)].copy()
    recs = pickle.load(open(RECS, 'rb'))
    rows = []
    for r in recs:
        t = r['trials'].sort_values('trial')
        resp = t.animal_response.isin([0, 1]).to_numpy()
        ch = t.animal_response.where(resp).to_numpy(float)
        rew = t.earned_reward.fillna(False).astype(bool).to_numpy() & resp
        n = len(t)
        last = np.full(n, np.nan); prev_rew = np.full(n, np.nan); run = np.full(n, np.nan)
        ch2 = np.full(n, np.nan); ch3 = np.full(n, np.nan); rew2 = np.full(n, np.nan)
        hist = []; hrew = []; r_run = 0
        for i in range(n):
            if not resp[i]:
                continue
            if hist:
                last[i] = hist[-1]; prev_rew[i] = hrew[-1]
                r_run = r_run + 1 if ch[i] == hist[-1] else 1
            if len(hist) >= 2:
                ch2[i] = hist[-2]; rew2[i] = hrew[-2]
            if len(hist) >= 3:
                ch3[i] = hist[-3]
            run[i] = r_run if hist else np.nan
            hist.append(ch[i]); hrew.append(float(rew[i]))
        sw = np.where(np.isfinite(ch) & np.isfinite(last), (ch != last).astype(float), np.nan)
        rows.append(pd.DataFrame(dict(ses_idx=r['ses_idx'], trial=t.trial.astype(int).to_numpy(), sw=sw,
                                      prev_rew=prev_rew, run=run, ch2=ch2, ch3=ch3, rew2=rew2, ch_own=ch)))
    sw = pd.concat(rows)
    d = s5.merge(sw, on=['ses_idx', 'trial'], how='left')
    d = d[d.sw.notna()].copy()
    d['swr'] = d.sw * d.rewarded.astype(float)
    d['rew'] = d.rewarded.astype(float)
    return d


def ols_cells(d, resp, covs, conv='post', min_trials=50, rpe='RPE_earned'):
    """Per site x session: resp (- pre for 'change') ~ 1 + reward + RPE*reward + RPE*(1-reward) + trial_frac + covs."""
    out = []
    for (site, ses), g in d.groupby(['site', 'ses_idx']):
        if len(g) < min_trials:
            continue
        y = g[resp].to_numpy(float) - (g['pre'].to_numpy(float) if conv == 'change' else 0)
        r = g.rew.to_numpy(); x = g[rpe].to_numpy(float)
        cols = [np.ones(len(g)), r, x * r, x * (1 - r), g.trial_frac.to_numpy(float)] + [g[c].to_numpy(float) for c in covs]
        names = ['icpt', 'reward', 'rpe_rew', 'rpe_unrew', 'trial_frac'] + list(covs)
        X = np.column_stack(cols)
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        X, y = X[ok], y[ok]
        if len(y) < min_trials:
            continue
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        row = dict(site=site, ses_idx=ses, subject=g.subject.iloc[0], n=len(y)); row.update(dict(zip(names, b)))
        out.append(row)
    return pd.DataFrame(out)


def cells_ok(d, min_sw=5, min_out=2):
    g = d.groupby(['site', 'ses_idx'])
    n = g.sw.sum()
    nr = d[d.rewarded].groupby(['site', 'ses_idx']).sw.sum().reindex(n.index, fill_value=0)
    nu = d[~d.rewarded].groupby(['site', 'ses_idx']).sw.sum().reindex(n.index, fill_value=0)
    ok = (n >= min_sw) & (nr >= min_out) & (nu >= min_out)
    return set(ok[ok].index)


def restrict(d, cells):
    return d[[k in cells for k in zip(d.site, d.ses_idx)]]


def summ(f, terms):
    """session -> site -> mouse means; mean over mice, mice positive, n, Wilcoxon p."""
    res = {}
    for t in terms:
        if t not in f:
            continue
        m = f.groupby(['subject', 'site'])[t].mean().groupby('subject').mean().dropna()
        p = wilcoxon(m).pvalue if len(m) > 5 and (m != 0).any() else np.nan
        res[t] = (m.mean(), int((m > 0).sum()), len(m), p)
    return res


def fmt(res):
    return {k: f"{v[0]:+.3f} ({v[1]}/{v[2]}, p {v[3]:.1e})" for k, v in res.items()}
