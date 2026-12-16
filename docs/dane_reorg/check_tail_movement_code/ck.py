"""Shared checker helpers: build DA analysis rows (own code) and the per-mouse tail."""
import numpy as np, pandas as pd
from scipy import stats

OUT = '/root/capsule/scratch/dane/r_check_tail_movement'
STAGE = '/root/capsule/scratch/dane/reorg/precue_state'
BINS = [5.0, 8.0, 13.0, 20.0, 60.0]
LAB = ['5-8 s', '8-13 s', '13-20 s', '20-60 s']
OV = ['5-8 s', '8-13 s', '13-20 s']


def wil(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return stats.wilcoxon(v).pvalue if len(v) > 5 and np.any(v != 0) else np.nan


def load_rows():
    """DA (latNAcc) site-trial rows: included, previous trial responded, finite pre, 5-60 s after the previous outcome."""
    own = pd.read_parquet(f'{OUT}/own_trials.parquet')
    own = own.sort_values(['session', 'trial']).reset_index(drop=True)
    g = own.groupby('session')
    prev = own[['session', 'trial', 'go_cue', 'outcome', 'resp', 'rewarded', 'lick_post', 'late_licks', 'me_post', 'kept',
                'Q_chosen', 'reward_load_7p5']].copy()
    prev = prev.rename(columns={c: c + '_p' for c in prev.columns if c not in ('session', 'trial')})
    prev['trial'] = prev['trial'] + 1                  # keyed by the next trial
    own = own.merge(prev, on=['session', 'trial'], how='left')
    site = pd.read_parquet(f'{STAGE}/site_trials.parquet', columns=['subject', 'session', 'trial', 'region', 'site', 'pre', 'include'])
    site['subject'] = site['subject'].astype(str)
    st = site[(site.region == 'latNAcc')]
    st = st.merge(own, on=['session', 'trial'], how='inner')
    cnt = [('site_trials latNAcc, sessions with ME+licks', len(st), st[['session', 'trial']].drop_duplicates().shape[0], st.subject.nunique())]
    st = st[st.include]
    cnt.append(('included', len(st), st[['session', 'trial']].drop_duplicates().shape[0], st.subject.nunique()))
    st = st[(st.resp_p == True) & np.isfinite(st.pre)]
    st['dt1'] = st.go_cue - st.outcome_p
    st = st[np.isfinite(st.dt1)]
    cnt.append(('prev responded, finite pre, dt1', len(st), st[['session', 'trial']].drop_duplicates().shape[0], st.subject.nunique()))
    st = st[(st.dt1 > 5) & (st.dt1 <= 60)].copy()
    cnt.append(('5-60 s after prev outcome', len(st), st[['session', 'trial']].drop_duplicates().shape[0], st.subject.nunique()))
    st['R'] = st.rewarded_p.astype(float)
    st['tbin'] = pd.cut(st.dt1, BINS, labels=LAB).astype(object)
    st['uid'] = st.session + '|' + st.trial.astype(str)
    return st.reset_index(drop=True), pd.DataFrame(cnt, columns=['step', 'site_trials', 'trials', 'mice'])


def tail_mouse(d, col='pre', min_cell=20, w=None):
    """per mouse x bin: mean(col | R=1) - mean(col | R=0); cells need >= min_cell unique trials. w: optional weight column."""
    rows = []
    for (subj, tb, R), g in d.dropna(subset=['tbin', col]).groupby(['subject', 'tbin', 'R']):
        nu = g.uid.nunique()
        if nu < min_cell:
            continue
        m = np.average(g[col], weights=g[w]) if w else g[col].mean()
        rows.append((subj, tb, R, m, nu, len(g)))
    c = pd.DataFrame(rows, columns=['subject', 'tbin', 'R', 'mean', 'n_trials', 'n_rows'])
    p = c.pivot_table(index=['subject', 'tbin'], columns='R', values='mean')
    if 0.0 not in p or 1.0 not in p:
        return pd.DataFrame(columns=['subject', 'tbin', 'diff'])
    diff = (p[1.0] - p[0.0]).dropna().rename('diff').reset_index()
    ov = diff[diff.tbin.isin(OV)].groupby('subject').filter(lambda g: len(g) == 3).groupby('subject')['diff'].mean().reset_index()
    ov['tbin'] = '5-20 s'
    return pd.concat([diff, ov], ignore_index=True)


def summ(m, key='tbin'):
    out = []
    for tb, g in m.groupby(key):
        v = g['diff']
        out.append(dict(tbin=tb, mean=v.mean(), sem=v.sem(), mice=len(v), pos=int((v > 0).sum()), p=wil(v)))
    return pd.DataFrame(out).set_index('tbin')
