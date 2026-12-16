"""Checker prep for T10: own per-trial measures from the record cache (licks, ME, trial table), own code.
Uses only loaders/helpers for reading (record cache, trial_flags for trial columns, lick refractory mask) and the
stage's stored tables (site_trials, impulse_preds, impulse_kernels, trials4 for the previous-trial rules).
Writes /root/capsule/scratch/dane/r_check_tail_movement/{da_rows.parquet,designs.pkl}."""
import sys, os, pickle, time
sys.path.insert(0, '/root/capsule/.claude/worktrees/agent-a03c998ffb0e257df/code/dane')
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from analysis import precue_state_supp as ps
from shared import trial_table as s4
from shared import config as cfg

OUT = '/root/capsule/scratch/dane/r_check_tail_movement'
STAGE = '/root/capsule/scratch/dane/reorg/precue_state'
EDGES = [0, 1, 2, 3, 5, 8, 13, 20, 30]
FREE_S = 15.0


def wmean(cs, cn, t0, fs, a, b):
    """mean of samples (cs cumsum of finite-valued x, cn cumsum of finite count) in [a,b)."""
    n = len(cs) - 1
    a0 = np.where(np.isfinite(a), a, t0); b0 = np.where(np.isfinite(b), b, t0)
    i0 = np.clip(np.ceil((a0 - t0) * fs - 1e-9), 0, n).astype(int)
    i1 = np.clip(np.ceil((b0 - t0) * fs - 1e-9), 0, n).astype(int)
    i1 = np.maximum(i1, i0)
    k = cn[i1] - cn[i0]
    with np.errstate(invalid='ignore', divide='ignore'):
        out = (cs[i1] - cs[i0]) / k
    ok = np.isfinite(a) & np.isfinite(b) & (k > 0)
    return np.where(ok, out, np.nan)


def cums(x, keep=None):
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    v = np.where(fin, x, 0.0)
    if keep is not None:
        v = np.where(keep, v, 0.0)
    return np.r_[0.0, np.cumsum(v)], np.r_[0, np.cumsum(fin)]


def cnt(lt, a, b):
    lo = np.searchsorted(lt, np.where(np.isfinite(a), a, 0), 'left')
    hi = np.searchsorted(lt, np.where(np.isfinite(b), b, 0), 'left')
    return np.where(np.isfinite(a) & np.isfinite(b), np.maximum(hi - lo, 0), np.nan).astype(float)


def job(args):
    ses, rec, raw_path, kerns, da_sites = args
    t0, fs = rec['t0'], rec['fs']
    me = np.asarray(rec['me'], float)
    lt_raw = np.sort(np.asarray(rec['licks'], float))
    f = s4.trial_flags(rec['trials']).sort_values('trial').reset_index(drop=True)
    lk = lt_raw[s4.refractory_mask(lt_raw, 0.0 + ps.Settings().lick_refractory_s,
                                   s4.choice_licks(lt_raw, f['choice_time'].to_numpy()))]
    raw = rec['trials'].sort_values('trial').reset_index(drop=True)
    rew_flag = ((raw.earned_reward.astype(float).fillna(0) + raw.extra_reward.astype(float).fillna(0)) > 0).to_numpy()
    out_t = raw.reward_outcome_time_in_session.to_numpy(float)
    rew_t = np.sort(out_t[rew_flag & np.isfinite(out_t)])
    cue = f.go_cue.to_numpy(float)
    o = f.outcome.to_numpy(float)
    ch = f.choice_time.to_numpy(float)
    nc = f.next_cue.to_numpy(float)
    resp = f.responded.to_numpy(bool)
    cs_me, cn_me = cums(me)
    grid = t0 + np.arange(len(me)) / fs
    # reward-free flags
    def rfree(t):
        j = np.searchsorted(rew_t, t + 0.005, 'right') - 1
        last = np.where(j >= 0, rew_t[np.clip(j, 0, None)], -np.inf)
        return (t - last) > FREE_S
    lk_free = rfree(lk)
    me_free = rfree(grid)
    cs_mf, cn_mf = cums(me, me_free)
    # lag designs at every go cue (lick counts and mean ME, all / reward-free)
    nb = len(EDGES) - 1
    LA = np.zeros((len(cue), nb)); MA = np.zeros((len(cue), nb)); LF = np.zeros((len(cue), nb)); MF = np.zeros((len(cue), nb))
    lkf = lk[lk_free]
    for k in range(nb):
        a, b = cue - EDGES[k + 1], cue - EDGES[k]
        LA[:, k] = np.nan_to_num(cnt(lk, a, b)); LF[:, k] = np.nan_to_num(cnt(lkf, a, b))
        MA[:, k] = np.nan_to_num(wmean(cs_me, cn_me, t0, fs, a, b))
        # reward-free ME: non-free samples count as 0 in the denominator (builder's rule), i.e. mean of x*keep
        v = np.where(np.isfinite(me) & me_free, me, 0.0)
        csv = np.r_[0.0, np.cumsum(v)]
        n = len(me)
        i0 = np.clip(np.ceil((a - t0) * fs - 1e-9), 0, n).astype(int); i1 = np.clip(np.ceil((b - t0) * fs - 1e-9), 0, n).astype(int)  # cue finite
        i1 = np.maximum(i1, i0); kk = cn_me[i1] - cn_me[i0]
        with np.errstate(invalid='ignore', divide='ignore'):
            MF[:, k] = np.nan_to_num(np.where(kk > 0, (csv[i1] - csv[i0]) / kk, np.nan))
    # per-trial own post-outcome measures (used for the NEXT trial as 'previous trial')
    post_end = np.minimum(o + 5.0, nc)
    own = pd.DataFrame(dict(
        session=ses, trial=f.trial.to_numpy(), go_cue=cue, outcome=o, nc=nc, resp=resp, rewarded=f.rewarded.to_numpy(bool),
        Q_chosen=f.Q_chosen.to_numpy(float), rt=f.rt.to_numpy(float), kept=f.kept.to_numpy(bool),
        lick_post=cnt(lk, ch + 0.02, post_end), late_licks=cnt(lk, o + 5.0, nc),
        me_post=wmean(cs_me, cn_me, t0, fs, o, post_end),
        me_pre1=wmean(cs_me, cn_me, t0, fs, cue - 1, cue), me_pre2=wmean(cs_me, cn_me, t0, fs, cue - 2, cue),
        me_pre3=wmean(cs_me, cn_me, t0, fs, cue - 3, cue), me_pre5=wmean(cs_me, cn_me, t0, fs, cue - 5, cue),
        lick_rate_2_10=cnt(lk, o + 2.0, o + 10.0) / 8.0, me_2_10=wmean(cs_me, cn_me, t0, fs, o + 2.0, o + 10.0),
        lick_rate_5_10=cnt(lk, o + 5.0, o + 10.0) / 5.0, me_5_10=wmean(cs_me, cn_me, t0, fs, o + 5.0, o + 10.0),
        lick_rate_2_5=cnt(lk, o + 2.0, o + 5.0) / 3.0, me_2_5=wmean(cs_me, cn_me, t0, fs, o + 2.0, o + 5.0),
        pre_licks=cnt(lk, cue - 1, cue)))
    own['trial_rel'] = own.trial / own.trial.max()
    # previous trial info for each trial = row above in session order (trial numbers consecutive checked later)
    # kernel load at probe o+7.5 from events before this trial's own outcome
    ev_t = np.where(resp, o, cue); ev_c = np.where(rew_flag, 0, np.where(resp, 1, 2))
    # (reward event at outcome time here; stage uses reward_time when present, a small difference)
    load = np.zeros(len(own))
    kk = kerns
    probe = o + 7.5
    for c, name in ((0, 'R'), (1, 'U'), (2, 'N')):
        m = (ev_c == c) & np.isfinite(ev_t)
        if not m.any():
            continue
        lag = probe[:, None] - ev_t[m][None, :]
        before = ev_t[m][None, :] < o[:, None] - 1e-6
        h = np.interp(lag, kk[name]['lag'], kk[name]['h'], left=kk[name]['h'][0], right=0.0)
        load += np.nansum(np.where(before & (lag > 0) & np.isfinite(lag), h, 0.0), 1)
    own['reward_load_7p5'] = load
    # DA window means per site
    rows = []
    for key, z in rec['z'].items():
        if cfg.region_of(key) != 'latNAcc':
            continue
        site = cfg.site_id(rec['subject'], key)
        z = np.asarray(z, float)
        cz, nz = cums(z)
        d = own[['session', 'trial']].copy()
        d['site'] = site
        for (a, b) in ((2, 5), (5, 10)):
            d[f'da_{a}_{b}'] = wmean(cz, nz, t0, fs, o + a, o + b)
        rows.append(d)
    da = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    des = dict(session=ses, trial=f.trial.to_numpy(), LA=LA, MA=MA, LF=LF, MF=MF)
    return ses, own, da, des


if __name__ == '__main__':
    tt = time.time()
    recs = ps.load_record_cache()
    kern_df = pd.read_csv(f'{STAGE}/impulse_kernels.csv')
    kern_df['subject'] = kern_df['subject'].astype(str)
    kd = kern_df[(kern_df.region == 'latNAcc') & (kern_df.model == 'fir')]
    kmap = {}
    for subj, g in kd.groupby('subject'):
        kmap[subj] = {ty: dict(lag=gg.sort_values('lag').lag.to_numpy(float), h=gg.sort_values('lag').h.to_numpy(float))
                      for ty, gg in g.groupby('type') if ty in ('R', 'U', 'N')}
    jobs = []
    for ses, rec in recs.items():
        slim = {k: rec.get(k) for k in ('licks', 'trials', 'me', 'z', 't0', 'fs', 'n', 'subject')}
        if rec.get('me_status') != 'ok' or str(rec['subject']) not in kmap:
            continue
        jobs.append((ses, slim, None, kmap[str(rec['subject'])], None))
    print(len(jobs), 'sessions', flush=True)
    with ProcessPoolExecutor(12) as ex:
        res = []
        for i, r in enumerate(ex.map(job, jobs, chunksize=2)):
            res.append(r)
            if i % 40 == 0:
                print(f'{i} sessions done {time.time()-tt:.0f}s', flush=True)
    own = pd.concat([r[1] for r in res], ignore_index=True)
    da = pd.concat([r[2] for r in res], ignore_index=True)
    des = {r[0]: r[3] for r in res}
    own.to_parquet(f'{OUT}/own_trials.parquet'); da.to_parquet(f'{OUT}/da_win.parquet')
    with open(f'{OUT}/designs.pkl', 'wb') as fh:
        pickle.dump(des, fh)
    print('done', len(own), len(da), time.time() - tt)
