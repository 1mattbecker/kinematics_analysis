"""Checks 4 and 5: offset-free R2 recomputed from scratch (6 pair sessions, NE and DA) and sample-set recount."""
import sys, time
sys.path.insert(0, "/root/capsule/.claude/worktrees/agent-a319c68ec54405839/docs/dane_reorg")
from check_reverse_lib import *
from shared import movement_kernel as mk
import multiprocessing as mp

pairs = pd.read_csv(f"{OUT}/pairs.csv")
kw = pd.read_csv(f"{BUILD}/kernel_window_sessions.csv")
sets_b = pd.read_csv(f"{BUILD}/kernel_window_sets.csv")
rng = np.random.default_rng(777)
SPAN = (mk.COS_LAGS[0], mk.COS_LAGS[-1])
AFTER, BEFORE = 3.0, 0.5
RECS = None


def my_sets(rec):
    """Between and in-trial sets from the document's definitions, written independently."""
    n, t0 = rec["n"], rec["t0"]
    t = t0 + np.arange(n) / FS
    tr = rec["trials"].sort_values("trial").reset_index(drop=True)
    resp = (tr["animal_response"] < 2).to_numpy()
    cue = tr["goCue_start_time_in_session"].to_numpy(float)
    out = np.where(resp, tr["reward_outcome_time_in_session"].to_numpy(float), np.nan)
    got = resp & np.isfinite(out)
    ref = np.where(got, out, cue)
    nxt = np.r_[cue[1:], np.inf]
    valid = np.zeros(n, bool)
    valid[int(round(SPAN[1] * FS)):n - int(round(-SPAN[0] * FS))] = True
    between = np.zeros(n, bool)
    for r, nx in zip(ref, nxt):
        stop = nx - BEFORE if np.isfinite(nx) else t0 + n / FS
        between |= (t >= r + AFTER - 1e-9) & (t < stop - 1e-9)
    between &= valid
    # in trial, directly from the document's words: from 0.5 s before each go cue to outcome + 3 s (cue + 3 s w/o response)
    intrial = np.zeros(n, bool)
    for c, r in zip(cue, ref):
        intrial |= (t >= c - BEFORE - 1e-9) & (t < r + AFTER - 1e-9)
    intrial &= valid
    return between, intrial, valid, t


def raised_design(rec, licks, form_lick=True):
    n = rec["n"]
    idx = grid_idx(licks, rec["t0"], n)
    rate = np.bincount(idx, minlength=n).astype(float) * FS
    cols = [np.ones(n)]
    for x in (rec["me"].astype(float), rate):
        cols.append(lagged(x, int(round(mk.COS_LAGS[0] * FS)), int(round(mk.COS_LAGS[-1] * FS))) @ mk.COS_B)
    return np.column_stack(cols)


def transfer(y, yh):
    e = y - yh
    tss = ((y - y.mean()) ** 2).sum()
    return 1 - (e ** 2).sum() / tss, 1 - ((e - e.mean()) ** 2).sum() / tss, e.mean()


def fit(X, y, rows):
    Xr = X[rows]
    return np.linalg.solve(Xr.T @ Xr + RIDGE * np.eye(X.shape[1]), Xr.T @ y[rows])


def job(ses):
    rec = RECS[ses]
    row = pairs[pairs.ses_idx == ses].iloc[0]
    licks = em.filtered_licks(rec, SET)
    between, intrial, valid, t = my_sets(rec)
    # builder's sets for the same session
    fl, bs, sec = em.window_sets(rec, SPAN, SET)
    cnt = dict(session=ses, my_between=int(between.sum()), my_in=int(intrial.sum()), both=int((between & intrial).sum()),
               neither=int((valid & ~between & ~intrial).sum()), valid=int(valid.sum()),
               b_between=int(bs["between"].sum()), b_in=int(bs["in_trial"].sum()),
               between_equal=bool((between == bs["between"]).all()), in_equal=bool((intrial == bs["in_trial"]).all()),
               # neither: split into pre-first-cue and tail
               neither_pre_first_cue=int((valid & ~between & ~intrial & (t < np.nanmin(rec["trials"]["goCue_start_time_in_session"]) - BEFORE)).sum()),
               n=rec["n"], sec_between=sec["between_s"], sec_in=sec["in_trial_s"])
    Mv = raised_design(rec, licks)
    E, _ = build_E_L(rec, licks)
    n = rec["n"]
    Xa = Mv                                   # intercept + ME + lick (a) / between
    Xb = np.hstack([E, Mv])                   # events + intercept + movement
    out = []
    for ch, lab in ((row["da"], "DA"), (row["ne"], "NE")):
        y = np.nan_to_num(rec["z"][ch])
        ba = fit(Xa, y, between)              # between fit
        r_bi = transfer(y[intrial], Xa[intrial] @ ba)             # between -> in trial
        bb = fit(Xb, y, intrial)              # in-trial (b)
        keep = np.arange(E.shape[1], Xb.shape[1])
        r_ib = transfer(y[between], Xb[between][:, keep] @ bb[keep])   # in(b) -> between, movement + intercept only
        b_a = fit(Xa, y, intrial)             # in-trial (a)
        r_iab = transfer(y[between], Xa[between] @ b_a)
        out.append(dict(session=ses, signal=lab, channel=ch,
                        bw_to_in_raw=r_bi[0], bw_to_in_free=r_bi[1], bw_to_in_offset=r_bi[2],
                        inb_to_bw_raw=r_ib[0], inb_to_bw_free=r_ib[1], inb_to_bw_offset=r_ib[2],
                        ina_to_bw_raw=r_iab[0], ina_to_bw_free=r_iab[1]))
    return cnt, out


if __name__ == "__main__":
    RECS = load_recs()
    ses6 = list(rng.choice(pairs.ses_idx.to_numpy(), 10, replace=False))
    t = time.time()
    with mp.get_context("fork").Pool(10) as p:
        res = p.map(job, ses6, chunksize=1)
    cnt = pd.DataFrame([r[0] for r in res])
    pd.set_option("display.width", 250)
    print(cnt.to_string())
    cnt.to_csv(f"{OUT}/check5_counts.csv", index=False)
    mine = pd.DataFrame([o for r in res[:6] for o in r[1]])
    rows = []
    for _, m in mine.iterrows():
        for fit_, test_, a, b, c in (("between", "in_trial", "bw_to_in_raw", "bw_to_in_free", "bw_to_in_offset"),
                                     ("in_trial_move_events", "between", "inb_to_bw_raw", "inb_to_bw_free", "inb_to_bw_offset"),
                                     ("in_trial_move", "between", "ina_to_bw_raw", "ina_to_bw_free", None)):
            q = kw[(kw.session == m.session) & (kw.channel == m.channel) & (kw.fit == fit_) & (kw.test == test_)].iloc[0]
            rows.append(dict(session=m.session, signal=m.signal, cell=f"{fit_}->{test_}", mine_raw=m[a], builder_raw=q.r2,
                             mine_free=m[b], builder_free=q.r2_offset_free,
                             mine_offset=m[c] if c else np.nan, builder_offset=q.offset))
    cmp = pd.DataFrame(rows)
    cmp["d_raw"] = cmp.mine_raw - cmp.builder_raw
    cmp["d_free"] = cmp.mine_free - cmp.builder_free
    print(cmp.round(4).to_string())
    cmp.to_csv(f"{OUT}/check4_offset_free.csv", index=False)
    print("max abs d_raw", cmp.d_raw.abs().max(), "max abs d_free", cmp.d_free.abs().max())
    print(cmp.groupby(["signal", "cell"])[["mine_raw", "mine_free", "builder_raw", "builder_free"]].mean().round(3))
    print("time", time.time() - t)
