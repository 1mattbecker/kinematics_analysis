"""
M-9 ``iti_kernel_prediction``, step 2: shifted-ME null, raised-cosine kernel, side camera, and an
ME + lick kernel fit on every non-outcome sample (Matt's decisions of 2026-12-09).

Builds on step 1 (:mod:`analysis.iti_kernel_prediction`, same records, masks, window values and
M-7 trial set). The ITI is unchanged (outcome + 3 s to the next go cue - 0.5 s, lick-free).

Variants (per site x session; ``KERNELS``)
------------------------------------------
``raw_bottom``      step 1 exactly: bottom-camera ME, 81 raw 50-ms lags -1…+3 s, fit on the ITI.
``cos_bottom``      bottom-camera ME on ``N_BASIS`` raised cosines (linearly spaced centres
                    -1…+3 s, half-width = spacing, so the support is -1.36…+3.36 s and tapers to
                    zero at both ends), fit on the ITI.
``cos_side``        the same with the side camera whole frame (``SideCameraRight``).
``cos_whiskerpad``  the same with the side camera's whisker-pad ROI.
``cos_bottom_nonout``  bottom ME, raised cosines, fit on every non-outcome sample: all valid
                    samples except [outcome, outcome + ``NONOUT_GAP_S``) of responded trials
                    (licks, go cues and no-response trials included). The control for the next one.
``cos_bottom_lick_nonout``  bottom ME and lick rate (licks/s on the 20 Hz grid, both spouts,
                    40 ms refractory), each on the raised cosines, fit together on the same
                    non-outcome samples.

Null (``N_SHIFTS`` per session)
-------------------------------
Within each session the movement regressor(s) are circularly shifted by an offset drawn
uniformly from [``MIN_SHIFT_S``, session length - ``MIN_SHIFT_S``] (the same offsets for every
variant and every site of the session; ME and licks shifted together in the lick variant); the
kernel is refit on the same samples and the prediction's RPE terms recomputed. Because the window
values and the RPE regression are linear in the trace, raw - residual equals the prediction's
term exactly, so the null of the change is the null of the prediction's term.

Run from ``code/dane``::

    python -m analysis.iti_kernel_step2 --out-dir /root/capsule/scratch/dane/m9/step2 --n-jobs 14
    python -m analysis.iti_kernel_step2 --n-shifts 10   # quick run

Outputs (``out_dir``): ``fits_sessions.csv``, ``kernels.pkl``, ``terms_sessions.csv``,
``null_sessions.parquet``, ``rpe_summary.csv``, ``null_summary.csv``, ``null_mice.csv``,
``fit_summary.csv``, ``counts.csv``, ``side_sites.csv``.
"""

import argparse
import multiprocessing as mp
import os
import time
import warnings
import zlib

import numpy as np
import pandas as pd
from scipy import sparse

from analysis import iti_kernel_prediction as ik
from shared import config as cfg
from shared import motion_energy as me_mod
from shared import task_model as tm
from shared import trial_table as s4
from shared.motion_energy import me_sessions
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

FS = ik.FS
OUT_DIR = "/root/capsule/scratch/dane/m9/step2"
CACHE = "/root/capsule/scratch/dane/m9/cache/records.pkl"
N_BASIS = 12
BASIS_CENTRES_S = (-1.0, 3.0)
#: post-outcome samples left out of the non-outcome fit, s
NONOUT_GAP_S = 3.0
#: lick refractory (as S-4 v2), s
LICK_REFRACTORY_S = 0.040
N_SHIFTS = 100
MIN_SHIFT_S = 30.0
SEED = 20261209
SIDE = "SideCameraRight"
KERNELS = {
    # name: (ME source, lag form, fit set, licks)
    "raw_bottom": ("bottom", "raw", "iti", False),
    "cos_bottom": ("bottom", "cos", "iti", False),
    "cos_side": ("side", "cos", "iti", False),
    "cos_whiskerpad": ("whiskerpad", "cos", "iti", False),
    "cos_bottom_nonout": ("bottom", "cos", "nonout", False),
    "cos_bottom_lick_nonout": ("bottom", "cos", "nonout", True),
}
WINDOWS = ik.WINDOWS
TERMS = ik.TERMS


# --------------------------------------------------------------------------------------
# basis and design
# --------------------------------------------------------------------------------------
def raised_cosine_basis(fs=FS, centres=BASIS_CENTRES_S, n=N_BASIS):
    """``(lags_s, B)``: raised cosines with linearly spaced centres, half-width = spacing.

    ``B[:, j] = 0.5 (1 + cos(pi (lag - c_j) / d))`` for ``|lag - c_j| < d``; the bumps sum to 1
    between the first and last centre and taper to 0 one spacing beyond them.
    """
    c = np.linspace(centres[0], centres[1], n)
    d = c[1] - c[0]
    k = np.arange(int(np.ceil((centres[0] - d) * fs)), int(np.floor((centres[1] + d) * fs)) + 1)
    lags = k / fs
    u = (lags[:, None] - c[None, :]) / d
    B = np.where(np.abs(u) < 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)
    return lags, B


COS_LAGS, COS_B = raised_cosine_basis()
COS_SPAN = (COS_LAGS[0], COS_LAGS[-1])


def design(traces, form):
    cols = [np.ones(len(traces[0]))]
    for x in traces:
        if form == "raw":
            cols.append(tm.lagged_columns(x, FS, ik.ME_LAGS_S))
        else:
            cols.append(tm.lagged_columns(x, FS, COS_SPAN) @ COS_B)
    return np.column_stack(cols)


def kernel_of(b, form, n_traces):
    """Per-trace kernels on the 50-ms lag grid from the coefficients (intercept dropped)."""
    w = b[1:].reshape(n_traces, -1)
    if form == "raw":
        return w
    return w @ COS_B.T


#: step 3 sets this to keep each trial's choice lick through the refractory filter (S-4 v2's rule)
LICK_KEEP_CHOICE = False


def choice_licks(t, choice_times, tol=1e-3):
    """Which of the sorted licks ``t`` are a trial's choice lick (nearest lick within ``tol`` s;
    one per choice). Copy of S-4 v2's ``shared.trial_table.choice_licks`` (on
    ``remote/dane-movement``, not on this branch's ``shared``)."""
    ch = np.asarray(choice_times, float)
    ch = ch[np.isfinite(ch)]
    near = np.zeros(len(t), bool)
    if not len(ch) or not len(t):
        return near
    k = np.clip(np.searchsorted(t, ch), 0, len(t) - 1)
    km = np.clip(k - 1, 0, len(t) - 1)
    best = np.where(np.abs(t[km] - ch) <= np.abs(t[k] - ch), km, k)
    ok = np.abs(t[best] - ch) <= tol
    near[best[ok]] = True
    return near


def lick_rate(rec):
    """Licks/s on the session grid, both spouts, ``LICK_REFRACTORY_S`` refractory (choice licks
    always kept when ``LICK_KEEP_CHOICE``, as S-4 v2's ``refractory_mask``)."""
    t = np.sort(np.asarray(rec["licks"], float))
    forced = (choice_licks(t, s4.trial_flags(rec["trials"])["choice_time"].to_numpy())
              if LICK_KEEP_CHOICE else np.zeros(len(t), bool))
    keep = np.zeros(len(t), bool)
    last = -np.inf
    for i, x in enumerate(t):
        if forced[i] or x - last >= LICK_REFRACTORY_S:
            keep[i] = True
            last = x
    idx = np.floor((t[keep] - rec["t0"]) * FS + 0.5).astype(int)
    idx = idx[(idx >= 0) & (idx < rec["n"])]
    return np.bincount(idx, minlength=rec["n"]).astype(float) * FS, int(len(t)), int(keep.sum())


def side_me(rec, roi):
    t_me, y, _ = me_mod.motion_energy_to_session(rec["ses_idx"], rec["trials"], ik.ME_ROOT,
                                                 camera=SIDE, roi=roi)
    return me_mod.me_on_grid(t_me, y, rec["t0"], rec["fs"], rec["n"], ik.ME_NORM)[0]


# --------------------------------------------------------------------------------------
# window operator (S-4's window values as one sparse matrix per window)
# --------------------------------------------------------------------------------------
def _mean_matrix(n, t0, times, stops, lags, a, b):
    sel = (lags >= a - 1e-9) & (lags < b - 1e-9)
    lg = lags[sel]
    tt = np.asarray(times, float)[:, None] + lg[None, :]
    idx = np.round((np.where(np.isfinite(tt), tt, 0) - t0) * FS).astype(int)
    ok = np.isfinite(tt) & (idx >= 0) & (idx < n) & (tt < np.asarray(stops, float)[:, None])
    cnt = ok.sum(1)
    r, c = np.nonzero(ok)
    w = 1.0 / cnt[r]
    return sparse.csr_matrix((w, (r, idx[r, c])), shape=(len(tt), n)), cnt == 0


def window_operator(rec, fl):
    """``{window: (A, empty)}``: ``A @ x`` = S-4's baseline-subtracted window value per trial."""
    n, t0 = rec["n"], rec["t0"]
    lp = np.arange(s4.BASELINE_PRECUE[0], s4.BASELINE_PRECUE[1] + 1e-9, 1 / FS)
    Ab, eb = _mean_matrix(n, t0, fl["go_cue"].to_numpy(), np.full(len(fl), np.inf), lp,
                          *s4.BASELINE_PRECUE)
    out = {}
    for w in WINDOWS:
        Aw, ew = _mean_matrix(n, t0, fl["outcome"].to_numpy(), fl["next_cue"].to_numpy(),
                              s4.LAGS, *s4.WINDOWS[w])
        out[w] = ((Aw - Ab).tocsr(), ew | eb)
    return out


# --------------------------------------------------------------------------------------
# per session (runs in workers; RECS / PROJ are globals inherited by fork)
# --------------------------------------------------------------------------------------
RECS, PROJ, SIDE_OK = [], {}, set()


def _masks(rec):
    fl, m = ik.session_masks(rec)
    n = rec["n"]
    valid = np.zeros(n, bool)
    lo, hi = int(round(-COS_SPAN[0] * FS)), int(round(COS_SPAN[1] * FS))
    valid[hi:n - lo] = True
    resp = fl["responded"].to_numpy() & np.isfinite(fl["outcome"].to_numpy())
    post = ik._ranges_mask(n, rec["t0"], FS, fl["outcome"][resp], fl["outcome"][resp] + NONOUT_GAP_S)
    masks = dict(raw=dict(iti=m["iti"], outcome=m["outcome"]),
                 cos=dict(iti=m["iti"] & valid, outcome=m["outcome"] & valid,
                          nonout=valid & ~post, iti_span=m["iti_span"] & valid))
    return fl, masks


def _shifts(rec, k):
    rng = np.random.default_rng([SEED, zlib.crc32(rec["ses_idx"].encode())])
    lo = int(MIN_SHIFT_S * FS)
    return rng.integers(lo, rec["n"] - lo + 1, size=k)


def _terms(ops, P, x):
    """``(3, n_windows)`` RPE terms of trace(s) ``x`` given projection ``P`` (3 x trials)."""
    pos, Pm = P
    v = np.column_stack([ops[w][0][pos] @ x for w in WINDOWS]) if x.ndim == 1 else None
    return Pm @ v


def session_job(args):
    i, variants, n_shifts = args
    rec = RECS[i]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fl, masks = _masks(rec)
        ops = window_operator(rec, fl)
        tt = rec["t0"] + np.arange(rec["n"]) / FS
        trial_of = np.searchsorted(fl["go_cue"].to_numpy(), tt, side="right")
        shifts = _shifts(rec, n_shifts)
        chans = [c for c in rec["z"] if (rec["ses_idx"], cfg.fip_key(c)) in PROJ]
        Y = np.column_stack([np.nan_to_num(rec["z"][c]) for c in chans]) if chans else None
        licks, n_lick_raw, n_lick_kept = lick_rate(rec)
        src = {"bottom": rec["me"]}
        fits, kerns, terms, null, cnt = [], [], [], [], []
        for v in variants:
            source, form, fitset, with_lick = KERNELS[v]
            if source != "bottom":
                if rec["ses_idx"] not in SIDE_OK:
                    continue
                if source not in src:
                    src[source] = side_me(rec, None if source == "side" else "whiskerpad_box")
            me = np.asarray(src[source], float)
            mk = masks[form]
            rows = mk[fitset]
            out = mk["outcome"]
            traces = [me, licks] if with_lick else [me]
            X = design(traces, form)
            cnt.append(dict(ses_idx=rec["ses_idx"], subject=rec["subject"], variant=v,
                            fit_min=rows.sum() / FS / 60, iti_min=mk["iti"].sum() / FS / 60,
                            outcome_min=out.sum() / FS / 60, licks_raw=n_lick_raw,
                            licks_kept=n_lick_kept))
            if not chans:
                continue
            B = ik.fit(X, Y, rows)
            pred = X @ B
            for j, ch in enumerate(chans):
                y, yh = Y[:, j], pred[:, j]
                key = (rec["ses_idx"], cfg.fip_key(ch))
                base = dict(variant=v, subject=rec["subject"], session=rec["ses_idx"], channel=ch,
                            site=cfg.site_id(rec["subject"], ch), region=cfg.region_of(ch))
                fits.append(dict(
                    base, fit_s=rows.sum() / FS,
                    r2_fit_in=ik.r2(y[rows], yh[rows]), r2_fit_cv=ik.cv_r2(X, y, rows),
                    r2_iti_in=ik.r2(y[mk["iti"]], yh[mk["iti"]]),
                    r2_transfer=ik.r2(y[out], yh[out]),
                    r2_transfer_shape=np.corrcoef(y[out], yh[out])[0, 1] ** 2,
                    offset_outcome=float(np.mean(y[out] - yh[out])),
                    r2_outcome_cv=ik.cv_r2(X, y, out, groups=trial_of)))
                kerns.append(dict(base, lag=(np.arange(int(round(ik.ME_LAGS_S[0] * FS)),
                                                       int(round(ik.ME_LAGS_S[1] * FS)) + 1) / FS
                                             if form == "raw" else COS_LAGS),
                                  me=kernel_of(B[:, j], form, len(traces))[0],
                                  lick=kernel_of(B[:, j], form, len(traces))[1] if with_lick else None))
                P = PROJ[key]
                t_raw = _terms(ops, P, y)
                t_pred = _terms(ops, P, yh)
                for kind, tv in (("raw", t_raw), ("pred", t_pred), ("resid", t_raw - t_pred)):
                    for wi, w in enumerate(WINDOWS):
                        terms.append(dict(base, window=w, kind=kind,
                                          **{t: tv[ti, wi] for ti, t in enumerate(TERMS)}))
            # null: shifted movement regressors, same samples
            nul = np.full((len(chans), n_shifts, 3, len(WINDOWS)), np.nan)
            for k, s in enumerate(shifts):
                Xs = design([np.roll(x, s) for x in traces], form)
                Bs = ik.fit(Xs, Y, rows)
                ps = Xs @ Bs
                for j, ch in enumerate(chans):
                    nul[j, k] = _terms(ops, PROJ[(rec["ses_idx"], cfg.fip_key(ch))], ps[:, j])
            for j, ch in enumerate(chans):
                null.append(dict(variant=v, subject=rec["subject"], session=rec["ses_idx"],
                                 channel=ch, site=cfg.site_id(rec["subject"], ch),
                                 region=cfg.region_of(ch), null=nul[j]))
    return dict(fits=fits, kernels=kerns, terms=terms, null=null, counts=cnt)


# --------------------------------------------------------------------------------------
# RPE projections (M-7 step 2 trial set, as step 1)
# --------------------------------------------------------------------------------------
def projections(recs, data_dir, log):
    """``{(ses_idx, signal): (trial positions, P)}`` with ``P`` the rows of pinv(X) for reward,
    rpe_rew, rpe_unrew; X = [1, rewarded, RPE·rew, RPE·(1-rew), rt, trial_frac] (fit_rpe_terms)."""
    from analysis import rpe_coding as rc
    trials, signals, _ = rc.load_table(ik.TABLE_DIR)
    poor = rc.poor_fit_sessions(data_dir, fallback=data_dir, log=log)
    keep = pd.DataFrame([(r["ses_idx"], cfg.fip_key(c)) for r in recs for c in r["z"]],
                        columns=["ses_idx", "signal"])
    resp, _ = rc.site_trials(trials, signals, keep, log, poor, "RPE part", WINDOWS)
    order = {r["ses_idx"]: s4.trial_flags(r["trials"])["trial"].to_numpy() for r in recs}
    proj = {}
    for (ses, sig), g in resp.groupby(["ses_idx", "signal"]):
        pos = np.searchsorted(order[ses], g["trial"].to_numpy())
        assert (order[ses][pos] == g["trial"].to_numpy()).all()
        r = g["rewarded"].to_numpy(float)
        rpe = g[rc.RPE_COL].to_numpy(float)
        X = np.c_[np.ones(len(g)), r, rpe * r, rpe * (1 - r), g[ik.NUISANCE].to_numpy(float)]
        proj[(ses, sig)] = (pos, np.linalg.pinv(X)[1:4])
    return proj, resp, signals


def mecov_terms(resp, signals, me_name, keys):
    """M-7's covariate version with ``me_name``'s window value, per site x session."""
    me = signals[signals["signal"] == me_name][["ses_idx", "trial"] + [f"{w}_bs" for w in WINDOWS]]
    me.columns = ["ses_idx", "trial"] + [f"{w}__me" for w in WINDOWS]
    d = resp.merge(me, on=["ses_idx", "trial"], how="left")
    d = d[d.set_index(["ses_idx", "signal"]).index.isin(list(keys))]
    rows = []
    for (subj, site, reg, sess), g in d.groupby(["subject", "site", "region", "session"]):
        for w in WINDOWS:
            gg = g.dropna(subset=[f"{w}__me"])
            if len(gg) < 10:
                continue
            b = tm.fit_rpe_terms(gg, w, "RPE_earned", ik.NUISANCE + [f"{w}__me"])
            rows.append(dict(subject=subj, site=site, region=reg, session=sess, window=w,
                             kind=f"raw_mecov_{me_name}", **{t: b[t] for t in TERMS}, n=b["n"]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------
def null_summary(nul, obs_terms):
    """Observed change (= prediction's term) vs the shifted-ME null, per mouse and pooled."""
    rows, mice = [], []
    for (v, reg), g in nul.groupby(["variant", "region"]):
        arr = np.stack(g["null"].to_numpy())  # site-sessions x K x 3 x W
        meta = g[["subject", "site"]].reset_index(drop=True)
        # session -> site -> mouse, per shift
        site_ids, s_inv = np.unique(meta["site"], return_inverse=True)
        site_mean = np.stack([np.nanmean(arr[s_inv == i], 0) for i in range(len(site_ids))])
        site_subj = meta.groupby("site")["subject"].first().reindex(site_ids).to_numpy()
        subj_ids, m_inv = np.unique(site_subj, return_inverse=True)
        mouse = np.stack([np.nanmean(site_mean[m_inv == i], 0) for i in range(len(subj_ids))])
        pooled = mouse.mean(0)  # K x 3 x W
        o = obs_terms[(obs_terms["variant"] == v) & (obs_terms["region"] == reg)
                      & (obs_terms["kind"] == "pred")]
        o_site = o.groupby(["subject", "site", "window"])[TERMS].mean()
        o_mouse = o_site.groupby(level=["subject", "window"]).mean()
        for ti, t in enumerate(TERMS):
            for wi, w in enumerate(WINDOWS):
                om = o_mouse.xs(w, level="window")[t].reindex(subj_ids).to_numpy()
                nd = pooled[:, ti, wi]
                ob = float(np.mean(om))
                K = len(nd)
                n_ge = int((nd >= ob).sum())
                n_le = int((nd <= ob).sum())
                p2 = min(1.0, 2 * (1 + min(n_ge, n_le)) / (K + 1))
                per = mouse[:, :, ti, wi]
                above95 = int((om > np.nanpercentile(per, 95, axis=1)).sum())
                below5 = int((om < np.nanpercentile(per, 5, axis=1)).sum())
                rows.append(dict(variant=v, region=reg, term=t, window=w, n_mice=len(subj_ids),
                                 obs_change=ob, null_mean=float(nd.mean()),
                                 null_p2_5=float(np.percentile(nd, 2.5)),
                                 null_p97_5=float(np.percentile(nd, 97.5)),
                                 obs_percentile=100 * float((nd < ob).mean()), p_two_sided=p2,
                                 excess=ob - float(nd.mean()),
                                 mice_above_null95=above95, mice_below_null5=below5, n_shifts=K))
                for mi, s in enumerate(subj_ids):
                    mice.append(dict(variant=v, region=reg, term=t, window=w, subject=s,
                                     obs_change=om[mi], null_mean=float(np.nanmean(per[mi])),
                                     null_p2_5=float(np.nanpercentile(per[mi], 2.5)),
                                     null_p97_5=float(np.nanpercentile(per[mi], 97.5)),
                                     obs_percentile=100 * float((per[mi] < om[mi]).mean())))
    return pd.DataFrame(rows), pd.DataFrame(mice)


def rpe_summary(terms):
    wide = terms.pivot_table(index=["variant", "subject", "site", "region", "session", "window"],
                             columns="kind", values=TERMS)
    wide.columns = [f"{t}|{k}" for t, k in wide.columns]
    wide = wide.reset_index()
    cols = [c for c in wide.columns if "|" in c]
    site, mouse = ik.site_mouse(wide, cols, ("variant", "region", "window"))
    return ik.summarise(mouse, cols, ("variant", "region", "window")), mouse


# --------------------------------------------------------------------------------------
# second null: the observed kernel applied to circularly shifted ME (no refit)
# --------------------------------------------------------------------------------------
KERN = {}


def _conv(x, w, kmin):
    """``pred[t] = sum_k w_k x[t - k]`` for lags k = kmin, kmin+1, ... (0 off the grid), as
    ``lagged_columns(x) @ w``."""
    return np.convolve(np.nan_to_num(x), w)[-kmin:-kmin + len(x)]


def fixed_kernel_job(args):
    """Prediction of each site's own fitted kernel(s) from movement regressors shifted by the
    session's offsets; RPE terms of that prediction (the change it would cause)."""
    i, variants, n_shifts = args
    rec = RECS[i]
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fl, _ = _masks(rec)
        ops = window_operator(rec, fl)
        shifts = _shifts(rec, n_shifts)
        licks = lick_rate(rec)[0]
        src = {"bottom": rec["me"]}
        for v in variants:
            source, form, _, with_lick = KERNELS[v]
            ks = {ch: KERN[(v, rec["ses_idx"], ch)] for ch in rec["z"]
                  if (v, rec["ses_idx"], ch) in KERN}
            if not ks:
                continue
            if source not in src:
                src[source] = side_me(rec, None if source == "side" else "whiskerpad_box")
            traces = [np.asarray(src[source], float)] + ([licks] if with_lick else [])
            for ch, (lag, wme, wlick) in ks.items():
                kmin = int(round(lag[0] * FS))
                nul = np.full((n_shifts, 3, len(WINDOWS)), np.nan)
                P = PROJ[(rec["ses_idx"], cfg.fip_key(ch))]
                for k, s in enumerate(shifts):
                    pr = _conv(np.roll(traces[0], s), wme, kmin)
                    if with_lick:
                        pr = pr + _conv(np.roll(traces[1], s), wlick, kmin)
                    nul[k] = _terms(ops, P, pr)
                out.append(dict(variant=v, subject=rec["subject"], session=rec["ses_idx"], channel=ch,
                                site=cfg.site_id(rec["subject"], ch), region=cfg.region_of(ch),
                                null=nul))
    return out


def main_fixed(data_dir=ik.DATA_DIR, out_dir=OUT_DIR, n_jobs=14, n_shifts=N_SHIFTS, variants=None):
    """The fixed-kernel null from the kernels a :func:`main` run wrote to ``out_dir``."""
    global RECS, PROJ, SIDE_OK, KERN
    variants = list(KERNELS) if variants is None else variants
    log = []
    _, recs, _ = ik.load(data_dir, ik.ME_ROOT, CACHE, n_jobs, log)
    PROJ, _, _ = projections(recs, data_dir, log)
    kern = pd.read_pickle(f"{out_dir}/kernels.pkl")
    KERN = {(r.variant, r.session, r.channel): (np.asarray(r.lag), np.asarray(r.me),
                                                 None if r.lick is None else np.asarray(r.lick))
            for r in kern.itertuples()}
    RECS = recs
    with mp.get_context("fork").Pool(n_jobs) as pool:
        res = pool.map(fixed_kernel_job, [(i, variants, n_shifts) for i in range(len(recs))],
                       chunksize=1)
    nul = pd.DataFrame([r for x in res for r in x])
    terms = pd.read_csv(f"{out_dir}/terms_sessions.csv", dtype={"subject": str})
    fits = pd.read_csv(f"{out_dir}/fits_sessions.csv", dtype={"subject": str})
    extra = []
    for v in ("cos_bottom", "cos_side", "cos_whiskerpad"):
        keys = set(zip(fits.loc[fits.variant == v + "@side_set", "session"],
                       fits.loc[fits.variant == v + "@side_set", "site"]))
        g = nul[(nul.variant == v) & np.array([(a, b) in keys for a, b in zip(nul.session, nul.site)], bool)]
        extra.append(g.assign(variant=v + "@side_set"))
    nul = pd.concat([nul] + extra, ignore_index=True)
    nsum, nmice = null_summary(nul, terms)
    nul.assign(null=nul["null"].map(lambda a: a.ravel().tolist())).to_parquet(
        f"{out_dir}/null_fixed_sessions.parquet")
    nsum.to_csv(f"{out_dir}/null_fixed_summary.csv", index=False)
    nmice.to_csv(f"{out_dir}/null_fixed_mice.csv", index=False)
    return nsum, nmice


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main(data_dir=ik.DATA_DIR, out_dir=OUT_DIR, n_jobs=14, n_shifts=N_SHIFTS, variants=None):
    global RECS, PROJ, SIDE_OK
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    variants = list(KERNELS) if variants is None else variants
    log = []
    sites, recs, log = ik.load(data_dir, ik.ME_ROOT, CACHE, n_jobs, log)
    # side-camera session set and its site rule
    table = session_table_from_asset(data_dir)
    both = set(me_sessions(ik.ME_ROOT, "BottomCamera")) & set(me_sessions(ik.ME_ROOT, SIDE))
    slog = []
    side_sites, _, side_chans = select_sites_with_me(table, both, need_me=True,
                                                     regions=ik.REGIONS, log=slog)
    log += [("side check: " + s, n, a) for s, n, a in slog]
    SIDE_OK = set(side_chans)
    PROJ, resp, signals = projections(recs, data_dir, log)
    RECS = recs
    jobs = [(i, variants, n_shifts) for i in range(len(recs))]
    ctx = mp.get_context("fork")
    with ctx.Pool(n_jobs) as pool:
        res = pool.map(session_job, jobs, chunksize=1)
    fits = pd.DataFrame([r for x in res for r in x["fits"]])
    kernels = pd.DataFrame([r for x in res for r in x["kernels"]])
    terms = pd.DataFrame([r for x in res for r in x["terms"]])
    nul = pd.DataFrame([r for x in res for r in x["null"]])
    counts = pd.DataFrame([r for x in res for r in x["counts"]])

    # side set: keep only site x sessions of kept side sites (for every camera, so rows match)
    side_keys = {(s, cfg.site_id(sub, c)) for s, cs in side_chans.items()
                 for sub in [s.split("_")[0]] for c in cs}

    def side_rows(df, col="session"):
        return df[[(s, si) in side_keys for s, si in zip(df[col], df["site"])]]

    side_vars = ["cos_bottom", "cos_side", "cos_whiskerpad"]
    extra_t, extra_f, extra_n = [], [], []
    for v in side_vars:
        if v in variants:
            extra_t.append(side_rows(terms[terms.variant == v]).assign(variant=v + "@side_set"))
            extra_f.append(side_rows(fits[fits.variant == v]).assign(variant=v + "@side_set"))
            extra_n.append(side_rows(nul[nul.variant == v]).assign(variant=v + "@side_set"))
    # raw + ME covariate (M-7) per camera on the side set, and bottom on the full set
    keys_all = set(zip(resp["ses_idx"], resp["signal"]))
    keys_side = {(s, cfg.fip_key(c)) for s, cs in side_chans.items() for c in cs}
    mc = [mecov_terms(resp, signals, "ME_bottom", keys_all).assign(variant="mecov")]
    for name in ("ME_bottom", "ME_side", "ME_whiskerpad"):
        mc.append(mecov_terms(resp, signals, name, keys_side).assign(variant="mecov@side_set"))
    terms_all = pd.concat([terms] + extra_t, ignore_index=True)
    fits_all = pd.concat([fits] + extra_f, ignore_index=True)
    nul_all = pd.concat([nul] + extra_n, ignore_index=True)
    mecov = pd.concat(mc, ignore_index=True)

    rpe_summ, rpe_mouse = rpe_summary(pd.concat([terms_all, mecov], ignore_index=True))
    nsum, nmice = null_summary(nul_all, terms_all)
    fcols = ["r2_fit_in", "r2_fit_cv", "r2_iti_in", "r2_transfer", "r2_transfer_shape",
             "offset_outcome", "r2_outcome_cv", "fit_s"]
    _, fmouse = ik.site_mouse(fits_all, fcols, ("variant", "region"))
    fsumm = ik.summarise(fmouse, fcols, ("variant", "region"))

    # counts
    for v in variants + [v + "@side_set" for v in side_vars if v in variants]:
        f = fits_all[fits_all.variant == v]
        log.append((f"{v}: site x session fits / sessions / sites", len(f), f["subject"].nunique()))
        log.append((f"  {v}: sessions", f["session"].nunique(), f["subject"].nunique()))
        log.append((f"  {v}: sites", f["site"].nunique(), f["subject"].nunique()))
        t = terms_all[(terms_all.variant == v) & (terms_all.kind == "raw")]
        log.append((f"  {v}: RPE site x sessions", t.groupby(["site", "session"]).ngroups,
                    t["subject"].nunique()))
    for v in variants:
        c = counts[counts.variant == v]
        log.append((f"{v}: fit minutes (sum over sessions; median per session "
                    f"{c['fit_min'].median():.1f})", round(c["fit_min"].sum(), 1), c["subject"].nunique()))
    c = counts[counts.variant == variants[0]]
    log.append(("licks (all sessions) raw / after 40 ms refractory",
                f"{c['licks_raw'].sum()} / {c['licks_kept'].sum()}", np.nan))
    log.append((f"run time {time.time() - t_start:.0f} s", np.nan, np.nan))

    fits_all.to_csv(f"{out_dir}/fits_sessions.csv", index=False)
    pd.to_pickle(kernels, f"{out_dir}/kernels.pkl")
    terms_all.to_csv(f"{out_dir}/terms_sessions.csv", index=False)
    mecov.to_csv(f"{out_dir}/mecov_sessions.csv", index=False)
    nul_all.assign(null=nul_all["null"].map(lambda a: a.ravel().tolist())).to_parquet(
        f"{out_dir}/null_sessions.parquet")
    rpe_summ.to_csv(f"{out_dir}/rpe_summary.csv", index=False)
    rpe_mouse.to_csv(f"{out_dir}/rpe_mice.csv")
    nsum.to_csv(f"{out_dir}/null_summary.csv", index=False)
    nmice.to_csv(f"{out_dir}/null_mice.csv", index=False)
    fsumm.to_csv(f"{out_dir}/fit_summary.csv", index=False)
    fmouse.to_csv(f"{out_dir}/fit_mice.csv")
    counts.to_csv(f"{out_dir}/fit_counts_sessions.csv", index=False)
    side_sites.to_csv(f"{out_dir}/side_sites.csv", index=False)
    logdf = pd.DataFrame(log, columns=["step", "N", "animals"])
    logdf.to_csv(f"{out_dir}/counts.csv", index=False)
    print(logdf.to_string(index=False))
    return dict(fits=fits_all, terms=terms_all, null=nul_all, null_summary=nsum,
                rpe_summary=rpe_summ, fit_summary=fsumm, log=log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="M-9 step 2")
    p.add_argument("--data-dir", default=ik.DATA_DIR)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--n-jobs", type=int, default=14)
    p.add_argument("--n-shifts", type=int, default=N_SHIFTS)
    p.add_argument("--variants", nargs="*", default=None, help=f"subset of {list(KERNELS)}")
    p.add_argument("--fixed-null", action="store_true",
                   help="only the fixed-kernel null, from the kernels of an earlier run in out-dir")
    a = p.parse_args()
    if a.fixed_null:
        main_fixed(a.data_dir, a.out_dir, a.n_jobs, a.n_shifts, a.variants)
    else:
        main(a.data_dir, a.out_dir, a.n_jobs, a.n_shifts, a.variants)
