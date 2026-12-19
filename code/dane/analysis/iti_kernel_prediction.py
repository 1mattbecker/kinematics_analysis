"""
M-9 ``iti_kernel_prediction``, step 1: does an ME-to-signal kernel fit on inter-trial movement
predict DA and NE in the outcome period, and is there RPE coding left in the residual?

Plan item D.4 (second): if movement explains the outcome-period RPE terms, a kernel that never
saw an outcome should carry them.

Sections
--------
1. **ITI periods and ME onsets (raw).** Per trial, the ITI runs from the outcome + ``ITI_AFTER_S``
   (the go cue + ``ITI_AFTER_S`` on trials without a response) to the next go cue − ``ITI_BEFORE_CUE_S``;
   samples with a lick in ``[t − LICK_BEFORE_S, t + LICK_AFTER_S]`` are removed. ITI time and ME
   onsets per session and mouse; DA, NE and ME around ME onsets inside the ITI (no lick and no go
   cue within ``ONSET_CLEAR_S``) and in the task period (go cue to outcome + ``ITI_AFTER_S``).
2. **Kernel on ITI samples only.** Per site x session: ``z ~ 1 + ME lagged ME_LAGS_S`` (bottom
   camera whole frame, ``floor_sd``), the normal equations of M-3 (:mod:`analysis.task_regression`)
   with its ridge, fit on ITI samples. Held-out R² inside the ITI (``N_BLOCKS`` contiguous blocks),
   and R² of the ITI kernel's prediction in the outcome period (outcome to + 2 s, cut at the next go
   cue, kept trials). For reference, a kernel fit on the outcome period itself (held out by blocks
   of trials).
3. **RPE on the residual.** The ITI kernel's prediction over the whole session is subtracted from
   the signal; window values are built exactly as S-4 builds them (:mod:`shared.trial_table`:
   window mean from the outcome, cut at the next go cue, minus the pre-cue baseline -1…0 s from the
   go cue). Within-outcome RPE slopes (:func:`shared.task_model.fit_rpe_terms`, nuisance ``rt`` and
   ``trial_frac``, as M-7 step 2) per site x session -> site -> mouse, on the raw value, the
   residual, the prediction, and the raw value with the ME window value as a covariate (M-7's
   covariate version). Trials as M-7 step 2 (:func:`analysis.rpe_coding.site_trials`).

Selection: site rule with ME (:func:`shared.sites.select_sites_with_me`, as M-3).

Run from ``code/dane``::

    python -m analysis.iti_kernel_prediction --out-dir /root/capsule/scratch/dane/m9 --n-jobs 8
"""

import argparse
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from shared import config as cfg
from shared import fip_sessions as fsn
from shared import stats as st
from shared import task_model as tm
from shared import trial_table as s4
from shared.motion_energy import me_sessions
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = "/root/capsule/scratch/dane/s4/trial_table"
FS = 20.0
CAMERA = "BottomCamera"
ME_NORM = "floor_sd"
#: ITI: from the outcome (go cue without a response) + this, s
ITI_AFTER_S = 3.0
#: ITI: up to the next go cue - this, s
ITI_BEFORE_CUE_S = 0.5
#: an ITI sample needs no lick in [t - LICK_BEFORE_S, t + LICK_AFTER_S]
LICK_BEFORE_S, LICK_AFTER_S = 2.0, 0.5
#: an ITI ME onset needs no lick and no go cue in [onset + a, onset + b]
ONSET_CLEAR_S = (-1.0, 2.0)
#: peri-onset lags, s
ONSET_LAGS = np.arange(-2.0, 3.0 + 1e-9, 1 / FS)
#: ME kernel lags, s (signal follows ME by up to 3 s, leads it by up to 1 s)
ME_LAGS_S = (-1.0, 3.0)
RIDGE = 1e-3
N_BLOCKS = 5
#: outcome period for the transfer R², s from the outcome
OUTCOME_PERIOD_S = (0.0, 2.0)
WINDOWS = ["early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1"]
NUISANCE = ["rt", "trial_frac"]
TERMS = ["reward", "rpe_rew", "rpe_unrew"]
KINDS = ["raw", "resid", "pred", "raw_mecov"]
REGIONS = list(cfg.REGION_ORDER)


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def _read(args):
    sel, data_dir, me_root, chans = args
    rec = fsn.load_sessions(sel, [data_dir], fs=FS, window="stored", me_root=me_root,
                            camera=CAMERA, me_norm=ME_NORM, onset_fs=100.0,
                            trial_cols=s4.TRIAL_COLS, verbose=False)[0]
    keep = [c for c in rec["z"] if c in set(cfg.fip_key(c) for c in chans)]
    return dict(ses_idx=rec["ses_idx"], subject=str(rec["subject_id"]), t0=rec["t0"], n=rec["n"],
                fs=rec["fs"], z={c: np.asarray(rec["z"][c], float) for c in keep},
                me=None if rec["me"] is None else np.asarray(rec["me"], float),
                me_status=rec["me_status"], me_onsets=rec["me_onsets"], licks=rec["licks"],
                trials=rec["trials"])


def load(data_dir=DATA_DIR, me_root=ME_ROOT, cache=None, n_jobs=8, log=None):
    """Site rule with ME; read every used session (S-4's grid and trial columns)."""
    log = [] if log is None else log
    table = session_table_from_asset(data_dir)
    me_ok = me_sessions(me_root, CAMERA)
    sites, load_rows, chans = select_sites_with_me(table, me_ok, need_me=True, regions=REGIONS,
                                                   log=log)
    if cache and os.path.exists(cache):
        with open(cache, "rb") as fh:
            recs = pickle.load(fh)
    else:
        jobs = [(g, data_dir, me_root, chans[s]) for s, g in load_rows.groupby("ses_idx")
                if s in chans]
        with ProcessPoolExecutor(n_jobs) as ex:
            recs = list(ex.map(_read, jobs))
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            with open(cache, "wb") as fh:
                pickle.dump(recs, fh)
    log.append(("sessions read", len(recs), len({r["subject"] for r in recs})))
    recs = [r for r in recs if r["me_status"] == "ok" and r["z"]]
    log.append(("  with ME and a kept site", len(recs), len({r["subject"] for r in recs})))
    return sites, recs, log


# --------------------------------------------------------------------------------------
# 1. ITI periods and onsets
# --------------------------------------------------------------------------------------
def _ranges_mask(n, t0, fs, starts, stops):
    """Boolean grid mask of the half-open spans [start, stop)."""
    m = np.zeros(n + 1, int)
    a = np.clip(np.ceil((np.asarray(starts) - t0) * fs - 1e-9).astype(int), 0, n)
    b = np.clip(np.ceil((np.asarray(stops) - t0) * fs - 1e-9).astype(int), 0, n)
    ok = b > a
    np.add.at(m, a[ok], 1)
    np.add.at(m, b[ok], -1)
    return np.cumsum(m)[:n] > 0


def session_masks(rec):
    """``(flags, masks)``: S-4 trial flags and grid masks ``iti_span`` (before the lick
    exclusion), ``iti`` (final), ``task`` (go cue to outcome + ITI_AFTER_S, responded trials),
    ``outcome`` (outcome period of kept trials), ``valid`` (every ME lag on the grid)."""
    n, t0, fs = rec["n"], rec["t0"], rec["fs"]
    fl = s4.trial_flags(rec["trials"])
    ref = np.where(fl["responded"] & np.isfinite(fl["outcome"]), fl["outcome"], fl["go_cue"])
    stop = np.where(np.isfinite(fl["next_cue"]), fl["next_cue"] - ITI_BEFORE_CUE_S, t0 + n / fs)
    span = _ranges_mask(n, t0, fs, ref + ITI_AFTER_S, stop)
    licks = np.asarray(rec["licks"], float)
    near_lick = _ranges_mask(n, t0, fs, licks - LICK_AFTER_S, licks + LICK_BEFORE_S + 1e-9)
    valid = np.zeros(n, bool)
    valid[int(round(ME_LAGS_S[1] * fs)):n - int(round(-ME_LAGS_S[0] * fs))] = True
    resp = fl["responded"].to_numpy() & np.isfinite(fl["outcome"].to_numpy())
    task = _ranges_mask(n, t0, fs, fl["go_cue"][resp], fl["outcome"][resp] + ITI_AFTER_S)
    kept = fl["kept"].to_numpy() & resp
    out = _ranges_mask(n, t0, fs, fl["outcome"][kept] + OUTCOME_PERIOD_S[0],
                       np.minimum(fl["outcome"][kept] + OUTCOME_PERIOD_S[1], fl["next_cue"][kept]))
    return fl, dict(iti_span=span & valid, iti=span & ~near_lick & valid, task=task,
                    outcome=out & valid, valid=valid)


def onset_groups(rec, fl, masks):
    """ME onsets inside the ITI (no lick, no go cue within ONSET_CLEAR_S) and in the task period."""
    on = np.asarray(rec["me_onsets"] if rec["me_onsets"] is not None else [], float)
    idx = np.round((on - rec["t0"]) * rec["fs"]).astype(int)
    ok = (idx >= 0) & (idx < rec["n"])
    on, idx = on[ok], idx[ok]
    a, b = ONSET_CLEAR_S
    licks, cues = np.asarray(rec["licks"], float), fl["go_cue"].to_numpy(float)

    def clear(ev):
        ev = np.sort(ev[np.isfinite(ev)])
        lo, hi = np.searchsorted(ev, on + a), np.searchsorted(ev, on + b)
        return hi == lo

    iti = masks["iti_span"][idx] & clear(licks) & clear(cues)
    task = masks["task"][idx]
    return {"ITI": on[iti], "task": on[task]}, len(on)


def peri(x, rec, times):
    return s4.peri(np.asarray(x, float), rec["t0"], rec["fs"], np.asarray(times, float),
                   np.full(len(times), np.inf), ONSET_LAGS)


# --------------------------------------------------------------------------------------
# 2. kernel
# --------------------------------------------------------------------------------------
def design(me):
    return np.c_[np.ones(len(me)), tm.lagged_columns(me, FS, ME_LAGS_S, fill=0.0)]


def fit(X, y, rows, ridge=RIDGE):
    Xs = X[rows]
    G = Xs.T @ Xs
    return np.linalg.solve(G + ridge * np.eye(G.shape[0]), Xs.T @ y[rows])


def r2(y, yhat, ref=None):
    ref = y.mean() if ref is None else ref
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - ref) ** 2)


def blocks(idx, k=N_BLOCKS):
    """Split sample indices (time order) into k contiguous blocks."""
    return np.array_split(np.asarray(idx), k)


def cv_r2(X, y, rows, groups=None, k=N_BLOCKS):
    """Held-out R² by contiguous blocks (of samples, or of ``groups`` such as trials)."""
    rows = np.flatnonzero(rows)
    if groups is None:
        parts = blocks(rows, k)
    else:
        g = groups[rows]
        ug = np.unique(g)
        parts = [rows[np.isin(g, gb)] for gb in np.array_split(ug, k)]
    pred, obs = [], []
    for p in parts:
        train = np.zeros(len(y), bool)
        train[rows] = True
        train[p] = False
        b = fit(X, y, train)
        pred.append(X[p] @ b)
        obs.append(y[p])
    return r2(np.concatenate(obs), np.concatenate(pred))


def session_fits(rec, fl, masks):
    """Per kept site: R² rows, the ITI kernel and the whole-session prediction."""
    X = design(rec["me"])
    tt = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    trial_of = np.searchsorted(fl["go_cue"].to_numpy(), tt, side="right")
    rows, kernels, preds = [], {}, {}
    for ch, y in rec["z"].items():
        y = np.nan_to_num(y)
        it, out = masks["iti"], masks["outcome"]
        b = fit(X, y, it)
        yhat = X @ b
        yo = y[out]
        rows.append(dict(
            subject=rec["subject"], session=rec["ses_idx"], channel=ch,
            site=cfg.site_id(rec["subject"], ch), region=cfg.region_of(ch),
            iti_s=it.sum() / FS, outcome_s=out.sum() / FS,
            r2_iti_in=r2(y[it], yhat[it]), r2_iti_cv=cv_r2(X, y, it),
            r2_transfer=r2(yo, yhat[out]),
            r2_transfer_shape=np.corrcoef(yo, yhat[out])[0, 1] ** 2,
            offset_outcome=float(np.mean(yo - yhat[out])),
            r2_outcome_cv=cv_r2(X, y, out, groups=trial_of),
        ))
        kernels[ch] = b
        preds[ch] = yhat
    return rows, kernels, preds


# --------------------------------------------------------------------------------------
# 3. window values
# --------------------------------------------------------------------------------------
def window_values(x, rec, fl):
    """S-4's window values for one trace: ``baseline_precue`` and each window, raw and ``_bs``."""
    t0, fs = rec["t0"], rec["fs"]
    m = s4.peri(x, t0, fs, fl["outcome"].to_numpy(), fl["next_cue"].to_numpy())
    lp = np.arange(s4.BASELINE_PRECUE[0], s4.BASELINE_PRECUE[1] + 1e-9, 1 / FS)
    pre = s4.peri(x, t0, fs, fl["go_cue"].to_numpy(), np.full(len(fl), np.inf), lp)
    d = pd.DataFrame(dict(trial=fl["trial"].to_numpy(),
                          baseline_precue=s4._window_mean(pre, lp, *s4.BASELINE_PRECUE)))
    for w in WINDOWS:
        d[w] = s4._window_mean(m, s4.LAGS, *s4.WINDOWS[w]) - d["baseline_precue"]
    return d


def _session_job(rec):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fl, masks = session_masks(rec)
        groups, n_on = onset_groups(rec, fl, masks)
        rows, kernels, preds = session_fits(rec, fl, masks)
        # per-session counts
        cnt = dict(subject=rec["subject"], session=rec["ses_idx"], n_trials=len(fl),
                   grid_s=rec["n"] / FS, iti_span_s=masks["iti_span"].sum() / FS,
                   iti_s=masks["iti"].sum() / FS, task_s=masks["task"].sum() / FS,
                   n_onsets=n_on, n_onsets_iti=len(groups["ITI"]), n_onsets_task=len(groups["task"]),
                   n_onsets_in_iti_any=int(masks["iti_span"][np.clip(np.round(
                       (np.asarray(rec["me_onsets"]) - rec["t0"]) * FS).astype(int), 0, rec["n"] - 1)].sum())
                   if rec["me_onsets"] is not None else 0)
        # peri-onset traces (session means)
        traces = []
        for g, on in groups.items():
            if len(on) == 0:
                continue
            for name, x in [("ME", rec["me"])] + list(rec["z"].items()):
                traces.append(dict(subject=rec["subject"], session=rec["ses_idx"], group=g,
                                   channel=name, n=len(on),
                                   trace=np.nanmean(peri(x, rec, on), axis=0)))
        # window values: raw, residual, prediction
        wv = []
        for ch, y in rec["z"].items():
            for kind, x in (("raw", y), ("resid", y - preds[ch]), ("pred", preds[ch])):
                d = window_values(np.asarray(x, float), rec, fl)
                d.insert(0, "kind", kind)
                d.insert(0, "signal", ch)
                d.insert(0, "ses_idx", rec["ses_idx"])
                wv.append(d)
        lags = np.arange(int(round(ME_LAGS_S[0] * FS)), int(round(ME_LAGS_S[1] * FS)) + 1) / FS
        kern = [dict(subject=rec["subject"], session=rec["ses_idx"], channel=ch,
                     site=cfg.site_id(rec["subject"], ch), region=cfg.region_of(ch),
                     lag=lags, weight=b[1:]) for ch, b in kernels.items()]
    return dict(rows=rows, counts=cnt, traces=traces, windows=pd.concat(wv, ignore_index=True),
                kernels=kern)


# --------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------
def site_mouse(df, cols, keys=("region",)):
    keys = list(keys)
    site = df.groupby(keys + ["subject", "site"])[cols].mean()
    mouse = site.groupby(level=keys + ["subject"]).mean()
    return site, mouse


def summarise(mouse, cols, keys=("region",)):
    rows = []
    keys = list(keys)
    for k, g in mouse.groupby(level=keys):
        k = k if isinstance(k, tuple) else (k,)
        for c in cols:
            v = g[c].to_numpy(float)
            m, p, n = st.wilcoxon_animals(v)
            med = np.nanmedian(v) if n else np.nan
            rows.append(dict(zip(keys, k), measure=c, mean=m, median=med, p=p, n_mice=n,
                             n_positive=int((v > 0).sum())))
    return pd.DataFrame(rows)


def rpe_tables(wv, fits, data_dir, table_dir=TABLE_DIR, log=None):
    """Section 3: RPE terms on raw / residual / prediction / raw + ME covariate."""
    from analysis import rpe_coding as rc
    log = [] if log is None else log
    trials, signals, _ = rc.load_table(table_dir)
    poor = rc.poor_fit_sessions(data_dir, fallback=data_dir, log=log)
    keep = fits[["session", "channel"]].rename(columns={"session": "ses_idx", "channel": "signal"})
    keep["signal"] = keep["signal"].map(cfg.fip_key)
    # before the poor_model_fit drop (for n before / after)
    resp0, _ = rc.site_trials(trials, signals, keep, [], (), "no poor-fit drop", WINDOWS)
    log.append(("RPE part, no poor_model_fit drop (the flagged sessions have no RPE, so the RPE filter drops them anyway): rows", len(resp0),
                resp0["subject"].nunique()))
    log.append(("  sessions / site-sessions", resp0["session"].nunique(),
                resp0.groupby(["site", "session"]).ngroups))
    resp, _ = rc.site_trials(trials, signals, keep, log, poor, "RPE part", WINDOWS)
    log.append(("RPE part, after poor_model_fit drop and M-7's filters: rows", len(resp),
                resp["subject"].nunique()))
    log.append(("  sessions / site-sessions", resp["session"].nunique(),
                resp.groupby(["site", "session"]).ngroups))
    w = wv.pivot_table(index=["ses_idx", "signal", "trial"], columns="kind", values=WINDOWS)
    w.columns = [f"{win}__{k}" for win, k in w.columns]
    d = resp.merge(w.reset_index(), on=["ses_idx", "signal", "trial"], how="left")
    me = signals[signals["signal"] == "ME_bottom"][["ses_idx", "trial"] + [f"{x}_bs" for x in WINDOWS]]
    me.columns = ["ses_idx", "trial"] + [f"{x}__me" for x in WINDOWS]
    d = d.merge(me, on=["ses_idx", "trial"], how="left")
    check = pd.DataFrame({x: (d[x] - d[f"{x}__raw"]).abs().describe() for x in WINDOWS})
    rows = []
    for (subj, site, reg, sess), g in d.groupby(["subject", "site", "region", "session"]):
        for x in WINDOWS:
            for kind in KINDS:
                if kind == "raw_mecov":
                    gg = g.dropna(subset=[f"{x}__me"])
                    b = tm.fit_rpe_terms(gg, x, rc.RPE_COL, NUISANCE + [f"{x}__me"])
                else:
                    b = tm.fit_rpe_terms(g, x if kind == "raw" else f"{x}__{kind}", rc.RPE_COL, NUISANCE)
                rows.append(dict(subject=subj, site=site, region=reg, session=sess, window=x,
                                 kind=kind, reward=b["reward"], rpe_rew=b["rpe_rew"],
                                 rpe_unrew=b["rpe_unrew"], n=b["n"]))
    sess = pd.DataFrame(rows)
    wide = sess.pivot_table(index=["subject", "site", "region", "session", "window"], columns="kind",
                            values=TERMS)
    wide.columns = [f"{t}|{k}" for t, k in wide.columns]
    for t in TERMS:
        wide[f"{t}|resid-raw"] = wide[f"{t}|resid"] - wide[f"{t}|raw"]
        wide[f"{t}|mecov-raw"] = wide[f"{t}|raw_mecov"] - wide[f"{t}|raw"]
    wide = wide.reset_index()
    cols = [c for c in wide.columns if "|" in c]
    site, mouse = site_mouse(wide, cols, ("region", "window"))
    summ = summarise(mouse, cols, ("region", "window"))
    return dict(sessions=sess, wide=wide, site=site, mouse=mouse, summary=summ, check=check,
                trial_rows=d)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main(data_dir=DATA_DIR, me_root=ME_ROOT, out_dir="/root/capsule/scratch/dane/m9", n_jobs=8):
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    log = []
    sites, recs, log = load(data_dir, me_root, os.path.join(out_dir, "cache", "records.pkl"),
                            n_jobs, log)
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_session_job, recs))
    fits = pd.DataFrame([r for x in res for r in x["rows"]])
    counts = pd.DataFrame([x["counts"] for x in res])
    traces = pd.DataFrame([t for x in res for t in x["traces"]])
    kernels = pd.DataFrame([k for x in res for k in x["kernels"]])
    wv = pd.concat([x["windows"] for x in res], ignore_index=True)
    log.append(("site x session kernel fits", len(fits), fits["subject"].nunique()))

    # 1. counts per mouse
    mouse_counts = counts.groupby("subject").agg(
        sessions=("session", "size"), trials=("n_trials", "sum"),
        grid_min=("grid_s", lambda v: v.sum() / 60), iti_span_min=("iti_span_s", lambda v: v.sum() / 60),
        iti_min=("iti_s", lambda v: v.sum() / 60), onsets=("n_onsets", "sum"),
        onsets_iti=("n_onsets_iti", "sum"), onsets_task=("n_onsets_task", "sum"))
    # 2. R² summaries
    r2_cols = ["r2_iti_in", "r2_iti_cv", "r2_transfer", "r2_transfer_shape", "offset_outcome",
               "r2_outcome_cv", "iti_s", "outcome_s"]
    r2_site, r2_mouse = site_mouse(fits, r2_cols)
    r2_summary = summarise(r2_mouse, r2_cols)
    # 3. RPE
    rpe = rpe_tables(wv, fits, data_dir, log=log)

    fits.to_csv(f"{out_dir}/kernel_fits_sessions.csv", index=False)
    r2_site.to_csv(f"{out_dir}/kernel_fits_sites.csv")
    r2_mouse.to_csv(f"{out_dir}/kernel_fits_mice.csv")
    r2_summary.to_csv(f"{out_dir}/kernel_fits_summary.csv", index=False)
    counts.to_csv(f"{out_dir}/iti_counts_sessions.csv", index=False)
    mouse_counts.to_csv(f"{out_dir}/iti_counts_mice.csv")
    sites.to_csv(f"{out_dir}/site_list.csv", index=False)
    pd.to_pickle(traces, f"{out_dir}/onset_traces.pkl")
    pd.to_pickle(kernels, f"{out_dir}/kernels.pkl")
    wv.to_parquet(f"{out_dir}/window_values.parquet")
    rpe["sessions"].to_csv(f"{out_dir}/rpe_sessions.csv", index=False)
    rpe["site"].to_csv(f"{out_dir}/rpe_sites.csv")
    rpe["mouse"].to_csv(f"{out_dir}/rpe_mice.csv")
    rpe["summary"].to_csv(f"{out_dir}/rpe_summary.csv", index=False)
    rpe["check"].to_csv(f"{out_dir}/check_raw_vs_s4.csv")
    log.append((f"run time {time.time() - t_start:.0f} s", np.nan, np.nan))
    pd.DataFrame(log, columns=["step", "N", "animals"]).to_csv(f"{out_dir}/counts.csv", index=False)
    print(pd.DataFrame(log, columns=["step", "N", "animals"]).to_string(index=False))
    return dict(fits=fits, counts=counts, mouse_counts=mouse_counts, traces=traces, kernels=kernels,
                r2_summary=r2_summary, rpe=rpe, sites=sites, log=log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="M-9 step 1")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--out-dir", default="/root/capsule/scratch/dane/m9")
    p.add_argument("--n-jobs", type=int, default=8)
    a = p.parse_args()
    main(a.data_dir, a.me_root, a.out_dir, a.n_jobs)
