"""S-4: the per-trial table, built once and cached; read by M-7, M-8, M-10, M-11, M-12.

Two tables, both one row per trial of every session in the asset (no trial or session dropped;
modules filter on the flags and on the site rule):

``trials.parquet`` -- one row per trial
    ``subject, ses_idx, trial``; times (``go_cue``, ``outcome``, ``next_cue``, s, session clock);
    flags ``responded`` (``animal_response < 2``), ``auto_water`` (``extra_reward > 0``),
    ``after_auto_water`` (the trial after one), ``kept`` (responded and neither of the other
    two); ``rewarded`` (``earned_reward > 0``), ``choice`` (``animal_response``: 0 left, 1 right,
    2 none); value ``Q_chosen, Q_unchosen, Q_sum, Q_chosen_minus_unchosen`` (the asset's
    ``Q_Delta``), ``Q_right_minus_left``, ``RPE_earned``; ``rt`` (go cue to first lick =
    the choice); ``rt_me`` (go cue to the first bottom-camera ME onset in [go cue, choice],
    NaN if none); lick measures (:data:`LICK_MEASURES`); ``me_bottom_ok, me_side_ok``.
    Lick measures and ``rt`` are NaN on trials without a response.

``signals.parquet`` -- one row per trial x signal
    ``signal`` is a recorded FIP channel (``df_fip`` spelling) or one of :data:`ME_TRACES`;
    ``region`` (``PL``, ``latNAcc``, ``medNAcc``, ``ME``), ``site`` (``cfg.site_id``; the trace
    name for ME). Values:

    ``baseline_precue``      mean over :data:`BASELINE_PRECUE` s from the go cue
    ``baseline_preoutcome``  mean over :data:`BASELINE_PREOUTCOME` s from the outcome
    ``<window>``             mean over the window, s from the outcome (raw)
    ``<window>_bs``          the same minus ``baseline_precue`` (the standard, 2026-12-06)

    Windows are :data:`WINDOWS` plus ``data_A``, chosen per region from the data
    (:func:`data_driven_windows`, method A: the span around the peak of the animal-mean
    rewarded - unrewarded difference where it is above half the peak; chosen on all the data,
    so circular until S-4b). Window values are cut at the next go cue; outcome windows are NaN
    on trials without a response.

Signals: FIP ``data`` (dF/F) z-scored over the stored grid (:mod:`shared.fip_sessions`), 20 Hz;
ME on the ``floor_sd`` scale, binned onto the same grid, for the three traces (bottom camera
whole frame, side camera whole frame, side camera whisker pad), each only where its camera
passes the ME screen.

Also written: ``windows.csv`` (every window used, per region for ``data_A``), ``traces.pkl``
(session-average traces around the outcome by outcome, the input of method A),
``counts.csv`` and ``settings.json``.

Build:  ``python -m shared.trial_table OUT_DIR [N_JOBS]`` from ``code/dane``.
Read:   :func:`load` (``trials, signals``), :func:`load_windows`.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from shared import config as cfg
from shared import fip_sessions as fsn
from shared import motion_energy as me_mod
from shared.selection import session_table_from_asset

__all__ = ["build", "load", "load_windows", "data_driven_windows", "lick_measures",
           "WINDOWS", "ME_TRACES", "LICK_MEASURES"]

DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
FS = 20.0
ME_NORM = "floor_sd"
BOUT_GAP_S = 0.7                       # lick bouts split at gaps > 0.7 s (bu.lick_bouts)
LAGS = np.arange(-2.0, 4.0 + 1e-9, 1 / FS)   # s from the outcome, for traces and windows
BASELINE_PRECUE = (-1.0, 0.0)          # s from the go cue (Bayer & Glimcher; decided 2026-12-06)
BASELINE_PREOUTCOME = (-0.2, 0.0)      # s from the outcome (first lick)
#: Fixed outcome windows, s from the outcome (= the choice lick, within 1 ms).
WINDOWS = {
    "early_0_0.5": (0.0, 0.5),
    "late_0.5_2": (0.5, 2.0),
    "full_0_2": (0.0, 2.0),
    "rachel_0.33_1": (0.33, 1.0),      # fip_15
    "rachel_0.33_1.5": (0.33, 1.5),    # the asset's avg_data_z_norm_*_0.33_1.5_choice
}
DATA_WINDOW = "data_A"
#: ME traces: name -> (camera, roi). Bottom camera whole frame is the default.
ME_TRACES = {
    "ME_bottom": ("BottomCamera", None),
    "ME_side": ("SideCameraRight", None),
    "ME_whiskerpad": ("SideCameraRight", "whiskerpad_box"),
}
TRIAL_COLS = list(fsn.TRIAL_COLS) + [
    "choice_time_in_session", "extra_reward", "Q_chosen", "Q_unchosen", "Q_sum", "Q_Delta",
    "Q_left", "Q_right", "RPE_earned",
]
LICK_MEASURES = [
    "licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration", "bout_rate",
    "bout_median_ili", "licks_other_spout", "last_lick_after_choice", "time_to_next_cue",
]


# --------------------------------------------------------------------------------------
# per trial
# --------------------------------------------------------------------------------------
def trial_flags(tr: pd.DataFrame) -> pd.DataFrame:
    """Times, flags, choice and value for every trial (no trial dropped)."""
    tr = tr.sort_values("trial").reset_index(drop=True)
    resp = (tr["animal_response"] < 2).to_numpy()
    auto = tr["extra_reward"].fillna(0).astype(float).to_numpy() > 0 if "extra_reward" in tr \
        else np.zeros(len(tr), bool)
    after = np.r_[False, auto[:-1]]
    cue = tr["goCue_start_time_in_session"].to_numpy(float)
    out = pd.DataFrame(dict(
        trial=tr["trial"].to_numpy(),
        go_cue=cue,
        outcome=np.where(resp, tr["reward_outcome_time_in_session"].to_numpy(float), np.nan),
        choice_time=np.where(resp, tr["choice_time_in_session"].to_numpy(float), np.nan),
        next_cue=np.r_[cue[1:], np.inf],
        responded=resp, auto_water=resp & auto, after_auto_water=resp & ~auto & after,
        kept=resp & ~auto & ~after,
        rewarded=tr["earned_reward"].astype(float).to_numpy() > 0,
        choice=tr["animal_response"].to_numpy(),
    ))
    for c in ("Q_chosen", "Q_unchosen", "Q_sum", "RPE_earned"):
        out[c] = tr[c].to_numpy(float) if c in tr else np.nan
    out["Q_chosen_minus_unchosen"] = tr["Q_Delta"].to_numpy(float) if "Q_Delta" in tr else np.nan
    out["Q_right_minus_left"] = (tr["Q_right"] - tr["Q_left"]).to_numpy(float) \
        if {"Q_right", "Q_left"} <= set(tr) else np.nan
    out["rt"] = out["choice_time"] - out["go_cue"]
    return out


def lick_measures(t: pd.DataFrame, licks: np.ndarray, sides: np.ndarray) -> pd.DataFrame:
    """Basic lick parameters per trial, each cut at the next go cue; NaN without a response.

    ``licks_0_2s``        licks in the 2 s from the choice lick (choice included)
    ``licks_to_next_cue`` licks from the choice to the next go cue
    ``bout_*``            the first bout from the choice lick (gaps <= BOUT_GAP_S): licks,
                          duration (first to last lick), rate ((n-1)/duration), median ILI
    ``licks_other_spout`` licks on the spout not chosen, choice to next go cue
    ``last_lick_after_choice``, ``time_to_next_cue`` (s from the choice)
    """
    rows = []
    for ch, stop, resp, choice in zip(t["choice_time"], t["next_cue"], t["responded"], t["choice"]):
        if not resp or not np.isfinite(ch):
            rows.append({m: np.nan for m in LICK_MEASURES})
            continue
        sel = (licks >= ch - 1e-6) & (licks < stop)
        post, sd = licks[sel], sides[sel]
        if len(post):
            gaps = np.diff(post)
            end = np.argmax(gaps > BOUT_GAP_S) if (gaps > BOUT_GAP_S).any() else len(gaps)
            bout = post[:end + 1]
        else:
            bout = post
        n_b = len(bout)
        dur = bout[-1] - bout[0] if n_b > 1 else 0.0
        ili = np.diff(bout)
        other = "right_lick_time" if choice == 0 else "left_lick_time"
        rows.append(dict(
            licks_0_2s=int((post < ch + 2.0).sum()),
            licks_to_next_cue=len(post),
            bout_licks=n_b, bout_duration=dur,
            bout_rate=(n_b - 1) / dur if dur > 0 else np.nan,
            bout_median_ili=np.median(ili) if len(ili) else np.nan,
            licks_other_spout=int((sd == other).sum()),
            last_lick_after_choice=(post[-1] - ch) if len(post) else np.nan,
            time_to_next_cue=stop - ch,
        ))
    return pd.DataFrame(rows, index=t.index)


def peri(x: np.ndarray, t0: float, fs: float, times: np.ndarray, stops: np.ndarray,
         lags: np.ndarray = LAGS) -> np.ndarray:
    """Trials x lags of ``x`` around ``times``; NaN past each trial's stop and off the grid."""
    times = np.asarray(times, float)
    tt = times[:, None] + lags[None, :]
    idx = np.round((np.where(np.isfinite(tt), tt, 0) - t0) * fs).astype(int)
    ok = np.isfinite(tt) & (idx >= 0) & (idx < len(x))
    out = np.full(idx.shape, np.nan)
    out[ok] = x[idx[ok]]
    out[tt >= stops[:, None]] = np.nan
    return out


def _window_mean(m: np.ndarray, lags: np.ndarray, a: float, b: float) -> np.ndarray:
    sel = (lags >= a - 1e-9) & (lags < b - 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m[:, sel], axis=1)


# --------------------------------------------------------------------------------------
# per session
# --------------------------------------------------------------------------------------
def _session(args) -> dict:
    """Read one session; trial rows, per-trial signal values and outcome traces."""
    sel, data_dir, me_root, me_ok = args
    ses, subj = sel["ses_idx"].iloc[0], str(sel["subject_id"].iloc[0])
    rec = fsn.load_sessions(sel, [data_dir], fs=FS, window="stored", me_root=me_root,
                            camera="BottomCamera", me_norm=ME_NORM, onset_fs=100.0,
                            trial_cols=TRIAL_COLS, verbose=False)[0]
    t = trial_flags(rec["trials"])
    le = rec["lick_events"].sort_values("timestamps")
    t = pd.concat([t, lick_measures(t, le["timestamps"].to_numpy(), le["event"].to_numpy())], axis=1)
    t["me_bottom_ok"] = rec["me_status"] == "ok"
    t["me_side_ok"] = ses in me_ok["SideCameraRight"]
    # movement-onset RT: first bottom-camera ME onset in [go cue, choice]
    t["rt_me"] = np.nan
    if rec["me_onsets"] is not None and len(rec["me_onsets"]):
        on = np.sort(rec["me_onsets"])
        k = np.searchsorted(on, t["go_cue"].to_numpy())
        first = np.where(k < len(on), on[np.minimum(k, len(on) - 1)], np.inf)
        ok = first <= t["choice_time"].to_numpy()
        t.loc[ok, "rt_me"] = (first - t["go_cue"].to_numpy())[ok]

    sigs = {ch: rec["z"][ch] for ch in rec["channels"]}
    if rec["me_status"] == "ok":
        sigs["ME_bottom"] = rec["me"]
    for name, (cam, roi) in ME_TRACES.items():
        if cam == "BottomCamera" or ses not in me_ok[cam]:
            continue
        t_me, y, _ = me_mod.motion_energy_to_session(ses, rec["trials"], me_root, camera=cam, roi=roi)
        sigs[name] = me_mod.me_on_grid(t_me, y, rec["t0"], rec["fs"], rec["n"], ME_NORM)[0]

    outcome, stops = t["outcome"].to_numpy(), t["next_cue"].to_numpy()
    rows, traces = [], []
    for name, x in sigs.items():
        x = np.asarray(x, float)
        m = peri(x, rec["t0"], rec["fs"], outcome, stops)
        pre = peri(x, rec["t0"], rec["fs"], t["go_cue"].to_numpy(), np.full(len(t), np.inf),
                   np.arange(BASELINE_PRECUE[0], BASELINE_PRECUE[1] + 1e-9, 1 / FS))
        lags_pre = np.arange(BASELINE_PRECUE[0], BASELINE_PRECUE[1] + 1e-9, 1 / FS)
        d = pd.DataFrame(dict(trial=t["trial"].to_numpy(), signal=name,
                              baseline_precue=_window_mean(pre, lags_pre, *BASELINE_PRECUE),
                              baseline_preoutcome=_window_mean(m, LAGS, *BASELINE_PREOUTCOME)))
        for w, (a, b) in WINDOWS.items():
            d[w] = _window_mean(m, LAGS, a, b)
        rows.append((d, m))
        for cond in (True, False):
            s = t["kept"].to_numpy() & (t["rewarded"].to_numpy() == cond)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                tr = np.nanmean(m[s], axis=0) if s.any() else np.full(len(LAGS), np.nan)
            traces.append(dict(ses_idx=ses, subject=subj, signal=name,
                               cond="rewarded" if cond else "unrewarded", n=int(s.sum()), trace=tr))
    t.insert(0, "subject", subj)
    t.insert(1, "ses_idx", ses)
    return dict(trials=t, signals=rows, traces=traces, ses_idx=ses)


# --------------------------------------------------------------------------------------
# method A
# --------------------------------------------------------------------------------------
def region_of(signal: str) -> str:
    return "ME" if signal.startswith("ME_") else cfg.region_of(signal)


def site_of(subject: str, signal: str) -> str:
    return signal if signal.startswith("ME_") else cfg.site_id(subject, signal)


def animal_difference(traces: pd.DataFrame, group: str, key: str = "region") -> np.ndarray:
    """Animals x lags of rewarded - unrewarded: session -> site -> animal means."""
    out = {}
    for cond in ("rewarded", "unrewarded"):
        g = traces[(traces[key] == group) & (traces.cond == cond)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            site = g.groupby(["subject", "site"])["trace"].apply(lambda s: np.nanmean(np.stack(s), 0))
            out[cond] = site.groupby(level=0).apply(lambda s: np.nanmean(np.stack(s), 0))
    subj = out["rewarded"].index.intersection(out["unrewarded"].index)
    return np.stack([out["rewarded"][s] - out["unrewarded"][s] for s in subj])


def data_driven_windows(traces: pd.DataFrame, key: str = "region") -> pd.DataFrame:
    """Method A per group: contiguous span around the peak of |animal-mean difference| after
    the outcome where it stays >= half the peak (on the LAGS grid; end exclusive)."""
    rows = []
    post = LAGS >= -1e-9
    for grp in sorted(traces[key].unique()):
        d = animal_difference(traces, grp, key)
        md = np.nanmean(d, 0)
        a = np.abs(md)
        a[~post] = np.nan
        k = int(np.nanargmax(a))
        half = a[k] / 2
        lo = k
        while lo - 1 >= 0 and post[lo - 1] and a[lo - 1] >= half:
            lo -= 1
        hi = k
        while hi + 1 < len(LAGS) and a[hi + 1] >= half:
            hi += 1
        rows.append(dict(group=grp, window=DATA_WINDOW, start_s=round(LAGS[lo], 3),
                         end_s=round(LAGS[hi] + 1 / FS, 3), peak_s=round(LAGS[k], 3),
                         peak_diff=md[k], n_animals=len(d)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# build / load
# --------------------------------------------------------------------------------------
def build(data_dir: str = DATA_DIR, me_root: str = ME_ROOT, out_dir: str = "scratch/dane/s4/trial_table",
          n_jobs: int = 6, sessions: Optional[list] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build both tables for every session in ``data_dir`` (or ``sessions``) and write them."""
    os.makedirs(out_dir, exist_ok=True)
    table = session_table_from_asset(data_dir)
    if sessions is not None:
        table = table[table["ses_idx"].isin(sessions)]
    me_ok = {cam: set(me_mod.me_sessions(me_root, cam)) for cam in ("BottomCamera", "SideCameraRight")}
    jobs = [(g[["ses_idx", "subject_id", "channel"]], data_dir, me_root, me_ok)
            for _, g in table.groupby("ses_idx")]
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_session, jobs))

    trials = pd.concat([r["trials"] for r in res], ignore_index=True)
    traces = pd.DataFrame([x for r in res for x in r["traces"]])
    traces["region"] = traces.signal.map(region_of)
    traces["site"] = [site_of(s, g) for s, g in zip(traces.subject, traces.signal)]
    # method A per region; ME per trace (three traces, one region)
    win = data_driven_windows(traces[traces.region != "ME"], "region")
    win_me = data_driven_windows(traces[traces.region == "ME"], "signal")
    data_win = pd.concat([win, win_me], ignore_index=True)
    lookup = {r.group: (r.start_s, r.end_s) for r in data_win.itertuples()}

    sig = []
    for r in res:
        meta = r["trials"][["subject", "ses_idx", "trial", "kept", "rewarded"]]
        for d, m in r["signals"]:
            name = d["signal"].iloc[0]
            reg = region_of(name)
            a, b = lookup[name] if reg == "ME" else lookup[reg]
            d[DATA_WINDOW] = _window_mean(m, LAGS, a, b)
            sig.append(meta.merge(d, on="trial", how="right"))
    signals = pd.concat(sig, ignore_index=True)
    signals.insert(4, "region", signals.signal.map(region_of))
    signals.insert(5, "site", [site_of(s, g) for s, g in zip(signals.subject, signals.signal)])
    for w in list(WINDOWS) + [DATA_WINDOW]:
        signals[f"{w}_bs"] = signals[w] - signals["baseline_precue"]

    windows = pd.concat([pd.DataFrame([dict(group="all", window=w, start_s=a, end_s=b)
                                       for w, (a, b) in WINDOWS.items()]), data_win], ignore_index=True)
    counts = pd.DataFrame([
        ("sessions", trials.ses_idx.nunique(), trials.subject.nunique()),
        ("  with bottom-camera ME", trials[trials.me_bottom_ok].ses_idx.nunique(),
         trials[trials.me_bottom_ok].subject.nunique()),
        ("  with side-camera ME", trials[trials.me_side_ok].ses_idx.nunique(),
         trials[trials.me_side_ok].subject.nunique()),
        ("trials", len(trials), np.nan),
        ("  responded", int(trials.responded.sum()), np.nan),
        ("  auto water", int(trials.auto_water.sum()), np.nan),
        ("  trial after auto water", int(trials.after_auto_water.sum()), np.nan),
        ("  kept", int(trials.kept.sum()), np.nan),
        ("  kept, rewarded / unrewarded", f"{int((trials.kept & trials.rewarded).sum())} / "
                                          f"{int((trials.kept & ~trials.rewarded).sum())}", np.nan),
        ("  kept without RPE_earned", int((trials.kept & trials.RPE_earned.isna()).sum()), np.nan),
        ("  kept with bottom-camera ME", int((trials.kept & trials.me_bottom_ok).sum()), np.nan),
        ("    with an ME onset in [go cue, choice] (rt_me; not for use)",
         int((trials.kept & trials.rt_me.notna()).sum()), np.nan),
        ("signal rows (trial x signal)", len(signals), np.nan),
    ] + [(f"  {s}", int((signals.signal == s).sum()), signals[signals.signal == s].subject.nunique())
         for s in ME_TRACES] + [(f"  {reg} sites", signals[signals.region == reg].site.nunique(),
                                 signals[signals.region == reg].subject.nunique())
                                for reg in cfg.REGION_ORDER], columns=["step", "N", "animals"])

    trials.to_parquet(f"{out_dir}/trials.parquet")
    signals.to_parquet(f"{out_dir}/signals.parquet")
    windows.to_csv(f"{out_dir}/windows.csv", index=False)
    pd.to_pickle(traces, f"{out_dir}/traces.pkl")
    counts.to_csv(f"{out_dir}/counts.csv", index=False)
    with open(f"{out_dir}/settings.json", "w") as fh:
        json.dump(dict(data_dir=data_dir, me_root=me_root, fs=FS, me_norm=ME_NORM, bout_gap_s=BOUT_GAP_S,
                       baseline_precue=BASELINE_PRECUE, baseline_preoutcome=BASELINE_PREOUTCOME,
                       windows=WINDOWS, me_traces=ME_TRACES, n_sessions=int(trials.ses_idx.nunique())),
                  fh, indent=1)
    return trials, signals


def load(out_dir: str = "scratch/dane/s4/trial_table") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(trials, signals)`` from a built table."""
    return pd.read_parquet(f"{out_dir}/trials.parquet"), pd.read_parquet(f"{out_dir}/signals.parquet")


def load_windows(out_dir: str = "scratch/dane/s4/trial_table") -> pd.DataFrame:
    return pd.read_csv(f"{out_dir}/windows.csv")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/s4/trial_table"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    tr, sg = build(out_dir=out, n_jobs=n)
    print(pd.read_csv(f"{out}/counts.csv").to_string(index=False))
    print(load_windows(out).to_string(index=False))
