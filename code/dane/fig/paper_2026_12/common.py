"""Helpers shared by the paper panels in this folder (``panel_*.py``). No analysis of its own.

* :func:`records` reads M-9's session records (``m9/cache/records.pkl``): the 258 sessions with usable
  bottom-camera ME and, in ``z``, only the channels kept by stage 3/4's site rule (557 site x session; PL 10 sites
  in 9 mice, latNAcc 24 in 15, medNAcc 2 in 2).
* :func:`kernel_prediction` is the between-trial movement kernel of stage 3 section 5 (default fit set,
  ``me_lick_iti``) = stage 4's ``iti_me_lick``: the same lines as ``fig/wip_2026_12_14/rpe_psth.kernel_cue``
  (bottom ME + lick rate with the choice lick kept, 12 raised cosines, ridge fit on ``iti_span``), returning the
  whole-session observed trace and prediction so that any alignment can be cut from them.
* :func:`lick_rate` is the lick rate the panels averaged around events: S-4 v2 licks (40 ms refractory, choice lick
  kept) counted per 50 ms bin, in licks/s, not smoothed (the stages' default since 2026-12-17: stage 4
  ``Settings.lick_smooth = 0``, stage 6 ``lick_smooth_samples = 0``). :func:`lick_rate_smoothed` (``fig_tail_deck.t0_post_outcome``'s,
  0.5 s centred running mean) is kept for the older scripts; averaged around an event its centred window shows licks
  up to 0.25 s before the first one.
* :func:`rachel_rows` is ``fig/wip_2026_12_14/rpe_rachel_psth.traces``' trial selection: stage 4's trial frame
  ``d`` (``outcome_coding.load_inputs``), Rachel's six fixed ``RPE_earned`` bins, rows with choice and go-cue
  times, and (site, session, bin) cells with >= 5 trials.
* :func:`to_mouse` averages session-level traces or values -> site -> mouse.
* :func:`supp_table` reads a table stage 4's supporting file stored (panels 6c, 6d and 7c only read these since
  2026-12-16; their computation is ``analysis.outcome_coding_supp``, section ``rpe_panels``; panel ``switch`` since
  2026-12-17, section ``switch``). :func:`supp6_table` reads stage 6's supporting tail tables (panel 4b: T5's
  ``t5_p4b_*``; switch: T8; laterality: T9; since 2026-12-17, I-9). :func:`rachel_rows`
  is kept for ``panel_floor`` / older scripts; the RPE grouping itself is ``outcome_coding_supp.rpe_group``.
"""
from __future__ import annotations

import os
import warnings
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from shared import config as cfg
from shared import movement_kernel as mk
from shared import stats as st
from shared import trial_table as s4

SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")
RECS = os.path.join(SCRATCH, "m9/cache/records.pkl")
S6 = os.path.join(SCRATCH, "reorg/precue_state")
OUT_ROOT = os.environ.get("DANE_PANEL_OUT", os.path.join(SCRATCH, "paper_panels"))
#: stage 4's supporting tables (``analysis.outcome_coding_supp``, sections ``rpe_panels`` etc.) that panels 6c, 6d and
#: 7c read; ``DANE_STAGE4_SUPP`` points elsewhere (e.g. a branch's output) without touching the stored outputs
STAGE4_SUPP = os.environ.get("DANE_STAGE4_SUPP", os.path.join(SCRATCH, "reorg/outcome_coding/supp"))
#: stage 6's supporting tail tables (``analysis.precue_state_supp --part tail``: T5's panel 4b view ``t5_p4b_*``, T8
#: ``t8_*`` switch before the go cue, T9 ``t9_*`` laterality) that panels 4b, switch and laterality read since
#: 2026-12-17 (I-9); ``DANE_STAGE6_SUPP_TAIL`` points elsewhere (e.g. a branch's output)
STAGE6_SUPP_TAIL = os.environ.get("DANE_STAGE6_SUPP_TAIL", os.path.join(SCRATCH, "reorg/precue_state/supp_tail"))
SIGNAL_NAME = {"latNAcc": "DA", "PL": "NE", "medNAcc": "DA medNAcc", "ME": "ME"}
#: Rachel's bin edges; trials are grouped by outcome first (``rpe_rachel_psth.rpe_group``): 0-2 unrewarded, 3-5 rewarded
EDGES = np.r_[np.arange(-1, 0.99, 1 / 3), 1.001]
BIN_LABELS = ["-1 to -0.67", "-0.67 to -0.33", "-0.33 to 0", "0 to 0.33", "0.33 to 0.67", "0.67 to 1"]
MIN_TRIALS = 5
CHOICE_LAGS = np.round(np.arange(-1.0, 4.0 + 1e-9, 0.05), 3)


def lags(a: float, b: float) -> np.ndarray:
    return np.round(np.arange(a, b + 1e-9, 0.05), 3)


def records() -> list:
    """M-9's records after the cache key check (``stage4_trials.read_m9_records``; a stale pickle raises, review F-3)."""
    from shared.stage4_trials import read_m9_records
    return read_m9_records(RECS)


def region_of(ch: str) -> str:
    return cfg.region_of(ch)


def kernel_prediction(rec: dict, chans: Sequence[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """``{channel: (observed, predicted)}`` on the session grid; the fit is ``rpe_psth.kernel_cue``'s."""
    Y = np.column_stack([np.asarray(rec["z"][c], float) for c in chans])
    lick = mk.lick_rate(rec, keep_choice=True)[0]
    _, masks = mk.session_masks(rec, span=mk.COS_SPAN)
    X = mk.design([np.asarray(rec["me"], float), lick], "cos")
    # missing samples (lags off the grid, FIP gaps, empty ME bins) out of the fit; observed and prediction stay
    # missing there (review IMP-1 / IMP-2)
    P = X @ mk.fit(X, Y, masks["iti_span"] & mk.finite_rows(X, Y))
    return {c: (Y[:, j], P[:, j]) for j, c in enumerate(chans)}


def lick_rate(rec: dict) -> np.ndarray:
    """Licks/s per 50 ms bin of the session grid (S-4 v2 licks: 40 ms refractory, choice lick kept), not smoothed."""
    return mk.lick_rate(rec, keep_choice=True)[0]


def lick_rate_smoothed(rec: dict) -> np.ndarray:
    """:func:`lick_rate` with a causal 0.5 s running mean (review L-1: causal since 2026-12-19, centred before)."""
    return mk.lick_rate(rec, keep_choice=True, smooth_samples=10)[0]


def peri(x, rec, times, stops=None, lg=CHOICE_LAGS) -> np.ndarray:
    times = np.asarray(times, float)
    stops = np.full(len(times), np.inf) if stops is None else np.asarray(stops, float)
    return s4.peri(np.asarray(x, float), rec["t0"], rec["fs"], times, stops, lg)


def nanmean0(m: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m, 0)


def rachel_rows(region=None):
    """Stage 4's trial frame with Rachel's bins; rows as in ``rpe_rachel_psth.traces`` (>= 5 trials per site x
    session x bin). Returns ``(rows, counts)``; ``counts`` lists rows before and after each step.

    Where the capsule's data are not mounted (a laptop), the same frame is read from stage 6's stored
    ``s5_rows.parquet``, which holds stage 4's trial set unfiltered (PL: 47,233 trials, 49,577 site-trials in both)."""
    from analysis import outcome_coding as oc
    if os.path.isdir(oc.DATA_DIR):
        s = oc.Settings()
        d = oc.load_inputs(s, oc.DATA_DIR, oc.ME_ROOT, oc.TABLE_DIR)["d"].copy()
        source = "stage 4 trial set (outcome_coding.load_inputs), these regions"
    else:
        d = pd.read_parquet(os.path.join(S6, "s5_rows.parquet"))
        source = "stage 4 trial set (read from stage 6's s5_rows, unfiltered), these regions"
    if region is not None:
        d = d[d["region"].isin([region] if isinstance(region, str) else region)]
    counts = [_count(source, d)]
    from fig.wip_2026_12_14 import rpe_rachel_psth as rr
    d["bin"] = rr.rpe_group(d["RPE_earned"], d["rewarded"])
    d = d.dropna(subset=["bin", "choice_time", "go_cue"]).copy()
    d["bin"] = d["bin"].astype(int)
    counts.append(_count("with an RPE bin, choice and go-cue time", d))
    n = d.groupby(["site", "ses_idx", "bin"])["trial"].transform("size")
    dropped = d[n < MIN_TRIALS]
    d = d[n >= MIN_TRIALS].copy()
    counts.append(_count(f"site x session x bin cells with >= {MIN_TRIALS} trials (Rachel's rule)", d,
                         excluded=f"{len(dropped)} rows in {dropped.groupby(['site', 'ses_idx', 'bin']).ngroups} cells"))
    d["subject"] = d["subject"].astype(str)
    return d, counts


def _count(step, d, excluded="", region_col="region"):
    rows = []
    for reg, g in d.groupby(region_col):
        rows.append(dict(step=step, region=reg, signal=SIGNAL_NAME.get(reg, reg), mice=g["subject"].nunique(),
                         sites=g["site"].nunique() if "site" in g else np.nan,
                         sessions=g["ses_idx"].nunique(), trials=g.drop_duplicates(["ses_idx", "trial"]).shape[0],
                         site_trials=len(g), excluded=excluded))
    return pd.DataFrame(rows)


def to_mouse(ses: pd.DataFrame, keys: Sequence[str], value_cols: Sequence[str], trial_col: str = "trials",
             site_col: str = "site") -> pd.DataFrame:
    """Session-level rows -> site means -> mouse means of ``value_cols`` per ``keys``; ``trials``, ``sessions``,
    ``sites`` summed / counted per mouse."""
    keys = list(keys)
    site = ses.groupby(keys + ["mouse", site_col])[list(value_cols)].mean()
    mouse = site.groupby(level=keys + ["mouse"]).mean()
    agg = ses.groupby(keys + ["mouse"]).agg(trials=(trial_col, "sum"), sessions=("session", "nunique"),
                                            sites=(site_col, "nunique"))
    return mouse.join(agg).reset_index()


def trace_rows(ses_rows: list, keys: Sequence[str], lg: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``ses_rows``: dicts with ``keys``, ``mouse``, ``site``, ``session``, ``trials``, ``trace`` (array over
    ``lg``) and ``n_at`` (trials with a finite sample at each lag). Returns the mouse-level long table
    (time, keys, mouse, value, trials contributing at that time, sessions, sites) and the session-level table."""
    x = pd.DataFrame(ses_rows)
    keys = list(keys)
    out = []
    for k, g in x.groupby(keys + ["mouse"], sort=True):
        site = g.groupby("site")["trace"].apply(lambda v: nanmean0(np.vstack(v.to_numpy())))
        val = nanmean0(np.vstack(site.to_numpy()))
        n_at = np.sum(np.vstack(g["n_at"].to_numpy()), 0)
        out.append(pd.DataFrame(dict(zip(keys + ["mouse"], k), time_s=lg, value=val, trials_at_time=n_at,
                                     trials=int(g["trials"].sum()), sessions=g["session"].nunique(),
                                     sites=g["site"].nunique())))
    return pd.concat(out, ignore_index=True), x


def window_mean(tr: pd.DataFrame, a: float, b: float, keys: Sequence[str]) -> pd.DataFrame:
    sel = (tr["time_s"] >= a - 1e-9) & (tr["time_s"] < b - 1e-9)
    return tr[sel].groupby(list(keys) + ["mouse"])["value"].mean().reset_index()


def paired_test(w: pd.DataFrame, by: str, hi, lo, keys: Sequence[str], value: str = "value", label: str = "") -> list:
    """Per mouse ``value`` at ``by == hi`` minus at ``by == lo``, per ``keys``: mean, mice positive, Wilcoxon p."""
    rows = []
    for k, g in w.groupby(list(keys)) if keys else [((), w)]:
        p = g.pivot_table(index="mouse", columns=by, values=value)
        if hi not in p or lo not in p:
            continue
        dlt = (p[hi] - p[lo]).dropna()
        m, pv, n = st.wilcoxon_animals(dlt.to_numpy())
        rows.append(dict(**dict(zip(keys, k if isinstance(k, tuple) else (k,))), contrast=f"{hi} minus {lo}",
                         measure=label or value, mean=m, mice_positive=int((dlt > 0).sum()), mice=n, p_wilcoxon=pv))
    return rows


def supp_table(name: str) -> pd.DataFrame:
    """A stored table of stage 4's supporting file (``<STAGE4_SUPP>/<name>.parquet`` or ``.csv``)."""
    p = os.path.join(STAGE4_SUPP, name)
    if os.path.exists(p + ".parquet"):
        return pd.read_parquet(p + ".parquet")
    if os.path.exists(p + ".csv"):
        return pd.read_csv(p + ".csv")
    raise FileNotFoundError(f"{p}.parquet/.csv: run python -m analysis.outcome_coding_supp --sections rpe_panels")


def supp6_table(name: str) -> pd.DataFrame:
    """A stored table of stage 6's supporting tail sections (``<STAGE6_SUPP_TAIL>/<name>.parquet`` or ``.csv``)."""
    p = os.path.join(STAGE6_SUPP_TAIL, name)
    if os.path.exists(p + ".parquet"):
        return pd.read_parquet(p + ".parquet")
    if os.path.exists(p + ".csv"):
        return pd.read_csv(p + ".csv")
    raise FileNotFoundError(f"{p}.parquet/.csv: run python -m analysis.precue_state_supp --part tail "
                            "--sections post_outcome switch_precue laterality")


def out_dir(panel: str) -> str:
    p = os.path.join(OUT_ROOT, panel)
    os.makedirs(p, exist_ok=True)
    return p
