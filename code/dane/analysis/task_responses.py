"""
How do DA and NE respond around the choice and outcome, by outcome and by RPE within an
outcome, and do their response sizes and go-cue peak latencies co-vary from trial to trial?

Moved from ``fip_15_task_responses.ipynb`` (``kinematics_analysis``), the last part of M-7. The
notebook ran Rachel's pipeline (``dummy_nwb``, ``trial_metrics.get_average_signal_window``,
``alignment.event_triggered_response``, ``Qch-binned3``); this module is our own code, checked
against her functions on the 3ch mice (``docs/dane_ports/m7_fip15_check.py``).

0. Per-trial measures: the mean in each window after the outcome; outcome-aligned traces
   (``PSTH_T``); the time and size of the largest value ``LATENCY_WIN`` after the go cue.
1. Outcome-aligned traces by outcome, and by Q_chosen third within each outcome (Rachel's
   ``Qch-binned3``; within an outcome each third is one RPE range, since RPE = reward - Q_chosen),
   per session, then site, then animal (:func:`group_traces`). The RPE groups leave out sessions
   with flat RPE (within-outcome SD < ``MIN_RPE_SD``) and trials before a session's first reward.
2. DA-NE coupling across trials, per session: Pearson r of the window means (all trials, within
   rewarded, within unrewarded; :func:`size_coupling`); Spearman rho of the go-cue peak latencies
   on trials where both signals have one (:func:`latency_coupling`), and the NE - DA median
   latency per outcome.
3. One figure per window (:func:`fig_window`).
4. Numbers (:func:`numbers_table`), and the notebook's per-animal tables (:func:`per_animal_tables`).

Two sources (``source`` of :func:`main`)
----------------------------------------
``"table"`` (default)
    Window values from the S-4 trial table (``<window>_bs``: minus the trial's pre-cue baseline,
    the standard; ``<window>`` raw is kept as ``kind="raw"``), every window set of the table.
    Traces and go-cue latencies from the stored-rows grid (z-scored dF/F, as S-4 read it) with
    S-4's :func:`shared.trial_table.peri` (cut at the next go cue), minus ``baseline_precue``.
    Trials are the table's ``kept`` (responded, no auto water, not the trial after it).
    Section 1: site rule per signal (``shared.sites``, every session with the channel counts,
    >= ``cfg.MIN_SESSIONS``); section 2: pair rule (``shared.pairs``). ``poor_model_fit``
    sessions are left out of the RPE groups (the only part that uses the behavioural model).
``"notebook"``
    fip_15's input and definitions, for the check: Rachel's ``data_z_norm`` on its own
    timestamps; window means (40 Hz), traces (20 Hz) and latencies (20 Hz, end excluded) by
    :func:`etr`, our vectorised version of ``event_triggered_response`` (linear interpolation at
    event + lag, censored at the neighbouring events of the same list); the pair rule for both
    sections; trials responded without extra water. Nothing about the model fit is dropped.

Session values are averaged within site, sites within animal; tests are Wilcoxon signed-rank
on animal means; bands are SEM over animals. Nothing is random.
"""

import argparse
import os
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import stats

from shared import config as cfg
from shared import fip_sessions as fsn
from shared import stats as st
from shared import style as sty
from shared.pairs import PAIR_MIN_SESSIONS, pair_filter
from shared.selection import session_table_from_asset

__all__ = [
    "FS", "PSTH_T", "LATENCY_WIN", "MIN_PEAK_Z", "MIN_RPE_SD", "MIN_GROUP_TRIALS", "QCH_EDGES",
    "QCH_BINS", "NB_DATA_COL", "NB_WINDOWS", "NB_WINDOW_FS", "TABLE_DIR", "TABLE_WINDOWS",
    "time_array", "etr", "qch_bin", "select_pairs", "poor_fit_sessions", "notebook_session",
    "load_notebook", "load_table_source", "rpe_flags", "group_traces", "size_coupling",
    "latency_coupling", "per_animal", "per_animal_tables", "numbers_table", "run", "fig_window",
    "main",
]

# --------------------------------------------------------------------------------------
# Per-figure choices (fip_15's setup cell, plus the table path's)
# --------------------------------------------------------------------------------------
#: Hz of the traces and latencies (fip_15; also the grid rate of the table path)
FS = 20.0
#: outcome-aligned traces, s
PSTH_T = (-1.0, 3.0)
#: peak search after the go cue, s (end excluded)
LATENCY_WIN = (0.0, 1.5)
#: a latency counts only if the peak is >= this (and not on the window's first or last sample)
#: in both signals. fip_15's text says "above the pre-cue baseline"; its code compares the raw
#: value. The notebook path does what the code did; the table path subtracts the baseline
#: (``peak_ref="bs"``) and also reports the raw rule.
MIN_PEAK_Z = 1.0
#: sessions with a smaller within-outcome RPE SD leave the RPE groups
MIN_RPE_SD = 0.05
#: a group enters a session's mean trace only with this many trials
MIN_GROUP_TRIALS = 3
#: Q_chosen thirds, Rachel's ``enrich_df_trials`` (``pd.cut``, right-closed, lowest included)
QCH_EDGES = [0.0, 1 / 3, 2 / 3, 1.01]
QCH_BINS = ["Qch 0", "Qch 0.33", "Qch 0.66"]
#: RPE range of each third within an outcome, low to high RPE
RPE_ORDER = ["Qch 0.66", "Qch 0.33", "Qch 0"]
RPE_RANGE = {("rewarded", "Qch 0.66"): "RPE 0–0.33", ("rewarded", "Qch 0.33"): "RPE 0.33–0.67",
             ("rewarded", "Qch 0"): "RPE 0.67–1", ("unrewarded", "Qch 0.66"): "RPE −1 to −0.67",
             ("unrewarded", "Qch 0.33"): "RPE −0.67 to −0.33", ("unrewarded", "Qch 0"): "RPE −0.33–0"}
SPLITS = ("total", "rewarded", "unrewarded")

# ---- notebook path ----
NB_DATA_COL = "data_z_norm"
NB_ALIGN = "choice_time_in_session"           # = outcome time (<= 1 ms apart)
NB_CUE = "goCue_start_time_in_session"
NB_WINDOWS = {"rachel": (0.33, 1.0), "early": (0.0, 0.5), "late": (0.5, 2.0), "full": (0.0, 2.0)}
#: get_average_signal_window samples its window at 40 Hz
NB_WINDOW_FS = 40.0
NB_TRIAL_COLS = ["trial", "animal_response", "earned_reward", "extra_reward", "RPE_earned",
                 "Q_chosen", "Qch-binned3", "response_time", NB_ALIGN, NB_CUE]

# ---- table path ----
TABLE_DIR = "/root/capsule/scratch/dane/s4/trial_table"
TABLE_WINDOWS = ["rachel_0.33_1", "early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1.5", "data_A"]
VALUE_KINDS = ("bs", "raw")
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
POOR_FIT_FALLBACK = "/root/capsule/data/DANE_bilateral"
SITE_REGIONS = ["latNAcc", "PL", "medNAcc"]
N_JOBS = 5

WINDOW_LABEL = {"rachel": "Rachel 0.33–1 s", "early": "early 0–0.5 s", "late": "late 0.5–2 s",
                "full": "full 0–2 s", "rachel_0.33_1": "Rachel 0.33–1 s",
                "early_0_0.5": "early 0–0.5 s", "late_0.5_2": "late 0.5–2 s",
                "full_0_2": "full 0–2 s", "rachel_0.33_1.5": "Rachel 0.33–1.5 s",
                "data_A": "data A (per region)"}
SIG_LABEL = {"da": "DA", "ne": "NE", "latNAcc": "DA latNAcc", "PL": "NE PL", "medNAcc": "DA medNAcc"}
SIG_COLOR = {"da": sty.region_color["latNAcc"], "ne": sty.region_color["PL"],
             "latNAcc": sty.region_color["latNAcc"], "PL": sty.region_color["PL"],
             "medNAcc": "#56B4E9"}
OUT_COLOR = {"rewarded": "#E69F00", "unrewarded": "0.45"}
TOTAL_COLOR = "k"
_NEUTRAL = "#666666"


def _rpe_colors(out):
    cmap = plt.cm.Oranges if out == "rewarded" else plt.cm.Greys
    return cmap(np.linspace(0.35, 0.9, 3) if out == "rewarded" else np.linspace(0.85, 0.35, 3))


def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def print_log(log):
    with pd.option_context("display.width", 250, "display.max_colwidth", 140):
        print(pd.DataFrame(log, columns=["step", "N", "animals"]).to_string(index=False))


# --------------------------------------------------------------------------------------
# 0. per-trial measures
# --------------------------------------------------------------------------------------
def time_array(t_start, t_end, fs, include_endpoint=True):
    """Relative times of :func:`etr`, built as ``alignment.get_time_array`` builds them: if
    the span is not a whole number of steps it is cut to the last whole step, endpoint kept."""
    step = 1 / fs
    n_steps = (t_end - t_start) / step
    if n_steps != int(n_steps):
        n_steps = int(n_steps)
        t_end = t_start + n_steps * step
        include_endpoint = True
    if include_endpoint:
        n_steps += 1
    return np.linspace(t_start, t_end, int(n_steps), endpoint=include_endpoint)


def etr(t, y, events, t_start, t_end, fs, include_endpoint=True, censor=True):
    """Event-aligned values of a sampled signal: one row per event (in the order given), one
    column per :func:`time_array` time.

    Each row is ``y`` linearly interpolated at ``event + lag`` from the samples in
    ``[event + t_start - dt, event + t_end + dt]`` (``dt`` = mean sample interval), NaN outside
    them. With ``censor``, lags past the next event (``> min(t_end, gap)``) and before the
    previous one (``< -min(|t_start|, gap)``) are NaN, the neighbours taken from ``events``
    itself. This is ``event_triggered_response(..., interpolate=True, censor=True)`` without the
    tidy frame (the check compares the two).

    Returns ``(lags, values)``.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    o = np.argsort(t, kind="stable")
    t, y = t[o], y[o]
    lags = time_array(t_start, t_end, fs, include_endpoint)
    events = np.asarray(events, float)
    order = np.argsort(events, kind="stable")
    ev = events[order]
    dt = np.diff(t).mean()
    out = np.full((len(ev), len(lags)), np.nan)
    i0 = np.searchsorted(t, ev + t_start - dt, "left")
    i1 = np.searchsorted(t, ev + t_end + dt, "right")
    for k, e in enumerate(ev):
        if i1[k] <= i0[k]:
            continue
        x = t[i0[k]:i1[k]] - e
        v = y[i0[k]:i1[k]]
        if np.isnan(v).any():
            raise ValueError(f"NaN value in data slice, at event time {e}")
        r = np.interp(lags, x, v)
        r[(lags < x[0]) | (lags > x[-1])] = np.nan
        out[k] = r
    if censor and len(ev):
        d = np.diff(ev)
        back = -np.minimum(abs(t_start), np.r_[np.inf, d])
        fwd = np.minimum(t_end, np.r_[d, np.inf])
        out[(lags[None, :] < back[:, None]) | (lags[None, :] > fwd[:, None])] = np.nan
    res = np.empty_like(out)
    res[order] = out
    return lags, res


def qch_bin(q):
    """Rachel's Q_chosen third (``Qch-binned3`` without the outcome prefix); NaN outside 0-1.01."""
    return pd.cut(pd.Series(q, dtype=float), bins=QCH_EDGES, labels=QCH_BINS, include_lowest=True,
                  right=True).astype(object).where(lambda s: s.notna(), np.nan).to_numpy()


def peak_latency(M, lags):
    """Per row: time of the maximum, the maximum and whether it sits on the first or last lag;
    rows with any non-finite value get NaN / NaN / False (as fip_15)."""
    ok = np.isfinite(M).all(1)
    k = np.full(len(M), -1)
    k[ok] = np.argmax(M[ok], 1)
    lat = np.where(k >= 0, lags[np.clip(k, 0, None)], np.nan)
    peak = np.where(ok, np.nanmax(np.where(ok[:, None], M, 0), 1), np.nan) if len(M) else np.zeros(0)
    edge = (k == 0) | (k == len(lags) - 1)
    return lat, peak, edge


# ---- notebook path -------------------------------------------------------------------
def select_pairs(table, subjects=None, min_sessions=PAIR_MIN_SESSIONS, log=None):
    """Pair rule on the session table (``shared.pairs.pair_filter``); N at each step."""
    log = [] if log is None else log
    log.append(("session table: sessions", table["ses_idx"].nunique(), table["subject_id"].nunique()))
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
        log.append(("subjects requested: sessions", table["ses_idx"].nunique(),
                    table["subject_id"].nunique()))
    kept, animals = pair_filter(table, min_sessions)
    log.append(("same-side DA+NE pairs (session x side)", int(animals[["L", "R"]].sum().sum()),
                len(animals)))
    for subj, r in animals[~animals["kept"]].iterrows():
        log.append((f"  dropped animal {subj}: {r['n_used']} pair sessions < {min_sessions}",
                    int(r["n_used"]), 1))
    log.append((f"pair rule: one side per animal, >= {min_sessions} sessions", len(kept),
                kept["subject_id"].nunique()))
    return kept, animals


def notebook_session(path, da_ch, ne_ch, subject, session):
    """fip_15's per-trial measures of one session on ``NB_DATA_COL``, by :func:`etr`.

    Returns ``(trials, items)``: every trial of ``df_trials`` with ``{sig}_{window}``,
    ``{sig}_lat``, ``{sig}_peak``, ``{sig}_edge``, ``{sig}_stored`` (the window mean Rachel's
    pipeline stored); ``items`` are the outcome-aligned traces (one per signal; float32, as
    fip_15 kept them) of the responded trials with a choice and a go-cue time.
    """
    fip = pd.read_parquet(os.path.join(path, "df_fip.parquet"),
                          columns=["timestamps", NB_DATA_COL, "event"])
    tr = pd.read_parquet(os.path.join(path, "df_trials.parquet"))
    out = tr[[c for c in NB_TRIAL_COLS if c in tr]].copy()
    resp = tr[(tr["animal_response"] < 2) & tr[NB_ALIGN].notna() & tr[NB_CUE].notna()] \
        .sort_values(NB_ALIGN)
    aligned = tr[tr[NB_ALIGN].notna()]
    items = []
    for sig, ch in (("da", da_ch), ("ne", ne_ch)):
        d = fip[fip["event"] == ch]
        t, y = d["timestamps"].to_numpy(), d[NB_DATA_COL].to_numpy()
        for w, (a, b) in NB_WINDOWS.items():
            _, M = etr(t, y, aligned[NB_ALIGN].to_numpy(), a, b, NB_WINDOW_FS)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[f"{sig}_{w}"] = out["trial"].map(pd.Series(np.nanmean(M, 1),
                                                               index=aligned["trial"].to_numpy()))
        lags, P = etr(t, y, resp[NB_ALIGN].to_numpy(), *PSTH_T, FS)
        items.append(dict(subject=subject, site=cfg.site_id(subject, ch), region=sig, sig=sig,
                          session=session, trials=resp["trial"].to_numpy(), lags=lags,
                          M=P.astype(np.float32)))
        llags, C = etr(t, y, resp[NB_CUE].to_numpy(), *LATENCY_WIN, FS, include_endpoint=False)
        lat, peak, edge = peak_latency(C, llags)
        for name, v in (("lat", lat), ("peak", peak), ("edge", edge)):
            out[f"{sig}_{name}"] = out["trial"].map(pd.Series(v, index=resp["trial"].to_numpy()))
        stored = f"avg_{NB_DATA_COL}_{ch}_choice_time"
        out[f"{sig}_stored"] = tr[stored] if stored in tr else np.nan
    out.insert(0, "subject", subject)
    out.insert(1, "session", session)
    return out, items


def load_notebook(kept, data_dir, log=None):
    """fip_15's trial table and traces for every kept pair (``source="notebook"``).

    Returns ``(trials, items)``: ``trials`` are responded trials without extra water, with
    ``rewarded`` and ``qbin``; the traces keep every responded trial (extra water included, as
    fip_15's traces did; the groups never select those trials).
    """
    log = [] if log is None else log
    paths = fsn.session_paths(kept, _roots(data_dir))
    path_of = dict(zip(paths["ses_idx"], paths["path"]))
    tabs, items = [], []
    for r in kept.sort_values(["subject_id", "ses_idx"]).itertuples():
        t, it = notebook_session(path_of[r.ses_idx], cfg.fip_key(r.da), cfg.fip_key(r.ne),
                                 str(r.subject_id), r.ses_idx)
        tabs.append(t)
        items += it
    T = pd.concat(tabs, ignore_index=True)
    T["responded"] = T["animal_response"] < 2
    T["extra"] = T["extra_reward"].fillna(0).astype(bool)
    T["rewarded"] = T["earned_reward"].fillna(0).astype(bool) & T["responded"]
    log.append(("trials (pair sessions)", len(T), T["subject"].nunique()))
    log.append(("  responded", int(T["responded"].sum()), np.nan))
    log.append(("  - extra (unearned) water", int((T["responded"] & T["extra"]).sum()), np.nan))
    trials = T[T["responded"] & ~T["extra"]].copy()
    trials["qbin"] = qch_bin(trials["Q_chosen"])
    log.append(("responded trials without extra water", len(trials), trials["subject"].nunique()))
    return trials, items


# ---- table path ----------------------------------------------------------------------
def poor_fit_sessions(roots, fallback=POOR_FIT_FALLBACK, log=None):
    """Sessions flagged ``poor_model_fit`` in ``df_sess_<subject>.csv`` of ``roots`` (else of
    ``fallback``); a session counts as flagged if any of its rows is True (as M-7)."""
    log = [] if log is None else log
    for src in (_roots(roots), [fallback] if fallback else []):
        files = [os.path.join(r, f) for r in src if os.path.isdir(r)
                 for f in sorted(os.listdir(r)) if f.startswith("df_sess_") and f.endswith(".csv")]
        tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit")) for f in files]
        tabs = [t for t in tabs if "poor_model_fit" in t]
        if tabs:
            d = pd.concat(tabs, ignore_index=True)
            flag = d.groupby("ses_idx")["poor_model_fit"].apply(
                lambda x: bool(x.fillna(False).astype(bool).any()))
            out = set(flag.index[flag])
            log.append((f"poor_model_fit flagged sessions ({', '.join(map(str, src))})", len(out), np.nan))
            return out
    log.append(("poor_model_fit flag not found: nothing dropped", 0, np.nan))
    return set()


def _load_chunk(args):
    sel, roots = args
    recs = fsn.load_sessions(sel, roots, fs=FS, window="stored", me_root=None,
                             trial_cols=fsn.TRIAL_COLS, verbose=False)
    for r in recs:
        r.pop("dff", None)
        r.pop("lick_events", None)
    return recs


def _load_grid(rows, data_dir, n_jobs=N_JOBS):
    """Every recorded channel of the sessions in ``rows`` on the stored-rows grid (as S-4 read
    them, so z is the table's). Returns ``{ses_idx: record}``."""
    from concurrent.futures import ProcessPoolExecutor
    ses = sorted(rows["ses_idx"].unique())
    chunks = [(rows[rows["ses_idx"].isin(ses[i::n_jobs])], _roots(data_dir)) for i in range(n_jobs)]
    chunks = [c for c in chunks if len(c[0])]
    with ProcessPoolExecutor(min(n_jobs, len(chunks))) as ex:
        recs = [r for part in ex.map(_load_chunk, chunks) for r in part]
    return {r["ses_idx"]: r for r in recs}


def _count(df, step, log, unit=None):
    extra = f"  [{df[unit].nunique()} {unit}s; {df['session'].nunique()} sessions]" if unit \
        else f"  [{df['session'].nunique()} sessions]"
    log.append((step + extra, len(df), df["subject"].nunique()))


def load_table_source(table, data_dir, table_dir=TABLE_DIR, me_root=ME_ROOT, subjects=None,
                      n_jobs=N_JOBS, log=None):
    """The table path's inputs.

    Returns ``(site_trials, site_items, pair_trials, pair_items_unused)``:

    * ``site_trials``: kept trials of every session with a kept site (one row per trial,
      ``rewarded``, ``RPE_earned``, ``Q_chosen``, ``qbin``);
    * ``site_items``: outcome-aligned traces (z minus ``baseline_precue``, float32) of every
      kept site x session on its kept trials;
    * ``pair_trials``: kept trials of the pair sessions with ``{da,ne}_<window>`` (``_bs``
      values) and ``{da,ne}_<window>_raw``, ``{sig}_lat``, ``{sig}_peak`` (baseline-subtracted),
      ``{sig}_peak_raw``, ``{sig}_edge``.
    """
    from shared import trial_table as s4
    from shared.motion_energy import me_sessions
    from shared.sites import select_sites_with_me
    log = [] if log is None else log
    trials, signals = s4.load(table_dir)
    if subjects is not None:
        keep_s = {str(s) for s in subjects}
        trials = trials[trials["subject"].astype(str).isin(keep_s)]
        signals = signals[signals["subject"].astype(str).isin(keep_s)]
    trials = trials.rename(columns={"ses_idx": "session"}).sort_values(["session", "trial"])
    trials["subject"] = trials["subject"].astype(str)
    trials["qbin"] = qch_bin(trials["Q_chosen"])
    signals = signals.rename(columns={"ses_idx": "session"})
    log.append(("S-4 table: trials", len(trials), trials["subject"].nunique()))
    log.append(("  responded", int(trials["responded"].sum()), np.nan))
    log.append(("  - auto water / - trial after auto water",
                f"{int(trials['auto_water'].sum())} / {int(trials['after_auto_water'].sum())}", np.nan))
    kept_tr = trials[trials["kept"]].copy()
    _count(kept_tr, "  kept", log)

    # site rule, FIP only (section 1)
    log.append(("== section 1: site rule (every session with the channel counts)", np.nan, np.nan))
    me_ok = set(me_sessions(me_root, "BottomCamera"))
    sites, _, chans = select_sites_with_me(table, me_ok, subjects, need_me=False, log=log)
    site_keep = pd.DataFrame([(s, cfg.fip_key(c)) for s, cs in chans.items() for c in cs],
                             columns=["session", "signal"])
    # pair rule (section 2)
    log.append(("== section 2: pair rule", np.nan, np.nan))
    kept_pairs, animals = select_pairs(table, subjects, log=log)
    roles = {s: (cfg.fip_key(d), cfg.fip_key(n)) for s, d, n in
             zip(kept_pairs["ses_idx"], kept_pairs["da"], kept_pairs["ne"])}

    need = set(site_keep["session"]) | set(roles)
    rows = table[table["ses_idx"].isin(need)][["ses_idx", "subject_id", "channel"]]
    t_g = time.time()
    grid = _load_grid(rows, data_dir, n_jobs)
    log.append((f"grid read: sessions ({time.time() - t_g:.0f} s)", len(grid), np.nan))

    sig_cols = ["session", "trial", "signal", "baseline_precue"] + \
        [c for w in TABLE_WINDOWS for c in (w, f"{w}_bs")]
    psth_lags = np.arange(PSTH_T[0], PSTH_T[1] + 1e-9, 1 / FS)
    lat_lags = np.arange(LATENCY_WIN[0], LATENCY_WIN[1] - 1e-9, 1 / FS)

    # section 1 traces
    items = []
    sg = signals.merge(site_keep, on=["session", "signal"])[sig_cols]
    for (ses, ch), g in sg.groupby(["session", "signal"], sort=True):
        t = kept_tr[kept_tr["session"] == ses].merge(g[["trial", "baseline_precue"]], on="trial")
        rec = grid[ses]
        M = s4.peri(np.asarray(rec["z"][ch], float), rec["t0"], rec["fs"], t["outcome"].to_numpy(),
                    t["next_cue"].to_numpy(), psth_lags) - t["baseline_precue"].to_numpy()[:, None]
        subj = str(t["subject"].iloc[0]) if len(t) else cfg.subject_of(ses)
        items.append(dict(subject=subj, site=cfg.site_id(subj, ch), region=cfg.region_of(ch),
                          sig=cfg.region_of(ch), session=ses, trials=t["trial"].to_numpy(),
                          lags=psth_lags, M=M.astype(np.float32)))
    site_trials = kept_tr[kept_tr["session"].isin(set(site_keep["session"]))].copy()
    it = pd.DataFrame([dict(subject=i["subject"], session=i["session"], site=i["site"],
                            region=i["region"], n=len(i["trials"])) for i in items])
    for reg in SITE_REGIONS:
        g = it[it["region"] == reg]
        log.append((f"  {reg}: site x session traces [{g['site'].nunique()} sites; "
                    f"{g['session'].nunique()} sessions; {int(g['n'].sum())} kept trials]",
                    len(g), g["subject"].nunique()))

    # section 2 per-trial pair table
    per = []
    for ses, (da, ne) in sorted(roles.items()):
        t = kept_tr[kept_tr["session"] == ses].copy()
        rec = grid[ses]
        for sig, ch in (("da", da), ("ne", ne)):
            v = signals[(signals["session"] == ses) & (signals["signal"] == ch)][sig_cols]
            v = v.set_index("trial")
            t = t.merge(v[["baseline_precue"] + TABLE_WINDOWS + [f"{w}_bs" for w in TABLE_WINDOWS]]
                        .rename(columns={**{w: f"{sig}_{w}_raw" for w in TABLE_WINDOWS},
                                         **{f"{w}_bs": f"{sig}_{w}" for w in TABLE_WINDOWS},
                                         "baseline_precue": f"{sig}_pre"}),
                        left_on="trial", right_index=True, how="left")
            C = s4.peri(np.asarray(rec["z"][ch], float), rec["t0"], rec["fs"], t["go_cue"].to_numpy(),
                        t["next_cue"].to_numpy(), lat_lags)
            lat, peak, edge = peak_latency(C, lat_lags)
            t[f"{sig}_lat"], t[f"{sig}_peak_raw"], t[f"{sig}_edge"] = lat, peak, edge
            t[f"{sig}_peak"] = peak - t[f"{sig}_pre"].to_numpy()
        per.append(t)
    pair_trials = pd.concat(per, ignore_index=True)
    _count(pair_trials, "pair rule: kept trials", log)
    return site_trials, items, pair_trials, dict(sites=sites, pair_rule=animals, roles=roles)


# --------------------------------------------------------------------------------------
# 1. traces by outcome and by RPE group
# --------------------------------------------------------------------------------------
def rpe_flags(trials, poor_fit=(), log=None, label=""):
    """Sessions left out of the RPE groups and trials before each session's first reward.

    ``trials`` is one row per trial (``session``, ``rewarded``, ``RPE_earned``), in trial order.
    Returns ``(trials + before_first_reward, excluded)``: ``excluded`` = ``{session: reason}``
    for flat RPE (smaller within-outcome SD < ``MIN_RPE_SD``) and ``poor_fit`` sessions.
    """
    log = [] if log is None else log
    trials = trials.copy()
    sd = trials.groupby(["session", "rewarded"])["RPE_earned"].std().unstack().min(axis=1)
    excluded = {s: f"flat RPE (within-outcome SD {sd[s]:.3f})" for s in sd.index[sd < MIN_RPE_SD]}
    for s in sorted(set(poor_fit) & set(trials["session"])):
        excluded[s] = (excluded[s] + "; " if s in excluded else "") + "poor_model_fit"
    trials["before_first_reward"] = trials.groupby("session")["rewarded"].transform(
        lambda r: r.cumsum().shift(fill_value=0) == 0)
    p = f"{label}: " if label else ""
    n_ses = trials["session"].nunique()
    for s, why in sorted(excluded.items()):
        log.append((f"{p}  RPE groups: - {s} ({why})", int((trials["session"] == s).sum()), np.nan))
    log.append((f"{p}  RPE groups: sessions before / after", f"{n_ses} / {n_ses - len(excluded)}",
                f"{trials['subject'].nunique()} / "
                f"{trials.loc[~trials['session'].isin(excluded), 'subject'].nunique()}"))
    left = trials[~trials["session"].isin(excluded)]
    log.append((f"{p}  RPE groups: - trials before the first reward",
                int(left["before_first_reward"].sum()), np.nan))
    log.append((f"{p}  RPE groups: - trials without Q_chosen",
                int((~left["before_first_reward"] & left["qbin"].isna()).sum()), np.nan))
    return trials, excluded


def by_outcome(t):
    return {"rewarded": t.index[t["rewarded"]], "unrewarded": t.index[~t["rewarded"]]}


def by_rpe_group(excluded):
    def select(t):
        if t.empty or t["session"].iloc[0] in excluded:
            return {}
        t = t[~t["before_first_reward"]]
        return {(out, q): t.index[(t["rewarded"] == (out == "rewarded")) & (t["qbin"] == q)]
                for out in ("rewarded", "unrewarded") for q in QCH_BINS}
    return select


def group_traces(items, trials, select):
    """Mean trace per group: trials -> session (nanmean over >= ``MIN_GROUP_TRIALS`` trials)
    -> site -> animal. Returns ``{(sig, group): (subjects, animals x lags)}`` and the per-session
    trial counts."""
    acc, counts = {}, []
    by_ses = {s: g.set_index("trial") for s, g in trials.groupby("session")}
    for it in items:
        t = by_ses.get(it["session"])
        if t is None:
            continue
        row_of = {tr: i for i, tr in enumerate(it["trials"])}
        for grp, ids in select(t).items():
            rows = [row_of[x] for x in ids if x in row_of]
            counts.append(dict(sig=it["sig"], group=str(grp), subject=it["subject"], site=it["site"],
                               session=it["session"], n_trials=len(rows)))
            if len(rows) < MIN_GROUP_TRIALS:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmean(it["M"][rows], 0)
            acc.setdefault((it["sig"], grp), []).append((it["site"], m))
    out = {}
    for key, v in acc.items():
        site, arr = zip(*v)
        sites, s_mean = st.group_means(arr, site)
        out[key] = st.group_means(s_mean, [s.split("|")[0] for s in sites])
    return out, pd.DataFrame(counts)


# --------------------------------------------------------------------------------------
# 2. trial-by-trial coupling
# --------------------------------------------------------------------------------------
def _corr(df, a, b, method="pearson", min_n=11):
    """Correlation of two columns over complete rows; NaN below ``min_n`` rows."""
    d = df[[a, b]].dropna()
    if len(d) < min_n:
        return np.nan, np.nan
    res = (stats.pearsonr if method == "pearson" else stats.spearmanr)(d[a], d[b])
    return float(res[0]), float(res[1])


def size_coupling(pair_trials, windows):
    """DA-NE Pearson r of the window means per session: ``<split>_<window>`` and ``..._p``."""
    rows = []
    for (subj, sess), g in pair_trials.groupby(["subject", "session"]):
        d = dict(subject=subj, session=sess)
        for w in windows:
            for k, gg in zip(SPLITS, (g, g[g["rewarded"]], g[~g["rewarded"]])):
                d[f"{k}_{w}"], d[f"{k}_{w}_p"] = _corr(gg, f"da_{w}", f"ne_{w}")
        rows.append(d)
    sess = pd.DataFrame(rows)
    return sess, st.animal_means(sess, [f"{k}_{w}" for w in windows for k in SPLITS], by_session=False)


def latency_coupling(pair_trials, peak="peak"):
    """Go-cue peak latencies: share of trials with a latency in both signals by outcome; per
    session DA-NE Spearman rho (``total``, ``rewarded``, ``unrewarded``) and the median latency
    of each signal and NE - DA per outcome. ``peak`` is the column suffix the threshold uses."""
    # a latency needs its peak too (the table path's baseline can be missing on a session's
    # first trial; on the notebook path the peak is missing exactly when the latency is)
    lat_all = pair_trials.dropna(subset=["da_lat", "ne_lat", f"da_{peak}", f"ne_{peak}"]).copy()
    lat_all["both_ok"] = ~(lat_all["da_edge"].astype(bool) | lat_all["ne_edge"].astype(bool)
                           | (lat_all[f"da_{peak}"] < MIN_PEAK_Z) | (lat_all[f"ne_{peak}"] < MIN_PEAK_Z))
    frac = lat_all.groupby("rewarded")["both_ok"].mean().rename(
        index={True: "rewarded", False: "unrewarded"})
    lat = lat_all[lat_all["both_ok"]]
    rows = []
    for (subj, sess), g in lat.groupby(["subject", "session"]):
        d = dict(subject=subj, session=sess)
        for k, gg in zip(SPLITS, (g, g[g["rewarded"]], g[~g["rewarded"]])):
            d[k], d[f"{k}_p"] = _corr(gg, "da_lat", "ne_lat", "spearman")
        for out, m in (("rew", g["rewarded"]), ("unrew", ~g["rewarded"])):
            for sig in ("da", "ne"):
                d[f"{sig}_lat_{out}"] = g.loc[m, f"{sig}_lat"].median()
            d[f"ne_minus_da_{out}"] = d[f"ne_lat_{out}"] - d[f"da_lat_{out}"]
        rows.append(d)
    sess = pd.DataFrame(rows)
    animal = st.animal_means(sess, [c for c in sess if c not in ("subject", "session")], by_session=False)
    return lat_all, frac, sess, animal


# --------------------------------------------------------------------------------------
# 4. numbers
# --------------------------------------------------------------------------------------
def per_animal(df, effect, p=None):
    """fip_15's per-animal table: sessions, median and range of ``effect``; with ``p`` the
    fraction of sessions with p < 0.05 and the range of p."""
    rows = []
    for subj, g in df.groupby("subject"):
        e = g[effect].dropna()
        r = dict(subject=subj, n_sessions=len(e), median=e.median(), min=e.min(), max=e.max())
        if p is not None:
            pv = g.loc[e.index, p]
            r.update(frac_p_lt_05=(pv < 0.05).mean(), p_min=pv.min(), p_max=pv.max())
        rows.append(r)
    return pd.DataFrame(rows).set_index("subject")


def _measures(windows, lat_prefix=""):
    """(label, source, column, p column) of every measure of section 2."""
    m = [(f"size r, {k}, {w}", "size", f"{k}_{w}", f"{k}_{w}_p") for w in windows for k in SPLITS]
    m += [(f"{lat_prefix}latency rho, {k}", "lat", k, f"{k}_p") for k in SPLITS]
    m += [(f"{lat_prefix}NE - DA median latency, rewarded (s)", "lat", "ne_minus_da_rew", None),
          (f"{lat_prefix}NE - DA median latency, unrewarded (s)", "lat", "ne_minus_da_unrew", None)]
    return m


def per_animal_tables(size_sess, lat_sess, windows):
    """Every per-animal table of fip_15 section 2, stacked (``measure`` column)."""
    out = []
    for label, src, col, p in _measures(windows):
        t = per_animal(size_sess if src == "size" else lat_sess, col, p)
        out.append(t.reset_index().assign(measure=label))
    return pd.concat(out, ignore_index=True)


def _row(measure, df, col, p=None):
    v = df.groupby("subject")[col].mean()
    m, pv, n = st.wilcoxon_animals(v)
    finite = v[np.isfinite(v)]
    out = dict(measure=measure, mean=m, sem=finite.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
               p=pv, animals_positive=f"{int((v > 0).sum())}/{n}", sessions_p_lt_05="",
               n_sessions=int(df[col].notna().sum()))
    if p is not None:
        d = df[[col, p]].dropna()
        out["sessions_p_lt_05"] = f"{int((d[p] < 0.05).sum())}/{len(d)}"
    return out


def numbers_table(size_sess, lat_sess, windows, lat_prefix=""):
    """Section 4: one row per measure: mean of animal means, SEM, Wilcoxon p, animals
    positive, sessions with p < 0.05 (not rounded)."""
    return pd.DataFrame([_row(label, size_sess if src == "size" else lat_sess, col, p)
                         for label, src, col, p in _measures(windows, lat_prefix)])


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
def _section2(pair_trials, windows, log, peaks=("peak",)):
    size_sess, size_animal = size_coupling(pair_trials, windows)
    res = dict(size_sessions=size_sess, size_animals=size_animal)
    for pk in peaks:
        tag = "" if pk == "peak" else f"_{pk.split('_', 1)[1]}"
        lat_all, frac, lat_sess, lat_animal = latency_coupling(pair_trials, pk)
        res.update({f"latency_trials{tag}": lat_all, f"latency_both_ok{tag}": frac,
                    f"latency_sessions{tag}": lat_sess, f"latency_animals{tag}": lat_animal})
        log.append((f"section 2 latency ({pk} >= {MIN_PEAK_Z}): trials with both latencies "
                    f"(rewarded / unrewarded share {frac.get('rewarded', np.nan):.3f} / "
                    f"{frac.get('unrewarded', np.nan):.3f})", int(lat_all['both_ok'].sum()),
                    lat_all['subject'].nunique()))
    return res


def run(source_data, source="table", windows=None, poor_fit=(), log=None):
    """Sections 1, 2 and 4 on loaded inputs.

    ``source_data`` is ``(trials, items)`` for ``source="notebook"`` (pair rule everywhere) or
    the 4-tuple of :func:`load_table_source`.
    """
    log = [] if log is None else log
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="An input array is constant")
        warnings.filterwarnings("ignore", message="Sample size too small")
        warnings.filterwarnings("ignore", message="Exact p-value calculation")
        if source == "notebook":
            trials, items = source_data
            windows = list(NB_WINDOWS) if windows is None else windows
            site_trials, pair_trials, extra = trials, trials, {}
            peaks = ("peak",)
        else:
            site_trials, items, pair_trials, extra = source_data
            windows = TABLE_WINDOWS if windows is None else windows
            peaks = ("peak", "peak_raw")
            windows = list(windows) + [f"{w}_raw" for w in windows]
        site_trials, excluded = rpe_flags(site_trials, poor_fit, log, "section 1")
        outcome_tr, outcome_n = group_traces(items, site_trials, by_outcome)
        rpe_tr, rpe_n = group_traces(items, site_trials, by_rpe_group(excluded))
        res = dict(source=source, windows=windows, trials=site_trials, rpe_excluded=excluded,
                   outcome_traces=outcome_tr, outcome_counts=outcome_n, rpe_traces=rpe_tr,
                   rpe_counts=rpe_n, lags=items[0]["lags"], pair_trials=pair_trials, **extra)
        res.update(_section2(pair_trials, windows, log, peaks))
        res["numbers"] = numbers_table(res["size_sessions"], res["latency_sessions"], windows)
        if "latency_sessions_raw" in res:
            res["numbers"] = pd.concat([res["numbers"], numbers_table(
                res["size_sessions"], res["latency_sessions_raw"], [],
                "raw-peak rule: ")], ignore_index=True)
        res["per_animal"] = per_animal_tables(res["size_sessions"], res["latency_sessions"], windows)
    return res


# --------------------------------------------------------------------------------------
# 3. figures
# --------------------------------------------------------------------------------------
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _mean_sem(ax, x, subj_arr, color, label):
    subjects, arr = subj_arr
    arr = np.atleast_2d(np.asarray(arr, float))
    if arr.size == 0:
        return
    m, sem, _ = st.mean_sem(arr)
    ax.plot(x, m, color=color, lw=1.6, label=f"{label} (n={len(subjects)})")
    if len(arr) > 1:
        ax.fill_between(x, m - sem, m + sem, color=color, alpha=0.2, lw=0)


def _strip(ax, df, cols, labels, colors, ylabel, title):
    """Per-animal points (joined by grey lines), mean bar, Wilcoxon stars against zero."""
    rng = np.random.default_rng(0)
    x = np.arange(len(cols))
    for _, row in df[list(cols)].iterrows():
        ax.plot(x, row.values, color="0.8", lw=0.8, zorder=1)
    for k, c in enumerate(cols):
        v = df[c].to_numpy(float)
        ax.scatter(x[k] + (rng.random(len(v)) - 0.5) * 0.15, v, s=18, color=colors[k], zorder=2,
                   edgecolor="none")
        m, p, _ = st.wilcoxon_animals(v)
        ax.plot([x[k] - 0.25, x[k] + 0.25], [m, m], color="k", lw=2, zorder=3)
        ax.text(x[k], 1.02, st.stars(p), transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=16, fontsize=10)
    _style_ax(ax)


def _window_span(res, w, sig):
    """(a, b) of window ``w`` for a signal; ``data_A`` is per region."""
    if res["source"] == "notebook":
        return NB_WINDOWS[w]
    win = res["windows_table"]
    if w == "data_A":
        reg = {"da": "latNAcc", "ne": "PL"}.get(sig, sig)
        r = win[(win["window"] == w) & (win["group"] == reg)].iloc[0]
    else:
        r = win[win["window"] == w].iloc[0]
    return float(r["start_s"]), float(r["end_s"])


def fig_window(res, w):
    """fip_15's figure for one window: a-b traces by outcome, c DA-NE r of the window means,
    d DA-NE rho of the go-cue peak latencies, e-h traces by RPE group."""
    nb = res["source"] == "notebook"
    sigs = ("da", "ne") if nb else ("latNAcc", "PL")
    x = res["lags"]
    fig = plt.figure(figsize=(17, 9))
    gs = GridSpec(2, 4, figure=fig, hspace=0.6, wspace=0.38, top=0.86)
    ylab = NB_DATA_COL if nb else "z − pre-cue baseline"
    ax0 = None
    for j, out in enumerate(("rewarded", "unrewarded")):
        ax = fig.add_subplot(gs[0, j], sharey=ax0)
        ax0 = ax0 or ax
        for sig in sigs:
            a, b = _window_span(res, w, sig)
            if sig == sigs[0] or w == "data_A":
                ax.axvspan(a, b, color=SIG_COLOR[sig] if w == "data_A" else "0.85",
                           alpha=0.12 if w == "data_A" else 0.35, lw=0)
            if (sig, out) in res["outcome_traces"]:
                _mean_sem(ax, x, res["outcome_traces"][(sig, out)], SIG_COLOR[sig], SIG_LABEL[sig])
        ax.axvline(0, color="k", lw=0.5)
        ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
        ax.set_xlabel("time from choice / outcome (s)")
        ax.set_ylabel(ylab)
        ax.set_title(f"{'ab'[j]}   {out} trials", loc="left", color=OUT_COLOR[out])
        ax.legend(fontsize=7, frameon=False)
        _style_ax(ax)
    labels = ["total", "within\nrewarded", "within\nunrewarded"]
    colors = [TOTAL_COLOR, OUT_COLOR["rewarded"], OUT_COLOR["unrewarded"]]
    _strip(fig.add_subplot(gs[0, 2]), res["size_animals"], [f"{k}_{w}" for k in SPLITS], labels,
           colors, "DA–NE r across trials", f"c   response size, {WINDOW_LABEL[w]}")
    _strip(fig.add_subplot(gs[0, 3]), res["latency_animals"], list(SPLITS), labels, colors,
           "DA–NE Spearman ρ across trials", "d   peak latency after go cue")
    for j, (sig, out) in enumerate([(s, o) for s in sigs for o in ("rewarded", "unrewarded")]):
        ax = fig.add_subplot(gs[1, j])
        a, b = _window_span(res, w, sig)
        ax.axvspan(a, b, color="0.85", alpha=0.35, lw=0)
        cols = _rpe_colors(out)
        for k, q in enumerate(RPE_ORDER):
            if (sig, (out, q)) in res["rpe_traces"]:
                _mean_sem(ax, x, res["rpe_traces"][(sig, (out, q))], cols[k], RPE_RANGE[(out, q)])
        ax.axvline(0, color="k", lw=0.5)
        ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
        ax.set_xlabel("time from choice / outcome (s)")
        ax.set_ylabel(ylab)
        ax.set_title(f"{'efgh'[j]}   {SIG_LABEL[sig]}, {out}, by RPE", loc="left", color=SIG_COLOR[sig])
        ax.legend(fontsize=6, frameon=False)
        _style_ax(ax)
    n_pair = res["size_animals"].shape[0]
    rule = "pair rule, mean ± SEM over animals" if nb else \
        f"traces: site rule per signal (n = mice); c, d: pair rule ({n_pair} mice); mean ± SEM over animals"
    fig.suptitle(f"{WINDOW_LABEL[w]}: task-aligned DA and NE responses and their trial-by-trial "
                 f"coupling ({rule})", x=0.01, ha="left")
    return fig


# --------------------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------------------
def _tidy_traces(d, lags):
    rows = []
    for key, (subjects, arr) in d.items():
        sig, grp = key
        grp = grp if isinstance(grp, str) else " ".join(grp)
        for s, tr in zip(subjects, np.atleast_2d(arr)):
            rows.append(pd.DataFrame(dict(signal=sig, group=grp, subject=s, lag_s=lags, value=tr)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def write_outputs(res, fig_dir, fig_windows, verbose=True):
    os.makedirs(fig_dir, exist_ok=True)
    tables = dict(numbers=res["numbers"], per_animal=res["per_animal"],
                  size_sessions=res["size_sessions"], size_animals=res["size_animals"].reset_index(),
                  latency_sessions=res["latency_sessions"],
                  latency_animals=res["latency_animals"].reset_index(),
                  latency_both_ok=res["latency_both_ok"].rename("share").reset_index(),
                  outcome_traces=_tidy_traces(res["outcome_traces"], res["lags"]),
                  rpe_traces=_tidy_traces(res["rpe_traces"], res["lags"]),
                  outcome_counts=res["outcome_counts"], rpe_counts=res["rpe_counts"],
                  rpe_excluded=pd.Series(res["rpe_excluded"], name="reason").rename_axis("session")
                  .reset_index(), counts=res["log"])
    if "latency_sessions_raw" in res:
        tables["latency_sessions_raw_peak"] = res["latency_sessions_raw"]
    for name, tab in tables.items():
        tab.to_csv(os.path.join(fig_dir, f"{name}.csv"), index=False)
    for w in fig_windows:
        fig = fig_window(res, w)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(fig_dir, f"task_{w}.{ext}"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        if verbose:
            print("saved", os.path.join(fig_dir, f"task_{w}.png"))


def main(data_dir, out_dir="/scratch", subjects=None, source="table", table_dir=TABLE_DIR,
         me_root=ME_ROOT, drop_poor_fit=True, poor_fit_fallback=POOR_FIT_FALLBACK,
         fig_name="task_responses", n_jobs=N_JOBS, verbose=True):
    """Compute sections 0-4, write the tables to ``<out_dir>/<fig_name>/``, then plot one
    figure per window.

    ``source="table"`` (default): the S-4 table in ``table_dir`` (read only) and the stored-rows
    grid; site rule per signal for section 1, pair rule for section 2; ``poor_model_fit``
    sessions out of the RPE groups (``drop_poor_fit``). ``source="notebook"``: fip_15's input
    (``data_z_norm``) and definitions, pair rule (for checks against the notebook).
    """
    matplotlib.use("Agg")
    t_start = time.time()
    log = []
    table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
    if source == "notebook":
        kept, animals = select_pairs(table, subjects, log=log)
        data = load_notebook(kept, data_dir, log)
        res = run(data, "notebook", log=log)
        res["pair_rule"] = animals
        fig_windows = list(NB_WINDOWS)
    elif source == "table":
        poor_fit = poor_fit_sessions(data_dir, poor_fit_fallback, log) if drop_poor_fit else set()
        data = load_table_source(table, data_dir, table_dir, me_root, subjects, n_jobs, log)
        res = run(data, "table", poor_fit=poor_fit, log=log)
        from shared import trial_table as s4
        res["windows_table"] = s4.load_windows(table_dir)
        fig_windows = TABLE_WINDOWS
    else:
        raise ValueError(f"source must be 'table' or 'notebook', not {source!r}")
    res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])
    if verbose:
        print_log(log)
    write_outputs(res, os.path.join(out_dir, fig_name), fig_windows, verbose)
    if verbose:
        with pd.option_context("display.width", 250):
            print(res["numbers"].to_string(float_format=lambda v: f"{v:.3g}"))
        print(f"run time {time.time() - t_start:.0f} s")
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream) as a module:
#
#     python -m analysis.task_responses --data-dir /root/capsule/data/DANE_bilateral \
#         --out-dir /root/capsule/scratch/dane/m7/fip15
#     python -m analysis.task_responses --data-dir /root/capsule/data/DANE_3channels_curated \
#         --source notebook --out-dir /root/capsule/scratch/dane/m7/fip15   # fip_15's definitions
#
# From Python:  from analysis import task_responses as tr; res = tr.main(root, out_dir=...)
#
# Outputs in ``<out_dir>/<fig_name>/``: numbers.csv, per_animal.csv, size_*.csv, latency_*.csv,
# outcome_traces.csv, rpe_traces.csv, *_counts.csv, rpe_excluded.csv, counts.csv (N at every
# step), and task_<window>.png/.pdf. The S-4 table is read, never written.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, nargs="+")
    p.add_argument("--out-dir", default="/scratch")
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--source", default="table", choices=("table", "notebook"))
    p.add_argument("--table-dir", default=TABLE_DIR)
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--keep-poor-fit", action="store_true")
    p.add_argument("--poor-fit-fallback", default=POOR_FIT_FALLBACK)
    p.add_argument("--fig-name", default="task_responses")
    p.add_argument("--n-jobs", type=int, default=N_JOBS)
    a = p.parse_args()
    main(a.data_dir if len(a.data_dir) > 1 else a.data_dir[0], a.out_dir, a.subjects, a.source,
         a.table_dir, a.me_root, not a.keep_poor_fit, a.poor_fit_fallback, a.fig_name, a.n_jobs)
