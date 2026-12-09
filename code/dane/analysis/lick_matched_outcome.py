"""
M-10 ``lick_matched_outcome``, step 1: is the RPE coding of DA, NE and ME after the outcome
explained by licking? The covariate-free version: within each outcome, match trials across RPE
bins on lick count and bout length, then compare the responses within matched strata.

Sections
--------
0. Selection (:func:`select`): the site rule per signal (:func:`shared.sites.select_sites_with_me`;
   FIP sites: every session with the channel counts, ``need_me=False``; ME_bottom as its own
   site: >= ``cfg.MIN_SESSIONS`` sessions with usable bottom-camera ME), sessions flagged
   ``poor_model_fit`` out, kept trials only (responded, no auto water, not the trial after
   auto water), ``RPE_earned`` and the four lick measures present, sessions with flat RPE
   (within-outcome SD < ``MIN_RPE_SD``) out, session x outcome cells with < ``MIN_CELL``
   trials out. N at every step.
1. RPE bins (:func:`add_rpe_bins`): terciles of ``RPE_earned`` within session x outcome
   (rank-based, so ties split evenly).
2. Raw (:func:`raw_licks`): lick measures (``LICK_MEASURES``) by RPE bin within outcome; session
   means -> mouse means; within-cell Spearman of each measure with RPE.
3. Matching (:func:`match`): coarsened exact matching per session x outcome on ``licks_0_2s``
   (exact count, top-coded) and ``bout_duration`` (binned); a stratum is kept if every RPE bin
   has a trial in it. Weights make every bin's stratum distribution equal to the matched
   pool's (``w = p_s * n_b / n_sb``), so the weighted lick measures of the three bins are equal
   up to within-stratum spread. Survival per bin and mouse; balance (standardized high - low
   difference of each lick measure, and the RPE contrast itself) before and after.
4. Responses (:func:`response_terms`): per site x session x outcome x window, the RPE slope
   (OLS of the response on ``RPE_earned``; weighted with the matching weights on matched
   trials) and the high - low bin difference, unmatched (all trials of the cell) and matched,
   on the same cells. session -> site -> mouse means; Wilcoxon over mice.
5. Traces (:func:`traces`, optional, reads the session grid): DA / NE / ME and lick rate around
   the outcome by RPE bin, matched (weighted) and unmatched, session -> site -> mouse.

Run from ``code/dane``::

    python -m analysis.lick_matched_outcome --out-dir /root/capsule/scratch/dane [--traces]
"""

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from shared import config as cfg
from shared import fip_sessions as fsn
from shared import stats as st
from shared import style as sty
from shared import trial_table as s4
from shared.motion_energy import me_sessions
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

__all__ = ["select", "add_rpe_bins", "raw_licks", "match", "balance", "response_terms",
           "summarise", "traces", "run", "main"]

# --------------------------------------------------------------------------------------
# choices
# --------------------------------------------------------------------------------------
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = "/root/capsule/scratch/dane/s4/trial_table"
ME_TRACE = "ME_bottom"
RPE_COL = "RPE_earned"
#: within-outcome RPE SD a session needs (M-7's MIN_RPE_SD)
MIN_RPE_SD = 0.05
#: trials a session x outcome cell needs before matching
MIN_CELL = 20
#: matched trials every RPE bin of a cell needs after matching
MIN_MATCHED_PER_BIN = 5
N_BINS = 3
BIN_LABELS = ["low", "mid", "high"]
LICK_MEASURES = ["licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration"]
#: coarsening schemes for CEM: licks_0_2s top-code, bout_duration bin edges (s; a single-lick
#: bout has duration 0 and gets its own bin)
SCHEMES = {
    "fine": dict(count_step=1, count_cap=14, dur_edges=[0.0, 1e-9] + list(np.arange(0.25, 3.01, 0.25)) + [np.inf]),
    "coarse": dict(count_step=2, count_cap=14, dur_edges=[0.0, 1e-9, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf]),
}
PRIMARY = "fine"
WINDOWS = ["early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1", "data_A"]
WINDOW_LABEL = {"early_0_0.5": "early 0–0.5", "late_0.5_2": "late 0.5–2", "full_0_2": "full 0–2",
                "rachel_0.33_1": "Rachel 0.33–1", "data_A": "data A"}
REGIONS = ["latNAcc", "PL", "medNAcc", "ME"]
REGION_LABEL = {"latNAcc": "DA latNAcc", "PL": "NE PL", "medNAcc": "DA medNAcc", "ME": "ME bottom"}
ME_COLOR = "#CC79A7"
REGION_COLOR = {"latNAcc": sty.region_color["latNAcc"], "PL": sty.region_color["PL"],
                "medNAcc": sty.region_color["medNAcc"], "ME": ME_COLOR}
BIN_COLOR = dict(zip(BIN_LABELS, sty.bin_colors(BIN_LABELS).values()))
OUTCOMES = {True: "rewarded", False: "unrewarded"}
#: traces (section 5)
FS = 20.0
LAGS = np.arange(-1.0, 3.0 + 1e-9, 1 / FS)
LICK_RATE_BIN = 0.1
N_JOBS = 8


def _log_n(log, step, df, unit=None):
    u = f"; {df[unit].nunique()} {unit}s" if unit and unit in df else ""
    log.append((f"{step}  [{len(df)} rows; {df['ses_idx'].nunique()} sessions{u}]", len(df),
                df["subject"].nunique()))


def print_log(log):
    print(pd.DataFrame(log, columns=["step", "N", "animals"]).to_string(index=False))


# --------------------------------------------------------------------------------------
# 0. selection
# --------------------------------------------------------------------------------------
def poor_fit_sessions(data_dir=DATA_DIR, log=None):
    """Sessions flagged ``poor_model_fit`` in ``df_sess_<subject>.csv`` under ``data_dir``
    (any row True); same rule as M-7's ``rpe_coding.poor_fit_sessions``."""
    log = [] if log is None else log
    files = [os.path.join(data_dir, f) for f in sorted(os.listdir(data_dir))
             if f.startswith("df_sess_") and f.endswith(".csv")]
    tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit")) for f in files]
    tabs = [t for t in tabs if "poor_model_fit" in t]
    if not tabs:
        log.append(("poor_model_fit flag: not found, nothing dropped", 0, np.nan))
        return set()
    d = pd.concat(tabs, ignore_index=True)
    flag = d.groupby("ses_idx")["poor_model_fit"].apply(lambda x: bool(x.fillna(False).astype(bool).any()))
    out = set(flag.index[flag])
    log.append(("poor_model_fit sessions flagged in the asset", len(out), np.nan))
    return out


def select(table, me_root=ME_ROOT, me_trace=ME_TRACE, log=None):
    """``(ses_idx, signal)`` pairs kept by the site rule: FIP sites (every session with the
    channel counts) and ME as a site (sessions with usable ME). Returns ``(keep, sites)``."""
    log = [] if log is None else log
    me_ok = set(me_sessions(me_root, "BottomCamera"))
    log.append(("== site rule, FIP (every session with the channel counts)", np.nan, np.nan))
    sites, _, chans = select_sites_with_me(table, me_ok, need_me=False, log=log)
    log.append((f"== site rule, {me_trace} as a site (sessions with usable ME)", np.nan, np.nan))
    rmap = dict(cfg.REGION_MAP)
    rmap[me_trace] = "ME"
    msites, _, mchans = select_sites_with_me(
        table, me_ok, need_me=True, me_channel=me_trace, region_map=rmap,
        channel_order=list(cfg.CHANNEL_ORDER) + [cfg.fip_key(me_trace)], regions=["ME"], log=log)
    keep = [(s, cfg.fip_key(c)) for s, cs in chans.items() for c in cs]
    keep += [(s, me_trace) for s, cs in mchans.items() if me_trace in [cfg.fip_key(c) for c in cs]]
    keep = pd.DataFrame(keep, columns=["ses_idx", "signal"]).drop_duplicates()
    return keep, pd.concat([sites, msites[msites["region"] == "ME"]], ignore_index=True)


def trial_set(trials, sessions, poor_fit, log=None):
    """Kept trials of ``sessions`` that enter matching, with N at every step."""
    log = [] if log is None else log
    t = trials[trials["ses_idx"].isin(set(sessions))].copy()
    _log_n(log, "trials of the selected sessions", t)
    t = t[t["kept"]]
    _log_n(log, "  kept (responded, no auto water, not after auto water)", t)
    bad = t["ses_idx"].isin(poor_fit)
    log.append((f"  - poor_model_fit sessions ({t.loc[bad, 'ses_idx'].nunique()})", int(bad.sum()),
                t.loc[bad, "subject"].nunique()))
    t = t[~bad]
    _log_n(log, "  poor_model_fit out", t)
    t = t.dropna(subset=[RPE_COL] + LICK_MEASURES)
    _log_n(log, f"  with {RPE_COL} and every lick measure", t)
    sd = t.groupby(["ses_idx", "rewarded"])[RPE_COL].std().unstack().min(axis=1)
    flat = set(sd.index[~(sd >= MIN_RPE_SD)])
    log.append((f"  - sessions with flat RPE (within-outcome SD < {MIN_RPE_SD}) ({len(flat)})",
                int(t["ses_idx"].isin(flat).sum()), t.loc[t["ses_idx"].isin(flat), "subject"].nunique()))
    t = t[~t["ses_idx"].isin(flat)]
    _log_n(log, "  RPE not flat", t)
    n = t.groupby(["ses_idx", "rewarded"])["trial"].transform("size")
    small = n < MIN_CELL
    log.append((f"  - session x outcome cells with < {MIN_CELL} trials "
                f"({t[small].groupby(['ses_idx', 'rewarded']).ngroups} cells)", int(small.sum()), np.nan))
    t = t[~small]
    _log_n(log, "  cells with enough trials", t)
    for rew, g in t.groupby("rewarded"):
        _log_n(log, f"    {OUTCOMES[rew]}", g)
    return t.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 1-2. RPE bins and the raw look
# --------------------------------------------------------------------------------------
def add_rpe_bins(t):
    """``rpe_bin`` 0..N_BINS-1: rank terciles of RPE within session x outcome."""
    t = t.copy()
    r = t.groupby(["ses_idx", "rewarded"])[RPE_COL].rank(method="first")
    n = t.groupby(["ses_idx", "rewarded"])[RPE_COL].transform("size")
    t["rpe_bin"] = np.minimum((N_BINS * (r - 1) / n).astype(int), N_BINS - 1)
    return t


def raw_licks(t):
    """Lick measures by RPE bin: session means, mouse means; within-cell Spearman with RPE.

    Returns ``(by_bin_mouse, rho_mouse, rho_summary)``.
    """
    ses = t.groupby(["rewarded", "subject", "ses_idx", "rpe_bin"])[LICK_MEASURES + [RPE_COL]].mean()
    mouse = ses.groupby(level=["rewarded", "subject", "rpe_bin"]).mean().reset_index()
    rows = []
    for (rew, subj, ses_), g in t.groupby(["rewarded", "subject", "ses_idx"]):
        for m in LICK_MEASURES:
            r = stats.spearmanr(g[RPE_COL], g[m]).correlation if g[m].nunique() > 1 else np.nan
            rows.append(dict(rewarded=rew, subject=subj, ses_idx=ses_, measure=m, rho=r))
    rho = pd.DataFrame(rows).groupby(["rewarded", "measure", "subject"])["rho"].mean().reset_index()
    summ = []
    for (rew, m), g in rho.groupby(["rewarded", "measure"]):
        mean, p, n = st.wilcoxon_animals(g["rho"])
        summ.append(dict(outcome=OUTCOMES[rew], measure=m, mean_rho=mean, p=p, n_mice=n,
                         n_positive=int((g["rho"] > 0).sum())))
    return mouse, rho, pd.DataFrame(summ)


# --------------------------------------------------------------------------------------
# 3. matching
# --------------------------------------------------------------------------------------
def strata(t, scheme):
    """Coarsened stratum label per trial."""
    sc = SCHEMES[scheme]
    c = np.minimum(t["licks_0_2s"].to_numpy(), sc["count_cap"])
    c = (c // sc["count_step"]).astype(int)
    d = np.digitize(t["bout_duration"].to_numpy(), sc["dur_edges"][1:-1], right=False)
    return c * 100 + d


def match(t, scheme=PRIMARY):
    """CEM per session x outcome. Adds ``stratum``, ``matched``, ``w`` (0 if unmatched) and
    ``cell_ok`` (every bin of the cell has >= MIN_MATCHED_PER_BIN matched trials)."""
    t = t.copy()
    t["stratum"] = strata(t, scheme)
    key = ["ses_idx", "rewarded"]
    nb = t.groupby(key + ["stratum"])["rpe_bin"].nunique()
    good = nb[nb == N_BINS].reset_index()[key + ["stratum"]].assign(matched=True)
    t = t.drop(columns=[c for c in ("matched", "w", "cell_ok") if c in t]).merge(good, on=key + ["stratum"], how="left")
    t["matched"] = t["matched"].astype("boolean").fillna(False).astype(bool)
    m = t[t["matched"]]
    n_sb = m.groupby(key + ["stratum", "rpe_bin"])["trial"].transform("size")
    n_s = m.groupby(key + ["stratum"])["trial"].transform("size")
    n_b = m.groupby(key + ["rpe_bin"])["trial"].transform("size")
    n_c = m.groupby(key)["trial"].transform("size")
    t["w"] = 0.0
    t.loc[m.index, "w"] = (n_s / n_c) * n_b / n_sb
    cnt = m.groupby(key + ["rpe_bin"]).size().unstack(fill_value=0).reindex(columns=range(N_BINS), fill_value=0)
    ok = cnt.min(axis=1) >= MIN_MATCHED_PER_BIN
    t = t.merge(ok.rename("cell_ok").reset_index(), on=key, how="left")
    t["cell_ok"] = t["cell_ok"].astype("boolean").fillna(False).astype(bool)
    return t


def survival(t):
    """Trials per outcome x RPE bin x mouse: before matching, matched, matched in usable cells."""
    t = t.assign(matched_cell_ok=t["matched"] & t["cell_ok"],
                 ses_ok=t["ses_idx"].where(t["cell_ok"]))
    g = t.groupby(["rewarded", "subject", "rpe_bin"])
    out = pd.DataFrame(dict(before=g.size(), matched=g["matched"].sum(),
                            matched_cell_ok=g["matched_cell_ok"].sum()))
    gc = t.groupby(["rewarded", "subject"])
    cells = pd.DataFrame(dict(sessions=gc["ses_idx"].nunique(), sessions_ok=gc["ses_ok"].nunique()))
    return out.reset_index(), cells.reset_index()


def _wmean(x, w):
    return np.sum(x * w) / np.sum(w) if np.sum(w) > 0 else np.nan


def balance(t):
    """Per session x outcome cell (cells usable after matching only): high - low difference of
    each lick measure and of RPE, unweighted on all trials and weighted on matched trials, in
    units of the cell's pooled SD (lick measures) or raw (RPE). session -> mouse means."""
    rows = []
    for (rew, subj, ses), g in t[t["cell_ok"]].groupby(["rewarded", "subject", "ses_idx"]):
        hi, lo = g["rpe_bin"] == N_BINS - 1, g["rpe_bin"] == 0
        for m in LICK_MEASURES + [RPE_COL]:
            x = g[m].to_numpy(float)
            sd = np.std(x, ddof=1) if m != RPE_COL else 1.0
            if not sd > 0:
                continue
            before = (x[hi].mean() - x[lo].mean()) / sd
            w = g["w"].to_numpy()
            after = (_wmean(x[hi], w[hi]) - _wmean(x[lo], w[lo])) / sd
            rows.append(dict(rewarded=rew, subject=subj, ses_idx=ses, measure=m, before=before, after=after))
    d = pd.DataFrame(rows)
    mouse = d.groupby(["rewarded", "measure", "subject"])[["before", "after"]].mean().reset_index()
    summ = mouse.groupby(["rewarded", "measure"])[["before", "after"]].agg(["mean", "min", "max"])
    return d, mouse, summ


# --------------------------------------------------------------------------------------
# 4. responses
# --------------------------------------------------------------------------------------
def _slope(x, y, w=None):
    ok = np.isfinite(x) & np.isfinite(y)
    if w is not None:
        ok &= w > 0
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan
    w = np.ones(len(x)) if w is None else w[ok]
    xm, ym = _wmean(x, w), _wmean(y, w)
    return np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)


def response_terms(t, signals, keep, windows=WINDOWS, log=None):
    """Per site x session x outcome x window: RPE slope and high - low difference, unmatched
    (all trials of the cell) and matched (weights), on cells usable after matching."""
    log = [] if log is None else log
    cols = [f"{w}_bs" for w in windows]
    sg = signals.merge(keep, on=["ses_idx", "signal"])[["ses_idx", "trial", "region", "site", "signal"] + cols]
    _log_n(log, "signal rows of the selected (session, signal) pairs", sg.merge(
        t[["ses_idx", "subject"]].drop_duplicates(), on="ses_idx"))
    d = t[t["cell_ok"]][["subject", "ses_idx", "trial", "rewarded", RPE_COL, "rpe_bin", "w", "matched"]] \
        .merge(sg, on=["ses_idx", "trial"])
    me = d["region"] == "ME"
    d.loc[me, "site"] = d.loc[me, "subject"].astype(str) + "|" + d.loc[me, "signal"]
    _log_n(log, "trial x signal rows in usable cells", d, "site")
    rows = []
    for (reg, site, subj, ses, rew), g in d.groupby(["region", "site", "subject", "ses_idx", "rewarded"]):
        x = g[RPE_COL].to_numpy(float)
        w = g["w"].to_numpy(float)
        b = g["rpe_bin"].to_numpy()
        hi, lo = b == N_BINS - 1, b == 0
        for win, c in zip(windows, cols):
            y = g[c].to_numpy(float)
            f = np.isfinite(y)
            rows.append(dict(
                region=reg, site=site, subject=subj, ses_idx=ses, rewarded=rew, window=win,
                n_all=int(f.sum()), n_matched=int((f & (w > 0)).sum()),
                slope_unmatched=_slope(x, y), slope_matched=_slope(x, y, w),
                diff_unmatched=np.nanmean(y[hi]) - np.nanmean(y[lo]),
                diff_matched=_wmean(y[hi & f], w[hi & f]) - _wmean(y[lo & f], w[lo & f]),
                rpe_diff_unmatched=x[hi].mean() - x[lo].mean(),
                rpe_diff_matched=_wmean(x[hi], w[hi]) - _wmean(x[lo], w[lo])))
    return pd.DataFrame(rows)


TERM_COLS = ["slope_unmatched", "slope_matched", "diff_unmatched", "diff_matched"]


def summarise(sess):
    """session -> site -> mouse; Wilcoxon over mice of each term and of matched - unmatched."""
    s = sess.copy()
    s["slope_change"] = s["slope_matched"] - s["slope_unmatched"]
    s["diff_change"] = s["diff_matched"] - s["diff_unmatched"]
    cols = TERM_COLS + ["slope_change", "diff_change", "rpe_diff_unmatched", "rpe_diff_matched"]
    keys = ["region", "rewarded", "window"]
    site = s.groupby(keys + ["subject", "site"])[cols].mean()
    mouse = site.groupby(level=keys + ["subject"]).mean().reset_index()
    nses = s.groupby(keys)["ses_idx"].nunique()
    nsite = s.groupby(keys)["site"].nunique()
    rows = []
    for k, g in mouse.groupby(keys):
        for c in cols:
            m, p, n = st.wilcoxon_animals(g[c])
            rows.append(dict(zip(keys, k), term=c, mean=m, p=p, n_mice=n,
                             n_positive=int((g[c] > 0).sum()), n_sites=int(nsite[k]),
                             n_sessions=int(nses[k])))
    out = pd.DataFrame(rows)
    out["outcome"] = out["rewarded"].map(OUTCOMES)
    return site.reset_index(), mouse, out


def null_check(t, signals, keep, n_perm=3, seed=0, scheme=PRIMARY):
    """Matching on lick measures shuffled (jointly, as rows) within session x outcome: the
    matched - unmatched change this gives is what weighting alone does to the slopes.
    Returns the mouse-mean summary of each permutation, stacked."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_perm):
        p = t.copy()
        for _, idx in p.groupby(["ses_idx", "rewarded"]).groups.items():
            idx = np.asarray(idx)
            p.loc[idx, LICK_MEASURES] = p.loc[rng.permutation(idx), LICK_MEASURES].to_numpy()
        sess = response_terms(match(p, scheme), signals, keep)
        out.append(summarise(sess)[2].assign(perm=k))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------------------
# 5. traces (reads the session grid)
# --------------------------------------------------------------------------------------
def _trace_session(args):
    sel, data_dir, me_root, tsub, me_wanted = args
    rec = fsn.load_sessions(sel, [data_dir], fs=FS, window="stored", me_root=me_root if me_wanted else None,
                            camera="BottomCamera", me_norm=s4.ME_NORM, onset_fs=None,
                            trial_cols=fsn.TRIAL_COLS, verbose=False)[0]
    tsub = tsub.sort_values("trial")
    out_t, stops = tsub["outcome_t"].to_numpy(float), tsub["next_cue"].to_numpy(float)
    sigs = {cfg.fip_key(ch): rec["z"][ch] for ch in rec["channels"]}
    if me_wanted and rec.get("me_status") == "ok":
        sigs[ME_TRACE] = rec["me"]
    res = {}
    for name, x in sigs.items():
        res[name] = s4.peri(np.asarray(x, float), rec["t0"], rec["fs"], out_t, stops, LAGS)
    # lick rate (Hz) around the outcome, both spouts, cut at the next go cue
    lk = np.sort(rec["lick_events"]["timestamps"].to_numpy(float))
    edges = np.arange(LAGS[0], LAGS[-1] + LICK_RATE_BIN + 1e-9, LICK_RATE_BIN)
    lr = np.full((len(out_t), len(edges) - 1), np.nan)
    for i, (o, s) in enumerate(zip(out_t, stops)):
        rel = lk[(lk >= o + edges[0]) & (lk < o + edges[-1])] - o
        h = np.histogram(rel, edges)[0] / LICK_RATE_BIN
        h = h.astype(float)
        h[o + edges[1:] > s] = np.nan
        lr[i] = h
    return dict(ses_idx=rec["ses_idx"], trial=tsub["trial"].to_numpy(), sig=res, licks=lr,
                lick_lags=edges[:-1] + LICK_RATE_BIN / 2)


def traces(t, keep, table, data_dir=DATA_DIR, me_root=ME_ROOT, n_jobs=N_JOBS):
    """Per session x signal x outcome x RPE bin: mean trace unmatched and weighted-matched;
    lick rate likewise. Usable cells only. Returns a tidy DataFrame of traces."""
    tt = t[t["cell_ok"]].assign(outcome_t=t["outcome"])
    jobs = []
    for ses, g in tt.groupby("ses_idx"):
        sel = table[table["ses_idx"] == ses][["ses_idx", "subject_id", "channel"]]
        me_wanted = bool(((keep["ses_idx"] == ses) & (keep["signal"] == ME_TRACE)).any())
        jobs.append((sel, data_dir, me_root, g[["trial", "outcome_t", "next_cue"]], me_wanted))
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_trace_session, jobs))
    kp = keep.groupby("ses_idx")["signal"].agg(set).to_dict()
    rows = []
    for r in res:
        g = tt[tt["ses_idx"] == r["ses_idx"]].set_index("trial").loc[r["trial"]]
        subj = g["subject"].iloc[0]
        items = [(n, m) for n, m in r["sig"].items() if n in kp.get(r["ses_idx"], set())]
        items.append(("licks", r["licks"]))
        for name, m in items:
            for rew in (True, False):
                for b in range(N_BINS):
                    s = (g["rewarded"].to_numpy() == rew) & (g["rpe_bin"].to_numpy() == b)
                    if not s.any():
                        continue
                    w = g["w"].to_numpy()[s]
                    mm = m[s]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        un = np.nanmean(mm, 0)
                        ww = np.where(np.isfinite(mm), w[:, None], 0)
                        ma = np.nansum(mm * w[:, None], 0) / ww.sum(0)
                    rows.append(dict(subject=subj, ses_idx=r["ses_idx"], signal=name, rewarded=rew,
                                     rpe_bin=b, unmatched=un, matched=ma))
    d = pd.DataFrame(rows)
    d["region"] = [("licks" if s == "licks" else s4.region_of(s)) for s in d["signal"]]
    d["site"] = [s if s == "licks" else (f"{sb}|{s}" if s == ME_TRACE else cfg.site_id(sb, s))
                 for sb, s in zip(d["subject"], d["signal"])]
    return d, res[0]["lick_lags"] if res else None


def trace_means(tr):
    """session -> site -> mouse mean traces. Returns dict[(region, rewarded, bin, kind)] -> mice x lags."""
    out = {}
    for (reg, rew, b), g in tr.groupby(["region", "rewarded", "rpe_bin"]):
        for kind in ("unmatched", "matched"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                site = g.groupby(["subject", "site"])[kind].apply(lambda s: np.nanmean(np.stack(s), 0))
                mouse = site.groupby(level=0).apply(lambda s: np.nanmean(np.stack(s), 0))
            out[(reg, rew, b, kind)] = (list(mouse.index), np.stack(mouse.to_numpy()))
    return out


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig_raw(t, mouse, out):
    """(a) lick measures by RPE bin within outcome: pooled distributions and per-mouse means."""
    fig, axes = plt.subplots(4, len(LICK_MEASURES), figsize=(3.2 * len(LICK_MEASURES), 11))
    xl = {"licks_0_2s": (0, 16), "licks_to_next_cue": (0, 40), "bout_licks": (0, 30), "bout_duration": (0, 5)}
    for j, m in enumerate(LICK_MEASURES):
        for i, rew in enumerate((False, True)):
            ax = axes[2 * i, j]
            g = t[t["rewarded"] == rew]
            lo, hi = xl[m]
            disc = m != "bout_duration"
            if rew is False and m == "bout_duration":
                hi = 1.5
            if rew is False and m != "bout_duration":
                hi = hi // 2
            bins = np.arange(lo - 0.5, hi + 1.5, 1) if disc else np.linspace(lo, hi, 40)
            for b in range(N_BINS):
                v = g.loc[g["rpe_bin"] == b, m]
                ax.hist(np.clip(v, lo, hi), bins, density=True, histtype="step", lw=1.3,
                        color=BIN_COLOR[BIN_LABELS[b]], label=f"RPE {BIN_LABELS[b]}")
            ax.set_title(f"{OUTCOMES[rew]}: {m}", fontsize=9)
            ax.set_ylabel("density (trials pooled)")
            _style(ax)
            ax = axes[2 * i + 1, j]
            mm = mouse[mouse["rewarded"] == rew].pivot(index="subject", columns="rpe_bin", values=m)
            for subj, row in mm.iterrows():
                ax.plot(range(N_BINS), row.to_numpy(), "-o", color="0.6", ms=3, lw=0.8)
            ax.plot(range(N_BINS), mm.mean().to_numpy(), "-o", color="k", lw=2)
            ax.set_xticks(range(N_BINS), [f"RPE {b}" for b in BIN_LABELS])
            ax.set_ylabel(f"{m} (mouse mean)")
            ax.set_title(f"{OUTCOMES[rew]}: per mouse (n={len(mm)})", fontsize=9)
            _style(ax)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Lick measures by RPE tercile within outcome (kept trials, matching set)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_balance(bal_mouse, surv, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, rew in enumerate((False, True)):
        ax = axes[i]
        g = bal_mouse[bal_mouse["rewarded"] == rew]
        ms = LICK_MEASURES + [RPE_COL]
        for j, m in enumerate(ms):
            h = g[g["measure"] == m]
            ax.scatter(np.full(len(h), j - 0.12), h["before"], color="0.5", s=12)
            ax.scatter(np.full(len(h), j + 0.12), h["after"], color="k", s=12)
            for b, a in zip(h["before"], h["after"]):
                ax.plot([j - 0.12, j + 0.12], [b, a], color="0.8", lw=0.6)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(ms)), [m.replace("_", "\n", 1) for m in ms], fontsize=8)
        ax.set_ylabel("high − low RPE bin\n(lick: cell SDs; RPE: raw)")
        ax.set_title(f"{OUTCOMES[rew]}: balance per mouse\n(grey before, black after matching)", fontsize=9)
        _style(ax)
    ax = axes[2]
    s = surv.groupby(["rewarded", "rpe_bin"])[["before", "matched_cell_ok"]].sum()
    x = np.arange(N_BINS)
    for k, rew in enumerate((False, True)):
        frac = (s.loc[rew, "matched_cell_ok"] / s.loc[rew, "before"]).to_numpy()
        ax.bar(x + (k - 0.5) * 0.38, frac, 0.36, color="#E69F00" if rew else "0.55", label=OUTCOMES[rew])
    ax.set_xticks(x, [f"RPE {b}" for b in BIN_LABELS])
    ax.set_ylabel("fraction of trials kept by matching")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_terms(mouse, summ, term, out, title):
    """Per region x outcome: unmatched vs matched per mouse, by window."""
    fig, axes = plt.subplots(2, len(REGIONS), figsize=(3.6 * len(REGIONS), 7), sharey=False)
    for i, rew in enumerate((False, True)):
        for j, reg in enumerate(REGIONS):
            ax = axes[i, j]
            g = mouse[(mouse["region"] == reg) & (mouse["rewarded"] == rew)]
            for k, w in enumerate(WINDOWS):
                h = g[g["window"] == w]
                a, b = h[f"{term}_unmatched"].to_numpy(), h[f"{term}_matched"].to_numpy()
                for u, v in zip(a, b):
                    ax.plot([k - 0.15, k + 0.15], [u, v], color="0.75", lw=0.6)
                ax.scatter(np.full(len(a), k - 0.15), a, s=10, color="0.55")
                ax.scatter(np.full(len(b), k + 0.15), b, s=10, color=REGION_COLOR[reg])
                for x0, col in ((k - 0.15, f"{term}_unmatched"), (k + 0.15, f"{term}_matched")):
                    r = summ[(summ.region == reg) & (summ.rewarded == rew) & (summ.window == w) & (summ.term == col)]
                    if len(r):
                        ax.plot([x0 - 0.1, x0 + 0.1], [r["mean"].iloc[0]] * 2, color="k", lw=2)
                        ax.text(x0, ax.get_ylim()[1] if False else np.nanmax(np.r_[a, b, 0]) * 1.05,
                                st.stars(r["p"].iloc[0]), ha="center", fontsize=6)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(len(WINDOWS)), [WINDOW_LABEL[w].replace(" ", "\n", 1) for w in WINDOWS], fontsize=7)
            n = g["subject"].nunique()
            ax.set_title(f"{REGION_LABEL[reg]}, {OUTCOMES[rew]} (n={n} mice)", fontsize=9)
            _style(ax)
        axes[i, 0].set_ylabel(title)
    fig.suptitle(f"{title}: unmatched (grey) vs lick-matched (colour), mouse means; bar = mean, stars = Wilcoxon vs 0",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_traces(tm, lick_lags, out, kind="matched"):
    fig, axes = plt.subplots(2, len(REGIONS) + 1, figsize=(3.4 * (len(REGIONS) + 1), 6.5))
    for i, rew in enumerate((False, True)):
        for j, reg in enumerate(REGIONS + ["licks"]):
            ax = axes[i, j]
            x = lick_lags if reg == "licks" else LAGS
            for b in range(N_BINS):
                key = (reg, rew, b, kind)
                if key not in tm:
                    continue
                subj, arr = tm[key]
                m, se, _ = st.mean_sem(arr)
                c = BIN_COLOR[BIN_LABELS[b]]
                ax.plot(x, m, color=c, lw=1.3, label=f"RPE {BIN_LABELS[b]}")
                ax.fill_between(x, m - se, m + se, color=c, alpha=0.25, lw=0)
                if reg != "licks" and kind == "matched":
                    su, au = tm[(reg, rew, b, "unmatched")]
                    ax.plot(x, np.nanmean(au, 0), color=c, lw=0.8, ls=":")
            ax.axvline(0, color="k", lw=0.5)
            ttl = "lick rate (Hz)" if reg == "licks" else REGION_LABEL[reg]
            n = len(tm.get((reg, rew, 0, kind), ([], None))[0])
            ax.set_title(f"{ttl}, {OUTCOMES[rew]} (n={n} mice)", fontsize=9)
            ax.set_xlabel("s from outcome")
            _style(ax)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Outcome-aligned traces by RPE tercile, {kind} trials (solid; dotted = unmatched mean); "
                 "mean ± SEM over mice", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# run / main
# --------------------------------------------------------------------------------------
def run(data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR, do_traces=False, log=None):
    log = [] if log is None else log
    table = session_table_from_asset(data_dir)
    keep, sites = select(table, me_root, log=log)
    poor = poor_fit_sessions(data_dir, log)
    trials, signals = s4.load(table_dir)
    log.append(("== matching set (sessions with any kept site)", np.nan, np.nan))
    t = trial_set(trials, keep["ses_idx"].unique(), poor, log)
    t = add_rpe_bins(t)
    raw_mouse, raw_rho, raw_summary = raw_licks(t)
    res = dict(keep=keep, sites=sites, trials=t, raw_mouse=raw_mouse, raw_rho=raw_rho,
               raw_summary=raw_summary, log=log)
    for scheme in SCHEMES:
        tm_ = match(t, scheme)
        surv, cells = survival(tm_)
        bal, bal_mouse, bal_summ = balance(tm_)
        lg = []
        sess = response_terms(tm_, signals, keep, log=lg if scheme == PRIMARY else None)
        site, mouse, summ = summarise(sess)
        res[scheme] = dict(trials=tm_, survival=surv, cells=cells, balance=bal, balance_mouse=bal_mouse,
                           balance_summary=bal_summ, sessions=sess, sites=site, mouse=mouse, summary=summ)
        if scheme == PRIMARY:
            log.extend(lg)
    res["null"] = null_check(t, signals, keep)
    if do_traces:
        tr, lick_lags = traces(res[PRIMARY]["trials"], keep, table, data_dir, me_root)
        res["traces"] = tr
        res["trace_means"] = trace_means(tr)
        res["lick_lags"] = lick_lags
    return res


def main(data_dir=DATA_DIR, me_root=ME_ROOT, out_dir="/root/capsule/scratch/dane", table_dir=TABLE_DIR,
         do_traces=False):
    out = os.path.join(out_dir, "m10")
    os.makedirs(out, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = run(data_dir, me_root, table_dir, do_traces)
    print_log(res["log"])
    pd.DataFrame(res["log"], columns=["step", "N", "animals"]).to_csv(f"{out}/log.csv", index=False)
    res["raw_mouse"].to_csv(f"{out}/raw_licks_by_bin_mouse.csv", index=False)
    res["raw_summary"].to_csv(f"{out}/raw_lick_rpe_rho.csv", index=False)
    for scheme in SCHEMES:
        r = res[scheme]
        for k in ("survival", "cells", "balance_mouse", "sessions", "mouse", "summary"):
            r[k].to_csv(f"{out}/{scheme}_{k}.csv", index=False)
    res["null"].to_csv(f"{out}/{PRIMARY}_null_shuffled_licks_summary.csv", index=False)
    fig_raw(res["trials"], res["raw_mouse"], f"{out}/m10_a_raw_licks_by_rpe.png")
    r = res[PRIMARY]
    fig_balance(r["balance_mouse"], r["survival"], f"{out}/m10_b_balance.png")
    fig_terms(r["mouse"], r["summary"], "slope", f"{out}/m10_c_rpe_slope.png", "RPE slope (z / RPE)")
    fig_terms(r["mouse"], r["summary"], "diff", f"{out}/m10_c_high_minus_low.png", "high − low RPE bin (z)")
    rc = res["coarse"]
    fig_terms(rc["mouse"], rc["summary"], "slope", f"{out}/m10_c_rpe_slope_coarse.png",
              "RPE slope (z / RPE), coarse CEM")
    if do_traces:
        fig_traces(res["trace_means"], res["lick_lags"], f"{out}/m10_d_traces_matched.png", "matched")
        pd.to_pickle(res["traces"], f"{out}/traces.pkl")
    pd.to_pickle({k: v for k, v in res.items() if k not in ("traces", "trace_means")}, f"{out}/res.pkl")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--me-root", default=ME_ROOT)
    ap.add_argument("--out-dir", default="/root/capsule/scratch/dane")
    ap.add_argument("--table-dir", default=TABLE_DIR)
    ap.add_argument("--traces", action="store_true")
    a = ap.parse_args()
    main(a.data_dir, a.me_root, a.out_dir, a.table_dir, a.traces)
