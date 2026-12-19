"""Regret licks, workstream C (work in progress): the RAW DA and NE evidence around regret licks, with controls.

Question 3 of the regret-lick job, raw part (no regression model of the traces). A *regret lick* is the first lick on
the spout NOT chosen after an unrewarded choice, before the next go cue (``shared.regret_events``). Matt's prediction:
DA (dLight, ``latNAcc``) or NE (GCaMP in LC axons, ``PL``) shows a very large negative RPE around regret licks. The
measures and the criteria were fixed in section 0 of ``docs/dane_results/regret_licks_report.md`` before any neural data
were drawn; this file implements them as written.

Sections (each returns tidy DataFrames and does no plotting)
-----------------------------------------------------------
``section_counts``         n at every filter per signal; latencies of the regret licks that enter, per mouse.
``section_outcome``        outcome-aligned traces (time from the choice lick, -2 to +8 s): success, failure without any
                           other-spout lick, failure with a regret lick by latency bin; lick rates and ME; single-trial
                           matrices for heat maps; the per-mouse omission dip (section 6) from the same matrices.
``section_lick``           lick-aligned (time from the first other-spout lick, -2 to +3 s): R+ against matched R- at a
                           pseudo-event at the same latency L (sections 3 and 5: on failures, and on successes), the
                           pre-lick difference (section 7) on the same pairs, matching balance and coverage.
``section_same_spout``     section 4: chosen-spout licks at the same latency on failure trials without an other-spout
                           lick up to L + 1 s.
``mouse_summary``          session -> site -> mouse means and the tests across mice.

Data rules: 20 Hz z-scored traces exactly as recorded (no smoothing, filtering or interpolation; NaN stays NaN and is
left out of every mean); every trial is cut (NaN) at its next go cue; lick rates per 50 ms bin centred on the 20 Hz
lags, kept licks of the identity rule, the choice lick itself not counted.

``main(out_dir)`` writes tables, PNG figures (``fig/``) and ``settings.json``.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pickle
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from shared import config as cfg
from shared import regret_events as rev
from shared import stats as sst
from shared import style as sty

OUT_DIR = os.path.join(rev._paths.SCRATCH, "neural")
CACHE_NAME = "traces_cache.pkl"

#: colours: signals from shared.style; groups (Okabe-Ito)
COLOR = {"success": "#E69F00", "none": "#7f7f7f", "R+": None, "R-": "#7f7f7f", "S": "#009E73",
         "ME": "#333333", "lick_chosen": "#333333", "lick_other": "#009E73"}
BIN_COLORS = ["#440154", "#31688e", "#35b779", "#b8a000"]
SIGNAL_NAME = {"latNAcc": "DA latNAcc", "PL": "NE PL", "medNAcc": "DA medNAcc"}


def _excl(defn: rev.RegretDefinition) -> rev.RegretDefinition:
    """The 'any other-spout lick' definition used to EXCLUDE comparison trials: any kept other-spout lick of the
    same identity rule (single contacts included, any period, any latency)."""
    return rev.RegretDefinition(name=f"exclusion_{defn.rule}", rule=defn.rule)


@dataclass(frozen=True)
class NeuralSettings:
    """Every analytic choice of workstream C.

    Attributes
    ----------
    trial_rule : TrialSetRule
        Failure / success sets (default: auto-water trials and the trial after one out; reward-delay sessions out).
    regret : RegretDefinition
        The event lick (default: first kept other-spout lick, default identity rule, any latency before the cue).
    variants : tuple of (str, RegretDefinition)
        Headline variants of the event definition (two or more other-spout licks; strict identity rule).
    sensitivity_rule : TrialSetRule
        Trial sets with auto water put back (headline numbers only).
    early_max_s : float
        Early = L < early_max_s; late = L >= early_max_s. 1.0 s: fixed by the behavioural workstream (the hazard of
        a first other-spout lick after failures is ~10x that after successes at 0.3-0.5 s and back to the success
        level at 1.0 s); the provisional 1.5 s is kept as a sensitivity value.
    sensitivity_early_max_s : tuple
        Other early/late boundaries run for the headline numbers only.
    signals, supp_signals : tuple of str
        Primary regions (DA latNAcc, NE PL) and the supplementary one (DA medNAcc).
    min_sessions : int
        Sessions a site (mouse, channel) needs (signal-only rule, every session with the channel counts).
    outcome_lags_s, lick_lags_s : tuple
        (start, stop) of the outcome-aligned (from the choice lick) and lick-aligned views, s.
    windows : dict
        Lick-aligned windows, s from the (pseudo-)event: before and after (report section 0).
    after_margin_s : float
        R+ needs the next go cue later than L + margin; R- needs no other-spout lick and no go cue before L + margin.
    rpe_col, rpe_bins : str, int
        Matching on the model's RPE: rank bins within session x outcome (``RPE_earned`` = -Q_chosen after a failure,
        so this is matching on the chosen value too). Poor-fit sessions (RPE NaN) drop out of the full match.
    time_bins : int
        Time in session: ``trial_frac`` cut in this many equal parts.
    match_prev : bool
        Match on the previous responded trial's outcome (``prev1_rewarded``; NaN its own level).
    same_tol_s : float
        Same-spout control: a chosen-spout lick within this of L.
    latency_edges_s : tuple
        Outcome-aligned latency bins (edges from the pooled failure regret-lick latencies: quartiles 0.32 and 0.52 s,
        rounded, plus the early/late boundary of 1.0 s).
    baseline_s : tuple
        Pre-outcome level (``shared.trial_table.BASELINE_PREOUTCOME``, s from the choice lick).
    dip_search_s, dip_width_s : tuple, float
        Omission dip: the most negative window of this width starting within the search range, chosen on the
        across-mouse mean trace.
    pre_lick_start_s, pre_lick_long_s : float
        Section 7: mean over [start, L) from the choice lick; the "long" subset has L > pre_lick_long_s.
    prelick_matchings : tuple
        Matchings for which section 7 is computed (the full match, as the brief defines it).
    lick_rule : str
        Identity rule of the lick-rate traces.
    min_coverage : float
        A window value needs this share of its intended samples present.
    n_heatmap_sites : int
        Sites per signal in the single-trial heat maps (those with the most regret trials).
    ci : float
        Interval across mice (t-based on the mouse values).
    """
    trial_rule: rev.TrialSetRule = field(default_factory=rev.TrialSetRule)
    regret: rev.RegretDefinition = field(default_factory=lambda: rev.RegretDefinition(name="any"))
    variants: tuple = (("min2", rev.RegretDefinition(name="min2", min_other_licks=2)),
                       ("strict", rev.RegretDefinition(name="strict", rule="strict")))
    sensitivity_rule: rev.TrialSetRule = field(
        default_factory=lambda: rev.TrialSetRule(auto_water="include", after_auto_water="include"))
    early_max_s: float = 1.0
    sensitivity_early_max_s: tuple = (1.5,)
    signals: tuple = ("latNAcc", "PL")
    supp_signals: tuple = ("medNAcc",)
    min_sessions: int = cfg.MIN_SESSIONS
    outcome_lags_s: tuple = (-2.0, 8.0)
    lick_lags_s: tuple = (-2.0, 3.0)
    windows: tuple = (("before", -0.5, 0.0), ("after", 0.0, 1.0))
    after_margin_s: float = 1.0
    rpe_col: str = "RPE_earned"
    rpe_bins: int = 3
    time_bins: int = 3
    match_prev: bool = True
    same_tol_s: float = 0.05
    latency_edges_s: tuple = (0.0, 0.3, 0.5, 1.0, np.inf)
    baseline_s: tuple = (-0.2, 0.0)
    dip_search_s: tuple = (0.0, 2.5)
    dip_width_s: float = 0.5
    pre_lick_start_s: float = 0.2
    pre_lick_long_s: float = 1.0
    prelick_matchings: tuple = ("full",)
    lick_rule: str = "default"
    min_coverage: float = cfg.MIN_WINDOW_COVERAGE
    n_heatmap_sites: int = 3
    ci: float = 0.95
    fs: float = 20.0


CLASSES = ("early", "late", "all")


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------
def select_sites(index: pd.DataFrame, s: NeuralSettings) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sites (mouse, channel) with at least ``min_sessions`` sessions, counted on every session record with the
    channel (signal-only rule; the same count as ``shared.sites.select_sites_with_me(need_me=False)``).

    Returns
    -------
    sites : DataFrame  ``subject, channel, region, n_sessions, kept``
    counts : DataFrame  ``region, step, sessions, sites, mice``
    """
    rows = [(r.ses_idx, str(r.subject), c) for r in index.itertuples() for c in r.channels.split(";") if c]
    tab = pd.DataFrame(rows, columns=["ses_idx", "subject", "channel"])
    tab["region"] = [cfg.region_of(c) for c in tab["channel"]]
    sites = tab.groupby(["subject", "channel", "region"])["ses_idx"].nunique().rename("n_sessions").reset_index()
    sites["kept"] = sites["n_sessions"] >= s.min_sessions
    cnt = []
    for reg in s.signals + s.supp_signals:
        a = tab[tab.region == reg]
        k = a.merge(sites[sites.kept][["subject", "channel"]], on=["subject", "channel"])
        sa, sk = sites[sites.region == reg], sites[(sites.region == reg) & sites.kept]
        cnt += [dict(region=reg, step="records with the channel", sessions=a.ses_idx.nunique(), sites=len(sa),
                     mice=sa.subject.nunique()),
                dict(region=reg, step=f"sites with >= {s.min_sessions} sessions", sessions=k.ses_idx.nunique(),
                     sites=len(sk), mice=sk.subject.nunique())]
    return sites, pd.DataFrame(cnt)


def load_traces(index: pd.DataFrame, cache_dir: str = OUT_DIR, rebuild: bool = False) -> Dict[str, dict]:
    """Every session's z-scored channels and bottom-camera ME (float32, 20 Hz grid ``t0 + i / fs``), read once from
    the record cache and kept in one pickle under ``cache_dir`` (no copy is changed; NaN stays NaN)."""
    path = os.path.join(cache_dir, CACHE_NAME)
    if os.path.exists(path) and not rebuild:
        with open(path, "rb") as fh:
            store = pickle.load(fh)
        if set(store) == set(index["ses_idx"]):
            return store
    store = {}
    for ses in index["ses_idx"]:
        r = rev.load_record(ses, check=False)
        if r["me"] is not None and len(r["me"]) != r["n"]:
            raise ValueError(f"{ses}: ME length {len(r['me'])} != n {r['n']}")
        store[ses] = dict(subject=str(r["subject"]), t0=float(r["t0"]), fs=float(r["fs"]), n=int(r["n"]),
                          z={c: np.asarray(v, np.float32) for c, v in r["z"].items()},
                          me=None if r["me"] is None else np.asarray(r["me"], np.float32))
    os.makedirs(cache_dir, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(store, fh, protocol=4)
    os.replace(tmp, path)
    return store


def load_inputs(s: NeuralSettings = NeuralSettings(), cache_dir: str = OUT_DIR) -> dict:
    """Event and lick tables (``rev.load_tables``), the record index, the sites and the trace store."""
    tabs = rev.load_tables(which=("trials", "licks"))
    index = rev.records_index()
    sites, site_counts = select_sites(index, s)
    traces = load_traces(index, cache_dir)
    licks = tabs["licks"]
    return dict(trials=tabs["trials"], licks=licks, index=index, sites=sites, site_counts=site_counts,
                traces=traces, lick_times=_lick_times(licks, s.lick_rule))


def _lick_times(licks: pd.DataFrame, rule: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Per session: sorted kept (``rule``) non-choice lick times on the left and on the right spout."""
    m = licks[f"kept_{rule}"].to_numpy(bool) & ~licks["is_choice_lick"].to_numpy(bool)
    l = licks.loc[m, ["ses_idx", "time", "spout"]]
    out = {}
    for ses, g in l.groupby("ses_idx", sort=False):
        t, sp = g["time"].to_numpy(), g["spout"].to_numpy()
        out[ses] = (np.sort(t[sp == 0]), np.sort(t[sp == 1]))
    return out


def trial_frame(inp: dict, s: NeuralSettings, defn: Optional[rev.RegretDefinition] = None,
                rule: Optional[rev.TrialSetRule] = None) -> pd.DataFrame:
    """Failure and success trials with the event lick of ``defn``, the exclusion latency (any other-spout lick, same
    identity rule) and the matching variables.

    Columns added: ``outcome`` (failure / success), ``t_choice`` (choice lick, s), ``L`` (event latency, NaN if none),
    ``t_event``, ``n_other_before``, ``anyL`` (first kept other-spout lick of any kind, inf if none), ``rpe_bin``
    (-1 where the RPE is NaN), ``prev`` (-1 for NaN), ``tbin``.
    """
    defn = s.regret if defn is None else defn
    rule = s.trial_rule if rule is None else rule
    trials, licks = inp["trials"], inp["licks"]
    sets = rev.trial_sets(trials, rule)
    ev = rev.first_other_lick(trials, licks, defn, spout="other")
    ex = rev.first_other_lick(trials, licks, _excl(defn), spout="other")
    keep = (sets["failure"] | sets["success"]).to_numpy()
    cols = ["subject", "ses_idx", "trial", "choice", "choice_lick_time", "choice_time", "go_cue", "next_cue",
            "censor_s", "trial_frac", "prev1_rewarded", s.rpe_col, "Q_chosen", "poor_model_fit", "me_bottom_ok",
            "has_PL", "has_latNAcc", "has_medNAcc", "n_chosen", "n_other"]
    tf = trials.loc[keep, cols].copy()
    tf["subject"] = tf["subject"].astype(str)
    tf["outcome"] = np.where(sets.loc[keep, "failure"], "failure", "success")
    tf["t_choice"] = tf["choice_lick_time"].fillna(tf["choice_time"])
    tf["L"] = ev.loc[keep, "event_lat"].to_numpy()
    tf["t_event"] = ev.loc[keep, "event_time"].to_numpy()
    tf["n_other_before"] = ev.loc[keep, "n_other_before"].to_numpy()
    tf["anyL"] = ex.loc[keep, "event_lat"].fillna(np.inf).to_numpy()
    rpe = tf[s.rpe_col].where(~tf["poor_model_fit"].astype(bool))
    r = rpe.groupby([tf["ses_idx"], tf["outcome"]]).rank(method="first")
    n = rpe.groupby([tf["ses_idx"], tf["outcome"]]).transform("count")
    tf["rpe_bin"] = np.where(rpe.notna(), np.minimum((s.rpe_bins * (r - 1) // n.clip(lower=1)), s.rpe_bins - 1),
                             -1).astype(int)
    tf["prev"] = tf["prev1_rewarded"].fillna(-1).astype(int)
    tf["tbin"] = np.minimum((tf["trial_frac"].to_numpy(float) * s.time_bins).astype(int), s.time_bins - 1)
    return tf.reset_index(drop=True)


def _cls_mask(L: np.ndarray, cls: str, s: NeuralSettings) -> np.ndarray:
    L = np.asarray(L, float)
    if cls == "early":
        return np.isfinite(L) & (L < s.early_max_s)
    if cls == "late":
        return np.isfinite(L) & (L >= s.early_max_s)
    return np.isfinite(L)


def _lags(a: float, b: float, fs: float) -> np.ndarray:
    return np.round(np.arange(int(round(a * fs)), int(round(b * fs)) + 1) / fs, 6)


# --------------------------------------------------------------------------------------
# per-session matrices
# --------------------------------------------------------------------------------------
def _sources(sd: dict, ses: str, kept_channels: Dict[str, List[str]], me_ok: bool) -> List[str]:
    src = [c for c in kept_channels.get(ses, []) if c in sd["z"]]
    if me_ok and sd["me"] is not None:
        src.append("ME")
    return src + ["lick_chosen", "lick_other"]


def matrix(sd: dict, lick_t: Tuple[np.ndarray, np.ndarray], source: str, times, lags, stops, choice,
           starts=None) -> np.ndarray:
    """Events x lags of ``source`` around ``times`` (nearest sample, no interpolation), NaN at or after ``stops`` and
    before ``starts``. ``source``: a channel, ``"ME"``, ``"lick_chosen"`` / ``"lick_other"`` (kept licks per bin of
    1 / fs centred on each lag, Hz, relative to each trial's ``choice``; choice licks not counted; a bin not wholly inside
    [starts, stops) is NaN)."""
    times = np.asarray(times, float)
    stops = np.asarray(stops, float)
    if source.startswith("lick_"):
        fs = sd["fs"]
        half = 0.5 / fs
        edges_rel = np.r_[lags - half, lags[-1] + half]
        side = np.asarray(choice, int) if source == "lick_chosen" else 1 - np.asarray(choice, int)
        out = np.zeros((len(times), len(lags)))
        for sp in (0, 1):
            sel = side == sp
            if sel.any():
                idx = np.searchsorted(lick_t[sp], times[sel, None] + edges_rel[None, :], "left")
                out[sel] = np.diff(idx, axis=1)
        out *= fs
        # a bin is missing unless it lies wholly in [starts, stops): no lick after the stop (e.g. the event lick
        # itself when the stop is the lick) can enter through the bin's half-width
        tt = times[:, None] + lags[None, :]
        out[tt + half > stops[:, None]] = np.nan
        if starts is not None:
            out[tt - half < np.asarray(starts, float)[:, None]] = np.nan
        return out
    x = sd["me"] if source == "ME" else sd["z"][source]
    return rev.peri_event(x, sd["t0"], sd["fs"], times, lags, stops=stops, starts=starts)


def win_mean(m: np.ndarray, lags: np.ndarray, a: float, b: float, intended: np.ndarray, min_cov: float) -> np.ndarray:
    """Mean of ``m`` over lags in [a, b) over the present samples; NaN unless at least ``min_cov`` of the intended
    samples (``intended``: events x lags, bool) are present. Also returns nothing else: coverage is the caller's."""
    sel = (lags >= a - 1e-9) & (lags < b - 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmean(m[:, sel], axis=1)
    n_int = intended[:, sel].sum(1)
    n_fin = np.isfinite(m[:, sel]).sum(1)
    return np.where((n_int > 0) & (n_fin >= min_cov * n_int), out, np.nan)


def _nanmean0(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m, axis=0), np.isfinite(m).sum(0)


def _group_mean(m: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    """Row means of ``m`` within each group id 0..n_groups-1 (NaN-aware)."""
    fin = np.isfinite(m)
    sm = np.zeros((n_groups, m.shape[1]))
    ct = np.zeros((n_groups, m.shape[1]))
    np.add.at(sm, group, np.where(fin, m, 0.0))
    np.add.at(ct, group, fin)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ct > 0, sm / ct, np.nan)


# --------------------------------------------------------------------------------------
# section 1: counts and latencies
# --------------------------------------------------------------------------------------
def _panel_sessions(inp: dict, region: str) -> set:
    sites = inp["sites"]
    k = sites[(sites.region == region) & sites.kept]
    keys = set(zip(k.subject, k.channel))
    out = set()
    for r in inp["index"].itertuples():
        if any((str(r.subject), c) in keys for c in r.channels.split(";")):
            out.add(r.ses_idx)
    return out


def _kept_channels(inp: dict, regions: Sequence[str]) -> Dict[str, List[str]]:
    sites = inp["sites"]
    k = sites[sites.region.isin(regions) & sites.kept]
    keys = set(zip(k.subject, k.channel))
    return {r.ses_idx: [c for c in r.channels.split(";") if (str(r.subject), c) in keys]
            for r in inp["index"].itertuples()}


def section_counts(inp: dict, tf: pd.DataFrame, s: NeuralSettings) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """n at every filter per signal, and the latency distribution of the entering regret licks per mouse.

    Returns
    -------
    counts : DataFrame  ``region, step, sessions, mice, trials``
    latencies : DataFrame  ``region, subject, cls, n, q10, q25, q50, q75, q90`` of L of the R+ trials that enter
    """
    rows = []

    def add(reg, step, d):
        rows.append(dict(region=reg, step=step, sessions=d.ses_idx.nunique(), mice=d.subject.nunique(), trials=len(d)))

    tr = inp["trials"]
    add("all", "answered trials (event table)", tr)
    add("all", "failure (trial rule)", tf[tf.outcome == "failure"])
    add("all", "success (trial rule)", tf[tf.outcome == "success"])
    lat = []
    for reg in s.signals + s.supp_signals:
        for r in inp["site_counts"][inp["site_counts"].region == reg].itertuples():
            rows.append(dict(region=reg, step=r.step + " (sites: %d)" % r.sites, sessions=r.sessions, mice=r.mice,
                             trials=np.nan))
        ps = _panel_sessions(inp, reg)
        f = tf[(tf.outcome == "failure") & tf.ses_idx.isin(ps)]
        add(reg, "failures in sessions with a kept site", f)
        add(reg, "  of which with model RPE (full match possible)", f[f.rpe_bin >= 0])
        add(reg, "  of which with usable bottom-camera ME", f[f.me_bottom_ok.astype(bool)])
        add(reg, "failures without any other-spout lick before the cue", f[~np.isfinite(f.anyL)])
        for cls in CLASSES:
            rp = f[_cls_mask(f.L, cls, s)]
            add(reg, f"R+ {cls}: failure with event lick", rp)
            ok = rp[rp.censor_s > rp.L + s.after_margin_s]
            add(reg, f"R+ {cls}: next cue later than L + {s.after_margin_s:g} s", ok)
            for subj, g in ok.groupby("subject"):
                q = np.quantile(g.L, [0.1, 0.25, 0.5, 0.75, 0.9])
                lat.append(dict(region=reg, subject=subj, cls=cls, n=len(g), q10=q[0], q25=q[1], q50=q[2],
                                q75=q[3], q90=q[4]))
        sc = tf[(tf.outcome == "success") & tf.ses_idx.isin(ps)]
        add(reg, "successes in sessions with a kept site", sc)
        for cls in CLASSES:
            rp = sc[_cls_mask(sc.L, cls, s)]
            add(reg, f"success with other-spout lick {cls}", rp[rp.censor_s > rp.L + s.after_margin_s])
    return pd.DataFrame(rows), pd.DataFrame(lat)


# --------------------------------------------------------------------------------------
# section 2 (and 6): outcome-aligned view, heat maps, omission dip
# --------------------------------------------------------------------------------------
def section_outcome(inp: dict, tf: pd.DataFrame, s: NeuralSettings, regions: Sequence[str]) -> dict:
    """Outcome-aligned session means (time from the choice lick) per group and source, the per-trial pre-outcome
    baseline-subtracted failure-without-other-lick trace (omission dip), and single-trial matrices of the regret
    trials of the heat-map sites.

    Groups: ``success``; ``none`` (failure, no kept other-spout lick before the next cue); ``bin<k>`` (failure with
    the event lick at latency in [edge_k, edge_k+1)).

    Returns
    -------
    dict with ``traces`` (rows: ses_idx, subject, source, group, n_trials, mean_lat, trace, n_lag), ``dip_traces``
    (same, group ``none_bl``: baseline subtracted), ``heat`` ({site: DataFrame of trials with ``L`` and ``trace``}).
    """
    lags = _lags(*s.outcome_lags_s, s.fs)
    kc = _kept_channels(inp, regions)
    edges = np.asarray(s.latency_edges_s, float)
    rows, dip_rows = [], []
    heat_sites = _heat_sites(inp, tf, s, regions)
    heat = {k: [] for k in heat_sites}
    for ses, g in tf.groupby("ses_idx", sort=False):
        if not kc.get(ses):
            continue
        sd = inp["traces"][ses]
        lt = inp["lick_times"].get(ses, (np.array([]), np.array([])))
        f = g.outcome.to_numpy() == "failure"
        L = g.L.to_numpy()
        groups = {"success": ~f, "none": f & ~np.isfinite(g.anyL.to_numpy())}
        for k in range(len(edges) - 1):
            groups[f"bin{k}"] = f & np.isfinite(L) & (L >= edges[k]) & (L < edges[k + 1])
        me_ok = bool(g.me_bottom_ok.iloc[0])
        for src in _sources(sd, ses, kc, me_ok):
            m = matrix(sd, lt, src, g.t_choice.to_numpy(), lags, g.next_cue.to_numpy(), g.choice.to_numpy())
            for name, msk in groups.items():
                if msk.sum() == 0:
                    continue
                mu, nl = _nanmean0(m[msk])
                rows.append(dict(ses_idx=ses, subject=sd["subject"], source=src, group=name, n_trials=int(msk.sum()),
                                 mean_lat=float(np.nanmean(L[msk])) if name.startswith("bin") else np.nan,
                                 trace=mu.astype(np.float32), n_lag=nl.astype(np.int32)))
            if not src.startswith("lick_") and groups["none"].any():
                inten = np.isfinite(g.t_choice.to_numpy())[:, None] & np.ones((len(g), len(lags)), bool)
                bl = win_mean(m, lags, *s.baseline_s, inten, s.min_coverage)
                mb = m - bl[:, None]
                mu, nl = _nanmean0(mb[groups["none"]])
                dip_rows.append(dict(ses_idx=ses, subject=sd["subject"], source=src, group="none_bl",
                                     n_trials=int(groups["none"].sum()), trace=mu.astype(np.float32),
                                     n_lag=nl.astype(np.int32)))
            site = f"{sd['subject']}|{src}"
            if site in heat:
                sel = f & np.isfinite(L)
                heat[site].append(pd.DataFrame(dict(ses_idx=ses, trial=g.trial.to_numpy()[sel], L=L[sel],
                                                    trace=list(m[sel].astype(np.float32)))))
    heat = {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in heat.items()}
    return dict(lags=lags, traces=pd.DataFrame(rows), dip_traces=pd.DataFrame(dip_rows), heat=heat)


def _heat_sites(inp: dict, tf: pd.DataFrame, s: NeuralSettings, regions: Sequence[str]) -> List[str]:
    """``n_heatmap_sites`` sites per region with the most failure trials with an event lick."""
    out = []
    rp = tf[(tf.outcome == "failure") & np.isfinite(tf.L)]
    per_ses = rp.groupby("ses_idx").size()
    sites = inp["sites"]
    for reg in regions:
        k = sites[(sites.region == reg) & sites.kept]
        sc = []
        for r in k.itertuples():
            ses = [x.ses_idx for x in inp["index"].itertuples()
                   if str(x.subject) == r.subject and r.channel in x.channels.split(";")]
            sc.append((int(per_ses.reindex(ses).fillna(0).sum()), f"{r.subject}|{r.channel}"))
        sc.sort(reverse=True)
        chosen, mice = [], set()
        for n, site in sc:
            if site.split("|")[0] not in mice:
                chosen.append(site)
                mice.add(site.split("|")[0])
            if len(chosen) == s.n_heatmap_sites:
                break
        out += chosen
    return out


def omission_dip(dip_traces: pd.DataFrame, lags: np.ndarray, inp: dict, s: NeuralSettings,
                 regions: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Section 6: per mouse and signal, the mean unrewarded response below the pre-outcome level.

    The window (``dip_width_s`` wide, starting in ``dip_search_s``) is chosen on the across-mouse mean trace of the
    failure trials without an other-spout lick (baseline-subtracted per trial); each mouse's dip is its mean in that
    window (``dip``); ``dip_own`` is the most negative window of the mouse's own trace (alternative).

    Returns
    -------
    dips : DataFrame  ``region, subject, dip, dip_own, win_start, win_stop``
    mouse_traces : DataFrame  ``region, subject, lag, value``
    """
    rows, tr_rows = [], []
    w = int(round(s.dip_width_s * s.fs))
    starts = np.where((lags >= s.dip_search_s[0] - 1e-9) & (lags <= s.dip_search_s[1] + 1e-9))[0]
    for reg in regions:
        mt = _mouse_traces(dip_traces, reg, inp, source_kind="signal")
        if mt.empty:
            continue
        M = np.stack(mt.trace.to_numpy())
        grand, _ = _nanmean0(M)
        vals = [np.nanmean(grand[i:i + w]) for i in starts]
        i0 = starts[int(np.nanargmin(vals))]
        for subj, tr in zip(mt.subject, M):
            own = [np.nanmean(tr[i:i + w]) for i in starts]
            rows.append(dict(region=reg, subject=subj, dip=float(np.nanmean(tr[i0:i0 + w])), dip_own=float(np.nanmin(own)),
                             win_start=float(lags[i0]), win_stop=float(lags[i0] + s.dip_width_s)))
            tr_rows += [dict(region=reg, subject=subj, lag=float(l), value=float(v)) for l, v in zip(lags, tr)]
    return pd.DataFrame(rows), pd.DataFrame(tr_rows)


# --------------------------------------------------------------------------------------
# sections 3, 5, 7: lick-aligned R+ against matched R- at the same latency
# --------------------------------------------------------------------------------------
def _candidates(g: pd.DataFrame, i: int, L: float, s: NeuralSettings, full: bool) -> np.ndarray:
    """Comparison trials (positions in ``g``) for the R+ trial at position ``i`` with latency ``L``: same session and
    outcome, no kept other-spout lick and no go cue before L + margin; with ``full``, the same RPE bin (finite),
    previous outcome and time-in-session bin."""
    m = (g.anyL.to_numpy() >= L + s.after_margin_s) & (g.censor_s.to_numpy() >= L + s.after_margin_s)
    m[i] = False
    if full:
        rb = g.rpe_bin.to_numpy()
        if rb[i] < 0:
            return np.array([], int)
        m &= (rb == rb[i]) & (g.tbin.to_numpy() == g.tbin.to_numpy()[i])
        if s.match_prev:
            m &= g.prev.to_numpy() == g.prev.to_numpy()[i]
    return np.where(m)[0]


def section_lick(inp: dict, tf: pd.DataFrame, s: NeuralSettings, regions: Sequence[str],
                 outcome: str = "failure", matchings: Sequence[str] = ("full", "latency"),
                 keep_traces: bool = True) -> dict:
    """Lick-aligned R+ against matched R- (pseudo-event at the same latency L from the choice lick), per class and
    matching, for every source; and the section-7 pre-lick difference on the same pairs.

    For each R+ trial (``outcome`` trial with an event lick at L, next cue later than L + margin) the R- trace is the
    mean over its comparison trials (:func:`_candidates`), each aligned at its own choice lick + L. Per-trial window
    values: ``before`` / ``after`` (``windows``), ``before_postchoice`` (the before window with samples before each
    trial's choice lick removed, on both R+ and R-; ``n_samples`` gives how many remain), ``prelick`` (outcome-aligned,
    mean over [pre_lick_start_s, L) from the choice lick, both trials cut at choice + L).

    Returns
    -------
    dict with ``traces`` (session means: ses_idx, subject, source, cls, matching, kind in R+ / R- / diff, n_trials,
    trace, n_lag), ``windows`` (per trial: ses_idx, subject, source, cls, matching, window, rplus, rminus, diff,
    n_samples, L), ``pairs`` (per R+ trial: n candidates per matching) and ``balance`` (per R+ trial: matching
    variables of R+ and the weighted mean of its comparison trials).
    """
    lags = _lags(*s.lick_lags_s, s.fs)
    kc = _kept_channels(inp, regions)
    trace_rows, win_rows, pair_rows, bal_rows = [], [], [], []
    T = tf[tf.outcome == outcome]
    for ses, g in T.groupby("ses_idx", sort=False):
        if not kc.get(ses):
            continue
        g = g.reset_index(drop=True)
        sd = inp["traces"][ses]
        lt = inp["lick_times"].get(ses, (np.array([]), np.array([])))
        L = g.L.to_numpy()
        rp = np.where(np.isfinite(L) & (g.censor_s.to_numpy() > L + s.after_margin_s))[0]
        if len(rp) == 0:
            continue
        cand = {mt: [_candidates(g, i, L[i], s, mt == "full") for i in rp] for mt in matchings}
        for k, i in enumerate(rp):
            pair_rows.append(dict(ses_idx=ses, subject=sd["subject"], trial=int(g.trial[i]), L=L[i],
                                  **{f"n_{mt}": len(cand[mt][k]) for mt in matchings}))
            for mt in matchings:
                c = cand[mt][k]
                bal_rows.append(dict(ses_idx=ses, subject=sd["subject"], trial=int(g.trial[i]), L=L[i], matching=mt,
                                     n_cand=len(c), rpe_rplus=g[s.rpe_col][i], prev_rplus=g.prev1_rewarded[i],
                                     frac_rplus=g.trial_frac[i],
                                     rpe_rminus=np.nanmean(g[s.rpe_col].to_numpy()[c]) if len(c) else np.nan,
                                     prev_rminus=np.nanmean(g.prev1_rewarded.to_numpy()[c]) if len(c) else np.nan,
                                     frac_rminus=np.nanmean(g.trial_frac.to_numpy()[c]) if len(c) else np.nan))
        tc, nc, t_ev = g.t_choice.to_numpy(), g.next_cue.to_numpy(), g.t_choice.to_numpy() + L
        me_ok = bool(g.me_bottom_ok.iloc[0])
        Lmax = np.nanmax(L[rp])
        pre_lags = _lags(0.0, Lmax + 1.0 / s.fs, s.fs)
        for src in _sources(sd, ses, kc, me_ok):
            ch = g.choice.to_numpy()
            A = matrix(sd, lt, src, t_ev[rp], lags, nc[rp], ch[rp])
            Apre = matrix(sd, lt, src, tc[rp], pre_lags, np.minimum(nc[rp], t_ev[rp]), ch[rp])
            for mt in matchings:
                has = np.array([len(c) > 0 for c in cand[mt]])
                if not has.any():
                    continue
                ii = np.concatenate([np.full(len(c), k) for k, c in enumerate(cand[mt])]).astype(int)
                jj = np.concatenate(cand[mt]).astype(int)
                Lp = L[rp][ii]
                B = matrix(sd, lt, src, tc[jj] + Lp, lags, nc[jj], ch[jj])
                Bm = _group_mean(B, ii, len(rp))
                do_pre = mt in s.prelick_matchings
                if do_pre:
                    Bpre = matrix(sd, lt, src, tc[jj], pre_lags, np.minimum(nc[jj], tc[jj] + Lp), ch[jj])
                    Bpre_m = _group_mean(Bpre, ii, len(rp))
                for cls in CLASSES:
                    sel = has & _cls_mask(L[rp], cls, s)
                    if not sel.any():
                        continue
                    D = A[sel] - Bm[sel]
                    if keep_traces:
                        for kind, X in (("R+", A[sel]), ("R-", Bm[sel]), ("diff", D)):
                            mu, nl = _nanmean0(X)
                            trace_rows.append(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                   matching=mt, kind=kind, n_trials=int(sel.sum()),
                                                   trace=mu.astype(np.float32), n_lag=nl.astype(np.int32)))
                    Ls = L[rp][sel]
                    full_int = np.ones((sel.sum(), len(lags)), bool)
                    post_int = lags[None, :] >= -Ls[:, None] - 1e-9
                    for wname, a, b in s.windows:
                        va = win_mean(A[sel], lags, a, b, full_int, s.min_coverage)
                        vb = win_mean(Bm[sel], lags, a, b, full_int, s.min_coverage)
                        win_rows.append(pd.DataFrame(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                          matching=mt, window=wname, rplus=va, rminus=vb,
                                                          diff=va - vb, n_samples=np.nan, L=Ls)))
                        if wname == "before":
                            Am, Bmm = A[sel].copy(), Bm[sel].copy()
                            Am[~post_int], Bmm[~post_int] = np.nan, np.nan
                            va = win_mean(Am, lags, a, b, post_int, s.min_coverage)
                            vb = win_mean(Bmm, lags, a, b, post_int, s.min_coverage)
                            nsamp = (post_int & (lags[None, :] >= a - 1e-9) & (lags[None, :] < b - 1e-9)).sum(1)
                            win_rows.append(pd.DataFrame(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                              matching=mt, window="before_postchoice", rplus=va,
                                                              rminus=vb, diff=va - vb, n_samples=nsamp, L=Ls)))
                    # section 7: outcome-aligned, [pre_lick_start, L) from the choice lick, both cut at choice + L
                    if not do_pre:
                        continue
                    pint = (pre_lags[None, :] >= s.pre_lick_start_s - 1e-9) & (pre_lags[None, :] < Ls[:, None] - 1e-9)
                    Ap, Bp = Apre[sel].copy(), Bpre_m[sel].copy()
                    Ap[~pint], Bp[~pint] = np.nan, np.nan
                    va = win_mean(Ap, pre_lags, s.pre_lick_start_s, np.inf, pint, s.min_coverage)
                    vb = win_mean(Bp, pre_lags, s.pre_lick_start_s, np.inf, pint, s.min_coverage)
                    win_rows.append(pd.DataFrame(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                      matching=mt, window="prelick", rplus=va, rminus=vb,
                                                      diff=va - vb, n_samples=pint.sum(1), L=Ls)))
    return dict(lags=lags, traces=pd.DataFrame(trace_rows),
                windows=pd.concat(win_rows, ignore_index=True) if win_rows else pd.DataFrame(),
                pairs=pd.DataFrame(pair_rows), balance=pd.DataFrame(bal_rows))


# --------------------------------------------------------------------------------------
# section 4: same-spout licks at the same latency
# --------------------------------------------------------------------------------------
def _chosen_lats(inp: dict, rule: str) -> Dict[Tuple[str, int], np.ndarray]:
    """Sorted latencies (s from the choice lick) of kept chosen-spout licks, choice lick excluded, per trial."""
    l = inp["licks"]
    m = (l[f"kept_{rule}"].to_numpy(bool) & ~l["is_choice_lick"].to_numpy(bool) & l["trial"].notna().to_numpy()
         & l["same_spout"].fillna(False).to_numpy(bool))
    d = l.loc[m, ["ses_idx", "trial", "t_from_choice"]]
    return {(k[0], int(k[1])): np.sort(v.to_numpy()) for k, v in d.groupby(["ses_idx", "trial"])["t_from_choice"]}


def section_same_spout(inp: dict, tf: pd.DataFrame, s: NeuralSettings, regions: Sequence[str]) -> dict:
    """Section 4. For each R+ failure trial (latency L), control trials S: failure trials of the same session with no
    kept other-spout lick and no go cue before L + margin and a kept chosen-spout lick (not the choice lick) within
    ``same_tol_s`` of L; each S is aligned to that lick (the one nearest L). R- is the full-matched pseudo-event
    (:func:`_candidates`). Per R+ trial with at least one S: R+ - S, S - R- (where R- exists) and R+ - R- on the same
    trials.

    Returns
    -------
    dict with ``traces`` (session means per kind R+ / S / R- / R+-S / S-R- / R+-R-), ``windows`` (per trial),
    ``found`` (per R+ trial: n_S, n_Rminus).
    """
    lags = _lags(*s.lick_lags_s, s.fs)
    kc = _kept_channels(inp, regions)
    cl = _chosen_lats(inp, s.regret.rule)
    trace_rows, win_rows, found = [], [], []
    T = tf[tf.outcome == "failure"]
    for ses, g in T.groupby("ses_idx", sort=False):
        if not kc.get(ses):
            continue
        g = g.reset_index(drop=True)
        sd = inp["traces"][ses]
        lt = inp["lick_times"].get(ses, (np.array([]), np.array([])))
        L = g.L.to_numpy()
        rp = np.where(np.isfinite(L) & (g.censor_s.to_numpy() > L + s.after_margin_s))[0]
        if len(rp) == 0:
            continue
        lat_list = [cl.get((ses, int(t)), np.array([])) for t in g.trial]
        S_i, S_j, S_t, R_i, R_j = [], [], [], [], []
        for k, i in enumerate(rp):
            c = _candidates(g, i, L[i], s, full=False)
            ns = 0
            for j in c:
                la = lat_list[j]
                if len(la) == 0:
                    continue
                q = la[np.argmin(np.abs(la - L[i]))]
                if abs(q - L[i]) <= s.same_tol_s:
                    S_i.append(k); S_j.append(j); S_t.append(g.t_choice[j] + q); ns += 1
            cf = _candidates(g, i, L[i], s, full=True)
            R_i += [k] * len(cf); R_j += list(cf)
            found.append(dict(ses_idx=ses, subject=sd["subject"], trial=int(g.trial[i]), L=L[i], n_S=ns,
                              n_Rminus=len(cf)))
        if not S_i:
            continue
        S_i, S_j, S_t = np.array(S_i), np.array(S_j), np.array(S_t)
        R_i, R_j = np.array(R_i, int), np.array(R_j, int)
        tc, nc, ch = g.t_choice.to_numpy(), g.next_cue.to_numpy(), g.choice.to_numpy()
        hasS = np.bincount(S_i, minlength=len(rp)) > 0
        hasR = np.bincount(R_i, minlength=len(rp)) > 0 if len(R_i) else np.zeros(len(rp), bool)
        for src in _sources(sd, ses, kc, bool(g.me_bottom_ok.iloc[0])):
            A = matrix(sd, lt, src, tc[rp] + L[rp], lags, nc[rp], ch[rp])
            Sm = _group_mean(matrix(sd, lt, src, S_t, lags, nc[S_j], ch[S_j]), S_i, len(rp))
            Rm = (_group_mean(matrix(sd, lt, src, tc[R_j] + L[rp][R_i], lags, nc[R_j], ch[R_j]), R_i, len(rp))
                  if len(R_i) else np.full_like(A, np.nan))
            for cls in CLASSES:
                sel = hasS & _cls_mask(L[rp], cls, s)
                if not sel.any():
                    continue
                kinds = {"R+": A[sel], "S": Sm[sel], "R-": Rm[sel], "R+-S": A[sel] - Sm[sel],
                         "S-R-": Sm[sel] - Rm[sel], "R+-R-": A[sel] - Rm[sel]}
                for kind, X in kinds.items():
                    mu, nl = _nanmean0(X)
                    trace_rows.append(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls, kind=kind,
                                           n_trials=int(sel.sum()), n_with_rminus=int((sel & hasR).sum()),
                                           trace=mu.astype(np.float32), n_lag=nl.astype(np.int32)))
                full_int = np.ones((sel.sum(), len(lags)), bool)
                for wname, a, b in s.windows:
                    va, vs, vr = (win_mean(X, lags, a, b, full_int, s.min_coverage) for X in (A[sel], Sm[sel], Rm[sel]))
                    win_rows.append(pd.DataFrame(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                      window=wname, rplus=va, same=vs, rminus=vr,
                                                      rplus_minus_same=va - vs, same_minus_rminus=vs - vr,
                                                      rplus_minus_rminus=va - vr, L=L[rp][sel])))
    return dict(lags=lags, traces=pd.DataFrame(trace_rows),
                windows=pd.concat(win_rows, ignore_index=True) if win_rows else pd.DataFrame(),
                found=pd.DataFrame(found))


# --------------------------------------------------------------------------------------
# session -> site -> mouse, and tests
# --------------------------------------------------------------------------------------
def _is_signal(src: str) -> bool:
    return not (src == "ME" or src.startswith("lick_"))


def _region_rows(df: pd.DataFrame, region: str, inp: dict) -> pd.DataFrame:
    """Rows of ``df`` belonging to the panel of ``region``: its kept channels, plus ME / lick rows of the sessions
    with a kept site of the region."""
    ps = _panel_sessions(inp, region)
    sig = df.source.map(lambda c: _is_signal(c) and cfg.region_of(c) == region)
    other = ~df.source.map(_is_signal) & df.ses_idx.isin(ps)
    return df[sig | other]


def _mouse_traces(df: pd.DataFrame, region: str, inp: dict, source_kind: str = "signal",
                  by: Sequence[str] = ()) -> pd.DataFrame:
    """Session-mean traces -> site (mouse, channel) -> mouse, for the signal of ``region`` (``source_kind="signal"``)
    or for ``"ME"`` / ``"lick_chosen"`` / ``"lick_other"`` on the region's sessions. Returns ``by + subject, trace,
    n_sessions``."""
    d = _region_rows(df, region, inp)
    d = d[d.source.map(_is_signal)] if source_kind == "signal" else d[d.source == source_kind]
    if d.empty:
        return pd.DataFrame()
    rows = []
    for key, g in d.groupby(list(by) + ["subject"], sort=True):
        key = key if isinstance(key, tuple) else (key,)
        site_tr = [_nanmean0(np.stack(gs.trace.to_numpy()))[0] for _, gs in g.groupby("source")]
        tr, _ = _nanmean0(np.stack(site_tr))
        rows.append(dict(zip(list(by) + ["subject"], key), trace=tr, n_sessions=g.ses_idx.nunique()))
    return pd.DataFrame(rows)


def _mouse_values(win: pd.DataFrame, region: str, inp: dict, value: str, by: Sequence[str],
                  source_kind: str = "signal") -> pd.DataFrame:
    """Per-trial window values -> session -> site -> mouse means (``by + subject, value, n_trials, n_sessions``)."""
    d = _region_rows(win, region, inp)
    d = d[d.source.map(_is_signal)] if source_kind == "signal" else d[d.source == source_kind]
    if d.empty:
        return pd.DataFrame()
    keys = list(by)
    sess = d.groupby(keys + ["subject", "source", "ses_idx"])[value].agg(["mean", "count"]).reset_index()
    sess = sess[sess["count"] > 0]
    site = sess.groupby(keys + ["subject", "source"]).agg(v=("mean", "mean"), n_trials=("count", "sum"),
                                                          n_sessions=("ses_idx", "nunique")).reset_index()
    mouse = site.groupby(keys + ["subject"]).agg(value=("v", "mean"), n_trials=("n_trials", "sum"),
                                                 n_sessions=("n_sessions", "max")).reset_index()
    return mouse


def mouse_test(v: np.ndarray, ci: float = 0.95) -> dict:
    """Mean, t-interval, Wilcoxon signed-rank p against 0 and mice negative / n over the finite mouse values."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    mean, p, _ = sst.wilcoxon_animals(v)
    if n >= 2:
        h = stats.t.ppf(0.5 + ci / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    else:
        h = np.nan
    return dict(n_mice=n, mean=mean, ci_lo=mean - h, ci_hi=mean + h, p=p, n_neg=int((v < 0).sum()))


def summarize(mouse: pd.DataFrame, by: Sequence[str], dips: Optional[pd.DataFrame] = None,
              ci: float = 0.95) -> pd.DataFrame:
    """Tests across mice per ``by`` group; with ``dips`` (``region, subject, dip``) also the mean value as a fraction
    of the mean dip of the same mice and the median of the per-mouse fractions."""
    rows = []
    for key, g in mouse.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key), **mouse_test(g["value"].to_numpy(), ci))
        if dips is not None and "region" in by:
            dd = dips[dips.region == r["region"]].set_index("subject")["dip"]
            gg = g[np.isfinite(g["value"])]
            d = dd.reindex(gg.subject).to_numpy()
            ok = np.isfinite(d)
            r["dip_mean_same_mice"] = float(np.mean(d[ok])) if ok.any() else np.nan
            r["frac_of_dip"] = float(np.mean(gg["value"].to_numpy()[ok]) / np.mean(d[ok])) if ok.any() else np.nan
            r["frac_of_dip_median_mouse"] = float(np.median(gg["value"].to_numpy()[ok] / d[ok])) if ok.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def lick_summary(lk: dict, inp: dict, s: NeuralSettings, regions: Sequence[str], dips: pd.DataFrame,
                 extra: Optional[dict] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Mouse values and tests of the lick-aligned windows for every region and source kind."""
    mice, summ = [], []
    w = lk["windows"]
    if w.empty:
        return pd.DataFrame(), pd.DataFrame()
    for reg in regions:
        for kind in ("signal", "ME", "lick_chosen", "lick_other"):
            for val in ("diff", "rplus", "rminus"):
                m = _mouse_values(w, reg, inp, val, ["cls", "matching", "window"], kind)
                if m.empty:
                    continue
                m = m.assign(region=reg, source_kind=kind, quantity=val, **(extra or {}))
                mice.append(m)
                summ.append(summarize(m, ["region", "source_kind", "quantity", "cls", "matching", "window"],
                                      dips if kind == "signal" and val == "diff" else None, s.ci)
                            .assign(**(extra or {})))
    return pd.concat(mice, ignore_index=True), pd.concat(summ, ignore_index=True)


def latency_movement(out: dict, inp: dict, s: NeuralSettings, regions: Sequence[str]) -> pd.DataFrame:
    """Does a feature move with the latency bin in the outcome-aligned view? For each bin, the mouse-mean trace of
    (bin - failure without other-spout lick); the most negative and most positive 0.5 s window between 0 and 8 s and
    its start time, on the across-mouse mean and per mouse; the bin's mean lick latency. Descriptive only."""
    lags = out["lags"]
    tr = out["traces"]
    rows = []
    w = int(round(0.5 * s.fs))
    starts = np.where((lags >= 0) & (lags <= lags[-1] - 0.5 + 1e-9))[0]
    for reg in regions:
        base = _mouse_traces(tr[tr.group == "none"], reg, inp).set_index("subject")
        for k in range(len(s.latency_edges_s) - 1):
            b = tr[tr.group == f"bin{k}"]
            mb = _mouse_traces(b, reg, inp)
            if mb.empty:
                continue
            lat = _region_rows(b, reg, inp)
            mean_lat = np.average(lat.mean_lat, weights=lat.n_trials)
            diffs = []
            for subj, t in zip(mb.subject, mb.trace):
                if subj in base.index:
                    diffs.append((subj, t - base.loc[subj, "trace"]))
            for subj, d in [("mean", _nanmean0(np.stack([d for _, d in diffs]))[0])] + diffs:
                vals = np.array([np.nanmean(d[i:i + w]) for i in starts])
                rows.append(dict(region=reg, bin=k, lo=s.latency_edges_s[k], hi=s.latency_edges_s[k + 1],
                                 mean_lat=mean_lat, subject=subj, min_val=np.nanmin(vals),
                                 min_t=lags[starts[np.nanargmin(vals)]], max_val=np.nanmax(vals),
                                 max_t=lags[starts[np.nanargmax(vals)]], n_mice=len(diffs)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# plots (each takes the tables; ax=None makes a figure)
# --------------------------------------------------------------------------------------
def _ax(ax):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3))
    return ax


def _band(ax, lags, M, color, label, lw=1.3):
    """Mean across mice with +/- SEM across mice."""
    if len(M) == 0:
        return
    m, se, n = sst.mean_sem(np.stack(M))
    ax.plot(lags, m, color=color, lw=lw, label=label)
    ax.fill_between(lags, m - se, m + se, color=color, alpha=0.2, lw=0)


def _sig_color(reg):
    return sty.region_color[reg]


def _ylabel(kind):
    return {"signal": "z", "ME": "ME (floor/SD)", "lick_chosen": "chosen-spout licks (Hz)",
            "lick_other": "other-spout licks (Hz)"}[kind]


def plot_outcome(out: dict, inp: dict, s: NeuralSettings, regions: Sequence[str], fig=None):
    """Section 2: outcome-aligned traces by group, with lick rates and ME (rows) for each region (columns)."""
    import matplotlib.pyplot as plt
    kinds = ["signal", "lick_chosen", "lick_other", "ME"]
    fig, axes = plt.subplots(len(kinds), len(regions), figsize=(5.5 * len(regions), 2.6 * len(kinds)), sharex=True,
                             squeeze=False)
    lags, tr = out["lags"], out["traces"]
    nb = len(s.latency_edges_s) - 1
    groups = [("success", COLOR["success"], "success"), ("none", COLOR["none"], "failure, no other-spout lick")]
    groups += [(f"bin{k}", BIN_COLORS[k], f"failure, regret lick {s.latency_edges_s[k]:g}-{s.latency_edges_s[k+1]:g} s")
               for k in range(nb)]
    for c, reg in enumerate(regions):
        for r, kind in enumerate(kinds):
            ax = axes[r, c]
            for gname, col, lab in groups:
                mt = _mouse_traces(tr[tr.group == gname], reg, inp, kind)
                if mt.empty:
                    continue
                _band(ax, lags, list(mt.trace), col, f"{lab} ({len(mt)} mice)")
                if gname.startswith("bin"):
                    sub = _region_rows(tr[tr.group == gname], reg, inp)
                    ml = np.average(sub.mean_lat, weights=sub.n_trials)
                    ax.axvline(ml, color=col, ls=":", lw=1)
            ax.axvline(0, color="k", lw=0.6)
            ax.set_ylabel(_ylabel(kind))
            if r == 0:
                ax.set_title(f"{SIGNAL_NAME[reg]}: from the choice lick")
            if r == len(kinds) - 1:
                ax.set_xlabel("time from choice lick (s)")
            if r == 0 and c == 0:
                ax.legend(fontsize=6, loc="lower right")
    fig.suptitle("Outcome-aligned: dotted lines = mean regret-lick time of each latency bin; mean +/- SEM across mice",
                 fontsize=9)
    fig.tight_layout()
    return fig


def plot_heatmaps(out: dict, s: NeuralSettings):
    """Single-trial heat maps (failure trials with a regret lick, sorted by latency; the lick marked white)."""
    import matplotlib.pyplot as plt
    heat = {k: v for k, v in out["heat"].items() if len(v)}
    fig, axes = plt.subplots(1, max(len(heat), 1), figsize=(3.2 * max(len(heat), 1), 4.5), squeeze=False)
    lags = out["lags"]
    for ax, (site, d) in zip(axes[0], heat.items()):
        d = d.sort_values("L")
        M = np.stack(d.trace.to_numpy())
        im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest",
                       extent=[lags[0] - 0.025, lags[-1] + 0.025, len(M), 0])
        ax.plot(np.clip(d.L.to_numpy(), None, lags[-1]), np.arange(len(M)) + 0.5, ".", color="w", ms=1)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(f"{site}\n{len(M)} regret trials", fontsize=7)
        ax.set_xlabel("time from choice lick (s)")
    axes[0, 0].set_ylabel("trial (sorted by regret-lick latency)")
    fig.colorbar(im, ax=axes[0, -1], label="z (as recorded)")
    fig.suptitle("Single trials as recorded (no smoothing); white = first other-spout lick; NaN after next cue",
                 fontsize=9)
    fig.tight_layout()
    return fig


def plot_lick_aligned(lk: dict, inp: dict, s: NeuralSettings, regions: Sequence[str], matching: str = "full",
                      title: str = ""):
    """Sections 3 / 5: R+ and matched R- and their difference (mean +/- SEM across mice), with lick rates and ME,
    for each class (column groups) and region."""
    import matplotlib.pyplot as plt
    kinds = ["signal", "diff", "lick_chosen", "lick_other", "ME"]
    cols = [(reg, cls) for reg in regions for cls in CLASSES]
    fig, axes = plt.subplots(len(kinds), len(cols), figsize=(3.0 * len(cols), 2.2 * len(kinds)), sharex=True,
                             squeeze=False)
    lags, tr = lk["lags"], lk["traces"]
    tr = tr[tr.matching == matching]
    for c, (reg, cls) in enumerate(cols):
        t = tr[tr.cls == cls]
        for r, kind in enumerate(kinds):
            ax = axes[r, c]
            if kind == "diff":
                mt = _mouse_traces(t[t.kind == "diff"], reg, inp, "signal")
                if not mt.empty:
                    _band(ax, lags, list(mt.trace), _sig_color(reg), f"R+ - R- ({len(mt)} mice)")
                    for x in mt.trace:
                        ax.plot(lags, x, color=_sig_color(reg), lw=0.3, alpha=0.4)
                ax.axhline(0, color="k", lw=0.5)
                for _, a, b in s.windows:
                    ax.axvspan(a, b, color="k", alpha=0.05)
                ax.set_ylabel("R+ - R- (z)")
            else:
                for kk, col in (("R+", _sig_color(reg) if kind == "signal" else COLOR.get(kind, "k")),
                                ("R-", "#9e9e9e")):
                    mt = _mouse_traces(t[t.kind == kk], reg, inp, kind)
                    if not mt.empty:
                        _band(ax, lags, list(mt.trace), col, f"{kk} ({len(mt)} mice)")
                ax.set_ylabel(_ylabel(kind))
            ax.axvline(0, color="k", lw=0.6)
            if r == 0:
                rr = _region_rows(t[t.kind == "R+"], reg, inp)
                n = int(rr[rr.source.map(_is_signal)].n_trials.sum())
                ax.set_title(f"{SIGNAL_NAME[reg]}, {cls}\n(site x R+ trials {n})", fontsize=8)
                ax.legend(fontsize=6)
            if r == len(kinds) - 1:
                ax.set_xlabel("time from other-spout lick (s)")
    fig.suptitle(title or f"Lick-aligned: R+ vs R- matched ({matching}); mean +/- SEM across mice", fontsize=9)
    fig.tight_layout()
    return fig


def plot_windows(summ_mouse: pd.DataFrame, regions: Sequence[str], panels: Sequence[Tuple[str, dict]], title: str):
    """Per-mouse window values (dots) with the across-mouse mean and 95 % interval, one row per region and one group
    of points per (panel label, filter)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(regions), 1, figsize=(max(6, 0.55 * len(panels) + 2), 2.8 * len(regions)),
                             squeeze=False)
    for r, reg in enumerate(regions):
        ax = axes[r, 0]
        for x, (lab, flt) in enumerate(panels):
            d = summ_mouse[summ_mouse.region == reg]
            for k, v in flt.items():
                d = d[d[k] == v]
            v = d["value"].to_numpy(float)
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            jit = (np.random.default_rng(x).random(len(v)) - 0.5) * 0.25
            ax.plot(x + jit, v, "o", ms=3, color=_sig_color(reg), alpha=0.6)
            t = mouse_test(v)
            ax.errorbar(x + 0.3, t["mean"], yerr=[[t["mean"] - t["ci_lo"]], [t["ci_hi"] - t["mean"]]], fmt="s",
                        color="k", ms=4, capsize=2)
            ax.text(x, ax.get_ylim()[1] if False else np.nanmax(v), f"p={t['p']:.2g}\n{t['n_neg']}/{t['n_mice']} neg",
                    fontsize=5, ha="center", va="bottom")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(panels)))
        ax.set_xticklabels([p[0] for p in panels], rotation=60, ha="right", fontsize=6)
        ax.set_ylabel(f"{SIGNAL_NAME[reg]} (z)")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


def plot_same_spout(ss: dict, inp: dict, s: NeuralSettings, regions: Sequence[str]):
    """Section 4: R+ (regret lick), S (chosen-spout lick at the same latency), R- (pseudo-event), and lick rates."""
    import matplotlib.pyplot as plt
    kinds = ["signal", "lick_chosen", "lick_other", "ME"]
    cols = [(reg, cls) for reg in regions for cls in CLASSES]
    fig, axes = plt.subplots(len(kinds), len(cols), figsize=(3.0 * len(cols), 2.2 * len(kinds)), sharex=True,
                             squeeze=False)
    lags, tr = ss["lags"], ss["traces"]
    for c, (reg, cls) in enumerate(cols):
        t = tr[tr.cls == cls]
        for r, kind in enumerate(kinds):
            ax = axes[r, c]
            for kk, col in (("R+", _sig_color(reg) if kind == "signal" else "k"), ("S", COLOR["S"]),
                            ("R-", "#9e9e9e")):
                mt = _mouse_traces(t[t.kind == kk], reg, inp, kind)
                if not mt.empty:
                    _band(ax, lags, list(mt.trace), col, f"{kk} ({len(mt)} mice)")
            ax.axvline(0, color="k", lw=0.6)
            ax.set_ylabel(_ylabel(kind))
            if r == 0:
                ax.set_title(f"{SIGNAL_NAME[reg]}, {cls}", fontsize=8)
                ax.legend(fontsize=6)
            if r == len(kinds) - 1:
                ax.set_xlabel("time from lick / pseudo-event (s)")
    fig.suptitle(f"Same-spout control: S = chosen-spout lick within {s.same_tol_s * 1000:.0f} ms of L on failures "
                 f"without other-spout lick to L+{s.after_margin_s:g} s", fontsize=9)
    fig.tight_layout()
    return fig


def plot_dip(dips: pd.DataFrame, dip_tr: pd.DataFrame, regions: Sequence[str]):
    """Section 6: baseline-subtracted failure (no other-spout lick) trace per mouse, the chosen window, the dips."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2 * len(regions), figsize=(4 * len(regions) * 2, 3), squeeze=False)
    for c, reg in enumerate(regions):
        ax = axes[0, 2 * c]
        d = dip_tr[dip_tr.region == reg]
        piv = d.pivot(index="subject", columns="lag", values="value")
        for _, row in piv.iterrows():
            ax.plot(piv.columns, row.to_numpy(), color=_sig_color(reg), lw=0.4, alpha=0.5)
        ax.plot(piv.columns, piv.mean().to_numpy(), color="k", lw=1.5)
        dd = dips[dips.region == reg]
        if len(dd):
            ax.axvspan(dd.win_start.iloc[0], dd.win_stop.iloc[0], color="k", alpha=0.1)
        ax.axvline(0, color="k", lw=0.5); ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("time from choice lick (s)"); ax.set_ylabel("z - pre-outcome level")
        ax.set_title(f"{SIGNAL_NAME[reg]}: failures without other-spout lick ({len(piv)} mice)", fontsize=8)
        ax2 = axes[0, 2 * c + 1]
        ax2.plot(np.zeros(len(dd)), dd.dip, "o", color=_sig_color(reg))
        ax2.plot(np.ones(len(dd)), dd.dip_own, "o", color="#9e9e9e")
        ax2.set_xticks([0, 1]); ax2.set_xticklabels(["common window", "own window"])
        ax2.axhline(0, color="k", lw=0.5); ax2.set_ylabel("omission dip (z)")
        ax2.set_title("dip per mouse", fontsize=8)
    fig.tight_layout()
    return fig


def plot_summary(out, lk, ss, mouse_lick, mouse_same, inp, s, regions):
    """One page: outcome-aligned by latency bin; lick-aligned R+, R-, S (early); window differences per mouse."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(regions), 3, figsize=(15, 3.6 * len(regions)), squeeze=False)
    nb = len(s.latency_edges_s) - 1
    for r, reg in enumerate(regions):
        ax = axes[r, 0]
        tr = out["traces"]
        for gname, col in [("success", COLOR["success"]), ("none", COLOR["none"])] + \
                [(f"bin{k}", BIN_COLORS[k]) for k in range(nb)]:
            mt = _mouse_traces(tr[tr.group == gname], reg, inp)
            if not mt.empty:
                lab = gname if not gname.startswith("bin") else \
                    f"regret {s.latency_edges_s[int(gname[3:])]:g}-{s.latency_edges_s[int(gname[3:]) + 1]:g} s"
                _band(ax, out["lags"], list(mt.trace), col, lab)
                if gname.startswith("bin"):
                    sub = _region_rows(tr[tr.group == gname], reg, inp)
                    ax.axvline(np.average(sub.mean_lat, weights=sub.n_trials), color=col, ls=":", lw=1)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("time from choice lick (s)"); ax.set_ylabel(f"{SIGNAL_NAME[reg]} (z)")
        ax.set_title("outcome-aligned", fontsize=8); ax.legend(fontsize=6)
        ax = axes[r, 1]
        t = lk["traces"]; t = t[(t.matching == "full") & (t.cls == "early")]
        for kk, col in (("R+", _sig_color(reg)), ("R-", "#9e9e9e")):
            mt = _mouse_traces(t[t.kind == kk], reg, inp)
            if not mt.empty:
                _band(ax, lk["lags"], list(mt.trace), col, f"{kk} ({len(mt)} mice)")
        t2 = ss["traces"]; t2 = t2[(t2.cls == "early") & (t2.kind == "S")]
        mt = _mouse_traces(t2, reg, inp)
        if not mt.empty:
            _band(ax, ss["lags"], list(mt.trace), COLOR["S"], f"S same-spout ({len(mt)} mice)")
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("time from (pseudo-)lick (s)"); ax.set_title("early regret licks, lick-aligned", fontsize=8)
        ax.legend(fontsize=6)
        ax = axes[r, 2]
        panels = []
        for cls in CLASSES:
            for w in ("before", "after"):
                panels.append((f"R+-R- {cls} {w}", dict(source_kind="signal", quantity="diff", cls=cls,
                                                         matching="full", window=w)))
        d = mouse_lick[mouse_lick.region == reg]
        for x, (lab, flt) in enumerate(panels):
            dd = d
            for k, v in flt.items():
                dd = dd[dd[k] == v]
            v = dd.value.to_numpy(float); v = v[np.isfinite(v)]
            if len(v):
                ax.plot(x + (np.random.default_rng(x).random(len(v)) - 0.5) * 0.25, v, "o", ms=3,
                        color=_sig_color(reg), alpha=0.6)
                t_ = mouse_test(v)
                ax.errorbar(x + 0.3, t_["mean"], yerr=[[t_["mean"] - t_["ci_lo"]], [t_["ci_hi"] - t_["mean"]]],
                            fmt="s", color="k", ms=4, capsize=2)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(panels))); ax.set_xticklabels([p[0] for p in panels], rotation=50, ha="right",
                                                               fontsize=6)
        ax.set_ylabel("R+ - matched R- (z)"); ax.set_title("window differences per mouse (95% CI)", fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# run / main
# --------------------------------------------------------------------------------------
def run(s: NeuralSettings = NeuralSettings(), inp: Optional[dict] = None, regions: Optional[Sequence[str]] = None,
        log=print) -> dict:
    """All sections for ``regions`` (default the primary signals) with the default definition. Returns tables."""
    regions = list(s.signals) if regions is None else list(regions)
    inp = load_inputs(s) if inp is None else inp
    t0 = time.time()
    tf = trial_frame(inp, s)
    counts, latencies = section_counts(inp, tf, s)
    log(f"trial frame {len(tf)}; counts done {time.time() - t0:.0f}s")
    out = section_outcome(inp, tf, s, regions)
    dips, dip_tr = omission_dip(out["dip_traces"], out["lags"], inp, s, regions)
    latmove = latency_movement(out, inp, s, regions)
    log(f"outcome-aligned done {time.time() - t0:.0f}s")
    lk = section_lick(inp, tf, s, regions, "failure")
    log(f"lick-aligned failures done {time.time() - t0:.0f}s")
    lks = section_lick(inp, tf, s, regions, "success", matchings=("full",))
    log(f"lick-aligned successes done {time.time() - t0:.0f}s")
    ss = section_same_spout(inp, tf, s, regions)
    log(f"same-spout done {time.time() - t0:.0f}s")
    m_lick, s_lick = lick_summary(lk, inp, s, regions, dips, dict(comparison="R+ - R- (failure)"))
    m_succ, s_succ = lick_summary(lks, inp, s, regions, dips, dict(comparison="R+ - R- (success)"))
    # difference of differences per mouse
    a = m_lick[(m_lick.quantity == "diff") & (m_lick.matching == "full")]
    b = m_succ[(m_succ.quantity == "diff")]
    k = ["region", "source_kind", "cls", "window", "subject"]
    dd = a.merge(b[k + ["value"]], on=k, suffixes=("_fail", "_succ"))
    dd["value"] = dd["value_fail"] - dd["value_succ"]
    dd = dd.assign(quantity="diff_of_diff", matching="full", comparison="(fail R+ - R-) - (succ R+ - R-)")
    s_dd = summarize(dd[dd.source_kind == "signal"], ["region", "source_kind", "cls", "window"], dips, s.ci)
    s_dd_other = summarize(dd[dd.source_kind != "signal"], ["region", "source_kind", "cls", "window"], None, s.ci)
    s_dd = pd.concat([s_dd, s_dd_other], ignore_index=True).assign(comparison="diff of diff (fail - succ)")
    # same-spout mouse values
    ms_rows, ss_rows = [], []
    if not ss["windows"].empty:
        for reg in regions:
            for kind in ("signal", "ME", "lick_chosen", "lick_other"):
                for val in ("rplus_minus_same", "same_minus_rminus", "rplus_minus_rminus"):
                    m = _mouse_values(ss["windows"], reg, inp, val, ["cls", "window"], kind)
                    if m.empty:
                        continue
                    m = m.assign(region=reg, source_kind=kind, quantity=val)
                    ms_rows.append(m)
                    ss_rows.append(summarize(m, ["region", "source_kind", "quantity", "cls", "window"],
                                             dips if kind == "signal" else None, s.ci))
    m_same = pd.concat(ms_rows, ignore_index=True) if ms_rows else pd.DataFrame()
    s_same = pd.concat(ss_rows, ignore_index=True) if ss_rows else pd.DataFrame()
    found = ss["found"]
    found_mouse = pd.DataFrame()
    if len(found):
        f2 = found.assign(cls=np.where(found.L < s.early_max_s, "early", "late"), has_S=found.n_S > 0)
        found_mouse = f2.groupby(["subject", "cls"]).agg(n_rplus=("trial", "size"), n_with_S=("has_S", "sum"),
                                                         median_n_S=("n_S", "median")).reset_index()
    bal = balance_table(lk["balance"])
    return dict(tf=tf, counts=counts, latencies=latencies, out=out, dips=dips, dip_traces_mouse=dip_tr,
                latmove=latmove, lk=lk, lks=lks, ss=ss, mouse_lick=m_lick, summary_lick=s_lick,
                mouse_success=m_succ, summary_success=s_succ, mouse_dod=dd, summary_dod=s_dd,
                mouse_same=m_same, summary_same=s_same, found_mouse=found_mouse, balance=bal)


def balance_table(bal: pd.DataFrame) -> pd.DataFrame:
    """Per matching: mouse means of the matching variables for R+ and for its comparison trials (each R+ trial's
    comparison mean), and the share of R+ trials with at least one comparison trial."""
    if bal.empty:
        return bal
    b = bal.copy()
    b["has"] = b.n_cand > 0
    rows = []
    for mt, g in b.groupby("matching"):
        mm = g.groupby(["subject", "ses_idx"]).agg(has=("has", "mean"), rpe_rplus=("rpe_rplus", "mean"),
                                                   rpe_rminus=("rpe_rminus", "mean"), prev_rplus=("prev_rplus", "mean"),
                                                   prev_rminus=("prev_rminus", "mean"),
                                                   frac_rplus=("frac_rplus", "mean"),
                                                   frac_rminus=("frac_rminus", "mean")).groupby("subject").mean()
        gg = g[g.has]
        mm2 = gg.groupby(["subject", "ses_idx"])[["rpe_rplus", "rpe_rminus", "prev_rplus", "prev_rminus",
                                                  "frac_rplus", "frac_rminus"]].mean().groupby("subject").mean()
        r = dict(matching=mt, n_rplus=len(g), n_with_match=int(g.has.sum()), mice=g.subject.nunique())
        for v in ("rpe", "prev", "frac"):
            r[f"{v}_rplus_all"] = mm[f"{v}_rplus"].mean()
            r[f"{v}_rplus_matched"] = mm2[f"{v}_rplus"].mean()
            r[f"{v}_rminus_matched"] = mm2[f"{v}_rminus"].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def run_variant(inp: dict, s: NeuralSettings, regions: Sequence[str], dips: pd.DataFrame, name: str,
                defn: Optional[rev.RegretDefinition] = None, rule: Optional[rev.TrialSetRule] = None) -> pd.DataFrame:
    """Headline lick-aligned window tests (section 3 and 7) for a definition / trial-set variant."""
    tf = trial_frame(inp, s, defn, rule)
    lk = section_lick(inp, tf, s, regions, "failure", matchings=("full",), keep_traces=False)
    _, summ = lick_summary(lk, inp, s, regions, dips, dict(variant=name))
    n = lk["pairs"]
    return summ.assign(n_rplus_pairs=len(n))


def _jsonable(x):
    """Settings as JSON (inf as the string "inf", no NaN)."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def _write(df: pd.DataFrame, path: str):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object and len(df) and isinstance(df[c].iloc[0], np.ndarray):
            df[c] = df[c].map(lambda a: np.asarray(a, float).tolist())
    df.to_parquet(path, index=False)


def main(out_dir: str = OUT_DIR, s: NeuralSettings = NeuralSettings(), variants: bool = True,
         supplementary: bool = True) -> dict:
    """Run every section and write tables (parquet / CSV), figures (``fig/``) and ``settings.json``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out_dir, "fig"), exist_ok=True)
    t0 = time.time()
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    inp = load_inputs(s, out_dir)
    log(f"inputs loaded {time.time() - t0:.0f}s")
    regions = list(s.signals)
    res = run(s, inp, regions, log)
    res["site_counts"] = inp["site_counts"]
    res["sites"] = inp["sites"]
    # tables
    for name in ("counts", "latencies", "dips", "dip_traces_mouse", "latmove", "mouse_lick", "summary_lick",
                 "mouse_success", "summary_success", "mouse_dod", "summary_dod", "mouse_same", "summary_same",
                 "found_mouse", "balance", "site_counts", "sites"):
        df = res[name]
        if len(df):
            df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    _write(res["out"]["traces"], os.path.join(out_dir, "outcome_session_traces.parquet"))
    _write(res["lk"]["traces"], os.path.join(out_dir, "lick_session_traces.parquet"))
    _write(res["lks"]["traces"], os.path.join(out_dir, "lick_success_session_traces.parquet"))
    _write(res["ss"]["traces"], os.path.join(out_dir, "same_spout_session_traces.parquet"))
    res["lk"]["windows"].to_parquet(os.path.join(out_dir, "lick_trial_windows.parquet"), index=False)
    res["lks"]["windows"].to_parquet(os.path.join(out_dir, "lick_success_trial_windows.parquet"), index=False)
    res["ss"]["windows"].to_parquet(os.path.join(out_dir, "same_spout_trial_windows.parquet"), index=False)
    res["ss"]["found"].to_csv(os.path.join(out_dir, "same_spout_found.csv"), index=False)
    res["lk"]["pairs"].to_csv(os.path.join(out_dir, "lick_pairs.csv"), index=False)
    log(f"tables written {time.time() - t0:.0f}s")
    # figures
    figs = {
        "2_outcome_aligned.png": plot_outcome(res["out"], inp, s, regions),
        "2b_heatmaps.png": plot_heatmaps(res["out"], s),
        "3_lick_aligned_full.png": plot_lick_aligned(res["lk"], inp, s, regions, "full",
                                                     "Lick-aligned, failures: R+ vs R- matched on RPE bin, previous "
                                                     "outcome, time in session, at the same latency"),
        "3b_lick_aligned_latency_only.png": plot_lick_aligned(res["lk"], inp, s, regions, "latency",
                                                              "Lick-aligned, failures: R+ vs R- matched on latency "
                                                              "only"),
        "4_same_spout.png": plot_same_spout(res["ss"], inp, s, regions),
        "5_success_lick_aligned.png": plot_lick_aligned(res["lks"], inp, s, regions, "full",
                                                        "Control: other-spout licks after REWARDED choices, R+ vs "
                                                        "matched R- (successes)"),
        "6_omission_dip.png": plot_dip(res["dips"], res["dip_traces_mouse"], regions),
    }
    ml, ms, md = res["mouse_lick"], res["mouse_same"], res["mouse_dod"]
    pan = []
    for cls in CLASSES:
        for w in ("before", "before_postchoice", "after"):
            pan.append((f"{cls} {w}: R+-R-", dict(source_kind="signal", quantity="diff", cls=cls, matching="full",
                                                  window=w)))
    figs["3c_windows_per_mouse.png"] = plot_windows(ml, regions, pan, "R+ - matched R- per mouse (window means)")
    pan = []
    for cls in CLASSES:
        for w in ("before", "after"):
            pan.append((f"{cls} {w}: R+-S", dict(source_kind="signal", quantity="rplus_minus_same", cls=cls,
                                                 window=w)))
            pan.append((f"{cls} {w}: S-R-", dict(source_kind="signal", quantity="same_minus_rminus", cls=cls,
                                                 window=w)))
    if len(ms):
        figs["4b_same_spout_windows.png"] = plot_windows(ms, regions, pan, "Same-spout control per mouse")
    pan = []
    for cls in CLASSES:
        for w in ("before", "after"):
            pan.append((f"{cls} {w}: DoD", dict(source_kind="signal", cls=cls, window=w)))
    figs["5b_diff_of_diff.png"] = plot_windows(md, regions, pan,
                                               "(failure R+ - R-) - (success R+ - R-) per mouse")
    pan = [(f"{cls} prelick", dict(source_kind="signal", quantity="diff", cls=cls, matching="full",
                                   window="prelick")) for cls in CLASSES]
    tfw = res["lk"]["windows"]
    long_ = tfw[(tfw.window == "prelick") & (tfw.L > s.pre_lick_long_s) & (tfw.cls == "all")].assign(cls="L>1s")
    m_long = pd.concat([_mouse_values(long_, reg, inp, "diff", ["cls", "matching", "window"]).assign(
        region=reg, source_kind="signal", quantity="diff") for reg in regions], ignore_index=True)
    res["mouse_prelick_long"] = m_long
    m_long.to_csv(os.path.join(out_dir, "mouse_prelick_long.csv"), index=False)
    summ_long = summarize(m_long, ["region", "cls", "matching"], res["dips"], s.ci)
    summ_long.to_csv(os.path.join(out_dir, "summary_prelick_long.csv"), index=False)
    res["summary_prelick_long"] = summ_long
    pan.append(("L>1 s prelick", dict(cls="L>1s", matching="full")))
    figs["7_prelick.png"] = plot_windows(pd.concat([ml, m_long], ignore_index=True), regions, pan,
                                         "Outcome-aligned R+ - R- before the lick (0.2 s to L) per mouse")
    figs["8_summary.png"] = plot_summary(res["out"], res["lk"], res["ss"], ml, ms, inp, s, regions)
    for name, fig in figs.items():
        fig.savefig(os.path.join(out_dir, "fig", name), dpi=130)
        plt.close(fig)
    log(f"figures written {time.time() - t0:.0f}s")
    # variants of the headline numbers
    if variants:
        vs = [("default", None, None)]
        vs += [(n, d, None) for n, d in s.variants]
        vs += [("auto_water_included", None, s.sensitivity_rule)]
        vs = [(n, d, r, s) for n, d, r in vs]
        vs += [(f"early_boundary_{b:g}s", None, None, dataclasses.replace(s, early_max_s=b))
               for b in s.sensitivity_early_max_s]
        vt = pd.concat([run_variant(inp, ss_, regions, res["dips"], n, d, r) for n, d, r, ss_ in vs],
                       ignore_index=True)
        vt.to_csv(os.path.join(out_dir, "summary_variants.csv"), index=False)
        res["summary_variants"] = vt
        log(f"variants done {time.time() - t0:.0f}s")
    if supplementary:
        sup = list(s.supp_signals)
        r2 = run(s, inp, sup, log)
        for name in ("summary_lick", "summary_same", "summary_dod", "dips", "latmove"):
            if len(r2[name]):
                r2[name].to_csv(os.path.join(out_dir, f"supp_medNAcc_{name}.csv"), index=False)
        f1 = plot_outcome(r2["out"], inp, s, sup)
        f2 = plot_lick_aligned(r2["lk"], inp, s, sup, "full", "Supplementary DA medNAcc: lick-aligned R+ vs R-")
        f1.savefig(os.path.join(out_dir, "fig", "S1_medNAcc_outcome.png"), dpi=110)
        f2.savefig(os.path.join(out_dir, "fig", "S2_medNAcc_lick_aligned.png"), dpi=110)
        plt.close(f1); plt.close(f2)
        res["supp"] = r2
        log(f"supplementary done {time.time() - t0:.0f}s")
    with open(os.path.join(out_dir, "settings.json"), "w") as fh:
        json.dump(_jsonable(dataclasses.asdict(s)), fh, indent=1)
    with open(os.path.join(out_dir, "log.txt"), "w") as fh:
        fh.write("\n".join(log_lines))
    return res


# --------------------------------------------------------------------------------------
# single contact versus two or more other-spout licks (coordinator's addition, 2026-12-19)
# --------------------------------------------------------------------------------------
def regret_kinds(inp: dict, s: NeuralSettings) -> Dict[str, pd.DataFrame]:
    """Trial frames for the event-lick variants shown side by side.

    ``default``  first kept other-spout lick (``s.regret``).
    ``min2``     ``RegretDefinition(min_other_licks=2)``: the first other-spout lick that starts a run of two or more
                 within ``run_window_s`` (it can be a later lick than the default one).
    ``single``   default event whose run window holds exactly one other-spout lick (it is not the min2 event).
    ``multi``    default event that starts a run of two or more (the default lick IS the min2 event).
    Single and multi split the default R+ trials; R- and the exclusion rule are unchanged.
    """
    d2 = dataclasses.replace(s.regret, name="min2", min_other_licks=2)
    tf = trial_frame(inp, s)
    tf2 = trial_frame(inp, s, d2)
    same = np.isfinite(tf.t_event.to_numpy()) & (np.abs(tf.t_event.to_numpy() - tf2.t_event.to_numpy()) < 1e-9)
    single, multi = tf.copy(), tf.copy()
    for fr, keep in ((single, np.isfinite(tf.L.to_numpy()) & ~same), (multi, same)):
        fr.loc[~keep, ["L", "t_event"]] = np.nan
    return dict(default=tf, min2=tf2, single=single, multi=multi)


def plot_kinds_lick(lks: Dict[str, dict], sss: Dict[str, dict], inp: dict, regions: Sequence[str], kinds_shown,
                    cls: str = "early", show_same: bool = True, title: str = ""):
    """Lick-aligned R+ / matched R- (/ same-spout S) for several event-lick variants side by side (columns), with lick
    rates and ME (rows)."""
    import matplotlib.pyplot as plt
    rows = ["signal", "lick_chosen", "lick_other", "ME"]
    cols = [(reg, k) for reg in regions for k in kinds_shown]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.1 * len(cols), 2.3 * len(rows)), sharex=True,
                             squeeze=False)
    for c, (reg, k) in enumerate(cols):
        t = lks[k]["traces"]
        t = t[(t.matching == "full") & (t.cls == cls)]
        for r, kind in enumerate(rows):
            ax = axes[r, c]
            series = [("R+", t[t.kind == "R+"], _sig_color(reg) if kind == "signal" else "k"),
                      ("R- matched", t[t.kind == "R-"], "#9e9e9e")]
            if show_same and k in sss and not sss[k]["traces"].empty:
                st = sss[k]["traces"]
                series.append(("S same-spout", st[(st.cls == cls) & (st.kind == "S")], COLOR["S"]))
            for lab, d, col in series:
                mt = _mouse_traces(d, reg, inp, kind)
                if not mt.empty:
                    _band(ax, lks[k]["lags"], list(mt.trace), col, f"{lab} ({len(mt)} mice)")
            ax.axvline(0, color="k", lw=0.6)
            ax.set_ylabel(_ylabel(kind))
            if r == 0:
                rr = _region_rows(t[t.kind == "R+"], reg, inp)
                n = int(rr[rr.source.map(_is_signal)].n_trials.sum())
                ax.set_title(f"{SIGNAL_NAME[reg]}, {cls}: {k}\n(site x R+ trials {n})", fontsize=8)
                ax.legend(fontsize=5)
            if r == len(rows) - 1:
                ax.set_xlabel("time from other-spout lick (s)")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


def main_single_multi(out_dir: str = OUT_DIR, s: NeuralSettings = NeuralSettings()) -> dict:
    """Default vs two-or-more vs single-contact regret licks: lick-aligned traces (with same-spout control), the
    outcome-aligned view for two-or-more, the window table for default / min2 / single / multi, and lick rate and ME
    around single-contact vs multi-lick regret licks. Writes ``kinds_*`` tables and ``fig/9*.png``. Reads ``dips.csv``
    of :func:`main` (run it first)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out_dir, "fig"), exist_ok=True)
    t0 = time.time()
    inp = load_inputs(s, out_dir)
    regions = list(s.signals)
    dips = pd.read_csv(os.path.join(out_dir, "dips.csv"))
    dips["subject"] = dips["subject"].astype(str)
    frames = regret_kinds(inp, s)
    lks, sss, summ, counts = {}, {}, [], []
    for k, tf in frames.items():
        lks[k] = section_lick(inp, tf, s, regions, "failure", matchings=("full",))
        if k in ("default", "min2"):
            sss[k] = section_same_spout(inp, tf, s, regions)
        _, sm = lick_summary(lks[k], inp, s, regions, dips, dict(variant=k))
        summ.append(sm)
        f = tf[tf.outcome == "failure"]
        for reg in regions:
            ps = _panel_sessions(inp, reg)
            ff = f[f.ses_idx.isin(ps)]
            for cls in CLASSES:
                rp = ff[_cls_mask(ff.L, cls, s) & (ff.censor_s > ff.L + s.after_margin_s)]
                counts.append(dict(variant=k, region=reg, cls=cls, trials=len(rp), sessions=rp.ses_idx.nunique(),
                                   mice=rp.subject.nunique()))
        print(f"{k} done {time.time() - t0:.0f}s", flush=True)
    summ = pd.concat(summ, ignore_index=True)
    summ.to_csv(os.path.join(out_dir, "kinds_summary_lick.csv"), index=False)
    pd.DataFrame(counts).to_csv(os.path.join(out_dir, "kinds_counts.csv"), index=False)
    ss_summ = []
    for k, ss in sss.items():
        for reg in regions:
            m = _mouse_values(ss["windows"], reg, inp, "rplus_minus_same", ["cls", "window"])
            ss_summ.append(summarize(m.assign(region=reg), ["region", "cls", "window"], dips, s.ci).assign(variant=k))
    pd.concat(ss_summ, ignore_index=True).to_csv(os.path.join(out_dir, "kinds_summary_same.csv"), index=False)
    out2 = section_outcome(inp, frames["min2"], s, regions)
    figs = {
        "9a_lick_aligned_default_vs_min2_early.png": plot_kinds_lick(
            lks, sss, inp, regions, ("default", "min2"), "early", True,
            "Early regret licks: default (first other-spout lick) vs two or more other-spout licks within 0.5 s; "
            "R+, matched R-, same-spout control S"),
        "9a2_lick_aligned_default_vs_min2_late.png": plot_kinds_lick(
            lks, sss, inp, regions, ("default", "min2"), "late", True,
            "Late regret licks: default vs two or more other-spout licks"),
        "9b_outcome_aligned_min2.png": plot_outcome(out2, inp, s, regions),
        "9d_single_vs_multi_early.png": plot_kinds_lick(
            lks, sss, inp, regions, ("single", "multi"), "early", False,
            "Early regret licks split: single contact (one other-spout lick in 0.5 s) vs first lick of a run of two "
            "or more; R+ and matched R-"),
        "9d2_single_vs_multi_all.png": plot_kinds_lick(
            lks, sss, inp, regions, ("single", "multi"), "all", False,
            "All regret licks split: single contact vs run of two or more"),
    }
    figs["9b_outcome_aligned_min2.png"].suptitle("Outcome-aligned, two-or-more-lick definition (min_other_licks=2): "
                                                 "dotted = mean event-lick time per latency bin", fontsize=9)
    for name, fig in figs.items():
        fig.savefig(os.path.join(out_dir, "fig", name), dpi=120)
        plt.close(fig)
    print(f"figures done {time.time() - t0:.0f}s", flush=True)
    return dict(lks=lks, sss=sss, summary=summ, counts=pd.DataFrame(counts), out2=out2)


if __name__ == "__main__":
    main()
