"""
What do DA, NE and motion energy (ME) do at movements?

Moved from ``fip_12_movement_events.ipynb`` §1-3 (``movement-da-ne`` branch):

1. DA, NE and ME around ME onsets, and ME onsets per minute.
2. Four movement types (``men_00`` definitions):

   * instructed lick bouts (starting <= ``INSTRUCTED_S`` after a go cue), split by that
     trial's outcome into rewarded / unrewarded;
   * uninstructed lick bouts (starting later than that);
   * movement without licking: ME onsets with no lick in ``LICK_WIN`` and
     ``label_context == "quiet"``.

   Response = mean over ``RESP_WIN`` minus mean over ``PRE_WIN``.
3. Numbers: mean over animals, Wilcoxon p against zero, animals positive.

Signals
-------
DA and NE are the asset's ``data`` column (dF/F) z-scored over ``window``
(:mod:`shared.fip_sessions`; default the stored rows), never ``data_z`` / ``data_z_norm``.
ME is the bottom camera on ``ME_NORM`` (SDs above the session's 1st percentile); ME onsets
are found on the z-scored ME (:func:`shared.motion_energy.me_onsets`).

Event-triggered averages are our own (:func:`shared.signal.peri_event_grid`) and are not
censored at neighbouring events.

Selection and averaging
-----------------------
``"pairs"``: the pair rule (:func:`shared.pairs.pair_filter`: same-side latNAcc DA + PL NE,
one side per animal, >= 3 sessions), sessions whose camera passes the ME screen. Session
means, then animal means, then mean +- SEM over animals; Wilcoxon on animal means.

``"sites"``: the site rule (:func:`shared.selection.build_site_inventory`). A site is one
(animal, channel); ME is one more channel, so each animal has an ME site. A site needs
``MIN_SESSIONS`` sessions, and **only sessions whose bottom camera passes the ME screen
count** (``SITE_SESSIONS_NEED_ME``), so every measure and signal comes from the same
sessions. Session means, then site means, then two summaries per region, both reported:

* over animals: an animal's sites in a region (e.g. L and R latNAcc) averaged first;
* over sites: every site counts once.
"""

import argparse
import os
import re
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from shared import behavior as bu
from shared import config as cfg
from shared import fip_sessions as fsn
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared.motion_energy import me_sessions
from shared.pairs import PAIR_MIN_SESSIONS, pair_filter
from shared.selection import add_channel, build_site_inventory, session_table_from_asset

__all__ = [
    "FS", "CAMERA", "ME_NORM", "FS_ONSET", "ETA_LAGS", "INSTRUCTED_S", "LICK_WIN", "PRE_WIN",
    "RESP_WIN", "MIN_EVENTS", "SPAN_POST_S", "Z_WINDOW", "NOTEBOOK_WINDOW", "ME_ROOT",
    "SIGNALS", "TYPES", "ME_CHANNEL", "SITE_REGION_MAP", "SITE_SESSIONS_NEED_ME", "select_pairs",
    "load", "select_sites", "load_sites", "movement_events", "compute_onset_responses",
    "compute_type_responses", "compute_site_responses", "numbers_table", "numbers_table_sites",
    "plot_onsets", "plot_types", "plot_onsets_sites", "plot_types_sites", "run", "run_sites",
    "site_rule_text", "main",
]

# --------------------------------------------------------------------------------------
# Per-figure choices (fip_12's setup cell)
# --------------------------------------------------------------------------------------
#: grid rate, Hz
FS = 20.0
#: ME camera
CAMERA = "BottomCamera"
#: ME scale for traces and responses (``shared.motion_energy.normalise_me``)
ME_NORM = "floor_sd"
#: ME onsets are detected on a grid at this rate (men_00's)
FS_ONSET = 100.0
#: lags of the event-triggered averages, s
ETA_LAGS = np.arange(-2.0, 3.0 + 1e-9, 1 / FS)
#: lick bouts starting <= this long after a go cue are instructed, s
INSTRUCTED_S = 2.0
#: an ME onset "has licking" if a lick falls in [onset + a, onset + b], s
LICK_WIN = (-0.5, 1.0)
#: response = mean over RESP_WIN minus mean over PRE_WIN, s from onset
PRE_WIN = (-1.0, -0.2)
RESP_WIN = (0.0, 1.0)
#: a session enters a movement type's averages with at least this many events of it
MIN_EVENTS = 3
#: events are taken from the first go cue to this long after the last, s
SPAN_POST_S = 10.0
#: z-score window and grid (``shared.fip_sessions``): the stored rows
Z_WINDOW = "stored"
#: the notebook's grid, first go cue - 5 s to last go cue + 10 s (padded); for checks
NOTEBOOK_WINDOW = (5.0, 10.0)
#: ME table on Code Ocean
ME_ROOT = "/data/fip_motion_energy_aligned"

#: ME as a channel of the session table (site rule): one ME site per animal
ME_CHANNEL = f"ME-{CAMERA}"
SITE_REGION_MAP = {**cfg.REGION_MAP, ME_CHANNEL: "ME"}
SITE_CHANNEL_ORDER = [*cfg.CHANNEL_ORDER, ME_CHANNEL]
SITE_REGIONS = [*cfg.REGION_ORDER, "ME"]
#: Site rule, which sessions count. True: only sessions whose bottom camera passes the ME
#: screen count, for every site and every measure, and a site needs MIN_SESSIONS of them.
#: Lick-bout measures and ME-based measures (ME onsets, movement without licking, the ME
#: signal) then come from the same sessions. False: every session that recorded the
#: channel counts, and ME-based measures use only the subset with ME.
SITE_SESSIONS_NEED_ME = True

SIGNALS = ("da", "ne", "me")
TYPES = ["instructed, rewarded", "instructed, unrewarded", "uninstructed lick bout",
         "movement, no lick"]

# colors: DA and NE take their region color from shared.style (color = region, marker =
# hemisphere). ME and the movement types are not in shared.style, so they are set here.
_OKABE_ITO = {"orange": "#E69F00", "sky_blue": "#56B4E9", "bluish_green": "#009E73",
              "blue": "#0072B2", "vermillion": "#D55E00", "reddish_purple": "#CC79A7"}
_NEUTRAL = "#666666"
SIG_COLOR = {"da": sty.region_color["latNAcc"], "ne": sty.region_color["PL"], "me": "0.25"}
SIG_LABEL = {"da": "DA (NAc dLight)", "ne": "NE (PL LC-axon GCaMP)", "me": "ME (bottom camera)"}
TYPE_COLOR = {"instructed, rewarded": _OKABE_ITO["orange"], "instructed, unrewarded": "0.55",
              "uninstructed lick bout": _OKABE_ITO["bluish_green"],
              "movement, no lick": _OKABE_ITO["reddish_purple"]}
ME_UNIT = {"zscore": "z", "sd": "SD", "floor_sd": "SD above p1"}
REGION_COLOR = {**sty.region_color, "ME": SIG_COLOR["me"]}
REGION_LABEL = {"PL": "PL NE (LC-axon GCaMP)", "latNAcc": "lateral NAc DA (dLight)",
                "medNAcc": "medial NAc DA (dLight)", "ME": "ME (bottom camera)"}


# --------------------------------------------------------------------------------------
# selection and loading
# --------------------------------------------------------------------------------------
def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def select_pairs(table, subjects=None, min_sessions=PAIR_MIN_SESSIONS, log=None, sessions=None):
    """Pair rule on the session table. Returns the kept pairs (``ses_idx, subject_id, side,
    da, ne``); appends N at each step to ``log``.

    ``sessions`` (optional) restricts the table to these ``ses_idx`` first, e.g. a
    notebook's own session list; requested sessions not in the table are logged.
    """
    log = [] if log is None else log
    log.append(("session table: sessions", table["ses_idx"].nunique(), table["subject_id"].nunique()))
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
        log.append(("subjects requested: sessions", table["ses_idx"].nunique(),
                    table["subject_id"].nunique()))
    if sessions is not None:
        sessions = set(sessions)
        absent = sorted(sessions - set(table["ses_idx"]))
        table = table[table["ses_idx"].isin(sessions)]
        log.append((f"sessions requested ({len(sessions)}): found in the asset",
                    table["ses_idx"].nunique(), table["subject_id"].nunique()))
        for ses in absent:
            log.append((f"  requested, not in the asset: {ses}", 1, np.nan))
    kept, animals = pair_filter(table, min_sessions)
    n_inv = int(animals[["L", "R"]].sum().sum())
    log.append(("same-side DA+NE pairs (session x side)", n_inv, len(animals)))
    log.append((f"one side per animal, >= {min_sessions} sessions", len(kept),
                kept["subject_id"].nunique()))
    return kept, animals


def load(kept, data_dir, me_root=ME_ROOT, window=Z_WINDOW, cache_path=None, log=None,
         verbose=True):
    """Read the kept pairs and keep the sessions with usable ME.

    Returns ``(records, roles)``: one record per session (:mod:`shared.fip_sessions`) and
    ``{ses_idx: {"da": channel, "ne": channel}}``.
    """
    log = [] if log is None else log
    sel = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")],
                    ignore_index=True)
    recs = fsn.load_sessions(sel, _roots(data_dir), fs=FS, window=window, me_root=me_root,
                             camera=CAMERA, me_norm=ME_NORM, onset_fs=FS_ONSET,
                             cache_path=cache_path, verbose=False)
    log.append(("sessions read", len(recs), len({r["subject_id"] for r in recs})))
    no_me = pd.Series([r["me_status"].split(":")[0] for r in recs if r["me_status"] != "ok"],
                      dtype=object).value_counts()
    for why, k in no_me.items():
        log.append((f"  dropped, no ME: {why}", int(k), np.nan))
    recs = [r for r in recs if r["me_status"] == "ok"]
    log.append(("with usable ME", len(recs), len({r["subject_id"] for r in recs})))
    roles = {s: {"da": d, "ne": n} for s, d, n in zip(kept["ses_idx"], kept["da"], kept["ne"])}
    if verbose:
        print_log(log)
    return recs, roles


def print_log(log):
    print(pd.DataFrame(log, columns=["step", "N", "animals"]).to_string(index=False))


def site_rule_text(need_me=SITE_SESSIONS_NEED_ME, min_sessions=None):
    """The site rule in words, for logs and figure titles."""
    min_sessions = cfg.MIN_SESSIONS if min_sessions is None else min_sessions
    which = "sessions with usable ME only" if need_me else "all sessions with the channel"
    return f"site = animal x channel with >= {min_sessions} sessions, counting {which}"


def select_sites(table, me_ok, subjects=None, min_sessions=None, need_me=SITE_SESSIONS_NEED_ME,
                 log=None):
    """Site rule on the session table, with ME added as one more channel.

    ``me_ok`` are the sessions whose camera passes the ME screen. With ``need_me``, only
    those sessions count for any site (see ``SITE_SESSIONS_NEED_ME``).

    Returns ``(sites, load_rows, chans)``: the kept sites (``site, subject_id, channel,
    region, n_sessions``); the session x FIP channel rows to read (every recorded channel
    of a used session, so the grid does not depend on which sites are kept); and
    ``{ses_idx: [kept site channels in that session, incl. ME]}``.
    """
    log = [] if log is None else log
    min_sessions = cfg.MIN_SESSIONS if min_sessions is None else min_sessions

    def n(tab, step):
        log.append((step, tab["ses_idx"].nunique(), tab["subject_id"].nunique()))

    n(table, "session table: sessions")
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
        n(table, "subjects requested: sessions")
    me_ok = set(me_ok)
    if need_me:
        table = table[table["ses_idx"].isin(me_ok)]
        n(table, "with usable ME (only these sessions count for a site)")
    else:
        n(table[table["ses_idx"].isin(me_ok)], "  of which with usable ME")
    table = add_channel(table, me_ok, ME_CHANNEL, verbose=False)
    counts = table.groupby(["subject_id", "channel"])["ses_idx"].nunique()
    log.append(("candidate sites (animal x channel, incl. ME)", len(counts),
                counts.index.get_level_values(0).nunique()))
    sites = build_site_inventory(table, SITE_REGION_MAP, min_sessions, group_col=None,
                                 channel_order=SITE_CHANNEL_ORDER, verbose=False)
    kept = set(zip(sites["subject_id"], sites["channel"]))
    for (subj, ch), k in counts.items():
        if (subj, ch) not in kept:
            log.append((f"  dropped site {cfg.site_id(subj, ch)}: sessions < {min_sessions}",
                        int(k), np.nan))
    log.append((f"sites with >= {min_sessions} sessions", len(sites), sites["subject_id"].nunique()))
    for region in SITE_REGIONS:
        g = sites[sites["region"] == region]
        log.append((f"  {region} sites", len(g), g["subject_id"].nunique()))
    use = table.merge(sites[["subject_id", "channel"]], on=["subject_id", "channel"])
    chans = use.groupby("ses_idx")["channel"].agg(list).to_dict()
    load_rows = table[table["ses_idx"].isin(chans) & (table["channel"] != ME_CHANNEL)]
    log.append(("sessions to read", load_rows["ses_idx"].nunique(), load_rows["subject_id"].nunique()))
    return sites, load_rows[["ses_idx", "subject_id", "channel"]], chans


def load_sites(load_rows, data_dir, me_root=ME_ROOT, window=Z_WINDOW,
               need_me=SITE_SESSIONS_NEED_ME, cache_path=None, log=None, verbose=True):
    """Read the sessions :func:`select_sites` chose. With ``need_me``, a session whose ME
    the reader cannot use is dropped (logged); it should not happen after the ME screen."""
    log = [] if log is None else log
    recs = fsn.load_sessions(load_rows, _roots(data_dir), fs=FS, window=window, me_root=me_root,
                             camera=CAMERA, me_norm=ME_NORM, onset_fs=FS_ONSET,
                             cache_path=cache_path, verbose=False)
    log.append(("sessions read", len(recs), len({r["subject_id"] for r in recs})))
    no_me = pd.Series([r["me_status"].split(":")[0] for r in recs if r["me_status"] != "ok"],
                      dtype=object).value_counts()
    for why, k in no_me.items():
        log.append((f"  {'dropped' if need_me else 'kept'}, no ME: {why}", int(k), np.nan))
    if need_me:
        recs = [r for r in recs if r["me_status"] == "ok"]
        log.append(("used", len(recs), len({r["subject_id"] for r in recs})))
    if verbose:
        print_log(log)
    return recs


def _side(channel):
    """Hemisphere ``"L"`` / ``"R"`` from a channel name such as ``latNAcc(L)-DA``."""
    m = re.search(r"\((L|R)\)", channel)
    return m.group(1) if m else None


def _signals(rec, roles):
    r = roles[rec["ses_idx"]]
    return {"da": rec["z"][r["da"]], "ne": rec["z"][r["ne"]], "me": rec["me"]}


# --------------------------------------------------------------------------------------
# compute
# --------------------------------------------------------------------------------------
def movement_events(rec, events_in_grid=True):
    """Onset times of the four movement types in one session (dict ``type -> times``).

    Events are taken from the first go cue to ``SPAN_POST_S`` after the last. With
    ``events_in_grid`` that span is also cut to the session's grid, so events after the
    stored FIP rows end are neither counted nor averaged (the notebook did not cut).
    """
    tr = rec["trials"]
    cues = tr["goCue_start_time_in_session"].to_numpy()
    rewarded = (tr["earned_reward"].fillna(0).astype(bool) & (tr["animal_response"] < 2)).to_numpy()
    span = (np.nanmin(cues), np.nanmax(cues) + SPAN_POST_S)
    if events_in_grid:
        span = (max(span[0], rec["t0"]), min(span[1], rec["t0"] + (rec["n"] - 1) / rec["fs"]))
    le = rec["lick_events"]
    bouts = bu.lick_bouts(le[(le.timestamps >= span[0]) & (le.timestamps < span[1])])
    instr, uninstr = bu.classify_bout_times(bouts["onset"], cues[np.isfinite(cues)],
                                            go_response_window_s=INSTRUCTED_S,
                                            iti_min_post_cue_s=INSTRUCTED_S, iti_min_pre_next_s=0.0)
    order = np.argsort(cues)
    k = order[np.searchsorted(cues[order], instr, side="right") - 1]  # trial of each bout
    ev = rec["me_onsets"] if rec["me_onsets"] is not None else np.empty(0)
    ev = ev[(ev >= span[0]) & (ev < span[1])]
    ev = ev[~su.near_any(ev, rec["licks"], *LICK_WIN)]
    ev = ev[bu.label_context(ev, tr, rec["licks"]) == "quiet"]
    return {"instructed, rewarded": instr[rewarded[k]], "instructed, unrewarded": instr[~rewarded[k]],
            "uninstructed lick bout": uninstr, "movement, no lick": ev}


def _eta(x, rec, t):
    """Session-mean trace of ``x`` around the event times ``t`` (``ETA_LAGS``)."""
    return np.nanmean(su.peri_event_grid(x, rec["t0"], FS, t, ETA_LAGS), 0)


def _response(x, rec, t):
    """Session-mean response: mean over ``RESP_WIN`` minus mean over ``PRE_WIN``."""
    return np.nanmean(su.window_mean_grid(x, rec["t0"], FS, t, *RESP_WIN)
                      - su.window_mean_grid(x, rec["t0"], FS, t, *PRE_WIN))


def compute_onset_responses(recs, roles):
    """§1. Returns ``(sessions, traces)``: per session ``subject, session, onsets_per_min``;
    ``traces[signal]`` = ``[(subject, session-mean trace at ME onsets)]``."""
    traces = {s: [] for s in SIGNALS}
    rows = []
    for rec in recs:
        on = rec["me_onsets"]
        for s, x in _signals(rec, roles).items():
            traces[s].append((rec["subject_id"], _eta(x, rec, on)))
        rows.append(dict(subject=rec["subject_id"], session=rec["ses_idx"],
                         onsets_per_min=len(on) / (rec["n"] / FS / 60)))
    return pd.DataFrame(rows), traces


def compute_type_responses(recs, roles, events_in_grid=True):
    """§2. Returns ``(sessions, traces)``: per session the event count ``n <type>`` and the
    mean response ``<signal>: <type>`` (NaN below ``MIN_EVENTS`` events);
    ``traces[(type, signal)]`` = ``[(subject, session-mean trace)]``."""
    traces = {(k, s): [] for k in TYPES for s in SIGNALS}
    rows = []
    for rec in recs:
        r = dict(subject=rec["subject_id"], session=rec["ses_idx"])
        sig = _signals(rec, roles)
        for typ, t in movement_events(rec, events_in_grid).items():
            r[f"n {typ}"] = len(t)
            if len(t) < MIN_EVENTS:
                continue
            for s in SIGNALS:
                traces[(typ, s)].append((rec["subject_id"], _eta(sig[s], rec, t)))
                r[f"{s}: {typ}"] = _response(sig[s], rec, t)
        rows.append(r)
    return pd.DataFrame(rows), traces


def animal_traces(per_session):
    """``[(subject, trace)]`` -> ``(n_animals, n_lags)``: session traces averaged within animal."""
    if not per_session:
        return np.empty((0, len(ETA_LAGS)))
    subj, traces = zip(*per_session)
    return st.group_means(traces, subj)[1]


DIFFS = ("uninstructed − instructed unrewarded", "no-lick movement − uninstructed bout")


def add_differences(tab, signals=("da", "ne")):
    """Paired differences per row, as fip_12 §2. Columns are ``"<signal>: <type>"``; pass
    ``signals=(None,)`` for columns named by the type alone (site tables)."""
    for s in signals:
        pre = "" if s is None else f"{s}: "
        tab[f"{pre}{DIFFS[0]}"] = tab[f"{pre}uninstructed lick bout"] - tab[f"{pre}instructed, unrewarded"]
        tab[f"{pre}{DIFFS[1]}"] = tab[f"{pre}movement, no lick"] - tab[f"{pre}uninstructed lick bout"]
    return tab


def numbers_table(onset_animal, type_animal):
    """§3: one row per measure: mean over animals, Wilcoxon p against 0, animals positive."""
    def row(section, measure, df, col):
        v = df[col]
        m, p, n = st.wilcoxon_animals(v)
        return dict(section=section, measure=measure, mean=m, p=p,
                    animals_positive=f"{int((v > 0).sum())}/{n}")

    rows = [row("1", "ME onsets per minute", onset_animal, "onsets_per_min")]
    rows += [row("2", f"{s.upper()} {t}", type_animal, f"{s}: {t}") for s in SIGNALS for t in TYPES]
    rows += [row("2", c, type_animal, c) for c in type_animal if " − " in c]
    return pd.DataFrame(rows).set_index(["section", "measure"])


def run(recs, roles, events_in_grid=True):
    """§1-3 on loaded records. Returns a dict of the session / animal tables, traces and
    the numbers table."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Sample size too small")
        warnings.filterwarnings("ignore", message="Exact p-value calculation")
        onset_sess, onset_traces = compute_onset_responses(recs, roles)
        type_sess, type_traces = compute_type_responses(recs, roles, events_in_grid)
        onset_animal = st.animal_means(onset_sess, ["onsets_per_min"], by_session=False)
        type_animal = st.animal_means(
            type_sess, [c for c in type_sess if c not in ("subject", "session")], by_session=False)
        type_animal = add_differences(type_animal)
        numbers = numbers_table(onset_animal, type_animal)
    side = {rec["subject_id"]: _side(roles[rec["ses_idx"]]["da"]) for rec in recs}
    return dict(onset_sess=onset_sess, onset_traces=onset_traces, onset_animal=onset_animal,
                type_sess=type_sess, type_traces=type_traces, type_animal=type_animal,
                numbers=numbers, n_animals=len(onset_animal), side=side)


def compute_site_responses(recs, chans, events_in_grid=True):
    """Per session x kept site: ME onsets per minute, event counts ``n <type>`` and the
    response per movement type (NaN below ``MIN_EVENTS`` events).

    Returns ``(sessions, traces)``; ``traces`` is a list of ``(site, measure, session-mean
    trace)`` with measure ``"ME onset"`` or a movement type.
    """
    region_of = {cfg.fip_key(k): v for k, v in SITE_REGION_MAP.items()}
    rows, traces = [], []
    for rec in recs:
        has_me = rec["me_status"] == "ok"
        ev = movement_events(rec, events_in_grid)
        for ch in chans[rec["ses_idx"]]:
            if ch == ME_CHANNEL and not has_me:
                continue
            x = rec["me"] if ch == ME_CHANNEL else rec["z"][ch]
            site = cfg.site_id(rec["subject_id"], ch)
            r = dict(region=region_of[ch], subject=rec["subject_id"], site=site, channel=ch,
                     session=rec["ses_idx"])
            if has_me:
                on = rec["me_onsets"]
                r["onsets_per_min"] = len(on) / (rec["n"] / FS / 60)
                traces.append((site, "ME onset", _eta(x, rec, on)))
            for typ, t in ev.items():
                if typ == "movement, no lick" and not has_me:
                    continue
                r[f"n {typ}"] = len(t)
                if len(t) >= MIN_EVENTS:
                    r[typ] = _response(x, rec, t)
                    traces.append((site, typ, _eta(x, rec, t)))
            rows.append(r)
    return pd.DataFrame(rows), traces


def site_tables(sess):
    """Session rows -> ``(site, animal)``: site = mean over its sessions; animal = mean of
    the animal's sites within a region. Both get the paired differences."""
    cols = [c for c in ["onsets_per_min", *TYPES, *[f"n {t}" for t in TYPES]] if c in sess]
    site = sess.groupby(["region", "subject", "site", "channel"])[cols].mean()
    site = add_differences(site, signals=(None,))
    animal = site.groupby(level=["region", "subject"]).mean()
    return site, animal


def region_traces(traces, sites):
    """``{unit: {(measure, region): (n, n_lags)}}`` for unit "sites" (one row per site,
    the mean over its sessions) and "animals" (an animal's sites in a region averaged)."""
    info = sites.set_index("site")
    by = {}
    for site, measure, tr in traces:
        by.setdefault((measure, site), []).append(tr)
    per = {}
    for (measure, site), trs in by.items():
        per.setdefault((measure, info.at[site, "region"]), []).append((site, np.nanmean(np.stack(trs), 0)))
    out = {"sites": {}, "animals": {}}
    for key, lst in per.items():
        names, trs = zip(*lst)
        out["sites"][key] = np.stack(trs)
        out["animals"][key] = st.group_means(trs, [info.at[s, "subject_id"] for s in names])[1]
    return out


SITE_MEASURES = ["onsets_per_min", *TYPES, *DIFFS]


def numbers_table_sites(site, animal):
    """One row per region x measure; mean, Wilcoxon p against 0 and number positive, over
    animals and over sites. ME onsets per minute is a session property, shown under ME."""
    rows = []
    for region in SITE_REGIONS:
        if region not in site.index.get_level_values("region"):
            continue
        for measure in SITE_MEASURES:
            if measure == "onsets_per_min" and region != "ME":
                continue
            r = dict(region=region, measure=measure)
            for unit, tab in (("animals", animal), ("sites", site)):
                v = tab.xs(region, level="region")[measure] if measure in tab else pd.Series(dtype=float)
                m, p, n = st.wilcoxon_animals(v)
                r.update({f"mean ({unit})": m, f"p ({unit})": p,
                          f"positive ({unit})": f"{int((v > 0).sum())}/{n}"})
            rows.append(r)
    return pd.DataFrame(rows).set_index(["region", "measure"])


def run_sites(recs, chans, sites, events_in_grid=True):
    """Site rule on loaded records: session, site and animal tables, traces, numbers."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Sample size too small")
        warnings.filterwarnings("ignore", message="Exact p-value calculation")
        sess, traces = compute_site_responses(recs, chans, events_in_grid)
        site, animal = site_tables(sess)
        numbers = numbers_table_sites(site, animal)
        traces = region_traces(traces, sites)
    n = {unit: tab.groupby(level="region").size().to_dict() for unit, tab in
         (("sites", site), ("animals", animal))}
    return dict(site_sess=sess, site=site, animal=animal, traces=traces, numbers=numbers,
                sites=sites, n=n)


# --------------------------------------------------------------------------------------
# plot
# --------------------------------------------------------------------------------------
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def plot_mean_sem(ax, x, arr, color, label=None, lw=sty.GROUP_LINEWIDTH, alpha=0.2):
    """Mean +- SEM across the rows of ``arr`` (animals), NaN-aware."""
    a = np.atleast_2d(np.asarray(arr, float))
    if a.size == 0:
        return
    m, sem, _ = st.mean_sem(a)
    ax.plot(x, m, color=color, lw=lw, label=label)
    if a.shape[0] > 1:
        ax.fill_between(x, m - sem, m + sem, color=color, alpha=alpha, lw=0)


def _point_kw(color, side):
    """shared.style's marker convention: filled circle = L, hollow triangle = R; a filled
    circle when there is no hemisphere (ME)."""
    if side == "R":
        return dict(marker="^", ms=4, color=color, markeredgecolor=color, markerfacecolor="white")
    return dict(marker="o", ms=4, color=color, markeredgecolor=color, markerfacecolor=color)


def strip_by_measure(ax, df, cols, labels, color, ylabel, sides=None, title=None, seed=0,
                     point_kw=None):
    """Per-row points (animals or sites) per measure, the mean as a bar, Wilcoxon stars
    against zero.

    Points are ``color``; ``sides`` (``{subject: "L"/"R"}``) sets the marker by hemisphere.
    ``point_kw(index)`` overrides both, returning ``plot()`` kwargs for one row.
    """
    rng = np.random.default_rng(seed)
    x = np.arange(len(cols))
    for k, c in enumerate(cols):
        v = df[c].to_numpy(float)
        jit = x[k] + (rng.random(len(v)) - 0.5) * 0.15
        for xi, vi, subj in zip(jit, v, df.index):
            kw = (point_kw(subj) if point_kw is not None
                  else _point_kw(color, None if sides is None else sides.get(subj)))
            ax.plot(xi, vi, ls="none", zorder=2, **kw)
        m, p, _ = st.wilcoxon_animals(v)
        ax.plot([x[k] - 0.25, x[k] + 0.25], [m, m], color="k", lw=2, zorder=3)
        ax.text(x[k], 1.02, st.stars(p), transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=16)
    _style_ax(ax)


def plot_onsets(res):
    """§1: ME, and DA and NE, around ME onsets (mean +- SEM over animals)."""
    fig = plt.figure(figsize=(9, 4.6))
    gs = GridSpec(1, 2, figure=fig, wspace=0.35, top=0.82)
    ax = fig.add_subplot(gs[0])
    plot_mean_sem(ax, ETA_LAGS, animal_traces(res["onset_traces"]["me"]), SIG_COLOR["me"], "ME")
    ax.axvline(0, color="k", lw=0.5)
    ax.set(xlabel="time from ME onset (s)", ylabel=ME_UNIT[ME_NORM])
    ax.set_title("a   ME at ME onsets", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)
    ax = fig.add_subplot(gs[1])
    for s in ("da", "ne"):
        plot_mean_sem(ax, ETA_LAGS, animal_traces(res["onset_traces"][s]), SIG_COLOR[s], s.upper())
    ax.axvline(0, color="k", lw=0.5)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set(xlabel="time from ME onset (s)", ylabel="z")
    ax.set_title("b   DA and NE at ME onsets", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)
    fig.suptitle(f"DA, NE and ME at ME onsets (mean ± SEM over {res['n_animals']} animals)",
                 x=0.01, ha="left")
    return fig


def plot_types(res):
    """§2: traces per signal by movement type, and per-animal responses."""
    fig = plt.figure(figsize=(17, 9))
    gs = GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.35, top=0.88)
    for j, s in enumerate(SIGNALS):
        unit = ME_UNIT[ME_NORM] if s == "me" else "z"
        ax = fig.add_subplot(gs[0, j])
        for typ in TYPES:
            plot_mean_sem(ax, ETA_LAGS, animal_traces(res["type_traces"][(typ, s)]),
                          TYPE_COLOR[typ], typ)
        ax.axvline(0, color="k", lw=0.5)
        ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
        ax.set(xlabel="time from onset (s)", ylabel=unit)
        ax.set_title(f"{'abc'[j]}   {SIG_LABEL[s]}", loc="left", color=SIG_COLOR[s])
        if j == 0:
            ax.legend(fontsize=7)
        _style_ax(ax)
        ax = fig.add_subplot(gs[1, j])
        strip_by_measure(ax, res["type_animal"], [f"{s}: {t}" for t in TYPES], TYPES,
                         SIG_COLOR[s], f"response ({unit})",
                         sides=None if s == "me" else res["side"],
                         title=f"{'def'[j]}   {s.upper()} response, 0–1 s")
    fig.suptitle(f"Instructed and uninstructed movement (mean ± SEM over {res['n_animals']} animals)",
                 x=0.01, ha="left")
    return fig


def _regions(res):
    return [g for g in SITE_REGIONS if g in res["n"]["sites"]]


def _unit_of(region):
    return ME_UNIT[ME_NORM] if region == "ME" else "z"


def plot_onsets_sites(res, unit="animals"):
    """§1 under the site rule: ME, and each FIP region, around ME onsets (mean +- SEM over
    ``unit``: "animals" or "sites")."""
    tr, n = res["traces"][unit], res["n"][unit]
    fig = plt.figure(figsize=(9, 4.6))
    gs = GridSpec(1, 2, figure=fig, wspace=0.35, top=0.80)
    ax = fig.add_subplot(gs[0])
    if ("ME onset", "ME") in tr:
        plot_mean_sem(ax, ETA_LAGS, tr[("ME onset", "ME")], REGION_COLOR["ME"], f"ME (n={n['ME']})")
    ax.axvline(0, color="k", lw=0.5)
    ax.set(xlabel="time from ME onset (s)", ylabel=ME_UNIT[ME_NORM])
    ax.set_title("a   ME at ME onsets", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)
    ax = fig.add_subplot(gs[1])
    for g in _regions(res):
        if g != "ME" and ("ME onset", g) in tr:
            plot_mean_sem(ax, ETA_LAGS, tr[("ME onset", g)], REGION_COLOR[g], f"{g} (n={n[g]})")
    ax.axvline(0, color="k", lw=0.5)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set(xlabel="time from ME onset (s)", ylabel="z")
    ax.set_title("b   DA and NE at ME onsets", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)
    fig.suptitle(f"DA, NE and ME at ME onsets (mean ± SEM over {unit})\n{site_rule_text()}",
                 x=0.01, ha="left", fontsize=10)
    return fig


def plot_types_sites(res, unit="animals"):
    """§2 under the site rule: traces by movement type per region, and per-``unit`` responses.
    Site points follow shared.style (filled circle = L, hollow triangle = R)."""
    tr, n = res["traces"][unit], res["n"][unit]
    regions = _regions(res)
    tab = res[unit[:-1]]  # "animal" / "site"
    fig = plt.figure(figsize=(5.6 * len(regions), 9))
    gs = GridSpec(2, len(regions), figure=fig, hspace=0.55, wspace=0.35, top=0.86)
    for j, g in enumerate(regions):
        ax = fig.add_subplot(gs[0, j])
        for typ in TYPES:
            if (typ, g) in tr:
                plot_mean_sem(ax, ETA_LAGS, tr[(typ, g)], TYPE_COLOR[typ], typ)
        ax.axvline(0, color="k", lw=0.5)
        ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
        ax.set(xlabel="time from onset (s)", ylabel=_unit_of(g))
        ax.set_title(f"{REGION_LABEL[g]}, n = {n[g]} {unit}", loc="left", color=REGION_COLOR[g])
        if j == 0:
            ax.legend(fontsize=7)
        _style_ax(ax)
        ax = fig.add_subplot(gs[1, j])
        df = tab.xs(g, level="region")
        if unit == "sites" and g != "ME":
            kw = lambda idx: sty.marker_kw(idx[-1])  # index (subject, site, channel)
        else:
            kw = lambda idx, c=REGION_COLOR[g]: _point_kw(c, None)
        strip_by_measure(ax, df, TYPES, TYPES, REGION_COLOR[g], f"response ({_unit_of(g)})",
                         title=f"{g} response, 0–1 s", point_kw=kw)
    fig.suptitle(f"Instructed and uninstructed movement (mean ± SEM over {unit})\n"
                 f"{site_rule_text()}", x=0.01, ha="left")
    return fig


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def _save(fig, fig_dir, name, png=True):
    """Save ``fig`` as PDF (and PNG at dpi 150) under ``fig_dir``; returns the PDF path."""
    path = os.path.join(fig_dir, f"{name}.pdf")
    fig.savefig(path, bbox_inches="tight")
    if png:
        fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def default_fig_name(selection="pairs", subjects=None):
    parts = ["movement_responses", selection]
    if subjects:
        parts.append("-".join(str(s) for s in subjects))
    return "_".join(parts)


def main(data_dir, out_dir="/scratch", subjects=None, selection="pairs", me_root=ME_ROOT,
         window=Z_WINDOW, events_in_grid=True, cache_dir=None, fig_name=None, verbose=True,
         sessions=None, png=True):
    """Compute §1-3 and save the figures and tables to ``<out_dir>/<fig_name>/``.

    ``data_dir`` is the FIP asset root, or a list of roots (e.g. two older builds).
    ``selection`` is "pairs" (the pair rule) or "sites" (the site rule; see
    ``SITE_SESSIONS_NEED_ME``). ``window`` and ``events_in_grid`` default to the stored
    rows; pass ``window=NOTEBOOK_WINDOW, events_in_grid=False`` to reproduce fip_12.
    ``sessions`` (optional, "pairs" only) restricts the session table to these ``ses_idx``
    before the pair rule (e.g. fip_12's 97 sessions). ``png`` also saves each figure as PNG
    (dpi 150) next to the PDF.
    Returns the results dict of :func:`run` / :func:`run_sites` plus ``log`` (N at each step).
    """
    if selection not in ("pairs", "sites"):
        raise ValueError(f"selection must be 'pairs' or 'sites', not {selection!r}")
    matplotlib.use("Agg")  # here, not at import, so notebooks keep their own backend
    fig_name = fig_name or default_fig_name(selection, subjects)
    fig_dir = os.path.join(out_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)

    log = []
    table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
    cache_path = None
    if cache_dir:
        tag = "stored" if isinstance(window, str) else "_".join(str(w) for w in window)
        cache_path = os.path.join(cache_dir, f"{fig_name}_{tag}.pkl")
    if selection == "sites":
        if sessions is not None:
            raise ValueError("sessions= is only implemented for selection='pairs'")
        return _main_sites(table, data_dir, fig_dir, subjects, me_root, window, events_in_grid,
                           cache_path, log, verbose)
    kept, _animals = select_pairs(table, subjects, log=log, sessions=sessions)
    if kept.empty:
        print_log(log)
        raise SystemExit("no sessions survive the pair rule")
    recs, roles = load(kept, data_dir, me_root, window, cache_path, log, verbose=verbose)
    if not recs:
        raise SystemExit("no sessions with usable ME")
    res = run(recs, roles, events_in_grid)
    res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])

    for name, fig in (("me_onsets", plot_onsets(res)), ("movement_types", plot_types(res))):
        path = _save(fig, fig_dir, name, png)
        if verbose:
            print("saved", path)
    res["numbers"].to_csv(os.path.join(fig_dir, "numbers.csv"))
    res["type_animal"].to_csv(os.path.join(fig_dir, "responses_by_animal.csv"))
    res["log"].to_csv(os.path.join(fig_dir, "counts.csv"), index=False)
    if verbose:
        print(res["numbers"].to_string(float_format=lambda v: f"{v:.3g}"))
    return res


def _main_sites(table, data_dir, fig_dir, subjects, me_root, window, events_in_grid,
                cache_path, log, verbose):
    sites, load_rows, chans = select_sites(table, me_sessions(me_root, CAMERA), subjects, log=log)
    if sites.empty:
        print_log(log)
        raise SystemExit("no sites survive the site rule")
    recs = load_sites(load_rows, data_dir, me_root, window, cache_path=cache_path, log=log,
                      verbose=verbose)
    if not recs:
        raise SystemExit("no sessions left to analyse")
    res = run_sites(recs, chans, sites, events_in_grid)
    res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])
    res["rule"] = site_rule_text()
    for unit in ("animals", "sites"):
        for name, fig in ((f"me_onsets_{unit}", plot_onsets_sites(res, unit)),
                          (f"movement_types_{unit}", plot_types_sites(res, unit))):
            path = _save(fig, fig_dir, name, True)
            if verbose:
                print("saved", path)
    res["numbers"].to_csv(os.path.join(fig_dir, "numbers.csv"))
    res["site"].to_csv(os.path.join(fig_dir, "responses_by_site.csv"))
    res["animal"].to_csv(os.path.join(fig_dir, "responses_by_animal.csv"))
    sites.to_csv(os.path.join(fig_dir, "sites.csv"), index=False)
    res["log"].to_csv(os.path.join(fig_dir, "counts.csv"), index=False)
    if verbose:
        print(res["rule"])
        print(res["numbers"].to_string(float_format=lambda v: f"{v:.3g}"))
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/``; as a module, because the file uses absolute imports of
# ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.movement_responses --data-dir /data/DANE_bilateral/
#     python -m analysis.movement_responses --data-dir /data/DANE_bilateral/ --subjects 800886
#     python -m analysis.movement_responses --data-dir /data/DANE_bilateral/ --subjects 800886 808057
#     python -m analysis.movement_responses --data-dir /data/DANE_bilateral/ --selection sites
#     python -m analysis.movement_responses --data-dir /data/DANE_bilateral/ --notebook-window
#     python -m analysis.movement_responses --data-dir ROOT_A ROOT_B --me-root PATH --out-dir OUT
#     python -m analysis.movement_responses --data-dir /data/DANE_bilateral/ --notebook-window \
#         --sessions-file fip12_sessions.csv --fig-name movement_responses_fip12   # fip_12's sessions
#
# From Python or a notebook:
#
#     from analysis import movement_responses as mr
#     mr.main("/data/DANE_bilateral/")                                   # all subjects
#     mr.main("/data/DANE_bilateral/", subjects=["800886"])              # a subset
#     mr.main("/data/DANE_bilateral/", selection="sites")                # site rule
#     mr.main("/data/DANE_bilateral/", window=mr.NOTEBOOK_WINDOW,
#             events_in_grid=False)                                      # fip_12's settings
#
# ``sessions`` / ``--sessions-file`` (a CSV with a ``ses_idx`` column) restricts "pairs" to
# a session list before the pair rule. ``subjects`` is a list of subject ids (default: all). ``selection`` is "pairs" (default;
# same-side latNAcc DA + PL NE, one side per animal, >= 3 sessions) or "sites" (every site
# incl. ME, >= MIN_SESSIONS sessions, counting only sessions with usable ME). ``window`` is
# "stored" (default, z-score over the stored rows) or (pre_s, post_s) around the first /
# last go cue (padded, as fip_12). ``me_root`` is the ME table folder (default
# /data/fip_motion_energy_aligned). There is no regions argument: "pairs" fixes the signals
# to latNAcc DA and PL NE, and "sites" reports every region (PL, latNAcc, medNAcc, ME).
# Outputs go to ``<out_dir>/<fig_name>/``, each figure as PDF and PNG (dpi 150). "pairs":
# me_onsets.pdf, movement_types.pdf,
# numbers.csv, responses_by_animal.csv, counts.csv. "sites": me_onsets_{animals,sites}.pdf,
# movement_types_{animals,sites}.pdf, numbers.csv (both units), responses_by_site.csv,
# responses_by_animal.csv, sites.csv, counts.csv. ``out_dir`` defaults to /scratch and ``fig_name``
# to ``movement_responses_<selection>[_<subjects>]``. ``--cache-dir`` caches the loaded
# sessions (keyed on sessions and settings).
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, nargs="+", help="FIP asset root(s)")
    p.add_argument("--out-dir", default="/scratch")
    p.add_argument("--subjects", nargs="+", help="subject ids; default is all")
    p.add_argument("--selection", default="pairs", choices=["pairs", "sites"])
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--notebook-window", action="store_true",
                   help="fip_12's grid and event span (for checks)")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--fig-name", default=None)
    p.add_argument("--sessions-file", default=None,
                   help="CSV with a ses_idx column: restrict to these sessions (pairs only)")
    a = p.parse_args()
    nb = a.notebook_window
    ses = None if a.sessions_file is None else pd.read_csv(a.sessions_file)["ses_idx"].tolist()
    main(a.data_dir if len(a.data_dir) > 1 else a.data_dir[0], a.out_dir, a.subjects,
         a.selection, a.me_root, NOTEBOOK_WINDOW if nb else Z_WINDOW, not nb, a.cache_dir,
         a.fig_name, sessions=ses)
