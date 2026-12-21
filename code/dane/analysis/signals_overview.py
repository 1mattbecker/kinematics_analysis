"""
Stage 1: what do DA, NE and movement look like?

DA is dLight in lateral nucleus accumbens (latNAcc), NE is GCaMP in LC axons in prelimbic cortex (PL), and
movement is video motion energy (ME, bottom camera, whole frame, SDs above the session floor). This entry point
takes over ``me_task`` (M-1), ``movement_responses`` (M-2) and the trace panels of ``task_responses`` (the
``fip_15`` port). The M-16 cue zoom, the 3 Hz filter's timing limits and the check against Rachel's functions
are in ``analysis/signals_overview_supp.py``.

Sections (``SECTIONS``; status in brackets)
-------------------------------------------
``example``          [primary]     one session: DA, NE, ME, licks, go cues and outcomes.
``task_traces``      [primary]     DA, NE and ME aligned to the go cue and to the choice (outcome), by outcome.
``movement_contexts`` [primary]    DA, NE and ME in two contexts (added 2026-12-13, replaces ``movement_types`` as
                                   the primary view). Task: go-cue aligned, by outcome (rewarded, unrewarded, no
                                   response). Inter-trial: lick bouts starting > 2 s after a go cue, ME onsets with
                                   licking from such bouts, ME onsets without licking. Also the time from the last
                                   outcome and the last reward to each inter-trial event.
``movement_types``   [supporting]  DA, NE and ME at four kinds of movement: lick bouts starting <= 2 s after a go
                                   cue (split by that trial's outcome), lick bouts later than that (outside
                                   trials), and ME onsets with no lick and no task event nearby.
``me_outcome``       [primary]     ME by outcome at the go cue and the choice, both cameras computed; the
                                   rewarded - unrewarded ME 0.5-2 s after the choice per mouse (M-1 section 2).
``me_value``         [primary]     pre-cue ME vs Q_chosen per session, with the session-permutation null (M-1 3).
``side_camera``      [sensitivity] ``me_outcome`` and ``me_value`` on the side camera instead of the bottom one.
``me_onsets``        [supporting]  DA, NE and ME at every ME onset, and ME onsets per minute (M-2 section 1).
``me_value_cv``      [supporting]  cross-validated prediction of Q_chosen from pre-cue ME and RT (M-1 3b).
``clock``            [supporting]  the lick-triggered ME clock check (M-1 section 1).
``task_traces_rpe``  [supporting]  outcome-aligned DA and NE by Q_chosen third within outcome (fip_15 port;
                                   duplicates Rachel's PSTH module A-1, kept as a supporting view).
``nomove_sensitivity`` [sensitivity] the "ITI: no movement" controls of ``movement_contexts`` under other rules
                                   (``nomove_variants``): wider exclusion window, exact match on the last
                                   outcome's type, controls matched to each ITI type, targets > 2 s after a cue.

Data and selection
------------------
FIP sections (``example``, ``task_traces``, ``task_traces_rpe``, ``movement_contexts``, ``movement_types``,
``me_onsets``) read the
asset's ``data`` column (dF/F), interpolated onto a 20 Hz grid over the stored rows and z-scored there
(:mod:`shared.fip_sessions`); ME is bin-averaged onto the same grid on ``floor_sd``. Trial flags (``kept`` =
responded, no auto water, not the trial after it) come from the S-4 trial table (:mod:`shared.trial_table`, read
only). The site rule (:func:`shared.sites.select_sites_with_me`; ME is one more site per mouse) selects
sessions. One rule (review P-2, Matt 2026-12-18): the sections where ME enters (``movement_contexts``,
``movement_types``, ``me_onsets``, ``nomove_sensitivity``) count only sessions whose bottom camera passes the ME
screen (``site_need_me``), so every signal in those panels comes from the same sessions; the signal-only task traces
(``task_traces``, ``task_traces_rpe``) count every session with the channel (``task_site_need_me=False``; until
2026-12-19 they used the ME rule too). The ME site counts ME sessions under both, so in the task-trace panels DA and NE
come from more sessions than ME (296 vs 264 sessions on DANE_bilateral; n per trace in ``task_trace_n`` and on the
panel, review CHK2-4). ``movement_selection="pairs"`` uses the pair rule instead (the old
M-2 default: same-side DA + NE, one side per mouse, >= 3 sessions).

ME-only sections (``me_outcome``, ``me_value``, ``me_value_cv``, ``clock``, ``side_camera``) read no photometry:
every session of the ME table with trial tables, each camera that passes the screen, ME bin-averaged onto a
100 Hz grid from the first go cue - 30 s to the last + 30 s, ``floor_sd`` over that grid (M-1's reader).

Pooling: trial -> session mean -> site mean -> animal mean; mean +- SEM over animals; Wilcoxon signed-rank on
animal means. Nothing is random (the session-permutation null is exhaustive; strip-plot jitter has seed 0).

``LEGACY`` reproduces the old modules: ``task_traces`` minus the pre-cue baseline on the site rule counting every
session with the channel; ``movement_types`` on the pair rule; no lick refractory filter. The default
(``Settings()``) follows the 2026-12-10 agreed defaults (see ``docs/dane_results/stage1_signals_overview.md``).
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import pickle
import re
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared import paths as _paths
from shared import behavior as bu
from shared import config as cfg
from shared import fip_sessions as fsn
from shared import motion_energy as mem
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared import trial_table as s4
from shared.pairs import pair_filter
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

__all__ = ["Settings", "LEGACY", "SECTIONS", "run", "main", "plot_example", "plot_task_traces",
           "plot_movement_types", "plot_movement_contexts", "plot_context_timing", "plot_nomove_match", "plot_nomove_diff", "plot_nomove_sensitivity", "plot_me_outcome", "plot_me_value", "plot_side_camera", "plot_me_onsets",
           "plot_me_value_cv", "plot_clock", "plot_task_traces_rpe"]

NAME = "signals_overview"
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = s4.TABLE_DIR
OUT_DIR = _paths.REORG

SECTIONS = {
    "example": "primary",
    "task_traces": "primary",
    "movement_contexts": "primary",
    "movement_types": "supporting",
    "me_outcome": "primary",
    "me_value": "primary",
    "side_camera": "sensitivity",
    "me_onsets": "supporting",
    "me_value_cv": "supporting",
    "clock": "supporting",
    "task_traces_rpe": "supporting",
    "nomove_sensitivity": "sensitivity",
}
FIP_SECTIONS = {"task_traces", "task_traces_rpe", "movement_contexts", "movement_types", "me_onsets",
                "nomove_sensitivity"}
ME_ONLY_SECTIONS = {"me_outcome", "me_value", "side_camera", "me_value_cv", "clock"}


# --------------------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """Every analytic choice of stage 1. ``LEGACY`` reproduces the old modules."""

    # --- FIP grid (shared.fip_sessions) ---
    fs: float = 20.0                     #: grid rate, Hz
    z_window: str = "stored"             #: z-score window and grid: the stored rows
    camera: str = "BottomCamera"         #: default ME camera
    side_camera: str = "SideCameraRight"  #: the sensitivity camera
    me_norm: str = "floor_sd"            #: ME scale: SDs above the session's 1st percentile
    onset_fs: float = 100.0              #: ME onsets are detected on this grid (shared.motion_energy)
    # --- selection ---
    min_sessions: int = 5                #: sessions a site needs (cfg.MIN_SESSIONS)
    site_need_me: bool = True            #: movement sections: site rule counts only sessions with usable ME
    task_site_need_me: bool = False      #: task traces (signal only): every session with the channel counts (P-2)
    movement_selection: str = "sites"    #: "sites" (site rule, ME a site) or "pairs" (pair rule, old M-2)
    pair_min_sessions: int = 3           #: pair rule: same-side sessions an animal needs
    # --- task traces (fip_15 port, section 1) ---
    cue_lags: Tuple[float, float] = (-1.0, 3.0)      #: s from the go cue
    outcome_lags: Tuple[float, float] = (-1.0, 3.0)  #: s from the outcome (= choice lick, <= 1 ms apart)
    trace_baseline: str = "none"         #: "none" (z as recorded) or "precue" (minus mean -1..0 s before the cue)
    summary_win: Tuple[float, float] = (0.0, 2.0)  #: window mean of the traces for the numbers table, s
    min_group_trials: int = 3            #: a session enters a group's trace with this many trials
    min_rpe_sd: float = 0.05             #: RPE groups: sessions with a flatter within-outcome RPE are out
    drop_poor_fit: bool = True           #: RPE groups: poor_model_fit sessions are out
    # --- licks ---
    lick_refractory_s: Optional[float] = 0.040  #: refractory filter on licks (choice licks kept); None = off
    # --- movement types (M-2) ---
    instructed_s: float = 2.0            #: lick bouts starting <= this after a go cue are instructed, s
    lick_win: Tuple[float, float] = (-0.5, 1.0)   #: an ME onset "has licking" with a lick in onset + [a, b]
    pre_win: Tuple[float, float] = (-1.0, -0.2)   #: response = mean over resp_win minus mean over pre_win
    resp_win: Tuple[float, float] = (0.0, 1.0)
    #: where the baseline (pre_win) of an instructed bout sits: "go_cue" (pre_win before the go cue of the
    #: bout's trial; the bout's own pre_win holds the cue on ~36% of bouts) or "bout" (pre_win before the bout, old M-2)
    instructed_baseline: str = "go_cue"
    #: drop instructed bouts on auto-water trials (extra_reward > 0) from the instructed split (old M-2 kept them)
    instructed_drop_auto_water: bool = True
    min_events: int = 3                  #: a session enters a movement type with this many events
    span_post_s: float = 10.0            #: events from the first go cue to this long after the last
    eta_lags: Tuple[float, float] = (-2.0, 3.0)   #: lags of the event-triggered averages, s
    events_in_grid: bool = True          #: cut the event span to the stored grid
    # --- movement_contexts: "ITI: no movement" control times (A-2, Matt 2026-12-15) ---
    #: no ME onset and no lick in t + [a, b]: the span the ITI events are measured over (pre_win start to
    #: resp_win end), which is also the lick-free span of "ITI: ME onset without licking" (label_context's
    #: +-1 s together with lick_win)
    nomove_win: Tuple[float, float] = (-1.0, 1.0)
    nomove_grid_s: float = 0.1           #: candidate control times: a grid with this step over the event span, s
    #: matching variables, standardized per session by the candidates' SD: log time since the last outcome
    #: (exact match on whether there is one) and time in session
    nomove_match_vars: Tuple[str, ...] = ("log_since_outcome", "t_session")
    nomove_caliper: float = 0.2          #: largest standardized Euclidean distance of a match
    nomove_min_sep_s: float = 2.0        #: matched controls of a session at least this far apart (windows don't overlap)
    nomove_seed: int = 0                 #: order of the greedy matching (rng seeded with (seed, crc32 of ses_idx))
    #: a second exclusion window computed and stored beside the default (kind ``CTX_NOMOVE_ALT``; None = off). Both
    #: are fully supported: setting ``nomove_win`` to this span makes it the default. −2 to +3 s is the displayed span
    #: (``eta_lags``); the independent check (``docs/dane_reorg/check_no_movement.md``) recommends it as the default
    nomove_win_alt: Optional[Tuple[float, float]] = (-2.0, 3.0)
    nomove_pre_level_win: Tuple[float, float] = (-2.0, -1.0)  #: balance: pre-event level window, s from the event
    nomove_high_sd: float = 2.5          #: ME check: a control window "holds high ME" with a sample > session mean + this
    nomove_high_win: Tuple[float, float] = (-1.0, 1.0)  #: ME check: the window searched for high ME, s
    nomove_onset_before: Tuple[float, float] = (-3.0, -1.0)  #: ME check: "after an onset" if one lies in t + this
    #: post hoc subsets of the default controls (no re-matching): also no ME onset and no lick in t + span
    nomove_posthoc: Tuple[Tuple[float, float], ...] = ((-2.0, -1.0), (1.0, 3.0))
    #: section nomove_sensitivity: (name, overrides) per variant; overrides are Settings fields, plus
    #: "exact_last_outcome" (exact match on the type of the last finished trial: rewarded / unrewarded / no
    #: response), "own_targets" (each ITI type matched to its own controls) and "targets_iti_rule" (ME onsets without
    #: licking only if > instructed_s after the preceding go cue and before the next one, for the event and the match)
    nomove_variants: Tuple[Tuple[str, Tuple[Tuple[str, object], ...]], ...] = (
        ("default", ()),
        ("exclusion −2 to +3 s", (("nomove_win", (-2.0, 3.0)),)),
        ("exact last outcome type", (("exact_last_outcome", True),)),
        ("own-matched controls", (("own_targets", True),)),
        ("exact outcome type + own-matched", (("exact_last_outcome", True), ("own_targets", True))),
        ("targets > 2 s after go cue", (("targets_iti_rule", True),)),
    )
    # --- ME-only reader (M-1) ---
    me_fs: float = 100.0                 #: grid rate of the ME-only reader, Hz
    me_pad_s: float = 30.0               #: grid from first go cue - pad to last go cue + pad
    me_cameras: Tuple[str, ...] = ("BottomCamera", "SideCameraRight")
    me_cue_lags: Tuple[float, float] = (-2.0, 5.0)
    me_choice_lags: Tuple[float, float] = (-1.0, 4.0)
    outcome_win: Tuple[float, float] = (0.5, 2.0)   #: ME after the choice for rewarded - unrewarded, s
    me_min_trials: int = 3               #: a session enters an ME outcome trace with this many trials
    early_win: Tuple[float, float] = (-2.0, -1.0)   #: pre-cue ME windows, s from the go cue
    late_win: Tuple[float, float] = (-1.0, 0.0)
    prelick_win: Tuple[float, float] = (-0.5, 0.0)  #: s from the first lick
    min_q_trials: int = 100              #: a session-camera needs this many complete responded trials
    n_folds: int = 5                     #: contiguous blocks for the cross-validated R²
    clock_lags: Tuple[float, float] = (-1.0, 1.0)
    clock_off_s: float = 0.15            #: a lick-triggered peak further than this from 0 is flagged
    # --- example session ---
    example_session: str = "818586_2026-01-20"
    example_span: Tuple[float, float] = (900.0, 960.0)  #: s on the session clock

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1)


#: the old modules' choices
LEGACY = Settings(site_need_me=False, task_site_need_me=False, movement_selection="pairs", trace_baseline="precue",
                  lick_refractory_s=None, instructed_baseline="bout", instructed_drop_auto_water=False)

# ---- labels and colours ----
PREDICTORS = {"ME −2…−1 s": "me_early", "ME −1…0 s": "me_late", "ME −0.5…0 s lick": "me_lick",
              "log RT": "log_rt"}
SETS = {"ME −2…−1 s": ["me_early"], "ME −1…0 s": ["me_late"], "ME −0.5…0 s lick": ["me_lick"],
        "ME windows": ["me_early", "me_late", "me_lick"], "log RT": ["log_rt"],
        "ME windows + RT": ["me_early", "me_late", "me_lick", "log_rt"]}
ME_TRIAL_COLS = ["trial", "goCue_start_time_in_session", "goCue_start_time_raw", "choice_time_in_session",
                 "reward_outcome_time_in_session", "animal_response", "earned_reward", "extra_reward",
                 "reward_time_in_session",
                 "Q_chosen"]
LICK_EVENTS = ("left_lick_time", "right_lick_time")
TYPES = ["instructed, rewarded", "instructed, unrewarded", "uninstructed lick bout", "movement, no lick"]
TYPE_LABEL = {"instructed, rewarded": "rewarded trial licking", "instructed, unrewarded": "unrewarded trial licking",
              "uninstructed lick bout": "lick bout outside trials", "movement, no lick": "movement without licking"}
DIFFS = ("uninstructed − instructed unrewarded", "no-lick movement − uninstructed bout")
#: movement_contexts: task events (go-cue aligned, by outcome) and inter-trial events
CTX_TASK = ["task: rewarded", "task: unrewarded", "task: no response"]
CTX_NOMOVE = "ITI: no movement"   #: control times, matched to "ITI: ME onset without licking" (A-2)
CTX_NOMOVE_TARGET = "ITI: ME onset without licking"
CTX_ITI_EVENTS = ["ITI: lick bout", "ITI: ME onset with licking", "ITI: ME onset without licking"]
CTX_NOMOVE_ALT = "ITI: no movement (alt window)"   #: the same, with ``Settings.nomove_win_alt``
CTX_ITI = [*CTX_ITI_EVENTS, CTX_NOMOVE, CTX_NOMOVE_ALT]
CTX_KINDS = CTX_TASK + CTX_ITI
#: what the main figures show (the default window only)
CTX_ITI_PLOT = [*CTX_ITI_EVENTS, CTX_NOMOVE]
CTX_KINDS_PLOT = CTX_TASK + CTX_ITI_PLOT
#: each ITI event type minus the matched no-movement control (session-paired, then site -> mouse)
CTX_DIFF = {f"{k} − no movement": k for k in CTX_ITI_EVENTS}
CTX_DIFF_ALT = {f"{k} − no movement (alt window)": k for k in CTX_ITI_EVENTS}
NOMOVE_KIND = {"default": CTX_NOMOVE, "alt": CTX_NOMOVE_ALT}
CTX_LABEL = {"task: rewarded": "rewarded", "task: unrewarded": "unrewarded", "task: no response": "no response",
             "ITI: lick bout": "lick bout", "ITI: ME onset with licking": "ME onset, licking",
             "ITI: ME onset without licking": "ME onset, no licking", CTX_NOMOVE: "no onset or lick (matched)",
             CTX_NOMOVE_ALT: "no onset or lick, alt window"}
ME_CHANNEL = "ME-BottomCamera"
SITE_REGION_MAP = {**cfg.REGION_MAP, ME_CHANNEL: "ME"}
SITE_CHANNEL_ORDER = [*cfg.CHANNEL_ORDER, ME_CHANNEL]
SITE_REGIONS = [*cfg.REGION_ORDER, "ME"]
TRACE_REGIONS = ["latNAcc", "PL", "medNAcc", "ME"]
SIG_OF_REGION = {"latNAcc": "DA", "PL": "NE", "medNAcc": "DA medNAcc", "ME": "ME"}
SIG_OF_PAIR = {"da": "DA", "ne": "NE", "me": "ME"}
QCH_EDGES = [0.0, 1 / 3, 2 / 3, 1.01]
QCH_BINS = ["Qch 0", "Qch 0.33", "Qch 0.66"]
RPE_ORDER = ["Qch 0.66", "Qch 0.33", "Qch 0"]
RPE_RANGE = {("rewarded", "Qch 0.66"): "RPE 0–0.33", ("rewarded", "Qch 0.33"): "RPE 0.33–0.67",
             ("rewarded", "Qch 0"): "RPE 0.67–1", ("unrewarded", "Qch 0.66"): "RPE −1 to −0.67",
             ("unrewarded", "Qch 0.33"): "RPE −0.67 to −0.33", ("unrewarded", "Qch 0"): "RPE −0.33–0"}

_OKABE_ITO = {"orange": "#E69F00", "sky_blue": "#56B4E9", "bluish_green": "#009E73", "blue": "#0072B2",
              "vermillion": "#D55E00", "reddish_purple": "#CC79A7"}
_NEUTRAL = "#666666"
SIG_COLOR = {"DA": sty.region_color["latNAcc"], "NE": sty.region_color["PL"], "ME": "0.25",
             "DA medNAcc": _OKABE_ITO["sky_blue"]}
SIG_LABEL = {"DA": "DA (lateral NAc, dLight)", "NE": "NE (PL, LC-axon GCaMP)", "ME": "ME (bottom camera)",
             "DA medNAcc": "DA (medial NAc)"}
COND_COLOR = {"rewarded": _OKABE_ITO["orange"], "unrewarded": "#9b9b9b"}
#: cameras in greys, not the DA / NE colours: bottom = the ME colour (dark grey), side = mid grey
CAM_COLOR = {"BottomCamera": SIG_COLOR["ME"], "SideCameraRight": "0.62"}
CAM_LABEL = {"BottomCamera": "Bottom camera", "SideCameraRight": "Side camera"}
TYPE_COLOR = {"instructed, rewarded": _OKABE_ITO["orange"], "instructed, unrewarded": "0.55",
              "uninstructed lick bout": _OKABE_ITO["bluish_green"], "movement, no lick": _OKABE_ITO["reddish_purple"]}
CTX_COLOR = {"task: rewarded": _OKABE_ITO["orange"], "task: unrewarded": "0.55", "task: no response": "0.15",
             "ITI: lick bout": _OKABE_ITO["bluish_green"], "ITI: ME onset with licking": _OKABE_ITO["sky_blue"],
             "ITI: ME onset without licking": _OKABE_ITO["reddish_purple"], CTX_NOMOVE: "0.35",
             CTX_NOMOVE_ALT: "0.6"}
CTX_LS = {CTX_NOMOVE: "--", CTX_NOMOVE_ALT: ":"}
#: ME predictors in the ME colour (dark grey); RT, not a signal, in mid grey; ME + RT in between
PRED_COLOR = {**{k: SIG_COLOR["ME"] for k in list(PREDICTORS)[:3]}, "log RT": "0.62"}
SET_COLOR = {**{k: SIG_COLOR["ME"] for k in list(SETS)[:4]}, "log RT": "0.62", "ME windows + RT": "0.45"}
ME_UNIT = "SD above floor"


def _lags(span, fs):
    return np.arange(span[0], span[1] + 1e-9, 1 / fs)


def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def _quiet():
    """Warnings that NaN-aware means and small-n Wilcoxon tests raise by design."""
    ctx = warnings.catch_warnings()
    ctx.__enter__()
    for msg in ("Mean of empty slice", "Degrees of freedom <= 0", "Sample size too small",
                "Exact p-value calculation", "invalid value encountered", "An input array is constant"):
        warnings.filterwarnings("ignore", message=msg)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    return ctx


class Counts:
    """n at every filter, one row per step: section, step, camera, sessions, sites, mice, trials, n."""

    def __init__(self):
        self.rows = []

    def add(self, section, step, camera="", sessions=np.nan, sites=np.nan, mice=np.nan, trials=np.nan,
            n=np.nan):
        self.rows.append(dict(section=section, step=step, camera=camera, sessions=sessions, sites=sites,
                              mice=mice, trials=trials, n=n))

    def frame(self):
        return pd.DataFrame(self.rows, columns=["section", "step", "camera", "sessions", "sites", "mice",
                                                "trials", "n"])


# ======================================================================================
# FIP reading and selection
# ======================================================================================
def _load_chunk(args):
    rows, roots, s, me_root, trial_cols = args
    recs = fsn.load_sessions(rows, roots, fs=s["fs"], window=s["z_window"], me_root=me_root,
                             camera=s["camera"], me_norm=s["me_norm"], onset_fs=s["onset_fs"],
                             trial_cols=trial_cols, verbose=False)
    for r in recs:
        r.pop("dff", None)
        r.pop("me_raw", None)
    return recs


def load_fip(rows, data_dir, settings, me_root=ME_ROOT, n_jobs=4, trial_cols=tuple(s4.TRIAL_COLS)):
    """Read the sessions in ``rows`` (``ses_idx, subject_id, channel``) onto the grid, ``n_jobs`` processes.

    Records are returned sorted by ``ses_idx`` (as :func:`shared.fip_sessions.load_sessions` orders them).
    """
    ses = sorted(rows["ses_idx"].unique())
    if not ses:
        return []
    n_jobs = max(1, min(n_jobs, len(ses)))
    sdict = dict(fs=settings.fs, z_window=settings.z_window, camera=settings.camera, me_norm=settings.me_norm,
                 onset_fs=settings.onset_fs)
    chunks = [(rows[rows["ses_idx"].isin(ses[i::n_jobs])], _roots(data_dir), sdict, me_root, list(trial_cols))
              for i in range(n_jobs)]
    if n_jobs == 1:
        recs = _load_chunk(chunks[0])
    else:
        with ProcessPoolExecutor(n_jobs) as ex:
            recs = [r for part in ex.map(_load_chunk, chunks) for r in part]
    return sorted(recs, key=lambda r: r["ses_idx"])


def select_sites(table, settings, me_root=ME_ROOT, subjects=None, counts=None, section="selection", need_me=None):
    """Site rule with ME as one more site (``ME_CHANNEL``); ``need_me`` default ``settings.site_need_me``.
    Returns ``(sites, load_rows, chans)``."""
    log = []
    me_ok = mem.me_sessions(me_root, settings.camera)
    need_me = settings.site_need_me if need_me is None else need_me
    sites, load_rows, chans = select_sites_with_me(
        table, me_ok, subjects, settings.min_sessions, need_me=need_me, me_channel=ME_CHANNEL,
        region_map=SITE_REGION_MAP, channel_order=SITE_CHANNEL_ORDER, regions=SITE_REGIONS, log=log)
    if counts is not None:
        for step, n, animals in log:
            counts.add(section, f"site rule: {step}", n=n, mice=animals)
    return sites, load_rows, chans


def select_pairs(table, settings, subjects=None, counts=None, section="selection"):
    """Pair rule (:func:`shared.pairs.pair_filter`). Returns ``(kept, animals)``."""
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
    if counts is not None:
        counts.add(section, "pair rule: session table", sessions=table["ses_idx"].nunique(),
                   mice=table["subject_id"].nunique())
    kept, animals = pair_filter(table, settings.pair_min_sessions)
    if counts is not None:
        counts.add(section, "pair rule: same-side DA+NE pairs (session x side)",
                   n=int(animals[["L", "R"]].sum().sum()), mice=len(animals))
        counts.add(section, f"pair rule: one side per animal, >= {settings.pair_min_sessions} sessions",
                   sessions=len(kept), mice=kept["subject_id"].nunique())
    return kept, animals


def apply_refractory(rec, refractory_s):
    """Drop licks closer than ``refractory_s`` to the last kept lick (both spouts; choice licks kept).

    Rewrites ``rec["licks"]`` and ``rec["lick_events"]``; records the number dropped in ``rec["licks_dropped"]``.
    """
    if not refractory_s:
        rec["licks_dropped"] = 0
        return rec
    le = rec["lick_events"].sort_values("timestamps", kind="stable")
    t = le["timestamps"].to_numpy(float)
    keep = s4.kept_lick_mask(t, rec["trials"], refractory_s)   # the one lick rule (review L-1)
    rec["licks_dropped"] = int((~keep).sum())
    rec["lick_events"] = le[keep]
    rec["licks"] = np.sort(le["timestamps"].to_numpy()[keep])
    return rec


# ======================================================================================
# section example: one session
# ======================================================================================
def example_session(settings, data_dir=DATA_DIR, me_root=ME_ROOT, table=None):
    """Grid traces of every channel, ME, licks and task events of ``settings.example_session`` in
    ``settings.example_span``. Returns ``(traces, events)`` (tidy)."""
    ses = settings.example_session
    table = session_table_from_asset(data_dir) if table is None else table
    rows = table[table["ses_idx"] == ses][["ses_idx", "subject_id", "channel"]]
    if rows.empty:
        raise ValueError(f"example session {ses} is not in the asset")
    rec = load_fip(rows, data_dir, settings, me_root, n_jobs=1)[0]
    rec = apply_refractory(rec, settings.lick_refractory_s)
    a, b = settings.example_span
    t = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    m = (t >= a) & (t <= b)
    sig = {cfg.fip_key(ch): rec["z"][ch] for ch in rec["channels"]}
    if rec["me"] is not None:
        sig["ME"] = rec["me"]
    traces = pd.concat([pd.DataFrame(dict(session=ses, signal=k, t=t[m], value=np.asarray(v, float)[m]))
                        for k, v in sig.items()], ignore_index=True)
    tr = s4.trial_flags(rec["trials"])
    ev = []
    for _, r in tr.iterrows():
        ev.append(("go cue", r["go_cue"]))
        if r["responded"]:
            ev.append(("rewarded" if r["rewarded"] else "unrewarded", r["outcome"]))
    ev += [("lick", x) for x in rec["licks"]]
    ev += [("ME onset", x) for x in (rec["me_onsets"] if rec["me_onsets"] is not None else [])]
    events = pd.DataFrame(ev, columns=["kind", "t"])
    events = events[(events["t"] >= a) & (events["t"] <= b)].assign(session=ses).reset_index(drop=True)
    return traces, events


# ======================================================================================
# section task_traces (+ task_traces_rpe): DA, NE and ME by outcome (fip_15 port, traces)
# ======================================================================================
def qch_bin(q):
    """Rachel's Q_chosen third (``Qch-binned3`` without the outcome prefix); NaN outside 0-1.01."""
    return pd.cut(pd.Series(q, dtype=float), bins=QCH_EDGES, labels=QCH_BINS, include_lowest=True,
                  right=True).astype(object).where(lambda s: s.notna(), np.nan).to_numpy()


def poor_fit_sessions(roots, counts=None, section="task_traces_rpe"):
    """Sessions flagged ``poor_model_fit`` in ``df_sess_<subject>.csv`` of ``roots`` (any row True)."""
    files = [os.path.join(r, f) for r in _roots(roots) if os.path.isdir(r)
             for f in sorted(os.listdir(r)) if f.startswith("df_sess_") and f.endswith(".csv")]
    tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit")) for f in files]
    tabs = [t for t in tabs if "poor_model_fit" in t]
    if not tabs:
        if counts is not None:
            counts.add(section, "poor_model_fit flag not found: nothing dropped", n=0)
        return set()
    d = pd.concat(tabs, ignore_index=True)
    flag = d.groupby("ses_idx")["poor_model_fit"].apply(lambda x: bool(x.fillna(False).astype(bool).any()))
    out = set(flag.index[flag])
    if counts is not None:
        counts.add(section, "poor_model_fit flagged sessions", sessions=len(out))
    return out


def trace_items(recs, chans, kept_tr, signals, settings, counts=None):
    """Per site x session: trials x lags around the go cue and around the outcome, on kept trials.

    FIP: z (minus ``baseline_precue`` of the S-4 table when ``trace_baseline == "precue"``); ME: the grid ME
    (never baseline-subtracted). Cut at the next go cue (:func:`shared.trial_table.peri`).
    Returns ``{align: [item]}``, item = ``subject, site, region, sig, session, trials, lags, M`` (float32).
    """
    lags = {"go_cue": _lags(settings.cue_lags, settings.fs), "outcome": _lags(settings.outcome_lags, settings.fs)}
    base = signals.set_index(["session", "signal", "trial"])["baseline_precue"] \
        if settings.trace_baseline == "precue" else None
    by_ses = {s: g for s, g in kept_tr.groupby("session")}
    items = {k: [] for k in lags}
    for rec in recs:
        ses = rec["ses_idx"]
        t = by_ses.get(ses)
        if t is None:
            continue
        for ch in chans.get(ses, []):
            if ch == ME_CHANNEL:
                if rec["me"] is None:
                    continue
                x, region, site = np.asarray(rec["me"], float), "ME", f"{rec['subject_id']}|ME"
            else:
                key = cfg.fip_key(ch)
                if key not in rec["z"]:
                    continue
                x, region, site = np.asarray(rec["z"][key], float), cfg.region_of(key), cfg.site_id(rec["subject_id"], key)
            tt = t
            if base is not None and region != "ME":
                tt = t.merge(signals[(signals["session"] == ses) & (signals["signal"] == cfg.fip_key(ch))]
                             [["trial", "baseline_precue"]], on="trial")
            for align, lg in lags.items():
                M = s4.peri(x, rec["t0"], rec["fs"], tt[align].to_numpy(), tt["next_cue"].to_numpy(), lg)
                if base is not None and region != "ME":
                    M = M - tt["baseline_precue"].to_numpy()[:, None]
                items[align].append(dict(subject=str(rec["subject_id"]), site=site, region=region, sig=region,
                                         session=ses, trials=tt["trial"].to_numpy(), lags=lg,
                                         M=M.astype(np.float32)))
    if counts is not None:
        it = pd.DataFrame([dict(subject=i["subject"], session=i["session"], site=i["site"], region=i["region"],
                                n=len(i["trials"])) for i in items["outcome"]])
        for reg in TRACE_REGIONS:
            g = it[it["region"] == reg] if len(it) else it
            if len(g):
                counts.add("task_traces", f"{reg}: site x session traces (kept trials)", sessions=g["session"].nunique(),
                           sites=g["site"].nunique(), mice=g["subject"].nunique(), trials=int(g["n"].sum()), n=len(g))
    return items


def rpe_flags(trials, settings, poor_fit=(), counts=None):
    """Sessions out of the RPE groups (flat RPE, poor_model_fit) and trials before each session's first reward."""
    trials = trials.copy()
    sd = trials.groupby(["session", "rewarded"])["RPE_earned"].std().unstack().min(axis=1)
    excluded = {s: f"flat RPE (within-outcome SD {sd[s]:.3f})" for s in sd.index[sd < settings.min_rpe_sd]}
    for s in sorted(set(poor_fit) & set(trials["session"])):
        excluded[s] = (excluded[s] + "; " if s in excluded else "") + "poor_model_fit"
    trials["before_first_reward"] = trials.groupby("session")["rewarded"].transform(
        lambda r: r.cumsum().shift(fill_value=0) == 0)
    if counts is not None:
        left = trials[~trials["session"].isin(excluded)]
        counts.add("task_traces_rpe", "RPE groups: sessions before", sessions=trials["session"].nunique(),
                   mice=trials["subject"].nunique(), trials=len(trials))
        counts.add("task_traces_rpe", "RPE groups: - flat RPE or poor_model_fit sessions", sessions=len(excluded),
                   trials=int(trials["session"].isin(excluded).sum()))
        counts.add("task_traces_rpe", "RPE groups: - trials before the first reward",
                   trials=int(left["before_first_reward"].sum()))
        counts.add("task_traces_rpe", "RPE groups: - trials without Q_chosen",
                   trials=int((~left["before_first_reward"] & pd.isna(left["qbin"])).sum()))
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


def group_traces(items, trials, select, min_trials=3):
    """Mean trace per group: trials -> session (nanmean, >= ``min_trials``) -> site -> animal.

    Returns ``({(sig, group): (subjects, animals x lags)}, per-session trial counts)``.
    """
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
            if len(rows) < min_trials:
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


def trace_n(counts: pd.DataFrame, min_trials: int) -> pd.DataFrame:
    """Mice, sites and sessions behind each trace (signal x group x align) of :func:`group_traces`' counts: the
    site-sessions with at least ``min_trials`` trials (review CHK2-4: the signals of one panel differ)."""
    c = counts[counts["n_trials"] >= min_trials]
    return c.groupby(["align", "sig", "group"]).agg(mice=("subject", "nunique"), sites=("site", "nunique"),
                                                     sessions=("session", "nunique"), site_sessions=("session", "size"),
                                                     trials=("n_trials", "sum")).reset_index()


def _tidy_group_traces(d, lags, align):
    rows = []
    for (sig, grp), (subjects, arr) in d.items():
        grp = grp if isinstance(grp, str) else " ".join(grp)
        for s, tr in zip(subjects, np.atleast_2d(arr)):
            rows.append(pd.DataFrame(dict(align=align, signal=sig, group=grp, subject=s, lag_s=lags, value=tr)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["align", "signal", "group", "subject", "lag_s", "value"])


def trace_summary(traces, settings):
    """Mean of each animal's trace over ``summary_win`` after the event; per signal x align x group: mean over
    animals, SEM, n; and rewarded - unrewarded per animal with its Wilcoxon p."""
    a, b = settings.summary_win
    w = traces[(traces["lag_s"] >= a - 1e-9) & (traces["lag_s"] < b - 1e-9)]
    per = w.groupby(["align", "signal", "group", "subject"])["value"].mean().reset_index()
    rows = []
    for (align, sig), g in per.groupby(["align", "signal"]):
        p = g.pivot(index="subject", columns="group", values="value")
        for grp in p.columns:
            v = p[grp].dropna()
            m, pv, n = st.wilcoxon_animals(v)
            rows.append(dict(align=align, signal=sig, measure=f"{grp}, mean {a:g}–{b:g} s", mean=m,
                             sem=v.sem(), p=pv, animals_positive=f"{int((v > 0).sum())}/{n}", n_animals=n))
        if {"rewarded", "unrewarded"} <= set(p.columns):
            d = (p["rewarded"] - p["unrewarded"]).dropna()
            m, pv, n = st.wilcoxon_animals(d)
            rows.append(dict(align=align, signal=sig, measure=f"rewarded − unrewarded, mean {a:g}–{b:g} s",
                             mean=m, sem=d.sem(), p=pv, animals_positive=f"{int((d > 0).sum())}/{n}", n_animals=n))
    return pd.DataFrame(rows)


# ======================================================================================
# section movement_types (+ me_onsets): M-2
# ======================================================================================
def movement_events(rec, settings, with_anchors=False):
    """Onset times of the four movement types in one session (dict ``type -> times``).

    With ``with_anchors`` also returns the baseline anchor of each event (dict ``type -> times``; the
    baseline is ``pre_win`` around the anchor: the go cue of the bout's trial for instructed bouts when
    ``instructed_baseline == "go_cue"``, else the event itself) and per-session counts of the instructed bouts
    (dict: ``instructed`` before the auto-water filter, ``auto water``, ``auto water dropped``)."""
    if settings.instructed_baseline not in ("go_cue", "bout"):
        raise ValueError(f"instructed_baseline must be 'go_cue' or 'bout', not {settings.instructed_baseline!r}")
    tr = rec["trials"]
    cues = tr["goCue_start_time_in_session"].to_numpy()
    rewarded = bu.reward_delivered(tr) & (tr["animal_response"] < 2).to_numpy()   # water delivered (review H-1)
    auto = tr["extra_reward"].fillna(0).astype(float).to_numpy() > 0
    span = (np.nanmin(cues), np.nanmax(cues) + settings.span_post_s)
    if settings.events_in_grid:
        span = (max(span[0], rec["t0"]), min(span[1], rec["t0"] + (rec["n"] - 1) / rec["fs"]))
    le = rec["lick_events"]
    bouts = bu.lick_bouts(le[(le.timestamps >= span[0]) & (le.timestamps < span[1])])
    instr, uninstr = bu.classify_bout_times(bouts["onset"], cues[np.isfinite(cues)],
                                            go_response_window_s=settings.instructed_s,
                                            iti_min_post_cue_s=settings.instructed_s, iti_min_pre_next_s=0.0)
    order = np.argsort(cues)
    k = order[np.searchsorted(cues[order], instr, side="right") - 1]  # trial of each bout
    on_auto = auto[k]
    keep = ~on_auto if settings.instructed_drop_auto_water else np.ones(len(instr), bool)
    rew, unrew = keep & rewarded[k], keep & ~rewarded[k]
    ev = rec["me_onsets"] if rec["me_onsets"] is not None else np.empty(0)
    ev = ev[(ev >= span[0]) & (ev < span[1])]
    ev = ev[~su.near_any(ev, rec["licks"], *settings.lick_win)]
    ev = ev[bu.label_context(ev, tr, rec["licks"]) == "quiet"]
    events = {"instructed, rewarded": instr[rew], "instructed, unrewarded": instr[unrew],
              "uninstructed lick bout": uninstr, "movement, no lick": ev}
    if not with_anchors:
        return events
    base = cues[k] if settings.instructed_baseline == "go_cue" else instr
    anchors = {**events, "instructed, rewarded": base[rew], "instructed, unrewarded": base[unrew]}
    info = {"instructed": len(instr), "auto water": int(on_auto.sum()),
            "auto water dropped": int((on_auto & ~keep).sum())}
    return events, anchors, info


def _eta(x, rec, t, settings):
    return np.nanmean(su.peri_event_grid(x, rec["t0"], settings.fs, t, _lags(settings.eta_lags, settings.fs)), 0)


def _response(x, rec, t, settings, anchor=None):
    """Mean over ``resp_win`` after each event minus mean over ``pre_win`` around its anchor (default: the
    event itself), averaged over events."""
    anchor = t if anchor is None else anchor
    return np.nanmean(su.window_mean_grid(x, rec["t0"], settings.fs, t, *settings.resp_win)
                      - su.window_mean_grid(x, rec["t0"], settings.fs, anchor, *settings.pre_win))


def add_differences(tab, signals=("da", "ne")):
    """Paired differences per row (fip_12 section 2); ``signals=(None,)`` for columns named by type alone."""
    for s in signals:
        pre = "" if s is None else f"{s}: "
        tab[f"{pre}{DIFFS[0]}"] = tab[f"{pre}uninstructed lick bout"] - tab[f"{pre}instructed, unrewarded"]
        tab[f"{pre}{DIFFS[1]}"] = tab[f"{pre}movement, no lick"] - tab[f"{pre}uninstructed lick bout"]
    return tab


def movement_pairs(recs, roles, settings):
    """Pair rule (old M-2 default): per-session and per-animal tables, traces, numbers (wide, as M-2)."""
    sigs = ("da", "ne", "me")
    on_traces = {s: [] for s in sigs}
    ty_traces = {(k, s): [] for k in TYPES for s in sigs}
    on_rows, ty_rows, ev_info = [], [], []
    for rec in recs:
        r_ = roles[rec["ses_idx"]]
        x_of = {"da": rec["z"][r_["da"]], "ne": rec["z"][r_["ne"]], "me": rec["me"]}
        on = rec["me_onsets"]
        for s, x in x_of.items():
            on_traces[s].append((rec["subject_id"], _eta(x, rec, on, settings)))
        on_rows.append(dict(subject=rec["subject_id"], session=rec["ses_idx"],
                            onsets_per_min=len(on) / ((rec["n"] - fsn.n_lead(rec)) / settings.fs / 60)))
        r = dict(subject=rec["subject_id"], session=rec["ses_idx"])
        events, anchors, info = movement_events(rec, settings, with_anchors=True)
        ev_info.append(dict(subject=rec["subject_id"], session=rec["ses_idx"], **info))
        for typ, t in events.items():
            r[f"n {typ}"] = len(t)
            if len(t) < settings.min_events:
                continue
            for s in sigs:
                ty_traces[(typ, s)].append((rec["subject_id"], _eta(x_of[s], rec, t, settings)))
                r[f"{s}: {typ}"] = _response(x_of[s], rec, t, settings, anchors[typ])
        ty_rows.append(r)
    onset_sess, type_sess = pd.DataFrame(on_rows), pd.DataFrame(ty_rows)
    onset_animal = st.animal_means(onset_sess, ["onsets_per_min"], by_session=False)
    type_animal = st.animal_means(type_sess, [c for c in type_sess if c not in ("subject", "session")],
                                  by_session=False)
    type_animal = add_differences(type_animal)

    def row(measure, df, col):
        v = df[col]
        m, p, n = st.wilcoxon_animals(v)
        return dict(measure=measure, mean=m, p=p, animals_positive=f"{int((v > 0).sum())}/{n}")

    num = [dict(section="1", **row("ME onsets per minute", onset_animal, "onsets_per_min"))]
    num += [dict(section="2", **row(f"{s.upper()} {t}", type_animal, f"{s}: {t}")) for s in sigs for t in TYPES]
    num += [dict(section="2", **row(c, type_animal, c)) for c in type_animal if " − " in c]
    side = {rec["subject_id"]: _side(roles[rec["ses_idx"]]["da"]) for rec in recs}
    return dict(onset_sess=onset_sess, onset_traces=on_traces, onset_animal=onset_animal, type_sess=type_sess,
                type_traces=ty_traces, type_animal=type_animal, numbers=pd.DataFrame(num), side=side,
                event_info=pd.DataFrame(ev_info))


def _side(channel):
    m = re.search(r"\((L|R)\)", channel)
    return m.group(1) if m else None


def movement_sites(recs, chans, sites, settings):
    """Site rule: per session x site responses, site and animal tables, region traces, numbers (as M-2 sites)."""
    region_of = {cfg.fip_key(k): v for k, v in SITE_REGION_MAP.items()}
    rows, traces, ev_info = [], [], []
    for rec in recs:
        has_me = rec["me_status"] == "ok"
        ev, anchors, info = movement_events(rec, settings, with_anchors=True)
        ev_info.append(dict(subject=rec["subject_id"], session=rec["ses_idx"], **info))
        for ch in chans[rec["ses_idx"]]:
            if ch == ME_CHANNEL and not has_me:
                continue
            x = rec["me"] if ch == ME_CHANNEL else rec["z"][ch]
            site = cfg.site_id(rec["subject_id"], ch)
            r = dict(region=region_of[ch], subject=rec["subject_id"], site=site, channel=ch, session=rec["ses_idx"])
            if has_me:
                on = rec["me_onsets"]
                r["onsets_per_min"] = len(on) / ((rec["n"] - fsn.n_lead(rec)) / settings.fs / 60)
                traces.append((site, "ME onset", _eta(x, rec, on, settings)))
            for typ, t in ev.items():
                if typ == "movement, no lick" and not has_me:
                    continue
                r[f"n {typ}"] = len(t)
                if len(t) >= settings.min_events:
                    r[typ] = _response(x, rec, t, settings, anchors[typ])
                    traces.append((site, typ, _eta(x, rec, t, settings)))
            rows.append(r)
    sess = pd.DataFrame(rows)
    cols = [c for c in ["onsets_per_min", *TYPES, *[f"n {t}" for t in TYPES]] if c in sess]
    site = sess.groupby(["region", "subject", "site", "channel"])[cols].mean()
    site = add_differences(site, signals=(None,))
    animal = site.groupby(level=["region", "subject"]).mean()
    info = sites.set_index("site")
    by = {}
    for s_, measure, tr in traces:
        by.setdefault((measure, s_), []).append(tr)
    per = {}
    for (measure, s_), trs in by.items():
        per.setdefault((measure, info.at[s_, "region"]), []).append((s_, np.nanmean(np.stack(trs), 0)))
    rtr = {"sites": {}, "animals": {}}
    for key, lst in per.items():
        names, trs = zip(*lst)
        rtr["sites"][key] = (list(names), np.stack(trs))
        rtr["animals"][key] = st.group_means(trs, [info.at[s, "subject_id"] for s in names])
    num = []
    for region in SITE_REGIONS:
        if region not in site.index.get_level_values("region"):
            continue
        for measure in ["onsets_per_min", *TYPES, *DIFFS]:
            if measure == "onsets_per_min" and region != "ME":
                continue
            r = dict(region=region, measure=measure)
            for unit, tab in (("animals", animal), ("sites", site)):
                v = tab.xs(region, level="region")[measure] if measure in tab else pd.Series(dtype=float)
                m, p, n = st.wilcoxon_animals(v)
                r.update({f"mean ({unit})": m, f"p ({unit})": p, f"positive ({unit})": f"{int((v > 0).sum())}/{n}"})
            num.append(r)
    return dict(site_sess=sess, site=site, animal=animal, traces=rtr, numbers=pd.DataFrame(num),
                event_info=pd.DataFrame(ev_info))


def movement_tidy(res, rule):
    """Long tables from either rule: ``values`` (level, signal, subject, site, session, measure, value),
    ``traces`` (unit, signal, measure, subject, lag_s, value) and ``numbers`` (signal, measure, unit, mean, p,
    positive, n)."""
    vals, trs, nums = [], [], []
    lags = res["lags"]
    if rule == "pairs":
        ts = res["type_sess"].merge(res["onset_sess"], on=["subject", "session"], how="left")
        for _, r in ts.iterrows():
            for c in ts.columns:
                if c in ("subject", "session"):
                    continue
                if c == "onsets_per_min":
                    sig, meas = "ME", c
                elif c.startswith("n "):
                    sig, meas = "", c
                else:
                    s_, meas = c.split(": ", 1)
                    sig = SIG_OF_PAIR[s_]
                vals.append(("session", sig, r["subject"], "", r["session"], meas, r[c]))
        ta = res["type_animal"].join(res["onset_animal"])
        for subj, r in ta.iterrows():
            for c in ta.columns:
                if c == "onsets_per_min":
                    sig, meas = "ME", c
                elif c.startswith("n "):
                    sig, meas = "", c
                else:
                    s_, meas = c.split(": ", 1)
                    sig = SIG_OF_PAIR[s_]
                vals.append(("animal", sig, subj, "", "", meas, r[c]))
        for s_, lst in res["onset_traces"].items():
            for subj, tr in zip(*_group(lst)):
                trs.append(("animals", SIG_OF_PAIR[s_], "ME onset", subj, tr))
        for (typ, s_), lst in res["type_traces"].items():
            for subj, tr in zip(*_group(lst)):
                trs.append(("animals", SIG_OF_PAIR[s_], typ, subj, tr))
    else:
        for _, r in res["site_sess"].iterrows():
            for c in res["site_sess"].columns:
                if c in ("region", "subject", "site", "channel", "session") or pd.isna(r[c]):
                    continue
                vals.append(("session", SIG_OF_REGION[r["region"]], r["subject"], r["site"], r["session"], c, r[c]))
        for (region, subj, site, _ch), r in res["site"].iterrows():
            for c, v in r.items():
                vals.append(("site", SIG_OF_REGION[region], subj, site, "", c, v))
        for (region, subj), r in res["animal"].iterrows():
            for c, v in r.items():
                vals.append(("animal", SIG_OF_REGION[region], subj, "", "", c, v))
        for unit in ("sites", "animals"):
            for (measure, region), (names, arr) in res["traces"][unit].items():
                for nm, tr in zip(names, np.atleast_2d(arr)):
                    trs.append((unit, SIG_OF_REGION[region], measure, nm, tr))
    values = pd.DataFrame(vals, columns=["level", "signal", "subject", "site", "session", "measure", "value"])
    values["value"] = values["value"].astype(float)
    values = values[values["value"].notna()].reset_index(drop=True)
    traces = pd.concat([pd.DataFrame(dict(unit=u, signal=s_, measure=m, subject=n, lag_s=lags, value=tr))
                        for u, s_, m, n, tr in trs], ignore_index=True) if trs else pd.DataFrame()
    a = values[values["level"] == "animal"]
    units = [("animals", a)] + ([("sites", values[values["level"] == "site"])] if rule == "sites" else [])
    for unit, tab in units:
        for (sig, meas), g in tab.groupby(["signal", "measure"]):
            if meas.startswith("n ") or sig == "" or (meas == "onsets_per_min" and sig != "ME"):
                continue
            v = g["value"]
            m, p, n = st.wilcoxon_animals(v)
            nums.append(dict(signal=sig, measure=meas, unit=unit, mean=m, sem=v.sem(), p=p,
                             positive=f"{int((v > 0).sum())}/{n}", n=n))
    return values, traces, pd.DataFrame(nums)


def _group(lst):
    if not lst:
        return [], np.empty((0, 0))
    subj, traces = zip(*lst)
    return st.group_means(traces, subj)


# ======================================================================================
# ME-only sections (M-1): reader
# ======================================================================================
def _since_last(sorted_ev, t):
    """Time from the last of ``sorted_ev`` at or before each ``t`` (inf if none)."""
    t = np.asarray(t, float)
    j = np.searchsorted(sorted_ev, t, side="right") - 1
    d = np.full(len(t), np.inf)
    d[j >= 0] = t[j >= 0] - sorted_ev[j[j >= 0]]
    return d


def _match_vars(t, last_out):
    """The matching variables at times ``t``: log time since the last outcome (NaN without one) and time in
    session."""
    since = _since_last(last_out, t)
    with np.errstate(divide="ignore"):
        log_since = np.where(np.isfinite(since), np.log(np.maximum(since, 1e-3)), np.nan)
    return dict(log_since_outcome=log_since, t_session=np.asarray(t, float))


def _nomove_candidates(rec, settings, span, good_cues, licks):
    """Candidate control times of one session (see :func:`nomove_controls`) and their counts per step."""
    tr = rec["trials"]
    grid = np.arange(span[0], span[1], settings.nomove_grid_s)
    steps = {"grid": len(grid)}
    after_cue = _since_last(good_cues, grid) > settings.instructed_s
    before_next = np.searchsorted(good_cues, grid, side="right") < len(good_cues)
    quiet = bu.label_context(grid, tr, licks) == "quiet"
    cand = grid[after_cue & before_next & quiet]
    steps["between trials (ITI rule, quiet context)"] = len(cand)
    me_all = rec["me_onsets"] if rec["me_onsets"] is not None else np.empty(0)
    a, b = settings.nomove_win
    cand = cand[~su.near_any(cand, me_all, a, b) & ~su.near_any(cand, licks, a, b)]
    steps[f"no ME onset and no lick in {a:g} to {b:g} s"] = len(cand)
    return cand, steps


def _nomove_match(cand, targets, last_out, settings, rng, code_t=None, code_c=None):
    """Greedy nearest-neighbour matching of sorted ``targets`` to free ``cand`` (see :func:`nomove_controls`).
    ``code_t`` / ``code_c``: optional integer strata matched exactly (besides "has a previous outcome").
    Returns ``(chosen, dist)``: index into ``cand`` per target (-1 = unmatched) and its distance."""
    vt, vc = _match_vars(targets, last_out), _match_vars(cand, last_out)
    names = list(settings.nomove_match_vars)
    sd = {v: np.nanstd(vc[v]) if np.isfinite(vc[v]).sum() > 1 and np.nanstd(vc[v]) > 0 else 1.0 for v in names}
    zt = np.column_stack([vt[v] / sd[v] for v in names]) if names else np.zeros((len(targets), 0))
    zc = np.column_stack([vc[v] / sd[v] for v in names]) if names else np.zeros((len(cand), 0))
    has_t, has_c = np.isfinite(zt).all(1), np.isfinite(zc).all(1)
    if code_t is not None:
        has_t = has_t.astype(int) + 2 * np.asarray(code_t, int)
        has_c = has_c.astype(int) + 2 * np.asarray(code_c, int)
    # without a previous outcome: match on the finite variables only (exact on "has one")
    finite_cols_t = np.isfinite(zt)
    free = np.ones(len(cand), bool)
    chosen = np.full(len(targets), -1)
    dist = np.full(len(targets), np.nan)
    for i in rng.permutation(len(targets)):
        pool = free & (has_c == has_t[i])
        if not pool.any():
            continue
        cols = finite_cols_t[i]
        d = np.sqrt(np.nansum((zc[pool][:, cols] - zt[i, cols]) ** 2, 1))
        j_rel = int(np.argmin(d))
        if d[j_rel] > settings.nomove_caliper:
            dist[i] = d[j_rel]
            continue
        j = np.flatnonzero(pool)[j_rel]
        chosen[i], dist[i] = j, d[j_rel]
        free &= np.abs(cand - cand[j]) >= settings.nomove_min_sep_s
    return chosen, dist


def nomove_controls(rec, settings, span, good_cues, licks, last_out, targets):
    """"ITI: no movement" control times of one session, matched to ``targets`` (its ME onsets without licking).

    Candidates are grid times (step ``nomove_grid_s``) over ``span`` that follow the ITI rule (more than
    ``instructed_s`` after the preceding go cue and before the next one, and ``label_context`` "quiet", as the ME
    onsets without licking) and have no ME onset (all of the session's onsets) and no lick in t + ``nomove_win``.
    Each target, in a seeded random order, takes the nearest free candidate in the standardized matching
    variables (``nomove_match_vars``; per-session SD over the candidates; exact on whether a previous outcome
    exists) within ``nomove_caliper``; candidates closer than ``nomove_min_sep_s`` to a taken one are then no
    longer free. Returns ``(times, steps, pairs)``: control times (sorted), candidate counts per step, and one
    row per target (matched or not)."""
    cand, steps = _nomove_candidates(rec, settings, span, good_cues, licks)
    targets = np.sort(np.asarray(targets, float))
    rng = np.random.default_rng([settings.nomove_seed, zlib.crc32(str(rec["ses_idx"]).encode())])
    chosen, dist = _nomove_match(cand, targets, last_out, settings, rng)
    ok = chosen >= 0
    steps["matched"] = int(ok.sum())
    ctrl_t = np.full(len(targets), np.nan)
    ctrl_t[ok] = cand[chosen[ok]]
    pairs = pd.DataFrame(dict(target_t=targets, control_t=ctrl_t, distance=dist, matched=ok,
                              target_since_outcome=_since_last(last_out, targets),
                              control_since_outcome=np.where(ok, _since_last(last_out, np.nan_to_num(ctrl_t)), np.nan)))
    return np.sort(ctrl_t[ok]), steps, pairs


def context_events(rec, settings, with_controls=False):
    """Event times of the seven ``CTX_KINDS`` in one session (dict ``kind -> times``) and a table of the
    inter-trial events with the time since the last outcome and the last reward. With ``with_controls`` also the
    candidate counts per step (dict ``window -> steps``, window "default" or "alt") and the matching table of
    :func:`nomove_controls` (column ``window``).

    Task kinds are go cues (auto-water trials dropped), by outcome; their baseline is ``pre_win`` before the cue.
    ``ITI: lick bout`` is stage 1's uninstructed bout (onset > ``instructed_s`` after the preceding go cue, before
    the next one). ``ITI: ME onset without licking`` is stage 1's ``movement, no lick``. ``ITI: ME onset with
    licking`` is an ME onset > ``instructed_s`` after the preceding go cue and before the next one, not in a task
    context (``label_context``), with a lick in onset + ``lick_win``, every such lick from an inter-trial bout (so ME
    inside a reward bout that runs past ``instructed_s`` is out). ``ITI: no movement`` are control times matched to
    the ME onsets without licking (:func:`nomove_controls`)."""
    tr = rec["trials"]
    cues = tr["goCue_start_time_in_session"].to_numpy(float)
    resp = (tr["animal_response"] < 2).to_numpy()
    rewarded = bu.reward_delivered(tr) & resp            # water delivered (review H-1)
    auto = tr["extra_reward"].fillna(0).astype(float).to_numpy() > 0
    span = (np.nanmin(cues), np.nanmax(cues) + settings.span_post_s)
    if settings.events_in_grid:
        span = (max(span[0], rec["t0"]), min(span[1], rec["t0"] + (rec["n"] - 1) / rec["fs"]))
    ok = np.isfinite(cues) & (cues >= span[0]) & (cues < span[1])
    if settings.instructed_drop_auto_water:
        ok &= ~auto
    ev = {"task: rewarded": cues[ok & rewarded], "task: unrewarded": cues[ok & resp & ~rewarded],
          "task: no response": cues[ok & ~resp & ~bu.auto_water_no_response(tr)]}   # review CHK2-2
    good_cues = np.sort(cues[np.isfinite(cues)])
    le = rec["lick_events"]
    bouts = bu.lick_bouts(le[(le.timestamps >= span[0]) & (le.timestamps < span[1])]).sort_values("onset")
    _, iti_bouts = bu.classify_bout_times(bouts["onset"], good_cues, go_response_window_s=settings.instructed_s,
                                          iti_min_post_cue_s=settings.instructed_s, iti_min_pre_next_s=0.0)
    ev["ITI: lick bout"] = iti_bouts
    licks = np.asarray(rec["licks"], float)
    on, off = bouts["onset"].to_numpy(float), bouts["offset"].to_numpy(float)
    k = np.clip(np.searchsorted(on, licks, side="right") - 1, 0, None)
    lick_iti = (np.searchsorted(on, licks, side="right") > 0) & (licks <= off[k] + 1e-9) & np.isin(on, iti_bouts)[k] \
        if len(on) else np.zeros(len(licks), bool)
    me_on = rec["me_onsets"] if rec["me_onsets"] is not None else np.empty(0)
    me_on = me_on[(me_on >= span[0]) & (me_on < span[1])]
    has_lick = su.near_any(me_on, licks, *settings.lick_win)
    ctx = bu.label_context(me_on, tr, licks)
    ev["ITI: ME onset without licking"] = me_on[~has_lick & (ctx == "quiet")]
    after_cue = _since_last(good_cues, me_on) > settings.instructed_s
    before_next = np.searchsorted(good_cues, me_on, side="right") < len(good_cues)
    i0 = np.searchsorted(licks, me_on + settings.lick_win[0], side="left")
    i1 = np.searchsorted(licks, me_on + settings.lick_win[1], side="right")
    all_iti = np.array([c > a and bool(lick_iti[a:c].all()) for a, c in zip(i0, i1)], bool)
    task_ctx = np.isin(ctx, ["rewarded", "unrewarded", "cue, no response", bu.AUTO_NR_LABEL])
    ev["ITI: ME onset with licking"] = me_on[has_lick & after_cue & before_next & ~task_ctx & all_iti]
    out_t = tr["reward_outcome_time_in_session"].to_numpy(float)
    last_out = np.sort(out_t[resp & np.isfinite(out_t)])
    # since_reward: time since the last reward of a responded trial, water delivered (earned or auto water, review
    # H-1); an unresponded auto-water trial has no outcome time and is not counted
    last_rew = np.sort(out_t[rewarded & np.isfinite(out_t)])
    ev[CTX_NOMOVE], st0, pr0 = nomove_controls(rec, settings, span, good_cues, licks, last_out,
                                               ev[CTX_NOMOVE_TARGET])
    steps, pairs = {"default": st0}, [pr0.assign(window="default")]
    if settings.nomove_win_alt is not None:
        alt = dataclasses.replace(settings, nomove_win=tuple(settings.nomove_win_alt))
        ev[CTX_NOMOVE_ALT], st1, pr1 = nomove_controls(rec, alt, span, good_cues, licks, last_out,
                                                       ev[CTX_NOMOVE_TARGET])
        steps["alt"] = st1
        pairs.append(pr1.assign(window="alt"))
    else:
        ev[CTX_NOMOVE_ALT] = np.empty(0)
    pairs = pd.concat(pairs, ignore_index=True)
    timing = pd.concat([pd.DataFrame(dict(kind=kind, t=ev[kind], since_outcome=_since_last(last_out, ev[kind]),
                                          since_reward=_since_last(last_rew, ev[kind]))) for kind in CTX_ITI],
                       ignore_index=True)
    if with_controls:
        return {kd: ev[kd] for kd in CTX_KINDS}, timing, steps, pairs
    return {kd: ev[kd] for kd in CTX_KINDS}, timing


def _nomove_event_info(rec, pairs, settings):
    """Signal-independent facts about each target (ME onset without licking) and each matched control of one
    session, per window: last finished trial type, time since the last outcome and the last lick, ME onset or lick
    in the post hoc spans, ME onset in ``nomove_onset_before``."""
    tr = rec["trials"]
    licks = np.asarray(rec["licks"], float)
    me_all = rec["me_onsets"] if rec["me_onsets"] is not None else np.empty(0)
    rows = []
    for wname, g in pairs.groupby("window", sort=False):
        tg = g["target_t"].to_numpy(float)
        ct = g.loc[g["matched"], "control_t"].to_numpy(float)
        for role, t, matched in (("target", tg, g["matched"].to_numpy(bool)), ("control", ct, np.ones(len(ct), bool))):
            d = pd.DataFrame(dict(window=wname, role=role, t=t, matched=matched))
            d["last_type"] = pd.Series(_last_trial_type(tr, t)).map(LAST_TYPE).to_numpy()
            d["since_outcome"] = (g["target_since_outcome"] if role == "target"
                                  else g.loc[g["matched"], "control_since_outcome"]).to_numpy(float)
            d["since_lick"] = _since_last(licks, t)
            for a, b in settings.nomove_posthoc:
                d[f"onset or lick in {a:g} to {b:g} s"] = su.near_any(t, me_all, a, b) | su.near_any(t, licks, a, b)
            a, b = settings.nomove_onset_before
            d[f"onset in {a:g} to {b:g} s"] = su.near_any(t, me_all, a, b)
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _nomove_event_values(rec, x, info, settings):
    """``info`` with, for signal ``x``, each event's response (mean ``resp_win`` minus mean ``pre_win``) and pre-event
    level (``nomove_pre_level_win``); for ME also the session percentile of the ``nomove_win`` mean (default window)
    and whether a sample in ``nomove_high_win`` exceeds the session mean + ``nomove_high_sd``."""
    t = info["t"].to_numpy(float)
    d = info.copy()
    d["response"] = su.window_mean_grid(x, rec["t0"], settings.fs, t, *settings.resp_win) \
        - su.window_mean_grid(x, rec["t0"], settings.fs, t, *settings.pre_win)
    d["pre_level"] = su.window_mean_grid(x, rec["t0"], settings.fs, t, *settings.nomove_pre_level_win)
    if x is rec["me"]:
        xst = x[fsn.stored_slice(rec)]        # session statistics over the stored span, not the lead (2026-12-21)
        xs = np.sort(xst[np.isfinite(xst)])
        lvl = su.window_mean_grid(x, rec["t0"], settings.fs, t, *settings.nomove_win)
        d["me_level"] = lvl
        d["me_percentile"] = 100.0 * np.searchsorted(xs, lvl, side="right") / max(len(xs), 1)
        seg = su.peri_event_grid(x, rec["t0"], settings.fs, t, _lags(settings.nomove_high_win, settings.fs))
        with np.errstate(invalid="ignore"):
            d["me_high"] = np.nanmax(seg, 1) > np.nanmean(xst) + settings.nomove_high_sd
    return d


def _mouse_series(df, value, min_events=1):
    """Event values -> session mean (sessions with >= ``min_events``) -> site mean -> mouse mean."""
    g = df.dropna(subset=[value]).groupby(["subject", "site", "session"])[value]
    sess = g.mean()[g.size() >= min_events]
    return sess.groupby(level=["subject", "site"]).mean().groupby(level="subject").mean()


def _wilcoxon_row(v, **kw):
    m, p, n = st.wilcoxon_animals(v)
    return dict(**kw, mean=m, sem=v.sem(), p=p, positive=f"{int((v > 0).sum())}/{n}", n=n)


def nomove_summaries(events, steps, settings):
    """Tables from the per-event table of :func:`movement_contexts`, per window: ``nomove_balance`` (targets vs
    matched controls on variables not matched), ``nomove_me_check`` (is the control still?), ``nomove_da_cells``
    (DA control response by last finished trial x tercile of time since the outcome), ``nomove_posthoc`` (post hoc
    subsets of the default controls) and ``nomove_unmatched`` (unmatched targets per mouse)."""
    bal, chk, cells, post = [], [], [], []
    sig_ok = events["signal"].isin(["DA", "NE", "ME"])
    for wname, ew in events[sig_ok].groupby("window", sort=False):
        tgt = ew[(ew["role"] == "target") & ew["matched"]]
        ctl = ew[ew["role"] == "control"]
        # one row per event for the signal-independent variables (ME channel: one per session)
        t1, c1 = tgt[tgt["signal"] == "ME"], ctl[ctl["signal"] == "ME"]
        for typ in ("rewarded", "unrewarded", "no response", "none"):
            bal.append(dict(window=wname, variable=f"last finished trial: {typ} (% of events, pooled)",
                            targets=100 * (t1["last_type"] == typ).mean(), controls=100 * (c1["last_type"] == typ).mean()))
        rs_t = _mouse_series(t1.assign(v=(t1["last_type"] == "rewarded").astype(float)), "v")
        rs_c = _mouse_series(c1.assign(v=(c1["last_type"] == "rewarded").astype(float)), "v")
        bal.append(dict(window=wname, variable="last finished trial rewarded (share, mouse mean)", targets=rs_t.mean(),
                        controls=rs_c.mean(), **{k: v for k, v in _wilcoxon_row(rs_t - rs_c).items()
                                                 if k in ("p", "positive", "n")}, diff=(rs_t - rs_c).mean()))
        bal.append(dict(window=wname, variable="time since the last lick, median (s, pooled)",
                        targets=float(np.median(t1["since_lick"])), controls=float(np.median(c1["since_lick"]))))
        a, b = settings.nomove_pre_level_win
        for sig in ("DA", "NE", "ME"):
            vt = _mouse_series(tgt[tgt["signal"] == sig], "pre_level")
            vc = _mouse_series(ctl[ctl["signal"] == sig], "pre_level")
            d = (vt - vc).dropna()
            r = _wilcoxon_row(d)
            bal.append(dict(window=wname, variable=f"pre-event {sig} ({a:g} to {b:g} s), mouse mean", targets=vt.mean(),
                            controls=vc.mean(), diff=d.mean(), p=r["p"], positive=r["positive"], n=r["n"]))
        # is the control still? (ME channel)
        a, b = settings.nomove_onset_before
        ob = f"onset in {a:g} to {b:g} s"
        for role, e in (("control", c1), ("target", t1)):
            q = np.nanpercentile(e["me_percentile"], [25, 50, 75])
            chk.append(dict(window=wname, role=role, n=len(e), me_percentile_median=q[1], me_percentile_q25=q[0],
                            me_percentile_q75=q[2], pct_high=100 * e["me_high"].mean(),
                            pct_high_after_onset=100 * e.loc[e[ob], "me_high"].mean(),
                            pct_high_no_onset_before=100 * e.loc[~e[ob], "me_high"].mean(),
                            pct_onset_before=100 * e[ob].mean()))
        # DA control response by last finished trial x tercile of time since the outcome
        da = ctl[ctl["signal"] == "DA"].copy()
        fin = da["since_outcome"].replace(np.inf, np.nan)
        edges = np.nanpercentile(c1["since_outcome"].replace(np.inf, np.nan), [100 / 3, 200 / 3])
        da["tercile"] = np.where(fin.isna(), "no outcome", np.where(fin <= edges[0], "1", np.where(fin <= edges[1],
                                                                                                    "2", "3")))
        for (lt, tc), g in da.groupby(["last_type", "tercile"]):
            v = _mouse_series(g, "response")
            cells.append(_wilcoxon_row(v, window=wname, last_type=lt, tercile=tc,
                                       since_outcome_range=f"{edges[0]:.1f}, {edges[1]:.1f} s edges",
                                       n_controls=int(g.drop_duplicates(["session", "t"]).shape[0])))
        # post hoc subsets (default window only; no re-matching)
        if wname == "default":
            specs = [("none (default)", np.ones(len(ctl), bool))]
            cols = [f"onset or lick in {a:g} to {b:g} s" for a, b in settings.nomove_posthoc]
            spans = [f"{a:g} to {b:g} s" for a, b in settings.nomove_posthoc]
            for c, sp in zip(cols, spans):
                specs.append((f"post hoc: also no onset or lick in {sp}", ~ctl[c].to_numpy(bool)))
            if len(cols) > 1:
                specs.append((f"post hoc: also no onset or lick in {' nor in '.join(spans)}",
                              ~ctl[cols].any(axis=1).to_numpy()))
            tg_all = ew[ew["role"] == "target"]
            for name, keep in specs:
                sub = ctl[keep]
                n_ctl = int((sub["signal"] == "ME").sum())
                for sig in ("DA", "NE", "ME"):
                    vc = _mouse_series(sub[sub["signal"] == sig], "response", settings.min_events)
                    post.append(_wilcoxon_row(vc, subset=name, signal=sig, measure="control response",
                                              controls=n_ctl))
                    # event (ME onset without licking, all targets) − control, session-paired
                    g_t = tg_all[tg_all["signal"] == sig].groupby(["subject", "site", "session"])["response"]
                    s_t = g_t.mean()[g_t.size() >= settings.min_events]
                    g_c = sub[sub["signal"] == sig].groupby(["subject", "site", "session"])["response"]
                    s_c = g_c.mean()[g_c.size() >= settings.min_events]
                    d = (s_t - s_c).dropna().groupby(level=["subject", "site"]).mean().groupby(level="subject").mean()
                    post.append(_wilcoxon_row(d, subset=name, signal=sig,
                                              measure="ME onset without licking − control", controls=n_ctl))
    un = steps.copy()
    un["unmatched"] = un["targets"] - un["matched"]
    unm = un.groupby(["window", "subject"]).agg(sessions=("session", "nunique"), targets=("targets", "sum"),
                                                matched=("matched", "sum"), unmatched=("unmatched", "sum"),
                                                sessions_with_unmatched=("unmatched", lambda v: int((v > 0).sum())))
    return dict(nomove_balance=pd.DataFrame(bal), nomove_me_check=pd.DataFrame(chk),
                nomove_da_cells=pd.DataFrame(cells), nomove_posthoc=pd.DataFrame(post),
                nomove_unmatched=unm.reset_index())


def movement_contexts(recs, chans, settings):
    """Site rule: DA, NE and ME at the seven ``CTX_KINDS`` (and each ITI event type minus the matched no-movement
    control, ``CTX_DIFF``, session-paired). Returns tidy ``values`` (level, signal, subject, site,
    session, measure, value; ``n <kind>`` rows hold event counts), animal and site ``traces`` (unit, signal,
    measure, subject, lag_s, value), ``numbers`` (Wilcoxon over mice and over sites), ``timing`` (one row per
    inter-trial event), ``nomove_steps`` (candidate control times per step, window and session), ``nomove_pairs``
    (one row per ME onset without licking and window: its matched control), ``me_level`` / ``me_level_animal``
    (absolute ME, floor scale, around the ITI events and over the whole session), ``nomove_events`` (one row per
    target or control, window and site) and the tables of :func:`nomove_summaries`."""
    region_of = {cfg.fip_key(k): v for k, v in SITE_REGION_MAP.items()}
    lags = _lags(settings.eta_lags, settings.fs)
    rows, traces, timing, steps, pairs, me_level, ev_rows = [], [], [], [], [], [], []
    for rec in recs:
        has_me = rec["me_status"] == "ok"
        ev, tm, stp, pr = context_events(rec, settings, with_controls=True)
        timing.append(tm.assign(subject=rec["subject_id"], session=rec["ses_idx"]))
        if has_me:
            for wname, stw in stp.items():
                steps.append(dict(window=wname, subject=rec["subject_id"], session=rec["ses_idx"],
                                  targets=len(ev[CTX_NOMOVE_TARGET]), **stw))
            pairs.append(pr.assign(subject=rec["subject_id"], session=rec["ses_idx"]))
            info = _nomove_event_info(rec, pr, settings)
        for ch in chans[rec["ses_idx"]]:
            if ch == ME_CHANNEL and not has_me:
                continue
            x = rec["me"] if ch == ME_CHANNEL else rec["z"][ch]
            site = cfg.site_id(rec["subject_id"], ch)
            r = dict(region=region_of[ch], subject=rec["subject_id"], site=site, session=rec["ses_idx"])
            for kind, t in ev.items():
                if (kind.startswith("ITI: ME onset") or kind in (CTX_NOMOVE, CTX_NOMOVE_ALT)) and not has_me:
                    continue
                r[f"n {kind}"] = len(t)
                if len(t) >= settings.min_events:
                    r[kind] = _response(x, rec, t, settings)
                    traces.append((region_of[ch], rec["subject_id"], site, kind, _eta(x, rec, t, settings)))
                    if ch == ME_CHANNEL and kind in CTX_ITI:
                        # the ME level itself (floor scale, not baseline-subtracted): the check that the
                        # no-movement times are still
                        lv = {f"level {nm}": np.nanmean(su.window_mean_grid(x, rec["t0"], settings.fs, t, *w))
                              for nm, w in (("pre_win", settings.pre_win), ("resp_win", settings.resp_win),
                                            ("nomove_win", settings.nomove_win))}
                        me_level.append(dict(subject=rec["subject_id"], session=rec["ses_idx"], kind=kind,
                                             n=len(t), **lv))
            for dname, kind in CTX_DIFF.items():
                if kind in r and CTX_NOMOVE in r:
                    r[dname] = r[kind] - r[CTX_NOMOVE]
            for dname, kind in CTX_DIFF_ALT.items():
                if kind in r and CTX_NOMOVE_ALT in r:
                    r[dname] = r[kind] - r[CTX_NOMOVE_ALT]
            if has_me and len(info):
                ev_rows.append(_nomove_event_values(rec, x, info, settings).assign(
                    region=region_of[ch], signal=SIG_OF_REGION[region_of[ch]], subject=rec["subject_id"], site=site,
                    session=rec["ses_idx"]))
            if ch == ME_CHANNEL:
                lo, hi = rec["t0"], rec["t0"] + (rec["n"] - 1) / rec["fs"]
                xst = x[fsn.stored_slice(rec)]    # the stored span (2026-12-21: not the grid's lead)
                me_level.append(dict(subject=rec["subject_id"], session=rec["ses_idx"], kind="session (all samples)",
                                     n=int(np.isfinite(xst).sum()), **{f"level {nm}": float(np.nanmean(xst))
                                                                     for nm in ("pre_win", "resp_win", "nomove_win")}))
            rows.append(r)
    sess = pd.DataFrame(rows)
    cols = [c for c in [*CTX_KINDS, *[f"n {k}" for k in CTX_KINDS], *CTX_DIFF, *CTX_DIFF_ALT] if c in sess]
    site = sess.groupby(["region", "subject", "site"])[cols].mean()
    animal = site.groupby(level=["region", "subject"]).mean()
    vals = []
    for _, r in sess.iterrows():
        for c in cols:
            if pd.notna(r[c]):
                vals.append(("session", SIG_OF_REGION[r["region"]], r["subject"], r["site"], r["session"], c, r[c]))
    for lvl, tab in (("site", site), ("animal", animal)):
        for idx, r in tab.iterrows():
            region, subj = idx[0], idx[1]
            st_ = idx[2] if lvl == "site" else ""
            for c, v in r.items():
                if pd.notna(v):
                    vals.append((lvl, SIG_OF_REGION[region], subj, st_, "", c, v))
    values = pd.DataFrame(vals, columns=["level", "signal", "subject", "site", "session", "measure", "value"])
    values["value"] = values["value"].astype(float)
    tr = pd.DataFrame(traces, columns=["region", "subject", "site", "kind", "trace"])
    trs = []
    site_tr = {k: np.nanmean(np.stack(g["trace"].to_list()), 0) for k, g in tr.groupby(["region", "subject", "site", "kind"])}
    for (region, subj, st_, kind), x in site_tr.items():
        trs.append(pd.DataFrame(dict(unit="sites", signal=SIG_OF_REGION[region], measure=kind, subject=st_,
                                     lag_s=lags, value=x)))
    by_an = {}
    for (region, subj, st_, kind), x in site_tr.items():
        by_an.setdefault((region, subj, kind), []).append(x)
    for (region, subj, kind), xs in by_an.items():
        trs.append(pd.DataFrame(dict(unit="animals", signal=SIG_OF_REGION[region], measure=kind, subject=subj,
                                     lag_s=lags, value=np.nanmean(np.stack(xs), 0))))
    nums = []
    for unit, lvl in (("animals", "animal"), ("sites", "site")):
        tab = values[(values["level"] == lvl) & values["measure"].isin([*CTX_KINDS, *CTX_DIFF, *CTX_DIFF_ALT])]
        for (sig, meas), g in tab.groupby(["signal", "measure"]):
            v = g["value"]
            m, p, n = st.wilcoxon_animals(v)
            nums.append(dict(signal=sig, measure=meas, unit=unit, mean=m, sem=v.sem(), p=p,
                             positive=f"{int((v > 0).sum())}/{n}", n=n))
    lvl_cols = ["level pre_win", "level resp_win", "level nomove_win"]
    me_level = pd.DataFrame(me_level)
    if len(me_level):
        me_level_animal = me_level.groupby(["kind", "subject"])[lvl_cols].mean().reset_index()
    else:
        me_level_animal = pd.DataFrame(columns=["kind", "subject", *lvl_cols])
    events = pd.concat(ev_rows, ignore_index=True) if ev_rows else pd.DataFrame()
    out = dict(values=values, traces=pd.concat(trs, ignore_index=True), numbers=pd.DataFrame(nums),
               timing=pd.concat(timing, ignore_index=True), nomove_steps=pd.DataFrame(steps),
               nomove_pairs=pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(),
               me_level=me_level, me_level_animal=me_level_animal, nomove_events=events)
    if len(events):
        out.update(nomove_summaries(events, out["nomove_steps"], settings))
    return out


# ======================================================================================
# section nomove_sensitivity [sensitivity]: the no-movement controls under other matching rules
# ======================================================================================
LAST_TYPE = {0: "none", 1: "rewarded", 2: "unrewarded", 3: "no response", 4: "auto water, no response"}


def _last_trial_type(trials, t):
    """Type of the last trial finished at or before each ``t`` (code of ``LAST_TYPE``): a responded trial
    finishes at its outcome, an ignored one at its go cue; an ignored trial with auto water finishes at the water
    and has its own type (4, review CHK2-3)."""
    tr = trials
    resp = (tr["animal_response"] < 2).to_numpy()
    rew = bu.reward_delivered(tr)                        # water delivered, responded or not (review H-1)
    end = np.where(resp | rew, bu.reward_event_times(tr), tr["goCue_start_time_in_session"].to_numpy(float))
    code = np.where(bu.auto_water_no_response(tr), 4, np.where(rew, 1, np.where(resp, 2, 3)))
    ok = np.isfinite(end)
    end, code = end[ok], code[ok]
    o = np.argsort(end)
    end, code = end[o], code[o]
    j = np.searchsorted(end, np.asarray(t, float), side="right") - 1
    return np.where(j >= 0, code[np.maximum(j, 0)], 0)


def _variant(settings, overrides):
    """Settings with the Settings-field overrides applied, and the three extra flags."""
    ov = dict(overrides)
    flags = {k: bool(ov.pop(k, False)) for k in ("exact_last_outcome", "own_targets", "targets_iti_rule")}
    ov = {k: tuple(v) if isinstance(v, list) else v for k, v in ov.items()}
    return dataclasses.replace(settings, **ov), flags


def nomove_sensitivity(recs, chans, settings):
    """DA, NE and ME at the three ITI event types and their matched no-movement controls under each of
    ``settings.nomove_variants`` (session -> site -> mouse, Wilcoxon over mice). Returns ``numbers`` (variant,
    signal, measure, unit, mean, sem, p, positive, n; measures: each ITI type, its control, and type − control),
    ``values`` (animal level), ``traces`` (animal traces of the controls), ``steps`` (per variant and session:
    candidates, targets, matched per ITI type)."""
    region_of = {cfg.fip_key(k): v for k, v in SITE_REGION_MAP.items()}
    lags = _lags(settings.eta_lags, settings.fs)
    variants = [(name, *_variant(settings, ov)) for name, ov in settings.nomove_variants]
    rows, steps, traces = [], [], []
    for rec in recs:
        if rec["me_status"] != "ok":
            continue
        ev, _ = context_events(rec, settings)
        tr = rec["trials"]
        cues = tr["goCue_start_time_in_session"].to_numpy(float)
        span = (np.nanmin(cues), np.nanmax(cues) + settings.span_post_s)
        if settings.events_in_grid:
            span = (max(span[0], rec["t0"]), min(span[1], rec["t0"] + (rec["n"] - 1) / rec["fs"]))
        good_cues = np.sort(cues[np.isfinite(cues)])
        licks = np.asarray(rec["licks"], float)
        resp = (tr["animal_response"] < 2).to_numpy()
        out_t = tr["reward_outcome_time_in_session"].to_numpy(float)
        last_out = np.sort(out_t[resp & np.isfinite(out_t)])
        crc = zlib.crc32(str(rec["ses_idx"]).encode())
        cand_cache = {}
        for vname, vs, fl in variants:
            if vs.nomove_win not in cand_cache:
                cand_cache[vs.nomove_win] = _nomove_candidates(rec, vs, span, good_cues, licks)
            cand, _ = cand_cache[vs.nomove_win]
            events = {k: np.asarray(ev[k], float) for k in CTX_ITI_EVENTS}
            if fl["targets_iti_rule"]:
                t = events[CTX_NOMOVE_TARGET]
                keep = (_since_last(good_cues, t) > vs.instructed_s) & \
                       (np.searchsorted(good_cues, t, side="right") < len(good_cues))
                events[CTX_NOMOVE_TARGET] = t[keep]
            code_c = _last_trial_type(tr, cand) if fl["exact_last_outcome"] else None
            targets_of = {k: events[k] for k in CTX_ITI_EVENTS} if fl["own_targets"] \
                else {"shared": events[CTX_NOMOVE_TARGET]}
            ctrl = {}
            st_row = dict(variant=vname, subject=rec["subject_id"], session=rec["ses_idx"], candidates=len(cand))
            for k_i, (key, tg) in enumerate(targets_of.items()):
                tg = np.sort(tg)
                seed = [vs.nomove_seed, crc] if key == "shared" else [vs.nomove_seed, crc, k_i + 1]
                code_t = _last_trial_type(tr, tg) if fl["exact_last_outcome"] else None
                chosen, _ = _nomove_match(cand, tg, last_out, vs, np.random.default_rng(seed), code_t, code_c)
                ctrl[key] = np.sort(cand[chosen[chosen >= 0]])
                st_row[f"targets {key}"] = len(tg)
                st_row[f"matched {key}"] = int((chosen >= 0).sum())
            steps.append(st_row)
            for ch in chans[rec["ses_idx"]]:
                x = rec["me"] if ch == ME_CHANNEL else rec["z"][ch]
                region = region_of[ch]
                if region not in ("latNAcc", "PL", "ME"):
                    continue
                site = cfg.site_id(rec["subject_id"], ch)
                r = dict(variant=vname, region=region, subject=rec["subject_id"], site=site, session=rec["ses_idx"])
                for kind in CTX_ITI_EVENTS:
                    c = ctrl[kind if fl["own_targets"] else "shared"]
                    t = events[kind]
                    if len(t) >= vs.min_events:
                        r[kind] = _response(x, rec, t, vs)
                    if len(c) >= vs.min_events:
                        cname = f"control for {CTX_LABEL[kind]}" if fl["own_targets"] else "control"
                        if cname not in r:
                            r[cname] = _response(x, rec, c, vs)
                            traces.append((vname, region, rec["subject_id"], site, cname, _eta(x, rec, c, vs)))
                        if kind in r:
                            r[f"{kind} − control"] = r[kind] - r[cname]
                rows.append(r)
    sess = pd.DataFrame(rows)
    meas = [c for c in sess.columns if c not in ("variant", "region", "subject", "site", "session")]
    site = sess.groupby(["variant", "region", "subject", "site"])[meas].mean()
    animal = site.groupby(level=["variant", "region", "subject"]).mean()
    values = animal.reset_index().melt(id_vars=["variant", "region", "subject"], var_name="measure",
                                       value_name="value").dropna(subset=["value"])
    values.insert(1, "signal", values["region"].map(SIG_OF_REGION))
    nums = []
    order = {n: i for i, (n, _) in enumerate(settings.nomove_variants)}
    for (vname, sig, m_), g in values.groupby(["variant", "signal", "measure"]):
        v = g["value"]
        m, p, n = st.wilcoxon_animals(v)
        nums.append(dict(variant=vname, signal=sig, measure=m_, unit="animals", mean=m, sem=v.sem(), p=p,
                         positive=f"{int((v > 0).sum())}/{n}", n=n))
    nums = pd.DataFrame(nums)
    nums = nums.assign(_o=nums["variant"].map(order)).sort_values(["_o", "signal", "measure"]).drop(columns="_o")
    trs = pd.DataFrame(traces, columns=["variant", "region", "subject", "site", "measure", "trace"])
    out_tr = []
    for (vname, region, subj, m_), g in trs.groupby(["variant", "region", "subject", "measure"]):
        site_means = [np.nanmean(np.stack(gg["trace"].to_list()), 0) for _, gg in g.groupby("site")]
        out_tr.append(pd.DataFrame(dict(variant=vname, signal=SIG_OF_REGION[region], measure=m_, subject=subj,
                                        lag_s=lags, value=np.nanmean(np.stack(site_means), 0))))
    return dict(numbers=nums.reset_index(drop=True), values=values.reset_index(drop=True),
                traces=pd.concat(out_tr, ignore_index=True) if out_tr else pd.DataFrame(),
                steps=pd.DataFrame(steps))


def me_inventory(roots, settings, me_root=ME_ROOT, subjects=None, sessions=None, counts=None):
    """One row per ME-table session with trial tables under ``roots``, and per-camera use (M-1)."""
    sec = "me_outcome"
    paths = {}
    for root in _roots(roots):
        for f in sorted(glob.glob(os.path.join(root, "*", "*", "df_trials.parquet"))):
            d = os.path.dirname(f)
            paths.setdefault(os.path.basename(d), (root, d))
    index = mem.load_me_index(me_root)
    wide = index.pivot_table(index=["ses_idx", "subject"], columns="camera", values=["status", "action", "error"],
                             aggfunc="first")
    wide.columns = ["%s_%s" % (cam, f) for f, cam in wide.columns]
    inv = wide.reset_index()
    inv["subject"] = inv["subject"].astype(str)
    for cam in settings.me_cameras:
        for f in ("status", "action", "error"):
            if f"{cam}_{f}" not in inv:
                inv[f"{cam}_{f}"] = np.nan
    if counts is not None:
        counts.add(sec, "ME table", sessions=inv["ses_idx"].nunique(), mice=inv["subject"].nunique())
    if subjects is not None:
        inv = inv[inv["subject"].isin([str(s) for s in subjects])]
    if sessions is not None:
        inv = inv[inv["ses_idx"].isin(set(sessions))]
    inv["root"] = inv["ses_idx"].map(lambda s: paths.get(s, (None, None))[0])
    inv["path"] = inv["ses_idx"].map(lambda s: paths.get(s, (None, None))[1])
    if counts is not None:
        in_asset = {s for s in paths if (subjects is None or s.split("_")[0] in {str(x) for x in subjects})}
        counts.add(sec, "asset sessions (trial tables)", sessions=len(in_asset),
                   mice=len({s.split("_")[0] for s in in_asset}))
        counts.add(sec, "  ME-table sessions without trial tables", sessions=int(inv["path"].isna().sum()))
    inv = inv[inv["path"].notna()].reset_index(drop=True)
    if counts is not None:
        counts.add(sec, "ME sessions with trial and event tables", sessions=len(inv), mice=inv["subject"].nunique())
    for cam in settings.me_cameras:
        used = inv[f"{cam}_status"] == "ok"
        inv[f"{cam}_used"] = used
        if counts is not None:
            why = inv.loc[~used, f"{cam}_status"].fillna("no row in the ME table")
            for w, k in why.value_counts().items():
                counts.add(sec, f"  camera not usable: {w}", camera=cam, sessions=int(k))
            counts.add(sec, "usable ME", camera=cam, sessions=int(used.sum()), mice=inv.loc[used, "subject"].nunique())
    return inv


def _me_load_one(args):
    row, me_root, fs, pad_s, cameras = args
    import pyarrow.parquet as pq
    tfile = os.path.join(row["path"], "df_trials.parquet")
    present = set(pq.ParquetFile(tfile).schema_arrow.names)
    trials = pd.read_parquet(tfile, columns=[c for c in ME_TRIAL_COLS if c in present])
    events = pd.read_parquet(os.path.join(row["path"], "df_events.parquet"), columns=["timestamps", "event"])
    trials = trials.sort_values("trial").reset_index(drop=True)
    cues = trials["goCue_start_time_in_session"].dropna().to_numpy()
    t0 = float(cues.min() - pad_s)
    n = int(np.ceil((cues.max() + pad_s - t0) * fs)) + 1
    lick_events = events[events["event"].isin(LICK_EVENTS)].sort_values("timestamps").reset_index(drop=True)
    me = {}
    for cam in cameras:
        if not bool(row[f"{cam}_used"]):
            me[cam] = None
            continue
        t_me, y, _ = mem.motion_energy_to_session(row["ses_idx"], trials, me_root, camera=cam)
        me[cam] = su.bin_to_grid(t_me, y, t0, fs, n).astype(np.float32)
    return dict(subject=str(row["subject"]), session=row["ses_idx"], t0=t0, fs=fs, trials=trials,
                licks=lick_events["timestamps"].to_numpy(float), lick_events=lick_events, me=me)


def load_me_sessions(inv, settings, me_root=ME_ROOT, n_jobs=4):
    """Read every inventory row (M-1's reader) and put ME on ``me_norm``; adds the trial flags."""
    args = [(r, me_root, settings.me_fs, settings.me_pad_s, tuple(settings.me_cameras))
            for r in inv.to_dict("records")]
    if n_jobs > 1 and len(args) > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            sessions = list(ex.map(_me_load_one, args, chunksize=2))
    else:
        sessions = [_me_load_one(a) for a in args]
    for s in sessions:
        s["me_n"] = {cam: (None if x is None else mem.normalise_me(x, settings.me_norm)) for cam, x in s["me"].items()}
        tr = s["trials"]
        tr["responded"] = tr["animal_response"] != 2
        tr["rewarded"] = bu.reward_delivered(tr)          # water delivered (review H-1); auto water left out below
        tr["auto_water"] = tr["extra_reward"].fillna(0) > 0
        tr["next_cue"] = tr["goCue_start_time_in_session"].shift(-1)
    return sessions


# ---- clock (supporting) ----
def lick_clock_check(sessions, settings):
    """Lick-triggered ME per session and camera, and the lag of its peak."""
    lags = _lags(settings.clock_lags, settings.me_fs)
    rows, recs = [], []
    for s in sessions:
        for cam in settings.me_cameras:
            x = s["me_n"][cam]
            if x is None:
                continue
            tr = np.nanmean(su.peri_event_grid(x, s["t0"], settings.me_fs, s["licks"], lags), axis=0)
            rows.append(dict(subject=s["subject"], session=s["session"], camera=cam, n_licks=len(s["licks"]),
                             peak_lag_s=lags[np.nanargmax(tr)], peak=np.nanmax(tr)))
            recs.append(dict(subject=s["subject"], session=s["session"], camera=cam, trace=tr))
    return pd.DataFrame(rows), pd.DataFrame(recs)


# ---- ME by outcome (primary) ----
def outcome_conditions():
    """Responded trials without auto water (``extra_reward``), split by ``earned_reward``."""
    return {"rewarded": lambda t: t["responded"] & t["rewarded"] & ~t["auto_water"],
            "unrewarded": lambda t: t["responded"] & ~t["rewarded"] & ~t["auto_water"]}


def me_trial_records(sessions, conds, align_col, lags, settings, censor=True):
    """One session-mean ME trace per session x camera x condition (>= ``me_min_trials``), cut at the next cue."""
    out = []
    for s in sessions:
        tr = s["trials"]
        for cam in settings.me_cameras:
            x = s["me_n"][cam]
            if x is None:
                continue
            for name, fn in conds.items():
                m = fn(tr).fillna(False).to_numpy(bool) & tr[align_col].notna().to_numpy()
                if m.sum() < settings.me_min_trials:
                    continue
                seg = su.peri_event_grid(x, s["t0"], settings.me_fs, tr.loc[m, align_col], lags,
                                         censor_after=tr.loc[m, "next_cue"] if censor else None)
                out.append(dict(subject=s["subject"], session=s["session"], camera=cam, cond=name, n=int(m.sum()),
                                trace=np.nanmean(seg, axis=0)))
    return pd.DataFrame(out)


def me_outcome_window(sessions, conds, settings, min_trials=1):
    """Mean ME ``outcome_win`` after the choice per session x camera x condition (``min_trials`` 1: any trial)."""
    rows = []
    for s in sessions:
        tr = s["trials"]
        for cam in settings.me_cameras:
            x = s["me_n"][cam]
            if x is None:
                continue
            for name, fn in conds.items():
                m = fn(tr).fillna(False).to_numpy(bool) & tr["choice_time_in_session"].notna().to_numpy()
                if m.sum() < min_trials:
                    continue
                v = su.window_mean_grid(x, s["t0"], settings.me_fs, tr.loc[m, "choice_time_in_session"],
                                        *settings.outcome_win)
                rows.append(dict(subject=s["subject"], session=s["session"], camera=cam, cond=name,
                                 n=int(m.sum()), me=np.nanmean(v)))
    return pd.DataFrame(rows)


def outcome_animals(sess, camera, conds=("rewarded", "unrewarded")):
    d = sess[sess["camera"] == camera]
    return (d.groupby(["subject", "session", "cond"])["me"].mean()
            .groupby(["subject", "cond"]).mean().unstack("cond").reindex(columns=list(conds)))


# ---- pre-cue ME vs Q_chosen (primary) and its cross-validated version (supporting) ----
def q_trial_table(s, cam, settings):
    """One row per responded trial with Q_chosen, log RT and the three ME window means (one session-camera);
    ``(None, n responded)`` without ME or with fewer than ``min_q_trials`` complete rows."""
    x = s["me_n"][cam]
    if x is None:
        return None, 0
    fs = settings.me_fs
    tr = s["trials"].reset_index(drop=True)
    cue = tr["goCue_start_time_in_session"].to_numpy()
    choice = tr["choice_time_in_session"].to_numpy()
    rt = choice - cue
    with np.errstate(invalid="ignore", divide="ignore"):
        log_rt = np.log(np.where(rt > 0, rt, np.nan))
    df = pd.DataFrame(dict(trial=tr["trial"], Q_chosen=tr["Q_chosen"], cue=cue, choice=choice, log_rt=log_rt,
                           me_early=su.window_mean_grid(x, s["t0"], fs, cue, *settings.early_win),
                           me_late=su.window_mean_grid(x, s["t0"], fs, cue, *settings.late_win),
                           me_lick=su.window_mean_grid(x, s["t0"], fs, choice, *settings.prelick_win)))
    responded = (tr["animal_response"] < 2).to_numpy()
    df = df[responded & np.isfinite(df[["Q_chosen", *PREDICTORS.values()]]).all(axis=1)]
    n_resp = int(responded.sum())
    if len(df) < settings.min_q_trials:
        return None, n_resp
    df = df.reset_index(drop=True)
    df.insert(0, "subject", s["subject"])
    df.insert(1, "session", s["session"])
    return df, n_resp


def q_tables(sessions, settings, counts=None):
    tables = {}
    stats_ = {cam: dict(ses=0, resp=0, kept_ses=0, kept_trials=0, short=0) for cam in settings.me_cameras}
    for s in sessions:
        for cam in settings.me_cameras:
            t, n_resp = q_trial_table(s, cam, settings)
            if s["me_n"][cam] is None:
                continue
            stats_[cam]["ses"] += 1
            stats_[cam]["resp"] += n_resp
            if t is None:
                stats_[cam]["short"] += 1
                continue
            tables[(s["session"], cam)] = t
            stats_[cam]["kept_ses"] += 1
            stats_[cam]["kept_trials"] += len(t)
    if counts is not None:
        for cam in settings.me_cameras:
            sub = [t for (_, c), t in tables.items() if c == cam]
            k = stats_[cam]
            counts.add("me_value", "sessions with ME; responded trials", cam, sessions=k["ses"], trials=k["resp"])
            counts.add("me_value", f"  - sessions with < {settings.min_q_trials} complete responded trials", cam,
                       sessions=k["short"])
            counts.add("me_value", "kept; complete responded trials", cam, sessions=k["kept_ses"],
                       mice=len({t["subject"].iloc[0] for t in sub}), trials=k["kept_trials"])
    return tables


def permuted(stat, key, tables):
    """``stat`` on the session itself and on every other session of the same animal and camera, both cut to
    the shorter session. Returns ``(null mean, mean of own - partner, n partners)``."""
    ses, cam = key
    df = tables[key]
    subj = df["subject"].iloc[0]
    partners = [t for (s2, c2), t in tables.items() if c2 == cam and s2 != ses and t["subject"].iloc[0] == subj]
    own, null = [], []
    for other in partners:
        n = min(len(df), len(other))
        y = df["Q_chosen"].to_numpy(float)[:n]
        own.append(stat(df.iloc[:n], y))
        null.append(stat(other.iloc[:n], y))
    own, null = np.array(own), np.array(null)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return null.mean(), (own - null).mean(), len(partners)


def q_correlations(tables):
    rows = []
    for key, df in tables.items():
        for lab, c in PREDICTORS.items():
            stat = lambda d, y, c=c: np.corrcoef(d[c].to_numpy(float), y)[0, 1]  # noqa: E731
            r_null, r_excess, n_p = permuted(stat, key, tables)
            rows.append(dict(subject=df["subject"].iloc[0], session=key[0], camera=key[1], predictor=lab,
                             n_trials=len(df), n_partners=n_p, r=stat(df, df["Q_chosen"].to_numpy(float)),
                             r_null=r_null, r_excess=r_excess))
    return pd.DataFrame(rows)


def cv_r2(X, y, n_folds=5):
    """R² of least-squares predictions (with intercept) over ``n_folds`` contiguous held-out blocks."""
    pred = np.empty(len(y))
    X1 = np.c_[np.ones(len(y)), X]
    for test in np.array_split(np.arange(len(y)), n_folds):
        train = np.ones(len(y), bool)
        train[test] = False
        beta, *_ = np.linalg.lstsq(X1[train], y[train], rcond=None)
        pred[test] = X1[test] @ beta
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def q_cv(tables, settings):
    rows = []
    for key, df in tables.items():
        for name, cols in SETS.items():
            stat = lambda d, y, cols=cols: cv_r2(d[cols].to_numpy(float), y, settings.n_folds)  # noqa: E731
            r2_null, r2_excess, n_p = permuted(stat, key, tables)
            rows.append(dict(subject=df["subject"].iloc[0], session=key[0], camera=key[1], set=name,
                             n_trials=len(df), n_partners=n_p, r2=stat(df, df["Q_chosen"].to_numpy(float)),
                             r2_null=r2_null, r2_excess=r2_excess))
    return pd.DataFrame(rows)


def per_animal(df, camera, cols, col_key, value):
    w = df[df["camera"] == camera].pivot_table(index=["subject", "session"], columns=col_key,
                                               values=value).reset_index()
    return st.animal_means(w, cols, by_session=False)[cols]


def _paired(a, b):
    d = (a - b).dropna()
    m, p, n = st.wilcoxon_animals(d.values)
    return dict(mean=m, sem=d.sem(), p=p, animals_above_0=f"{int((d > 0).sum())}/{n}")


def me_numbers(res, settings):
    """M-1's numbers table: clock lags, rewarded - unrewarded, r / r_null / r_excess, r2 / r2_null / r2_excess."""
    rows = []
    clock = res.get("clock_sessions")
    for cam in settings.me_cameras:
        if clock is None or clock.empty:
            break
        c = clock[clock["camera"] == cam]["peak_lag_s"]
        if c.empty:
            continue
        for stat, v in (("count", c.count()), ("mean", c.mean()), ("min", c.min()), ("median", c.median()),
                        ("max", c.max()), (f"n |lag| > {settings.clock_off_s} s",
                                           int((c.abs() > settings.clock_off_s).sum()))):
            rows.append(dict(section="1 clock", camera=cam, measure=f"lick-triggered peak lag (s): {stat}", mean=v))
    ow = settings.outcome_win
    if "me_outcome_sessions" in res:
        oc = res["me_outcome_sessions"]
        for tag, rule in (("§8 (any trials)", "any trials"), ("§9 d (>= 3 trials)", f">= {settings.me_min_trials} trials")):
            for cam in settings.me_cameras:
                a = outcome_animals(oc[oc["rule"] == rule], cam)
                if a.empty:
                    continue
                rows.append(dict(section="2 outcome", camera=cam,
                                 measure=f"rewarded − unrewarded, ME {ow[0]}–{ow[1]} s after choice {tag}",
                                 **_paired(a["rewarded"], a["unrewarded"])))
    for name, key, cols, measures in (("q_corr", "predictor", list(PREDICTORS), ("r", "r_null", "r_excess")),
                                      ("q_cv", "set", list(SETS), ("r2", "r2_null", "r2_excess"))):
        tab = res.get(name)
        if tab is None or tab.empty:
            continue
        for measure in measures:
            for cam in settings.me_cameras:
                if (tab["camera"] == cam).sum() == 0:
                    continue
                a = per_animal(tab, cam, cols, key, measure)
                sub = tab[tab["camera"] == cam]
                for c in cols:
                    m, p, n = st.wilcoxon_animals(a[c])
                    v = sub[sub[key] == c][measure]
                    rows.append(dict(section="3 Q_chosen", camera=cam, measure=f"{measure}: {c}", mean=m,
                                     sem=a[c].sem(), p=p, animals_above_0=f"{int((a[c] > 0).sum())}/{n}",
                                     sessions_above_0=f"{int((v > 0).sum())}/{len(v)}"))
    return pd.DataFrame(rows)


def _records_long(rec, lags, align=None):
    """Session-level trace records (``trace`` column) -> long (one row per lag)."""
    if rec.empty:
        return pd.DataFrame()
    meta = rec.drop(columns=["trace"])
    out = pd.concat([pd.DataFrame({**{c: r[c] for c in meta.columns}, "lag_s": lags, "value": r["trace"]})
                     for _, r in rec.iterrows()], ignore_index=True)
    if align is not None:
        out.insert(0, "align", align)
    return out


# ======================================================================================
# run
# ======================================================================================
def run(settings=Settings(), data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR, sections=None, n_jobs=4,
        subjects=None, verbose=True):
    """Compute the requested ``sections`` (default: all of ``SECTIONS``). Returns a dict of tidy DataFrames,
    including ``counts`` (n at every filter) and ``headline`` (the numbers the results document quotes).
    Does no plotting."""
    sections = list(SECTIONS) if sections is None else list(sections)
    unknown = set(sections) - set(SECTIONS)
    if unknown:
        raise ValueError(f"unknown sections {sorted(unknown)}; valid: {list(SECTIONS)}")
    t_start = time.time()
    counts = Counts()
    out = {}
    ctx = _quiet()
    try:
        need_fip = bool(set(sections) & FIP_SECTIONS) or "example" in sections
        table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True) \
            if need_fip else None
        if "example" in sections:
            out["example_traces"], out["example_events"] = example_session(settings, data_dir, me_root, table)
            counts.add("example", f"example session {settings.example_session}", sessions=1, mice=1,
                       n=int(out["example_events"]["kind"].eq("go cue").sum()))
        if set(sections) & FIP_SECTIONS:
            _run_fip(settings, data_dir, me_root, table_dir, sections, n_jobs, subjects, table, counts, out, verbose)
        if set(sections) & ME_ONLY_SECTIONS:
            _run_me_only(settings, data_dir, me_root, sections, n_jobs, subjects, counts, out, verbose)
        out["headline"] = headline(out, settings)
    finally:
        ctx.__exit__(None, None, None)
    out["counts"] = counts.frame()
    out["sections"] = pd.DataFrame([dict(section=k, status=v, computed=k in sections) for k, v in SECTIONS.items()])
    if verbose:
        print(f"{NAME}: computed {sections} in {time.time() - t_start:.0f} s")
    return out


def _run_fip(settings, data_dir, me_root, table_dir, sections, n_jobs, subjects, table, counts, out, verbose):
    t0 = time.time()
    sites, load_rows, chans = select_sites(table, settings, me_root, subjects, counts, "selection")
    tsites, tchans = sites, chans                    # task traces' sites (review P-2: signal only)
    if {"task_traces", "task_traces_rpe"} & set(sections) and settings.task_site_need_me != settings.site_need_me:
        tsites, tload, tchans = select_sites(table, settings, me_root, subjects, counts, "selection (task traces)",
                                             need_me=settings.task_site_need_me)
        load_rows = pd.concat([load_rows, tload], ignore_index=True).drop_duplicates(["ses_idx", "channel"])
    recs = load_fip(load_rows, data_dir, settings, me_root, n_jobs)
    counts.add("selection", "site rule: sessions read", sessions=len(recs), mice=len({r["subject_id"] for r in recs}))
    no_me = pd.Series([r["me_status"].split(":")[0] for r in recs if r["me_status"] != "ok"], dtype=object)
    for why, k in no_me.value_counts().items():
        counts.add("selection", f"  without usable ME ({why})", sessions=int(k))
    for r in recs:
        apply_refractory(r, settings.lick_refractory_s)
    if settings.lick_refractory_s:
        counts.add("selection", f"licks dropped by the {settings.lick_refractory_s * 1e3:.0f} ms refractory filter",
                   n=int(sum(r["licks_dropped"] for r in recs)), sessions=len(recs))
    if verbose:
        print(f"  site-rule sessions read: {len(recs)} ({time.time() - t0:.0f} s)")
    out["sites"] = sites
    out["task_sites"] = tsites
    me_recs = [r for r in recs if r["ses_idx"] in chans]     # the movement sections' sessions
    if {"task_traces", "task_traces_rpe"} & set(sections):
        trials, signals = s4.load(table_dir)
        if subjects is not None:
            ks = {str(s) for s in subjects}
            trials = trials[trials["subject"].astype(str).isin(ks)]
            signals = signals[signals["subject"].astype(str).isin(ks)]
        trials = trials.rename(columns={"ses_idx": "session"}).sort_values(["session", "trial"])
        trials["subject"] = trials["subject"].astype(str)
        trials["qbin"] = qch_bin(trials["Q_chosen"])
        signals = signals.rename(columns={"ses_idx": "session"})
        counts.add("task_traces", "S-4 table: trials", sessions=trials["session"].nunique(),
                   mice=trials["subject"].nunique(), trials=len(trials))
        counts.add("task_traces", "  responded", trials=int(trials["responded"].sum()))
        counts.add("task_traces", "  - auto water", trials=int(trials["auto_water"].sum()))
        counts.add("task_traces", "  - trial after auto water", trials=int(trials["after_auto_water"].sum()))
        kept_tr = trials[trials["kept"]].copy()
        counts.add("task_traces", "kept trials", sessions=kept_tr["session"].nunique(),
                   mice=kept_tr["subject"].nunique(), trials=len(kept_tr))
        site_trials = kept_tr[kept_tr["session"].isin(set(tchans))].copy()
        counts.add("task_traces", "kept trials in site-rule sessions", sessions=site_trials["session"].nunique(),
                   mice=site_trials["subject"].nunique(), trials=len(site_trials))
        items = trace_items([r for r in recs if r["ses_idx"] in tchans], tchans, kept_tr, signals, settings, counts)
        tr_tabs, cnt_tabs = [], []
        for align, its in items.items():
            lg = its[0]["lags"] if its else _lags(settings.outcome_lags, settings.fs)
            if "task_traces" in sections:
                d, c = group_traces(its, site_trials, by_outcome, settings.min_group_trials)
                tr_tabs.append(_tidy_group_traces(d, lg, align))
                cnt_tabs.append(c.assign(align=align))
        if "task_traces" in sections:
            out["task_traces"] = pd.concat(tr_tabs, ignore_index=True)
            out["task_trace_counts"] = pd.concat(cnt_tabs, ignore_index=True)
            out["task_trace_n"] = trace_n(out["task_trace_counts"], settings.min_group_trials)
            out["task_trace_summary"] = trace_summary(out["task_traces"], settings)
        if "task_traces_rpe" in sections:
            poor = poor_fit_sessions(data_dir, counts) if settings.drop_poor_fit else set()
            rt, excluded = rpe_flags(site_trials, settings, poor, counts)
            its = [i for i in items["outcome"] if i["region"] != "ME"]
            d, c = group_traces(its, rt, by_rpe_group(excluded), settings.min_group_trials)
            out["task_traces_rpe"] = _tidy_group_traces(d, its[0]["lags"], "outcome")
            out["task_trace_rpe_counts"] = c
            out["rpe_excluded"] = pd.Series(excluded, name="reason").rename_axis("session").reset_index()

    if {"movement_types", "me_onsets"} & set(sections):
        rule = settings.movement_selection
        if rule == "pairs":
            kept, _animals = select_pairs(table, settings, subjects, counts, "movement_types")
            sel = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")],
                            ignore_index=True)
            precs = load_fip(sel, data_dir, settings, me_root, n_jobs)
            counts.add("movement_types", "pair rule: sessions read", sessions=len(precs),
                       mice=len({r["subject_id"] for r in precs}))
            precs = [r for r in precs if r["me_status"] == "ok"]
            for r in precs:
                apply_refractory(r, settings.lick_refractory_s)
            counts.add("movement_types", "pair rule: with usable ME", sessions=len(precs),
                       mice=len({r["subject_id"] for r in precs}))
            roles = {s: {"da": d, "ne": n} for s, d, n in zip(kept["ses_idx"], kept["da"], kept["ne"])}
            res = movement_pairs(precs, roles, settings)
            use = precs
        elif rule == "sites":
            use = [r for r in me_recs if r["me_status"] == "ok"] if settings.site_need_me else me_recs
            res = movement_sites(use, chans, sites, settings)
            ss = res["site_sess"]
            for reg in SITE_REGIONS:
                g = ss[ss["region"] == reg]
                if len(g):
                    counts.add("movement_types", f"site rule: {reg} site x sessions", sessions=g["session"].nunique(),
                               sites=g["site"].nunique(), mice=g["subject"].nunique(), n=len(g))
        else:
            raise ValueError(f"movement_selection must be 'pairs' or 'sites', not {rule!r}")
        info = res["event_info"]
        counts.add("movement_types", "instructed lick bouts (<= "
                   f"{settings.instructed_s:g} s after a go cue)", sessions=len(info),
                   mice=info["subject"].nunique(), n=int(info["instructed"].sum()))
        counts.add("movement_types", "  of these on auto-water trials (extra_reward > 0)",
                   sessions=int((info["auto water"] > 0).sum()), n=int(info["auto water"].sum()))
        counts.add("movement_types", "  - dropped (instructed_drop_auto_water="
                   f"{settings.instructed_drop_auto_water})", n=int(info["auto water dropped"].sum()))
        counts.add("movement_types", "  instructed bouts kept", sessions=len(info),
                   n=int((info["instructed"] - info["auto water dropped"]).sum()))
        counts.add("movement_types", f"instructed baseline: pre_win {settings.pre_win[0]:g} to "
                   f"{settings.pre_win[1]:g} s from the {'go cue' if settings.instructed_baseline == 'go_cue' else 'bout'}")
        res["lags"] = _lags(settings.eta_lags, settings.fs)
        vals, trs, nums = movement_tidy(res, rule)
        nev = vals[(vals["level"] == "session") & vals["measure"].str.startswith("n ")]
        nev = nev.drop_duplicates(["session", "measure"])
        for typ in TYPES:
            g = nev[nev["measure"] == f"n {typ}"]
            counts.add("movement_types", f"events: {typ} (sessions with >= {settings.min_events} enter)",
                       sessions=int((g["value"] >= settings.min_events).sum()), n=int(g["value"].sum()))
        out["movement_values"] = vals.assign(rule=rule, instructed_baseline=settings.instructed_baseline)
        out["movement_traces"] = trs.assign(rule=rule)
        out["movement_numbers"] = nums.assign(rule=rule)
        if rule == "pairs":
            out["movement_numbers_m2"] = res["numbers"]
            out["movement_sides"] = pd.Series(res["side"], name="side").rename_axis("subject").reset_index()
        else:
            out["movement_numbers_m2"] = res["numbers"]
            out["movement_sides"] = res["site_sess"][["subject", "site", "channel"]].drop_duplicates() \
                .assign(side=lambda d: d["channel"].map(_side))

    if "movement_contexts" in sections:
        use = [r for r in me_recs if r["me_status"] == "ok"] if settings.site_need_me else me_recs
        res = movement_contexts(use, chans, settings)
        out["context_values"] = res["values"]
        out["context_traces"] = res["traces"]
        out["context_numbers"] = res["numbers"]
        out["context_timing"] = res["timing"]
        out["context_nomove_steps"] = res["nomove_steps"]
        out["context_nomove_pairs"] = res["nomove_pairs"]
        out["context_me_level"] = res["me_level"]
        out["context_me_level_animal"] = res["me_level_animal"]
        for k in ("nomove_events", "nomove_balance", "nomove_me_check", "nomove_da_cells", "nomove_posthoc",
                  "nomove_unmatched"):
            if k in res:
                out[f"context_{k}"] = res[k]
        sv = res["values"][res["values"]["level"] == "session"]
        nev = sv[sv["measure"].str.startswith("n ")].drop_duplicates(["session", "measure"])
        counts.add("movement_contexts", "sessions (site rule, usable ME)" if settings.site_need_me else
                   "sessions (site rule)", sessions=len(use), mice=len({r["subject_id"] for r in use}))
        for kind in CTX_KINDS:
            g = nev[nev["measure"] == f"n {kind}"]
            counts.add("movement_contexts", f"events: {kind} (sessions with >= {settings.min_events} enter)",
                       sessions=int((g["value"] >= settings.min_events).sum()), n=int(g["value"].sum()))
        for reg in SITE_REGIONS:
            g = sv[sv["signal"] == SIG_OF_REGION[reg]]
            if len(g):
                counts.add("movement_contexts", f"site rule: {reg} site x sessions", sessions=g["session"].nunique(),
                           sites=g["site"].nunique(), mice=g["subject"].nunique())
        # "ITI: no movement" control times (A-2): candidates per step, then matching
        for wname, ns in res["nomove_steps"].groupby("window", sort=False):
            ns = ns.dropna(axis=1, how="all")
            pre = "no movement: " if wname == "default" else "no movement (alt window): "
            step_cols = [c for c in ns.columns if c not in ("window", "subject", "session", "targets", "matched")]
            for c in step_cols:
                k = ns[ns[c] > 0]
                counts.add("movement_contexts", f"{pre}candidate times, {c} (grid {settings.nomove_grid_s:g} s)",
                           sessions=len(k), mice=k["subject"].nunique(), n=int(ns[c].sum()))
            k = ns[ns["targets"] > 0]
            counts.add("movement_contexts", f"{pre}targets ({CTX_NOMOVE_TARGET}, all sessions)",
                       sessions=len(k), mice=k["subject"].nunique(), n=int(ns["targets"].sum()))
            k = ns[ns["matched"] > 0]
            counts.add("movement_contexts", f"{pre}matched (caliper {settings.nomove_caliper:g} SD, "
                       f">= {settings.nomove_min_sep_s:g} s apart)", sessions=len(k), mice=k["subject"].nunique(),
                       n=int(ns["matched"].sum()))
            short = ns[ns["matched"] < ns["targets"]]
            counts.add("movement_contexts", f"{pre}sessions with fewer controls than targets (kept)",
                       sessions=len(short), mice=short["subject"].nunique(),
                       n=int((short["targets"] - short["matched"]).sum()))

    if "nomove_sensitivity" in sections:
        _run_nomove_sensitivity(me_recs, chans, settings, counts, out)


def _run_nomove_sensitivity(recs, chans, settings, counts, out):
    use = [r for r in recs if r["me_status"] == "ok"]
    res = nomove_sensitivity(use, chans, settings)
    out["nomove_sens_numbers"] = res["numbers"]
    out["nomove_sens_values"] = res["values"]
    out["nomove_sens_traces"] = res["traces"]
    out["nomove_sens_steps"] = res["steps"]
    sec = "nomove_sensitivity"
    counts.add(sec, "sessions (site rule, usable ME)", sessions=len(use), mice=len({r["subject_id"] for r in use}))
    for vname, g in res["steps"].groupby("variant", sort=False):
        g = g.dropna(axis=1, how="all")  # target keys a variant does not use
        k = g[g["candidates"] > 0]
        counts.add(sec, f"{vname}: candidate times", sessions=len(k), mice=k["subject"].nunique(),
                   n=int(g["candidates"].sum()))
        for c in [c for c in g.columns if c.startswith("targets ")]:
            key = c[len("targets "):]
            tg, mt = g[c].fillna(0), g[f"matched {key}"].fillna(0)
            k = g[mt >= settings.min_events]
            counts.add(sec, f"{vname}: targets ({key})", sessions=int((tg > 0).sum()),
                       mice=g.loc[tg > 0, "subject"].nunique(), n=int(tg.sum()))
            counts.add(sec, f"{vname}: matched ({key}); sessions with >= {settings.min_events}", sessions=len(k),
                       mice=k["subject"].nunique(), n=int(mt.sum()))
            counts.add(sec, f"{vname}: unmatched ({key})", sessions=int((mt < tg).sum()),
                       mice=g.loc[mt < tg, "subject"].nunique(), n=int((tg - mt).sum()))


def _run_me_only(settings, data_dir, me_root, sections, n_jobs, subjects, counts, out, verbose):
    t0 = time.time()
    inv = me_inventory(data_dir, settings, me_root, subjects, counts=counts)
    sessions = load_me_sessions(inv, settings, me_root, n_jobs)
    if verbose:
        print(f"  ME-only sessions read: {len(sessions)} ({time.time() - t0:.0f} s)")
    out["me_inventory"] = inv.drop(columns=["path"])
    res = {}
    if "clock" in sections:
        clock, crec = lick_clock_check(sessions, settings)
        for cam in settings.me_cameras:
            c = clock[clock["camera"] == cam]
            counts.add("clock", "session-cameras; licks", cam, sessions=len(c), mice=c["subject"].nunique(),
                       n=int(c["n_licks"].sum()))
        res["clock_sessions"] = clock
        lags = _lags(settings.clock_lags, settings.me_fs)
        out["clock_sessions"] = clock
        out["clock_traces"] = _records_long(crec, lags)
    if {"me_outcome", "side_camera"} & set(sections):
        conds = outcome_conditions()
        for cam in settings.me_cameras:
            ss = [s for s in sessions if s["me_n"][cam] is not None]
            if not ss:
                continue
            tr = pd.concat([s["trials"] for s in ss])
            counts.add("me_outcome", "trials in sessions with ME", cam, sessions=len(ss), trials=len(tr))
            counts.add("me_outcome", "  responded", cam, trials=int(tr["responded"].sum()))
            counts.add("me_outcome", "  - auto water (extra_reward)", cam,
                       trials=int((tr["responded"] & tr["auto_water"]).sum()))
            for name, fn in conds.items():
                counts.add("me_outcome", f"  {name}", cam, trials=int(fn(tr).fillna(False).sum()))
        cue = me_trial_records(sessions, conds, "goCue_start_time_in_session", _lags(settings.me_cue_lags, settings.me_fs),
                               settings)
        choice = me_trial_records(sessions, conds, "choice_time_in_session",
                                  _lags(settings.me_choice_lags, settings.me_fs), settings)
        for name, rec in (("go cue", cue), ("choice", choice)):
            for (cam, cond), g in rec.groupby(["camera", "cond"]):
                counts.add("me_outcome", f"traces at {name}, {cond} (>= {settings.me_min_trials} trials)", cam,
                           sessions=len(g), mice=g["subject"].nunique(), trials=int(g["n"].sum()))
        out["me_outcome_traces"] = pd.concat([
            _records_long(cue, _lags(settings.me_cue_lags, settings.me_fs), "go_cue"),
            _records_long(choice, _lags(settings.me_choice_lags, settings.me_fs), "choice")], ignore_index=True)
        oa = me_outcome_window(sessions, conds, settings, min_trials=1)
        om = me_outcome_window(sessions, conds, settings, min_trials=settings.me_min_trials)
        res["me_outcome_sessions"] = pd.concat([oa.assign(rule="any trials"),
                                                om.assign(rule=f">= {settings.me_min_trials} trials")],
                                               ignore_index=True)
        out["me_outcome_sessions"] = res["me_outcome_sessions"]
    if {"me_value", "me_value_cv", "side_camera"} & set(sections):
        tables = q_tables(sessions, settings, counts)
        out["q_trials"] = pd.concat([t.assign(camera=k[1]) for k, t in tables.items()], ignore_index=True) \
            if tables else pd.DataFrame()
        if {"me_value", "side_camera"} & set(sections):
            res["q_corr"] = out["q_corr"] = q_correlations(tables)
        if "me_value_cv" in sections:
            res["q_cv"] = out["q_cv"] = q_cv(tables, settings)
    out["me_numbers"] = me_numbers(res, settings)


# ======================================================================================
# headline numbers
# ======================================================================================
def headline(out, settings):
    """The numbers the results document quotes, one row each: section, measure, signal / camera, mean, SEM, p,
    positive, n."""
    rows = []
    if "task_trace_summary" in out:
        for _, r in out["task_trace_summary"].iterrows():
            rows.append(dict(section="task_traces", measure=f"{r['align']}: {r['measure']}", signal=r["signal"],
                             mean=r["mean"], sem=r["sem"], p=r["p"], positive=r["animals_positive"], n=r["n_animals"]))
    if "movement_numbers" in out:
        for _, r in out["movement_numbers"].iterrows():
            sec = "me_onsets" if r["measure"] in ("ME onset", "onsets_per_min") else "movement_types"
            rows.append(dict(section=sec, measure=f"{r['measure']} ({r['unit']})", signal=r["signal"], mean=r["mean"],
                             sem=r["sem"], p=r["p"], positive=r["positive"], n=r["n"]))
    if "context_numbers" in out:
        for _, r in out["context_numbers"].iterrows():
            rows.append(dict(section="movement_contexts", measure=f"{r['measure']} ({r['unit']})", signal=r["signal"],
                             mean=r["mean"], sem=r["sem"], p=r["p"], positive=r["positive"], n=r["n"]))
    if "me_numbers" in out:
        for _, r in out["me_numbers"].iterrows():
            if r["section"] == "1 clock":
                sec = "clock"
            elif r["section"] == "2 outcome":
                sec = "me_outcome"
            elif r["measure"].startswith("r2"):
                sec = "me_value_cv"
            else:
                sec = "me_value"
            if r["camera"] == settings.side_camera and sec in ("me_outcome", "me_value"):
                sec = "side_camera"
            pos = r.get("animals_above_0")
            rows.append(dict(section=sec, measure=r["measure"], signal=f"ME {r['camera']}", mean=r["mean"],
                             sem=r.get("sem", np.nan), p=r.get("p", np.nan),
                             positive=pos if isinstance(pos, str) else "",
                             n=int(pos.split("/")[1]) if isinstance(pos, str) else np.nan))
    h = pd.DataFrame(rows)
    if len(h):
        h.insert(1, "status", h["section"].map(SECTIONS))
    return h


# ======================================================================================
# plots: plot_<what>(tables, ax=None) -> figure
# ======================================================================================
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _axes(ax, nrows, ncols, figsize, **kw):
    """``ax`` as given (an array of nrows x ncols axes) or a new figure."""
    if ax is None:
        fig, ax = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, **kw)
        return fig, ax
    ax = np.asarray(ax, dtype=object).reshape(nrows, ncols)
    return ax[0, 0].figure, ax


def _mean_sem(ax, x, arr, color, label=None, lw=1.6, alpha=0.2, ls="-"):
    a = np.atleast_2d(np.asarray(arr, float))
    if a.size == 0:
        return
    m, sem, _ = st.mean_sem(a)
    ax.plot(x, m, color=color, lw=lw, label=label, ls=ls)
    if a.shape[0] > 1:
        ax.fill_between(x, m - sem, m + sem, color=color, alpha=alpha, lw=0)


def _wide(df, index="subject", col="lag_s", value="value"):
    if df.empty:
        return np.empty(0), np.empty((0, 0)), []
    w = df.pivot_table(index=index, columns=col, values=value, aggfunc="first", dropna=False)
    return w.columns.to_numpy(float), w.to_numpy(float), list(w.index)


def _strip(ax, df, cols, labels, colors, ylabel, title=None, seed=0, lines=True):
    """Per-animal points per column, mean bar, Wilcoxon stars against zero."""
    rng = np.random.default_rng(seed)
    x = np.arange(len(cols))
    if lines:
        for _, row in df[list(cols)].iterrows():
            ax.plot(x, row.values, color="0.85", lw=0.7, zorder=1)
    for k, c in enumerate(cols):
        v = df[c].to_numpy(float)
        jit = x[k] + (rng.random(len(v)) - 0.5) * 0.15
        ax.scatter(jit, v, s=16, color=colors[k], zorder=2, edgecolor="none")
        m, p, _ = st.wilcoxon_animals(v)
        ax.plot([x[k] - 0.25, x[k] + 0.25], [m, m], color="k", lw=2, zorder=3)
        ax.text(x[k], 1.01, st.stars(p), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=14, fontsize=10)
    _style_ax(ax)


def plot_example(tables, ax=None):
    """One session: DA and NE channels (z), ME (bottom camera), and licks, go cues and outcomes below."""
    tr, ev = tables["example_traces"], tables["example_events"]
    names = list(tr["signal"].unique())
    sigs = [s for s in names if s.startswith("latNAcc")] + [s for s in names if s.startswith("PL")] + \
        [s for s in names if s.startswith("medNAcc")] + (["ME"] if "ME" in names else [])
    n = len(sigs) + 1
    fig, ax = _axes(ax, n, 1, (11, 1.45 * n + 0.6), sharex=True,
                    gridspec_kw=dict(height_ratios=[1] * len(sigs) + [0.6]))
    ax = ax[:, 0]
    cues = ev.loc[ev["kind"] == "go cue", "t"].to_numpy()
    for a, s in zip(ax, sigs):
        d = tr[tr["signal"] == s]
        color = SIG_COLOR["ME"] if s == "ME" else sty.channel_color(s)
        a.plot(d["t"], d["value"], color=color, lw=0.9)
        for c in cues:
            a.axvline(c, color="0.6", lw=0.6, ls="--", zorder=0)
        a.set_ylabel(("ME\n(" + ME_UNIT + ")") if s == "ME" else f"{s}\n(z)", fontsize=8)
        _style_ax(a)
    a = ax[-1]
    lk = ev.loc[ev["kind"] == "lick", "t"]
    a.vlines(lk, 0.05, 0.45, color="k", lw=0.6)
    for c in cues:
        a.axvline(c, color="0.6", lw=0.6, ls="--", zorder=0)
    for kind, mk in (("rewarded", "v"), ("unrewarded", "x")):
        t = ev.loc[ev["kind"] == kind, "t"]
        a.plot(t, np.full(len(t), 0.75), mk, color=COND_COLOR[kind], ms=6, ls="none", label=f"{kind} outcome")
    on = ev.loc[ev["kind"] == "ME onset", "t"]
    a.plot(on, np.full(len(on), 1.0), "|", color=_OKABE_ITO["reddish_purple"], ms=7, ls="none", label="ME onset")
    a.set_ylim(0, 1.2)
    a.set_yticks([0.25, 0.75, 1.0])
    a.set_yticklabels(["licks", "outcome", "ME onset"], fontsize=7)
    a.set_xlabel("session time (s); dashed lines: go cues")
    a.legend(fontsize=7, loc="lower right", ncol=3, frameon=False, bbox_to_anchor=(1, -1.1))
    _style_ax(a)
    ses = tr["session"].iloc[0]
    fig.suptitle(f"One session ({ses}): DA, NE and movement with licks and task events", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_task_traces(tables, ax=None, signals=("DA", "NE", "ME")):
    """DA, NE and ME (rows) at the go cue and at the outcome (columns), by outcome; mean +- SEM over mice."""
    tr = tables["task_traces"]
    tn = tables.get("task_trace_n")
    reg_of = {"DA": "latNAcc", "NE": "PL", "ME": "ME", "DA medNAcc": "medNAcc"}
    fig, ax = _axes(ax, len(signals), 2, (9.5, 2.5 * len(signals) + 0.5), sharex="col")
    for i, s in enumerate(signals):
        for j, align in enumerate(("go_cue", "outcome")):
            a = ax[i, j]
            for cond in ("rewarded", "unrewarded"):
                x, arr, subj = _wide(tr[(tr["signal"] == reg_of[s]) & (tr["align"] == align) & (tr["group"] == cond)])
                lab = f"{cond} (n={len(subj)} mice)"
                if tn is not None and len(tn):            # review CHK2-4: the signals of a panel differ in sessions
                    r = tn[(tn["sig"] == reg_of[s]) & (tn["align"] == align) & (tn["group"] == cond)]
                    if len(r):
                        r = r.iloc[0]
                        lab = f"{cond} (n={len(subj)} mice, {int(r['sites'])} sites, {int(r['sessions'])} sessions)"
                _mean_sem(a, x, arr, COND_COLOR[cond], lab)
            a.axvline(0, color="k", lw=0.5)
            if s != "ME":
                a.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
            a.set_ylabel(f"{s} ({ME_UNIT})" if s == "ME" else f"{s} (z)", color=SIG_COLOR[s])
            if i == len(signals) - 1:
                a.set_xlabel("time from go cue (s)" if align == "go_cue" else "time from choice / outcome (s)")
            if i == 0:
                a.set_title("aligned to the go cue" if align == "go_cue" else "aligned to the choice (outcome)",
                            loc="left", fontsize=10)
            a.legend(fontsize=7, frameon=False, loc="upper right")
            _style_ax(a)
    fig.suptitle("DA, NE and ME by outcome (kept trials, each cut at the next go cue; mean ± SEM over mice)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_movement_types(tables, ax=None, signals=("DA", "NE", "ME"), unit="animals"):
    """Top: DA, NE and ME around the onset of four kinds of movement. Bottom: each mouse's response
    (mean 0-1 s minus mean -1 to -0.2 s before the bout, or before the go cue for trial licking under the
    default ``instructed_baseline``), with Wilcoxon stars against zero."""
    tr, vals = tables["movement_traces"], tables["movement_values"]
    rule = vals["rule"].iloc[0] if len(vals) else ""
    cue_base = len(vals) and "instructed_baseline" in vals and vals["instructed_baseline"].iloc[0] == "go_cue"
    fig, ax = _axes(ax, 2, len(signals), (5.3 * len(signals), 8.4))
    lev = "animal" if unit == "animals" else "site"
    key = "subject" if unit == "animals" else "site"
    for j, s in enumerate(signals):
        a = ax[0, j]
        for typ in TYPES:
            x, arr, subj = _wide(tr[(tr["unit"] == unit) & (tr["signal"] == s) & (tr["measure"] == typ)])
            _mean_sem(a, x, arr, TYPE_COLOR[typ], f"{TYPE_LABEL[typ]} (n={len(subj)})")
        a.axvline(0, color="k", lw=0.5)
        a.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
        a.set(xlabel="time from movement onset (s)", ylabel=ME_UNIT if s == "ME" else "z")
        a.set_title(SIG_LABEL[s], loc="left", color=SIG_COLOR[s], fontsize=10)
        if j == 0:
            a.legend(fontsize=7, frameon=False)
        _style_ax(a)
        w = vals[(vals["level"] == lev) & (vals["signal"] == s) & vals["measure"].isin(TYPES)] \
            .pivot_table(index=key, columns="measure", values="value").reindex(columns=TYPES)
        _strip(ax[1, j], w, TYPES, [TYPE_LABEL[t] for t in TYPES], [SIG_COLOR[s]] * 4,
               f"response ({ME_UNIT if s == 'ME' else 'z'})",
               f"{s}: mean 0–1 s minus mean −1 to −0.2 s\nbefore the " +
               ("bout (trial licking: before the go cue)" if cue_base else "bout"))
    fig.suptitle(f"Movement of four kinds ({'site' if rule == 'sites' else 'pair'} rule; mean ± SEM over {unit}; "
                 f"points: {unit})", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_me_onsets(tables, ax=None, unit="animals"):
    """ME, and DA and NE, at every ME onset; ME onsets per minute per mouse."""
    tr, vals = tables["movement_traces"], tables["movement_values"]
    fig, ax = _axes(ax, 1, 3, (13, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 0.45]))
    ax = ax[0]
    x, arr, subj = _wide(tr[(tr["unit"] == unit) & (tr["signal"] == "ME") & (tr["measure"] == "ME onset")])
    _mean_sem(ax[0], x, arr, SIG_COLOR["ME"], f"ME (n={len(subj)})")
    ax[0].set(xlabel="time from ME onset (s)", ylabel=ME_UNIT)
    ax[0].set_title("ME at ME onsets", loc="left", fontsize=10)
    for s in ("DA", "NE"):
        x, arr, subj = _wide(tr[(tr["unit"] == unit) & (tr["signal"] == s) & (tr["measure"] == "ME onset")])
        _mean_sem(ax[1], x, arr, SIG_COLOR[s], f"{s} (n={len(subj)})")
    ax[1].axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax[1].set(xlabel="time from ME onset (s)", ylabel="z")
    ax[1].set_title("DA and NE at ME onsets", loc="left", fontsize=10)
    for a in ax[:2]:
        a.axvline(0, color="k", lw=0.5)
        a.legend(fontsize=7, frameon=False)
        _style_ax(a)
    w = vals[(vals["level"] == "animal") & (vals["signal"] == "ME") & (vals["measure"] == "onsets_per_min")]
    w = w.set_index("subject")[["value"]].rename(columns={"value": "ME onsets / min"})
    _strip(ax[2], w, ["ME onsets / min"], ["per mouse"], [SIG_COLOR["ME"]], "ME onsets per minute", lines=False)
    fig.suptitle(f"DA, NE and ME at every ME onset (mean ± SEM over {unit})", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def _me_animal_traces(tables, camera, align, cond):
    d = tables["me_outcome_traces"]
    d = d[(d["camera"] == camera) & (d["align"] == align) & (d["cond"] == cond)]
    if d.empty:
        return np.empty(0), np.empty((0, 0)), []
    an = d.groupby(["subject", "lag_s"])["value"].mean().reset_index()
    return _wide(an)


def plot_me_outcome(tables, ax=None, camera="BottomCamera", outcome_win=(0.5, 2.0)):
    """ME by outcome at the go cue and at the choice (mean +- SEM over mice), and each mouse's mean ME
    ``outcome_win`` after the choice, rewarded vs unrewarded."""
    fig, ax = _axes(ax, 1, 3, (13.5, 3.9), gridspec_kw=dict(width_ratios=[1.4, 1.2, 0.55]))
    ax = ax[0]
    for a, align, xl in ((ax[0], "go_cue", "time from go cue (s)"), (ax[1], "choice", "time from choice (s)")):
        for cond in ("rewarded", "unrewarded"):
            x, arr, subj = _me_animal_traces(tables, camera, align, cond)
            _mean_sem(a, x, arr, COND_COLOR[cond], f"{cond} (n={len(subj)} mice)")
        a.axvline(0, color=_NEUTRAL, ls="--", lw=0.8)
        a.set(xlabel=xl, ylabel=f"ME ({ME_UNIT})")
        a.legend(fontsize=7, frameon=False, loc="upper right")
        _style_ax(a)
    ax[1].axvspan(*outcome_win, color="0.92", lw=0, zorder=0)
    ax[0].set_title("go cue", loc="left", fontsize=10)
    ax[1].set_title("choice", loc="left", fontsize=10)
    oc = tables["me_outcome_sessions"]
    a_ = outcome_animals(oc[oc["rule"] != "any trials"], camera)
    a = ax[2]
    for _, r in a_.iterrows():
        a.plot([0, 1], [r["rewarded"], r["unrewarded"]], color="0.75", lw=0.8)
    a.scatter(np.zeros(len(a_)), a_["rewarded"], color=COND_COLOR["rewarded"], s=20, zorder=3)
    a.scatter(np.ones(len(a_)), a_["unrewarded"], color=COND_COLOR["unrewarded"], s=20, zorder=3)
    p = _paired(a_["rewarded"], a_["unrewarded"])["p"] if len(a_) else np.nan
    a.set_xticks([0, 1])
    a.set_xticklabels(["rewarded", "unrewarded"])
    a.set_xlim(-0.4, 1.4)
    a.set_ylabel(f"ME {outcome_win[0]}–{outcome_win[1]} s after choice")
    a.set_title(f"per mouse ({len(a_)}),\nWilcoxon p = {p:.2g}", loc="left", fontsize=9)
    _style_ax(a)
    fig.suptitle(f"ME by outcome, {CAM_LABEL[camera].lower()} (responded trials, no auto water; cut at the next "
                 "go cue)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_me_value(tables, ax=None, camera="BottomCamera"):
    """Per-mouse r of each predictor with Q_chosen, and r minus the permuted-session null."""
    tab = tables["q_corr"]
    fig, ax = _axes(ax, 1, 2, (10, 4.2))
    for a, value in zip(ax[0], ("r", "r_excess")):
        w = per_animal(tab, camera, list(PREDICTORS), "predictor", value)
        _strip(a, w, list(PREDICTORS), list(PREDICTORS), [PRED_COLOR[c] for c in PREDICTORS],
               {"r": "r with Q_chosen", "r_excess": "r with Q_chosen − permuted sessions"}[value],
               f"{CAM_LABEL[camera]} ({len(w)} mice)")
    fig.suptitle("Movement before the outcome vs Q_chosen (per session, responded trials; points: mice)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_side_camera(tables, ax=None, camera="SideCameraRight"):
    """Sensitivity: the ME-by-outcome and pre-outcome-ME-vs-Q_chosen panels on the side camera."""
    if ax is None:
        fig = plt.figure(figsize=(13.5, 7.6))
        gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1.2, 0.55], height_ratios=[1, 1.15], hspace=0.45,
                              wspace=0.35, top=0.9, bottom=0.1)
        top = [fig.add_subplot(gs[0, k]) for k in range(3)]
        bot = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1:])]
    else:
        ax = np.atleast_1d(ax).ravel()
        fig = ax[0].figure
        top, bot = list(ax[:3]), list(ax[3:5])
    plot_me_outcome(tables, np.array(top), camera)
    plot_me_value(tables, np.array(bot), camera)
    fig.suptitle(f"Sensitivity: {CAM_LABEL[camera].lower()} instead of the bottom camera (top: ME by outcome; "
                 "bottom: pre-outcome ME vs Q_chosen)", x=0.01, ha="left", fontsize=10)
    return fig


def plot_me_value_cv(tables, ax=None, cameras=("BottomCamera", "SideCameraRight")):
    """Cross-validated R² of Q_chosen (contiguous blocks) and R² minus the permuted-session null."""
    tab = tables["q_cv"]
    cameras = [c for c in cameras if (tab["camera"] == c).any()]
    fig, ax = _axes(ax, len(cameras), 2, (11, 4.3 * len(cameras)))
    for i, cam in enumerate(cameras):
        for j, value in enumerate(("r2", "r2_excess")):
            w = per_animal(tab, cam, list(SETS), "set", value)
            _strip(ax[i, j], w, list(SETS), list(SETS), [SET_COLOR[c] for c in SETS],
                   {"r2": "cross-validated R²", "r2_excess": "R² − permuted sessions"}[value],
                   f"{CAM_LABEL[cam]} ({len(w)} mice)")
    fig.suptitle("Cross-validated prediction of Q_chosen from pre-outcome ME and RT (points: mice)", x=0.01,
                 ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_clock(tables, ax=None):
    """Lick-triggered ME per camera (thin lines: mice) and the per-session peak lag."""
    tr, clock = tables["clock_traces"], tables["clock_sessions"]
    cams = list(clock["camera"].unique())
    fig, ax = _axes(ax, 1, len(cams) + 1, (3.8 * (len(cams) + 1), 3.3))
    ax = ax[0]
    for a, cam in zip(ax, cams):
        an = tr[tr["camera"] == cam].groupby(["subject", "lag_s"])["value"].mean().reset_index()
        x, arr, subj = _wide(an)
        for r in arr:
            a.plot(x, r, color="0.6", lw=0.5, alpha=0.5)
        _mean_sem(a, x, arr, "0.15", f"mean ± SEM, {len(subj)} mice")
        a.axvline(0, color=_NEUTRAL, ls="--", lw=0.8)
        a.set(title=f"{CAM_LABEL[cam]}: ME around licks", xlabel="time from lick (s)", ylabel=f"ME ({ME_UNIT})")
        a.legend(fontsize=7, frameon=False)
        _style_ax(a)
    for cam in cams:  # bottom filled, side as an outline, so the two greys stay apart where they overlap
        filled = cam == "BottomCamera"
        ax[-1].hist(clock.loc[clock["camera"] == cam, "peak_lag_s"], bins=np.arange(-0.3, 0.31, 0.02),
                    color=CAM_COLOR[cam], alpha=0.55 if filled else 1.0, histtype="stepfilled" if filled else "step",
                    lw=0 if filled else 1.8, label=CAM_LABEL[cam])
    ax[-1].set(xlabel="peak lag per session (s)", ylabel="sessions", title="Lick-triggered peak lag")
    ax[-1].legend(fontsize=7, frameon=False)
    _style_ax(ax[-1])
    fig.tight_layout()
    return fig


def plot_task_traces_rpe(tables, ax=None):
    """Outcome-aligned DA and NE by Q_chosen third within each outcome (within an outcome each third is one
    RPE range); mean +- SEM over mice."""
    tr = tables["task_traces_rpe"]
    fig, ax = _axes(ax, 1, 4, (17, 3.8))
    k = 0
    for reg, s in (("latNAcc", "DA"), ("PL", "NE")):
        for out_ in ("rewarded", "unrewarded"):
            a = ax[0, k]
            k += 1
            cmap = plt.cm.Oranges if out_ == "rewarded" else plt.cm.Greys
            cols = cmap(np.linspace(0.35, 0.9, 3) if out_ == "rewarded" else np.linspace(0.85, 0.35, 3))
            for c, q in zip(cols, RPE_ORDER):
                x, arr, subj = _wide(tr[(tr["signal"] == reg) & (tr["group"] == f"{out_} {q}")])
                _mean_sem(a, x, arr, c, f"{RPE_RANGE[(out_, q)]} (n={len(subj)})")
            a.axvline(0, color="k", lw=0.5)
            a.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
            a.set(xlabel="time from choice / outcome (s)", ylabel="z")
            a.set_title(f"{s}, {out_}, by RPE", loc="left", color=SIG_COLOR[s], fontsize=10)
            a.legend(fontsize=6, frameon=False)
            _style_ax(a)
    fig.suptitle("DA and NE by expectation within outcome (Q_chosen thirds; supporting, duplicates Rachel's PSTH "
                 "module)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_movement_contexts(tables, ax=None, signals=("DA", "NE", "ME"), unit="animals", share_y=True):
    """Rows 1-2: DA, NE and ME at task events (go-cue aligned, by outcome) and at inter-trial events; with
    ``share_y`` the two rows of a signal share one y range. Row 3: each mouse's response (mean ``resp_win`` minus
    mean ``pre_win``; task: both from the go cue), mice positive and Wilcoxon stars."""
    tr, vals, nums = tables["context_traces"], tables["context_values"], tables["context_numbers"]
    fig, ax = _axes(ax, 3, len(signals), (5.0 * len(signals), 11.5))
    lev, key = ("animal", "subject") if unit == "animals" else ("site", "site")
    for j, s in enumerate(signals):
        u = ME_UNIT if s == "ME" else "z"
        for i, (kinds, xl, ctx) in enumerate([(CTX_TASK, "time from go cue (s)", "task"),
                                              (CTX_ITI_PLOT, "time from event onset (s)", "inter-trial")]):
            a = ax[i, j]
            for kind in kinds:
                x, arr, subj = _wide(tr[(tr["unit"] == unit) & (tr["signal"] == s) & (tr["measure"] == kind)])
                if len(subj):
                    _mean_sem(a, x, arr, CTX_COLOR[kind], f"{CTX_LABEL[kind]} (n={len(subj)})",
                              ls=CTX_LS.get(kind, "-"))
            a.axvline(0, color="k", lw=0.5)
            a.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
            a.axvspan(*Settings().pre_win, color="0.9", zorder=-1)  # the default baseline window
            a.set(xlabel=xl, ylabel=u)
            a.set_title(f"{SIG_LABEL[s]}: {ctx}", loc="left", color=SIG_COLOR[s], fontsize=10)
            a.legend(fontsize=7, frameon=False, loc="upper right")
            _style_ax(a)
        if share_y:
            lo = min(ax[0, j].get_ylim()[0], ax[1, j].get_ylim()[0])
            hi = max(ax[0, j].get_ylim()[1], ax[1, j].get_ylim()[1])
            ax[0, j].set_ylim(lo, hi)
            ax[1, j].set_ylim(lo, hi)
        a = ax[2, j]
        w = vals[(vals["level"] == lev) & (vals["signal"] == s) & vals["measure"].isin(CTX_KINDS_PLOT)] \
            .pivot_table(index=key, columns="measure", values="value").reindex(columns=CTX_KINDS_PLOT)
        rng = np.random.default_rng(0)
        for k, kind in enumerate(CTX_KINDS_PLOT):
            v = w[kind].dropna()
            a.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=CTX_COLOR[kind], alpha=0.8, lw=0)
            if len(v):
                a.hlines(v.mean(), k - 0.25, k + 0.25, color="k", lw=1.6)
            r = nums[(nums["signal"] == s) & (nums["measure"] == kind) & (nums["unit"] == unit)]
            if len(r):
                a.text(k, 0.99, f"{r['positive'].iloc[0]} {st.stars(r['p'].iloc[0])}",
                       transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=7)
        a.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
        a.axvline(len(CTX_TASK) - 0.5, color="0.7", lw=0.8)
        a.set_xticks(range(len(CTX_KINDS_PLOT)), [CTX_LABEL[k] for k in CTX_KINDS_PLOT], rotation=35, ha="right",
                     fontsize=8)
        a.set_ylabel(f"response ({u})")
        a.set_title(f"{s}: mean 0–1 s minus −1 to −0.2 s (task: from the go cue)", loc="left", fontsize=9, pad=14)
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + 0.12 * (hi - lo))
        _style_ax(a)
    fig.suptitle(f"Task (go-cue aligned) and inter-trial events · mean ± SEM over {unit} · grey band = baseline",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_context_timing(tables, ax=None):
    """Raw: time from the last outcome and from the last reward to each inter-trial event (last bin: 40 s or
    more), with DA's reward-tail time constant from stage 6 marked."""
    tm = tables["context_timing"]
    fig, ax = _axes(ax, 1, 2, (11, 3.6))
    ax = np.ravel(ax)
    bins = np.arange(0, 40.5, 1.0)
    for a, col, xl in [(ax[0], "since_outcome", "time since the last outcome (s)"),
                       (ax[1], "since_reward", "time since the last reward (s)")]:
        for kind in CTX_ITI_PLOT:
            v = tm.loc[tm["kind"] == kind, col].astype(float)
            v = v[np.isfinite(v)]
            a.hist(np.clip(v, 0, 40), bins=bins, histtype="step", color=CTX_COLOR[kind], lw=1.5, density=True,
                   label=f"{CTX_LABEL[kind]} (median {np.median(v):.1f} s)")
        a.axvline(6.6, color=SIG_COLOR["DA"], ls="--", lw=0.8)
        a.set(xlabel=xl, ylabel="fraction per s")
        a.legend(fontsize=7, frameon=False)
        _style_ax(a)
    ax[1].text(6.8, ax[1].get_ylim()[1] * 0.95, "DA tail τ 6.6 s (stage 6)", fontsize=7, color=SIG_COLOR["DA"],
               va="top")
    fig.suptitle("Inter-trial events: time since the last outcome (raw; last bin = 40 s or more)", x=0.01,
                 ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_nomove_match(tables, ax=None):
    """Raw match quality of the no-onset-or-lick controls, one row per exclusion window (default, alt): time since
    the last outcome (log axis) and time in session of the matched controls against the ME onsets without licking
    (all targets dotted); the ME level (floor scale, mean ``nomove_win``) around each ITI type, per mouse."""
    prs = tables["context_nomove_pairs"]
    lv = tables["context_me_level_animal"]
    windows = [w for w in ("default", "alt") if w in set(prs["window"])]
    fig, ax = _axes(ax, len(windows), 3, (15, 3.8 * len(windows)))
    tgt_c = CTX_COLOR[CTX_NOMOVE_TARGET]
    for i, wname in enumerate(windows):
        pr = prs[prs["window"] == wname]
        ctl_c = CTX_COLOR[NOMOVE_KIND[wname]]
        m = pr[pr["matched"].astype(bool)]
        bins = np.logspace(np.log10(2), np.log10(300), 40)
        for v, col, ls, lab in [(pr["target_since_outcome"], tgt_c, ":", f"all ME onsets, no licking (n={len(pr)})"),
                                (m["target_since_outcome"], tgt_c, "-", f"matched ME onsets (n={len(m)})"),
                                (m["control_since_outcome"], ctl_c, "--", f"controls (n={len(m)})")]:
            v = v.astype(float)
            v = v[np.isfinite(v)]
            ax[i, 0].hist(np.clip(v, bins[0], bins[-1]), bins=bins, histtype="step", color=col, ls=ls, lw=1.5,
                          density=True, label=f"{lab}, median {np.median(v):.1f} s")
        ax[i, 0].set(xscale="log", xlabel="time since the last outcome (s)", ylabel="density")
        ax[i, 0].axvline(6.6, color=SIG_COLOR["DA"], ls="--", lw=0.8)
        ax[i, 0].legend(fontsize=7, frameon=False)
        ax[i, 0].set_title(f"{CTX_LABEL[NOMOVE_KIND[wname]]} ({wname} window)", loc="left", fontsize=9)
        tb = np.arange(0, 4001, 100) / 60
        for v, col, ls, lab in [(pr["target_t"], tgt_c, ":", "all ME onsets, no licking"),
                                (m["target_t"], tgt_c, "-", "matched ME onsets"),
                                (m["control_t"], ctl_c, "--", "controls")]:
            ax[i, 1].hist(v.astype(float) / 60, bins=tb, histtype="step", color=col, ls=ls, lw=1.5, density=True,
                          label=lab)
        ax[i, 1].set(xlabel="time in session (min, session clock)", ylabel="density")
        ax[i, 1].legend(fontsize=7, frameon=False)
        kinds = [k for k in [*CTX_ITI_EVENTS, NOMOVE_KIND[wname], "session (all samples)"] if k in set(lv["kind"])]
        rng = np.random.default_rng(0)
        for k, kind in enumerate(kinds):
            v = lv.loc[lv["kind"] == kind, "level nomove_win"].astype(float).dropna()
            ax[i, 2].scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=CTX_COLOR.get(kind, "0.6"), lw=0)
            ax[i, 2].hlines(v.mean(), k - 0.25, k + 0.25, color="k", lw=1.6)
        ax[i, 2].set_xticks(range(len(kinds)), [CTX_LABEL.get(k, k) for k in kinds], rotation=30, ha="right",
                            fontsize=8)
        ax[i, 2].set_ylabel(f"ME, mean −1 to 1 s ({ME_UNIT})")
        ax[i, 2].set_title("ME level around the event (not baseline-subtracted), per mouse", loc="left", fontsize=9)
        for a in ax[i]:
            _style_ax(a)
    fig.suptitle("No-onset-or-lick controls: match quality (raw); rows = exclusion window", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout()
    return fig


def plot_nomove_diff(tables, ax=None, signals=("DA", "NE", "ME"), unit="animals"):
    """Each mouse's ITI responses (mean ``resp_win`` minus mean ``pre_win``) for the three ITI event types and the
    matched no-onset-or-lick controls of both windows, and each event type minus each control (session-paired,
    then site -> mouse); mice positive and Wilcoxon stars."""
    vals, nums = tables["context_values"], tables["context_numbers"]
    lev, key = ("animal", "subject") if unit == "animals" else ("site", "site")
    cols = [*CTX_ITI_EVENTS, CTX_NOMOVE, CTX_NOMOVE_ALT, *CTX_DIFF, *CTX_DIFF_ALT]
    labels = [CTX_LABEL[k] for k in [*CTX_ITI_EVENTS, CTX_NOMOVE, CTX_NOMOVE_ALT]] \
        + [f"{CTX_LABEL[k]} − ctrl" for k in CTX_DIFF.values()] + [f"{CTX_LABEL[k]} − ctrl (alt)" for k in CTX_DIFF_ALT.values()]
    colors = [CTX_COLOR[k] for k in [*CTX_ITI_EVENTS, CTX_NOMOVE, CTX_NOMOVE_ALT]] \
        + [CTX_COLOR[k] for k in CTX_DIFF.values()] + [CTX_COLOR[k] for k in CTX_DIFF_ALT.values()]
    n_raw = len(CTX_ITI_EVENTS) + 2
    fig, ax = _axes(ax, 1, len(signals), (6.5 * len(signals), 4.4))
    for j, s_ in enumerate(signals):
        a = ax[0, j]
        w = vals[(vals["level"] == lev) & (vals["signal"] == s_) & vals["measure"].isin(cols)]
        w = w.pivot_table(index=key, columns="measure", values="value").reindex(columns=cols)
        rng = np.random.default_rng(0)
        for k, c in enumerate(cols):
            v = w[c].dropna()
            a.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color=colors[k], alpha=0.8, lw=0,
                      marker="o" if k < n_raw else ("D" if c in CTX_DIFF else "s"))
            if len(v):
                a.hlines(v.mean(), k - 0.25, k + 0.25, color="k", lw=1.6)
            r = nums[(nums["signal"] == s_) & (nums["measure"] == c) & (nums["unit"] == unit)]
            if len(r):
                a.text(k, 0.99, f"{r['positive'].iloc[0]} {st.stars(r['p'].iloc[0])}",
                       transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6, rotation=90)
        a.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
        a.axvline(n_raw - 0.5, color="0.7", lw=0.8)
        a.axvline(n_raw + len(CTX_DIFF) - 0.5, color="0.85", lw=0.8)
        a.set_xticks(range(len(cols)), labels, rotation=40, ha="right", fontsize=7)
        a.set_ylabel(f"response ({ME_UNIT if s_ == 'ME' else 'z'})")
        a.set_title(f"{SIG_LABEL[s_]}: response, then minus the matched control (default | alt window)", loc="left",
                    fontsize=9, color=SIG_COLOR[s_], pad=30)
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + 0.2 * (hi - lo))
        _style_ax(a)
    fig.suptitle(f"Inter-trial events against time-matched controls without an ME onset or lick · per {unit[:-1]} · "
                 "mean 0–1 s minus −1 to −0.2 s · default window −1 to +1 s, alt −2 to +3 s", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout()
    return fig


VARIANT_COLORS = ["0.15", _OKABE_ITO["orange"], _OKABE_ITO["blue"], _OKABE_ITO["bluish_green"],
                  _OKABE_ITO["vermillion"], _OKABE_ITO["reddish_purple"]]


def _ctrl_measure(measures):
    """The control of the ME onsets without licking: "control" (shared) or its own-matched control."""
    own = f"control for {CTX_LABEL[CTX_NOMOVE_TARGET]}"
    return "control" if "control" in set(measures) else own


def plot_nomove_sensitivity(tables, ax=None):
    """Top: per-mouse ITI type − matched control for DA and NE, and the controls' own response (DA, NE, ME), under
    each variant of ``nomove_variants`` (mean +- SEM over mice; mice positive and stars). Bottom: the control
    traces (the control matched to the ME onsets without licking) under each variant."""
    nums, trs = tables["nomove_sens_numbers"], tables["nomove_sens_traces"]
    variants = list(dict.fromkeys(nums["variant"]))
    fig, ax = _axes(ax, 2, 3, (17, 8.5))
    w = 0.8 / max(len(variants), 1)

    def bars(a, sig, measures, labels):
        for vi, vn in enumerate(variants):
            g = nums[(nums["variant"] == vn) & (nums["signal"] == sig)]
            for k, m_ in enumerate(measures):
                mm = m_(g["measure"]) if callable(m_) else m_
                r = g[g["measure"] == mm]
                if not len(r):
                    continue
                x = k - 0.4 + w * (vi + 0.5)
                a.errorbar(x, r["mean"].iloc[0], r["sem"].iloc[0], fmt="o", ms=4, color=VARIANT_COLORS[vi % 6],
                           label=vn if k == 0 else None, lw=1.2)
                a.text(x, 1.0, f"{r['positive'].iloc[0].split('/')[0]}{st.stars(r['p'].iloc[0])}",
                       transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, rotation=90)
        a.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
        a.set_xticks(range(len(measures)), labels, rotation=20, ha="right", fontsize=8)
        _style_ax(a)

    diff_ms = [f"{k} − control" for k in CTX_ITI_EVENTS]
    diff_lb = [f"{CTX_LABEL[k]} − control" for k in CTX_ITI_EVENTS]
    for j, sig in enumerate(("DA", "NE")):
        bars(ax[0, j], sig, diff_ms, diff_lb)
        ax[0, j].set_ylabel("event − matched control (z)")
        ax[0, j].set_title(f"{SIG_LABEL[sig]}: event type − control", loc="left", color=SIG_COLOR[sig], fontsize=9,
                           pad=34)
    a = ax[0, 2]
    for vi, vn in enumerate(variants):
        g = nums[(nums["variant"] == vn)]
        cm = _ctrl_measure(g["measure"])
        for k, sig in enumerate(("DA", "NE", "ME")):
            r = g[(g["signal"] == sig) & (g["measure"] == cm)]
            if len(r):
                x = k - 0.4 + w * (vi + 0.5)
                a.errorbar(x, r["mean"].iloc[0], r["sem"].iloc[0], fmt="o", ms=4, color=VARIANT_COLORS[vi % 6], lw=1.2)
                a.text(x, 1.0, f"{r['positive'].iloc[0].split('/')[0]}{st.stars(r['p'].iloc[0])}",
                       transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, rotation=90)
    a.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    a.set_xticks(range(3), ["DA (z)", "NE (z)", f"ME ({ME_UNIT})"], fontsize=8)
    a.set_title("the control's own response (0–1 s minus −1 to −0.2 s)", loc="left", fontsize=9, pad=34)
    _style_ax(a)
    for j, sig in enumerate(("DA", "NE", "ME")):
        a = ax[1, j]
        for vi, vn in enumerate(variants):
            g = trs[(trs["variant"] == vn) & (trs["signal"] == sig)]
            g = g[g["measure"] == _ctrl_measure(g["measure"])]
            x, arr, subj = _wide(g)
            if len(subj):
                _mean_sem(a, x, arr, VARIANT_COLORS[vi % 6], vn, lw=1.3, alpha=0.12)
        a.axvline(0, color="k", lw=0.5)
        a.axvspan(*Settings().pre_win, color="0.9", zorder=-1)
        a.set(xlabel="time from control time (s)", ylabel=ME_UNIT if sig == "ME" else "z")
        a.set_title(f"{SIG_LABEL[sig]}: no-movement control (for ME onsets without licking)", loc="left",
                    color=SIG_COLOR[sig], fontsize=9)
        _style_ax(a)
    ax[1, 2].legend(fontsize=7, frameon=False)
    fig.suptitle("No-movement controls: sensitivity of the matching (mean ± SEM over mice; number = mice positive)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


FIGURES = {
    "example": [("fig_example_session", plot_example)],
    "task_traces": [("fig_task_traces", plot_task_traces)],
    "movement_contexts": [("fig_movement_contexts", plot_movement_contexts),
                          ("fig_context_timing", plot_context_timing),
                          ("fig_nomove_match", plot_nomove_match), ("fig_nomove_diff", plot_nomove_diff)],
    "movement_types": [("fig_movement_types", plot_movement_types)],
    "me_outcome": [("fig_me_outcome", plot_me_outcome)],
    "me_value": [("fig_me_value", plot_me_value)],
    "side_camera": [("fig_side_camera", plot_side_camera)],
    "me_onsets": [("fig_me_onsets", plot_me_onsets)],
    "me_value_cv": [("fig_me_value_cv", plot_me_value_cv)],
    "clock": [("fig_clock", plot_clock)],
    "task_traces_rpe": [("fig_task_traces_rpe", plot_task_traces_rpe)],
    "nomove_sensitivity": [("fig_nomove_sensitivity", plot_nomove_sensitivity)],
}


# ======================================================================================
# main
# ======================================================================================
def write_tables(tables, folder):
    """Each DataFrame as parquet; the small ones (up to 5,000 rows) also as CSV."""
    os.makedirs(folder, exist_ok=True)
    for name, tab in tables.items():
        if not isinstance(tab, pd.DataFrame):
            continue
        t = tab.copy()
        for c in t.columns:
            if t[c].dtype == object:
                t[c] = t[c].astype(str)
        t.to_parquet(os.path.join(folder, f"{name}.parquet"), index=False)
        if len(t) <= 5000:
            t.to_csv(os.path.join(folder, f"{name}.csv"), index=False)


def main(out_dir=OUT_DIR, settings=Settings(), data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR,
         sections=None, n_jobs=4, subjects=None, name=NAME, verbose=True):
    """Run, then write ``<out_dir>/<name>/``: tables (parquet; small ones also CSV), PNG figures, settings.json.
    Returns the tables."""
    matplotlib.use("Agg")
    t0 = time.time()
    folder = os.path.join(out_dir, name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "settings.json"), "w") as fh:
        fh.write(settings.to_json())
    tables = run(settings, data_dir, me_root, table_dir, sections, n_jobs, subjects, verbose)
    write_tables(tables, folder)
    done = tables["sections"].loc[tables["sections"]["computed"], "section"]
    for sec in done:
        for fname, fn in FIGURES[sec]:
            fig = fn(tables)
            fig.savefig(os.path.join(folder, f"{fname}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
            if verbose:
                print("saved", os.path.join(folder, f"{fname}.png"))
    if verbose:
        with pd.option_context("display.width", 220, "display.max_colwidth", 70, "display.max_rows", 400):
            print(tables["headline"].to_string(float_format=lambda v: f"{v:.4g}"))
        print(f"{name}: total {time.time() - t0:.0f} s")
    return tables


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream) as a module, because the file uses absolute imports of
# ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.signals_overview                                  # every section, default settings
#     python -m analysis.signals_overview --legacy                         # the old modules' choices
#     python -m analysis.signals_overview --sections task_traces movement_types
#     python -m analysis.signals_overview --subjects 800886 818586         # a subset of mice
#     python -m analysis.signals_overview --data-dir /data/DANE_bilateral --me-root /data/fip_motion_energy_aligned \
#         --table-dir /scratch/dane/s4/trial_table --out-dir /scratch --n-jobs 4
#
# From Python or a notebook:
#
#     from analysis import signals_overview as so
#     tables = so.run()                                    # tidy tables, no plotting
#     tables = so.run(so.LEGACY, sections=["movement_types"])
#     fig = so.plot_task_traces(tables)                    # one panel set
#     so.main(out_dir="/scratch")                          # tables + figures + settings.json
#
# ``sections``: any of example, task_traces, movement_contexts, movement_types, me_outcome, me_value, side_camera, me_onsets,
# me_value_cv, clock, task_traces_rpe, nomove_sensitivity (default: all). ``subjects``: subject ids (default: all). ``data_dir``: the
# FIP asset root (DANE_bilateral); ``me_root``: the ME table (fip_motion_energy_aligned); ``table_dir``: the S-4
# trial table (read only). Settings are the ``Settings`` dataclass (``--legacy`` = ``LEGACY``). Outputs go to
# ``<out_dir>/signals_overview/`` (default /root/capsule/scratch/dane/reorg/): one parquet per table (small ones
# also CSV; ``counts`` holds n at every filter, ``headline`` the quoted numbers), fig_<section>.png, settings.json.
# The M-16 cue zoom, the filter-timing limits and the check against Rachel's functions are in
# ``analysis.signals_overview_supp``.
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--table-dir", default=TABLE_DIR)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--sections", nargs="+", choices=list(SECTIONS))
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--legacy", action="store_true", help="the old modules' choices (LEGACY)")
    p.add_argument("--name", default=NAME)
    p.add_argument("--n-jobs", type=int, default=4)
    a = p.parse_args()
    main(a.out_dir, LEGACY if a.legacy else Settings(), a.data_dir, a.me_root, a.table_dir, a.sections,
         a.n_jobs, a.subjects, a.name)
