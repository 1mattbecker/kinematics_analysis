"""
Stage 3: how much of each signal, and of the DA-NE covariance, is task and how much is movement?

DA is dLight in lateral nucleus accumbens (latNAcc), NE is GCaMP in LC axons in prelimbic cortex (PL),
movement is video motion energy (ME; bottom camera, whole frame, SDs above the session floor) and the lick
rate. One continuous-time linear model per session, on the 20 Hz grid, with three blocks of regressors:

``E``  task events: go cue, rewarded outcome, unrewarded outcome; FIR kernels -1...+4 s (50 ms per weight)
``L``  licks: every lick as an event with its own FIR kernel -1...+4 s (= a kernel on the lick rate)
``M``  ME: lagged copies of the ME trace, -1 (signal leads) ... +4 s (signal follows)

plus an intercept, ridge 1e-3 on the normal equations. ``V`` (rewarded / unrewarded outcome x RPE, M-3's
value events) is a fourth block used only by the task-model sensitivity and the RPE supporting section.
Every model is a subset of these blocks, solved from one Gram matrix per session (M-3's method), so
"alone", "added last" and both orders of the covariance split come from the same fits.

Takes over ``task_regression`` (M-3), ``residual_coupling`` (M-6), the kernel fitting of
``iti_kernel_prediction`` / ``_step2`` / ``_step3`` (M-9; their RPE test is stage 4) and section 3 of
``docs/dane_ports/m14_effectors_raw.py`` (M-14). Equivalence: ``docs/dane_reorg/equiv_encoding_model.py``.
Results: ``docs/dane_results/stage3_encoding_model.md``.

Sections (``SECTIONS``; status in brackets)
-------------------------------------------
``variance``     [primary]     site rule: R² of DA and NE by each block alone and added last (5-fold
                               contiguous-block cross-validated; in-sample beside it); one session drawn
                               (signal, fit by block); the fitted kernels.
``covariance``   [primary]     pair rule: the DA-NE covariance shared by the fitted parts of each model, in
                               both orders (task first, movement first) and for every subset of blocks; the
                               residual DA-NE correlation; by timescale (four bands, 30 s-2 min to 0.5-2 s,
                               band-pass filter with the edge samples removed; Matt 2026-12-21) and
                               cross-correlation; supplement: the 2-10 min band per mouse, filter and
                               multitaper side by side (``bands_slow_supp``).
``kernel``       [primary]     the same movement blocks fit on between-trial samples only (M-9's kernel,
                               :mod:`shared.movement_kernel`): ME + lick-rate kernels on raised cosines,
                               fit on the ITI span with its licks; held-out R² between trials, transfer R²
                               to the task period and to the outcome period; lick-free and non-outcome fits
                               as bounds. ``Settings.kernel_fit_set`` picks the between-trial fit set
                               (:data:`KERNEL_FIT_SETS`); the default and lead-limited variants are also fit
                               on every set of ``kernel_fit_set_checks`` ("clean": no lag of any target
                               reaches a trial), table ``kernel_fit_sets``, figure ``kernel_fit_sets.png``.
``sensitivity``  [sensitivity] one table: task model (events; + licks; + RPE), ME lag span (-1...+2 s),
                               kernel leads limited to the filter's reach (0.15 s) against 1 s, side camera.
``supporting``   [supporting]  shifted-ME nulls (R² and covariance), M-3's RPE unique variance against
                               shuffled RPE, the split of the change in residual r (numerator /
                               denominator), slow components of one session, ITI licking and ITI ME onsets
                               (M-9 step 1 and 3, raw), side / whisker-pad lick-free kernels (M-9 step 2).
``effectors``    [supporting]  M-14 section 3: cross-validated R² of DA / NE on lagged lick rate, whisker
                               pad, side and bottom ME, alone, together and unique.
``kernel_window`` [primary]    A-4: the between-trial kernel's movement design (ME + lick rate, raised
                               cosines) fit between trials (``window_between_set``), in trial (its complement
                               from the first go cue - 0.5 s on) and in trial with task-event kernels; each
                               scored on its own set (held out, the kernel's block rule) and on the other
                               (transfer; with events only the movement part predicts). Leaves ``kernel``'s
                               tables untouched.
``reverse``      [primary]     A-3: ME (and sqrt / log(1+ME)) predicted from task events ``E``, licks ``L``
                               and lagged DA ``D`` / NE ``N`` (signal at t - 1 ... t + 4 s,
                               ``rev_sig_lags_s``), the variance section's design, solver and folds; pair rule
                               (D vs N on the same sessions) and each signal on its own site rule; shifted-signal
                               nulls (``rev_n_shift`` = 10 shifts; the test is the Wilcoxon over mice); the
                               2 x 2 fit / test window table on the pair rule (default and clean between-trial
                               sets); DA vs NE fairness rows (subsets, residualised, NE + noise, NE before the
                               iso correction, reliability measures).
``reverse_rigorous`` [on request] not part of a standard run (only when named, with ``rev_n_shift_last`` > 0;
                               CLI ``--rigorous-null``): DA added last and NE added last on the pair rule against
                               200 shifts per session, so a session's p can reach 1/201.

Data and selection
------------------
Signals are the asset's ``data`` column (dF/F), interpolated onto a 20 Hz grid over the stored rows and
z-scored there (:mod:`shared.fip_sessions`). ME is bin-averaged onto the grid, ``floor_sd``; bins with no ME
frame take the session mean on that scale (the reader's rule). Lagged columns are 0 where a lag runs off
the grid; the continuous model fits and scores those edge samples as the old code did (the kernel section
drops them). ``counts`` gives how many samples each rule touches.

* Variance and the between-trial kernel: the site rule (:func:`shared.sites.select_sites_with_me`), a site
  being an (animal, channel) with >= ``cfg.MIN_SESSIONS`` sessions, counting only sessions with usable
  bottom-camera ME. Each site's signal is fit on its own; summaries go session -> site -> mouse (within
  region) and Wilcoxon over mice.
* Covariance: the pair rule (:func:`shared.pairs.pair_filter`: same-side latNAcc DA + PL NE, one side per
  animal, >= 3 sessions), then sessions with usable bottom-camera ME; session -> mouse.

Random draws: per session, from ``default_rng([seed, crc32(session), stream])``, so a session's nulls do
not depend on which other sessions run or on ``n_jobs``. ``LEGACY_M3`` / ``LEGACY_M6`` draw as the old
modules did (one generator over the sessions in their order).

``LEGACY_M3``, ``LEGACY_M6``, ``LEGACY_M9`` and ``LEGACY_M14`` reproduce the old modules' choices
(``LEGACY`` maps their names). The default (``Settings()``) follows the 2026-12-10 agreed defaults.
"""

from __future__ import annotations

import os

# one BLAS thread per process: the fits run in forked workers (set before numpy loads, when it has not)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import dataclasses
import json
import multiprocessing as mp
import pickle
import time
import warnings
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy import sparse as spm

from shared import paths as _paths
from shared import config as cfg
from shared import fip_sessions as fsn
from shared import iso
from shared import motion_energy as mem
from shared import movement_kernel as mk
from shared import movement_traces as mtr
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared import task_model as tm
from shared import trial_table as s4
from shared.pairs import pair_filter
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

__all__ = ["Settings", "LEGACY", "LEGACY_M3", "LEGACY_M6", "LEGACY_M9", "LEGACY_M14", "SECTIONS",
           "run", "main", "plot_example", "plot_variance", "plot_kernels", "plot_covariance",
           "plot_residual_r", "plot_timescales", "plot_slow_band_supp", "plot_between_trial_kernel", "plot_kernel_r2",
           "plot_sensitivity", "plot_supporting", "plot_iti", "plot_effectors", "plot_kernel_fit_sets",
           "plot_kernel_window", "plot_kernel_window_shapes", "plot_reverse_example", "plot_reverse_r2",
           "plot_reverse_window"]

NAME = "encoding_model"
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = s4.TABLE_DIR
OUT_DIR = _paths.REORG

SECTIONS = {
    "variance": "primary",
    "covariance": "primary",
    "kernel": "primary",
    "sensitivity": "sensitivity",
    "supporting": "supporting",
    "effectors": "supporting",
    "kernel_window": "primary",
    "reverse": "primary",
    "reverse_rigorous": "on request",   # not part of a standard run: only when named (or --rigorous-null)
}

#: sections a run without ``sections`` computes
DEFAULT_SECTIONS = [k for k, v in SECTIONS.items() if v != "on request"]

#: DA-NE correlation by timescale (Matt 2026-12-21): the slowest main band is 30 s-2 min; the 2-10 min band left every
#: main table and figure and is a supplementary negative result (:data:`SLOW_BAND`, mouse level only)
BANDS = ((1 / 120, 1 / 30), (1 / 30, 1 / 8), (1 / 8, 0.5), (0.5, 2.0))
BAND_NAMES = ["30 s–2 min", "8–30 s", "2–8 s", "0.5–2 s"]
#: supplementary slow band (2-10 min): filter and multitaper estimates side by side, mouse level only; the
#: multitaper is a control for the filter's edge dependence
SLOW_BAND = (1 / 600, 1 / 120)
SLOW_BAND_NAME = "2–10 min"
#: the smallest DA-NE r worth reporting (figure-plan decision 8): the line in the slow-band supplement
SLOW_BAND_MIN_EFFECT = 0.1
#: band estimators: "filter" = zero-phase 2nd-order Butterworth band-pass per finite run with the edge samples
#: removed (``signal.band_corr_with_null``; rerun 1's method, the default since 2026-12-21), "multitaper" =
#: ``signal.band_corr_multitaper`` (BAND-1, 2026-12-19 to 2026-12-21; now a control for the slow supplement)
BAND_ESTIMATORS = ("filter", "multitaper")

#: between-trial kernel variants: name -> (ME camera / ROI, lag form, fit samples, with lick rate, basis)
#: (M-9 names in brackets in the module docstring of the old code: step 1 ``raw_bottom``, step 2
#: ``cos_bottom``, ``cos_side``, ``cos_whiskerpad``, ``cos_bottom_nonout``, ``cos_bottom_lick_nonout``,
#: step 3 ``cos_bottom_iti``, ``cos_bottom_lick_iti``, ``cos_side_lick_iti``)
KERNEL_VARIANTS = {
    "me_lick_iti": ("bottom", "cos", "iti_span", True, "cos"),        # default (step 3)
    "me_iti": ("bottom", "cos", "iti_span", False, "cos"),            # control: ME alone, same samples
    "me_lickfree": ("bottom", "cos", "iti", False, "cos"),            # bound: lick-free ITI (step 2)
    "raw_me_lickfree": ("bottom", "raw", "iti", False, "raw"),        # step 1: 81 raw lags
    "me_nonout": ("bottom", "cos", "nonout", False, "cos"),           # step 2 control
    "me_lick_nonout": ("bottom", "cos", "nonout", True, "cos"),       # bound: non-outcome samples
    "me_lick_iti_lead": ("bottom", "cos", "iti_span", True, "lead"),  # sensitivity: leads <= 0.15 s
    "side_me_lick_iti": ("side", "cos", "iti_span", True, "cos"),     # side camera check (step 3)
    "side_me_lickfree": ("side", "cos", "iti", False, "cos"),         # step 2 side check
    "wpad_me_lickfree": ("wpad", "cos", "iti", False, "cos"),         # step 2 whisker-pad check
}
OLD_KERNEL_NAME = {"me_lick_iti": "cos_bottom_lick_iti", "me_iti": "cos_bottom_iti",
                   "me_lickfree": "cos_bottom", "raw_me_lickfree": "raw_bottom",
                   "me_nonout": "cos_bottom_nonout", "me_lick_nonout": "cos_bottom_lick_nonout",
                   "side_me_lick_iti": "cos_side_lick_iti", "side_me_lickfree": "cos_side",
                   "wpad_me_lickfree": "cos_whiskerpad"}
SIDE_SOURCES = {"side", "wpad"}

#: between-trial fit sets: name -> (s after the outcome, s before the next go cue, share of 60-s chunks kept).
#: "default" is M-9's [outcome + 3 s, next cue - 0.5 s). Its first 3.35 s and last 0.86 s are targets whose
#: lag window (-1.35 ... +3.35 s) reads ME and licks from the task period (go cue -> outcome + 3 s). "clean"
#: moves both ends by the cosine span (3.0 + 3.35 -> 6.4 s; 1.35 -> 1.4 s), so no lag of any target reaches a
#: trial. "gap_4.5" is in between; "less_data" keeps the default's samples in a random 35 % of 60-s chunks
#: (about the clean set's amount), to tell the loss of data from the loss of trial-adjacent samples.
KERNEL_FIT_SETS = {
    "default": (3.0, 0.5, 1.0),
    "gap_4.5": (4.5, 0.5, 1.0),
    "less_data": (3.0, 0.5, 0.35),
    "clean": (6.4, 1.4, 1.0),
}
LESS_DATA_CHUNK_S = 60.0


# --------------------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """Every analytic choice of stage 3. ``LEGACY_*`` reproduce the old modules."""

    # --- grid, ME, selection ---
    fs: float = 20.0                          #: grid rate, Hz
    camera: str = "BottomCamera"              #: default ME camera
    side_camera: str = "SideCameraRight"      #: sensitivity camera (whole frame; ROI whiskerpad_box)
    me_norm: str = "floor_sd"                 #: ME scale: SDs above the session's 1st percentile
    min_sessions: Optional[int] = None        #: site rule (None: cfg.MIN_SESSIONS = 5)
    pair_min_sessions: int = 3                #: pair rule: same-side sessions an animal needs
    pair_grid: str = "session"                #: "session": one grid per session (all recorded channels,
    #:                                           as the site rule); "pair": DA + NE only (M-6)
    # --- continuous model ---
    kernel_s: Tuple[float, float] = (-1.0, 4.0)       #: event and lick FIR kernels, s (end exclusive)
    me_lags_s: Tuple[float, float] = (-1.0, 4.0)      #: ME lags, s (inclusive); M-6 used -1...+2
    me_lags_short_s: Tuple[float, float] = (-1.0, 2.0)  #: the ME span sensitivity (M-3's "short")
    lead_limit_s: float = 0.15                #: lead-limited sensitivity: ME and lick leads <= this, s
    ridge: float = 1e-3                       #: on the normal equations (intercept included)
    lick_refractory_s: Optional[float] = 0.040  #: refractory filter on licks (choice licks kept); None off
    lick_keep_choice: bool = True             #: the choice lick always survives the refractory filter
    r2: str = "cv"                            #: headline R²: "cv" (contiguous blocks) or "in" (in sample)
    n_folds: int = 5                          #: contiguous blocks for the cross-validated R²
    # --- nulls ---
    seed: int = 0
    draws: str = "per_session"                #: "per_session", or "m3" / "m6" (the old modules' order)
    n_shift_me: int = 10                      #: ME circular shifts per session (R² and covariance nulls)
    min_shift_me_s: float = 60.0
    n_perm_rpe: int = 10                      #: RPE shuffles per session (supporting RPE increment)
    #: review CHK-5 (2026-12-19, the coordinator's default for Matt's review): an outcome without a model RPE
    #: (auto water) in a session with RPE. "mask": the samples its "× RPE" kernel reaches are dropped from every
    #: fit of the variance section (its models are compared on identical rows); "zero": weight 0 (until 2026-12-19)
    rpe_missing: str = "mask"
    # --- covariance, timescales ---
    bands: Tuple[Tuple[float, float], ...] = BANDS
    #: main band estimator (:data:`BAND_ESTIMATORS`); Matt 2026-12-21: the filter (rerun 1's method)
    band_estimator: str = "filter"
    #: supplementary slow band (None: not computed); both estimators, mouse level only
    slow_band: Optional[Tuple[float, float]] = SLOW_BAND
    n_null_band: int = 200                    #: circular shifts of NE per band null
    min_shift_band_s: float = 120.0
    maxlag_s: float = 3.0                     #: cross-correlation lags, +- s
    band_fits: Tuple[str, ...] = ("raw", "E+L", "E+L+M")  #: traces whose band r is computed
    # --- between-trial kernel (M-9) ---
    kernel_variants: Tuple[str, ...] = tuple(KERNEL_VARIANTS)
    kernel_nonout_keep_choice: bool = True    #: M-9 step 2 fit the non-outcome lick kernel without it
    kernel_sessions: str = "all"              #: "all", or "with_rpe" (M-9 steps 2-3 fit only those)
    lead_basis_centres: Tuple[float, float] = (0.2, 3.0)  #: lead-limited cosines: support -0.15...+3.35 s
    lead_basis_n: int = 9
    kernel_fit_set: str = "default"           #: between-trial fit set of every ITI variant (KERNEL_FIT_SETS)
    #: fit sets compared in the fit-set table (the variants below on each), and the variants run on each
    kernel_fit_set_checks: Tuple[str, ...] = ("default", "gap_4.5", "less_data", "clean")
    kernel_fit_set_variants: Tuple[str, ...] = ("me_lick_iti", "me_lick_iti_lead")
    #: lag range (s) whose mean kernel weight is reported as the "lead weight" of each fit set
    lead_weight_lags_s: Tuple[float, float] = (-1.0, -0.5)
    #: ME onsets in the task period with no lick in ONSET_CLEAR_S (the like-for-like of the ITI onsets)
    onset_task_lickfree: bool = True
    # --- effectors (M-14 section 3) ---
    eff_lick_sigma_s: float = 0.0             #: must be 0 (review L-1: until 2026-12-19 a Gaussian SD 0.1 s)
    eff_lick_refractory_s: Optional[float] = 0.040
    eff_lags_s: Tuple[float, float] = (-1.0, 2.0)
    eff_ridge: float = 1e-3                   #: x mean diagonal, intercept unpenalised (M-14)
    # --- kernel fit window (A-4): movement kernels fit between trials and in trial, tested in both ---
    #: between-trial fit set (KERNEL_FIT_SETS, a set with all chunks kept); "in trial" is its complement
    #: within the lag-valid samples from (first go cue - its before-cue gap) on
    window_between_set: str = "default"
    #: movement design of the window fits: ME + lick rate on the between-trial kernel's 12 raised cosines
    window_variant: str = "me_lick_iti"
    # --- reverse model (A-3): ME predicted from task events, licks and lagged DA / NE ---
    #: signal lags, s (lagged_columns convention: column k holds signal(t - k)). The mirror of me_lags_s:
    #: the forward model lets the signal follow ME by up to 4 s and lead it by 1 s, so here ME(t) is
    #: predicted from the signal at t - 1 ... t + 4 s (lags -4 ... +1 s)
    rev_sig_lags_s: Tuple[float, float] = (-4.0, 1.0)
    #: ME targets: "me" (floor_sd scale, the default), "sqrt" (sqrt ME) and "log1p" (log(1 + ME)) as
    #: sensitivity rows for the floor-clipped, skewed ME
    rev_targets: Tuple[str, ...] = ("me", "sqrt", "log1p")
    #: circular shifts of the tested signal per session (signal nulls; the other signal, E and L kept) for every
    #: null measure except the two below; the inference is the Wilcoxon over mice, the per-session count descriptive
    rev_n_shift: int = 10
    #: on request only (section ``reverse_rigorous``, CLI ``--rigorous-null``, which sets 200): shifts for the two
    #: headline terms, DA added last and NE added last (pair rule, whole-session fit), so a session's shift p can reach
    #: 1 / (1 + shifts). 0 = off; the standard run neither computes nor expects it
    rev_n_shift_last: int = 0
    rev_min_shift_s: float = 60.0
    rev_window: bool = True                   #: the 2 x 2 fit / test window table for the reverse model
    #: lag-valid samples of the reverse window fits: the signal lags (-4 ... +1 s) and the lick FIR
    #: (-1 ... +4 s) both reach 4 s, so 4 s are cut at each end of the session
    rev_window_span: Tuple[float, float] = (-4.0, 4.0)
    # --- sensitivity of the 2 x 2 windows: a between-trial set with no lag of any target in a trial ---
    #: forward: KERNEL_FIT_SETS name ("clean": outcome + 6.4 s to next go cue - 1.4 s, the cosine span)
    window_clean_set: str = "clean"
    #: reverse: (s after the outcome, s before the next go cue) so that no signal lag (t - 1 ... t + 4 s), lick or
    #: event lag (t - 4 ... t + 1 s) reaches the in-trial set (go cue - 0.5 s ... outcome + 3 s): 3 + 4, 0.5 + 4
    rev_clean_gaps_s: Tuple[float, float] = (7.0, 4.5)
    # --- reverse-model fairness (DA vs NE; sensitivity rows on the pair rule) ---
    rev_fairness: bool = True
    #: lick-free samples: no lick in [t + a, t + b] s (the lick FIR -1 ... +4 s reaches t from licks at t - 4 ... t + 1)
    rev_lickfree_s: Tuple[float, float] = (-4.0, 1.0)
    #: NE degraded with independent 3 Hz low-passed noise: noise power = ratio x NE power (reliability 1 / (1 + ratio))
    rev_noise_ratios: Tuple[float, ...] = (1.0, 4.0, 9.0)
    #: NE before the pipeline's iso correction (bleach-only stage, 3 Hz zero-phase, from the A-1 cache via
    #: shared.iso); no uncorrected DA: dLight's 415 nm channel carries inverted dopamine signal
    rev_uncorrected_ne: bool = True
    iso_cache_dir: str = iso.CACHE_DIR

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1)

    @property
    def sites_min(self) -> int:
        return cfg.MIN_SESSIONS if self.min_sessions is None else self.min_sessions


#: M-3 ``task_regression``: in-sample R², all licks, its one generator over the sessions
#: (the old modules had no fit-set comparison and no lick-free task onsets: ``_OLD`` switches both off)
_OLD = dict(kernel_fit_set_checks=(), onset_task_lickfree=False)
LEGACY_M3 = Settings(lick_refractory_s=None, r2="in", draws="m3", **_OLD)
#: M-6 ``residual_coupling``: ME lags -1...+2 s, all licks, DA + NE grid, its draw order, raw and task bands
LEGACY_M6 = Settings(lick_refractory_s=None, me_lags_s=(-1.0, 2.0), pair_grid="pair", draws="m6",
                     r2="in", band_fits=("raw", "E+L"), **_OLD)
#: M-9: non-outcome lick kernel without the choice-lick rule, steps 2-3 summaries on sessions with RPE
LEGACY_M9 = Settings(kernel_nonout_keep_choice=False, kernel_sessions="with_rpe", **_OLD)
#: M-14 section 3: no refractory filter on the lick rate
LEGACY_M14 = Settings(eff_lick_refractory_s=None, **_OLD)
LEGACY = {"M-3": LEGACY_M3, "M-6": LEGACY_M6, "M-9": LEGACY_M9, "M-14": LEGACY_M14}

# ---- labels and colours ----
REGIONS = list(cfg.REGION_ORDER)
SIG_LABEL = {"PL": "NE (PL)", "latNAcc": "DA (latNAcc)", "medNAcc": "DA (medNAcc)"}
BLOCK_LABEL = {"E": "task events", "L": "licks", "M": "ME", "V": "RPE"}
BLOCK_COLOR = {"E": "#56B4E9", "L": "#009E73", "M": "0.25", "V": "#E69F00", "I": "0.5"}
EVENT_COLOR = {"go cue": "#56B4E9", "rewarded outcome": "#E69F00", "unrewarded outcome": "0.55",
               "lick": "#009E73", "ME": "0.25"}   # ME dark grey, as stage 1
NULL_COLOR = "#9b9b9b"
NEUTRAL = "#666666"
REGION_COLOR = dict(sty.region_color)
SIG_COLOR = {"da": sty.region_color["latNAcc"], "ne": sty.region_color["PL"]}
EVENTS = ["go cue", "rewarded outcome", "unrewarded outcome"]
VALUE_EVENTS = ["rewarded outcome × RPE", "unrewarded outcome × RPE"]
CUE = "goCue_start_time_in_session"


# --------------------------------------------------------------------------------------
# selection and loading
# --------------------------------------------------------------------------------------
def _n(log, step, tab):
    log.append(dict(step=step, sessions=tab["ses_idx"].nunique(), mice=tab["subject_id"].nunique(),
                    sites=np.nan, rows=np.nan))


def _log_row(log, step, sessions=np.nan, mice=np.nan, sites=np.nan, rows=np.nan):
    log.append(dict(step=step, sessions=sessions, mice=mice, sites=sites, rows=rows))


def select(settings: Settings, data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
           subjects: Optional[Sequence[str]] = None, log: Optional[list] = None) -> dict:
    """The site rule (variance, kernel), the pair rule (covariance) and the side-camera sets.

    Returns a dict: ``table`` (session table), ``sites`` / ``chans`` / ``load_rows`` (site rule with
    bottom-camera ME), ``pairs`` (pair rule with ME: ``ses_idx, subject_id, side, da, ne``),
    ``side_chans`` (site rule over sessions with bottom and side camera usable), ``side_ok`` (sessions with a
    usable side camera) and ``me_ok``.
    """
    log = [] if log is None else log
    table = session_table_from_asset(data_dir)
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
    me_ok = set(mem.me_sessions(me_root, settings.camera))
    side_ok = set(mem.me_sessions(me_root, settings.side_camera))
    wpad_ok = mtr.usable_sessions(me_root)["wpad"]
    _n(log, "session table", table)
    _n(log, "  with usable bottom-camera ME", table[table["ses_idx"].isin(me_ok)])
    _n(log, "  with usable side camera", table[table["ses_idx"].isin(side_ok)])
    _n(log, "  with bottom and side camera usable", table[table["ses_idx"].isin(me_ok & side_ok)])
    _n(log, "  with bottom, side and whisker-pad ME usable", table[table["ses_idx"].isin(me_ok & side_ok & wpad_ok)])
    slog = []
    sites, load_rows, chans = select_sites_with_me(table, me_ok, None, settings.sites_min, need_me=True,
                                                   regions=REGIONS, log=slog)
    for step, nn, an in slog:
        _log_row(log, "site rule: " + step, sessions=nn, mice=an)
    for region in REGIONS:
        g = sites[sites["region"] == region]
        _log_row(log, f"site rule: {region} sites", sites=len(g), mice=g["subject_id"].nunique())
    # pair rule, then ME (as M-6)
    kept, animals = pair_filter(table, settings.pair_min_sessions)
    _log_row(log, "pair rule: same-side DA + NE (session x side)", rows=int(animals[["L", "R"]].sum().sum()),
             mice=len(animals))
    for subj, r in animals[~animals["kept"]].iterrows():
        _log_row(log, f"pair rule: dropped {subj} ({r['n_used']} sessions < {settings.pair_min_sessions})",
                 sessions=int(r["n_used"]), mice=1)
    _log_row(log, f"pair rule: one side per animal, >= {settings.pair_min_sessions} sessions",
             sessions=len(kept), mice=kept["subject_id"].nunique())
    pairs = kept[kept["ses_idx"].isin(me_ok)].reset_index(drop=True)
    _log_row(log, "pair rule: with usable bottom-camera ME", sessions=len(pairs),
             mice=pairs["subject_id"].nunique())
    # side-camera site rule (M-9 step 2-3, M-14): sessions with both cameras count
    slog = []
    side_sites, _, side_chans = select_sites_with_me(table, me_ok & side_ok, None, settings.sites_min,
                                                     need_me=True, regions=REGIONS, log=slog)
    _log_row(log, "side set: site rule over sessions with both cameras", sessions=len(side_chans),
             mice=side_sites["subject_id"].nunique(), sites=len(side_sites))
    return dict(table=table, sites=sites, chans=chans, load_rows=load_rows, pairs=pairs, pair_animals=animals,
                side_sites=side_sites, side_chans=side_chans, side_ok=side_ok, me_ok=me_ok,
                eff_ok=me_ok & side_ok & wpad_ok)


def _read(args) -> dict:
    """One session onto its grid: z of the selected channels, bottom ME (and its empty bins), side and
    whisker-pad ME (raw binned) when the side camera is usable, licks, trials, ME onsets."""
    sel, data_dir, me_root, settings, side = args
    rec = fsn.load_sessions(sel, [data_dir], fs=settings.fs, window="stored", me_root=me_root,
                            camera=settings.camera, me_norm=settings.me_norm, onset_fs=100.0,
                            trial_cols=s4.TRIAL_COLS, verbose=False)[0]
    out = dict(ses_idx=rec["ses_idx"], subject=str(rec["subject_id"]), t0=rec["t0"], n=rec["n"],
               n_lead=fsn.n_lead(rec), fs=rec["fs"], z={c: np.asarray(v, float) for c, v in rec["z"].items()},
               me=None if rec["me"] is None else np.asarray(rec["me"], float),
               me_raw=None if rec["me_raw"] is None else np.asarray(rec["me_raw"], float),
               me_status=rec["me_status"], me_onsets=rec["me_onsets"], licks=rec["licks"],
               trials=rec["trials"], side_raw=None, wpad_raw=None)
    if side and rec["me_status"] == "ok":
        for key, roi in (("side_raw", None), ("wpad_raw", "whiskerpad_box")):
            try:
                t_me, y, _ = mem.motion_energy_to_session(rec["ses_idx"], rec["trials"], me_root,
                                                          camera=settings.side_camera, roi=roi)
                # binned as the reader bins ME (2026-12-21: the stored span exactly as before, plus the lead)
                out[key] = mem.me_on_grid(t_me, y, rec["t0"], rec["fs"], rec["n"], n_lead=fsn.n_lead(rec))[1]
            except Exception as e:  # noqa: BLE001 (recorded, the session leaves the side set)
                out[key] = None
                out[key + "_error"] = repr(e)
    return out


def load(settings: Settings, sel: dict, data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
         sessions: Optional[Sequence[str]] = None, n_jobs: int = 4, cache_dir: Optional[str] = None,
         grid: str = "session", log: Optional[list] = None) -> List[dict]:
    """Read every session the site rule or the pair rule uses (``grid="session"``: all recorded channels,
    the site rule's grid; ``grid="pair"``: DA and NE only, M-6's grid). Records are sorted by subject, then
    session. ``sessions`` restricts to these ``ses_idx``."""
    log = [] if log is None else log
    if grid == "session":
        rows = sel["table"][sel["table"]["ses_idx"].isin(set(sel["chans"]) | set(sel["pairs"]["ses_idx"]))]
        rows = rows[["ses_idx", "subject_id", "channel"]]
    else:
        p = sel["pairs"]
        rows = pd.concat([p[["ses_idx", "subject_id"]].assign(channel=p[c]) for c in ("da", "ne")],
                         ignore_index=True)
    if sessions is not None:
        rows = rows[rows["ses_idx"].isin(set(sessions))]
    groups = [g for _, g in rows.groupby("ses_idx", sort=True)]
    key = (grid, tuple(sorted(rows["ses_idx"].unique())), settings.fs, settings.camera, settings.me_norm,
           fsn.cache_fingerprint())                         # review F-3: module constants in the key
    path = None
    if cache_dir:
        path = os.path.join(cache_dir, f"records_{grid}_{zlib.crc32(repr(key).encode()):08x}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as fh:
                recs = pickle.load(fh)
            _log_row(log, f"records read ({grid} grid, from cache)", sessions=len(recs),
                     mice=len({r["subject"] for r in recs}))
            return recs
    jobs = [(g, data_dir, me_root, settings, grid == "session" and g["ses_idx"].iloc[0] in sel["side_ok"])
            for g in groups]
    if n_jobs > 1:
        with mp.get_context("fork").Pool(n_jobs) as pool:
            recs = pool.map(_read, jobs, chunksize=1)
    else:
        recs = [_read(j) for j in jobs]
    recs.sort(key=lambda r: (r["subject"], r["ses_idx"]))
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(recs, fh)
    _log_row(log, f"records read ({grid} grid)", sessions=len(recs), mice=len({r["subject"] for r in recs}))
    return recs


# --------------------------------------------------------------------------------------
# the continuous model: design, Gram matrices, subset solves
# --------------------------------------------------------------------------------------
def filtered_licks(rec: dict, settings: Settings) -> np.ndarray:
    """Lick times after the refractory filter (S-4 v2's rule; the choice lick kept), or all licks."""
    return s4.kept_licks(rec["licks"], rec["trials"], settings.lick_refractory_s or 0, settings.lick_keep_choice)


def side_trace(rec: dict, source: str, settings: Settings) -> Optional[np.ndarray]:
    """ME of ``source`` ("bottom", "side", "wpad") on the grid and scale of :func:`shared.motion_energy.
    me_on_grid` (bins without video NaN, review M-1)."""
    if source == "bottom":
        return rec["me"]
    raw = rec.get(f"{source}_raw")
    if raw is None:
        return None
    return mem.normalise_me(raw, settings.me_norm, ref=raw[fsn.stored_slice(rec)])   # scale of the stored span


def session_pair(rec: dict, settings: Settings, me: Optional[np.ndarray] = None) -> dict:
    """The task model's ``pair`` dict for one session (only the clock, trials and licks are read for the
    design; signals are passed separately)."""
    first = next(iter(rec["z"].values()))
    tr = rec["trials"]
    missing = [c for c in ("Q_sum", "RPE_earned") if c not in tr]
    if missing:                     # value events then weigh 0 (M-3's session_inputs)
        tr = tr.assign(**{c: np.nan for c in missing})
    return {"da": first, "ne": first, "t0": rec["t0"], "fs": rec["fs"], "trials": tr,
            "licks": filtered_licks(rec, settings), "subject": rec["subject"], "session": rec["ses_idx"],
            "me": rec["me"] if me is None else me}


def has_rpe(rec: dict) -> bool:
    """Any trial with a finite ``RPE_earned`` (a behavioural model fit)."""
    tr = rec["trials"]
    return "RPE_earned" in tr and bool(np.isfinite(pd.to_numeric(tr["RPE_earned"], errors="coerce")).any())


class Design:
    """Column groups of the superset design ``[S | M]``: S = FIR event blocks + intercept
    (:func:`shared.task_model.event_design`), M = lagged ME (:func:`shared.task_model.lagged_columns`).

    Tokens: ``E`` (go cue, rewarded, unrewarded), ``L`` (lick), ``V`` (the two RPE events), ``M`` (ME,
    ``me_lags_s``), ``Ms`` (ME lags within ``me_lags_short_s``), ``L'`` / ``M'`` (lick / ME lags with leads
    <= ``lead_limit_s``). A model is a ``+``-joined token string, e.g. ``"E+L+M"``; the intercept is always in.
    """

    def __init__(self, settings: Settings, events: Sequence[str]):
        fs = settings.fs
        self.events = list(events)
        self.lag_i = np.arange(int(round(settings.kernel_s[0] * fs)), int(round(settings.kernel_s[1] * fs)))
        self.n_k = len(self.lag_i)
        self.kernel_t = self.lag_i / fs
        self.me_i = np.arange(int(round(settings.me_lags_s[0] * fs)), int(round(settings.me_lags_s[1] * fs)) + 1)
        self.me_t = self.me_i / fs
        self.icpt = len(self.events) * self.n_k
        me0 = self.icpt + 1
        ev = {e: np.arange(j * self.n_k, (j + 1) * self.n_k) for j, e in enumerate(self.events)}
        lead = int(round(settings.lead_limit_s * fs))
        lo_s, hi_s = (int(round(x * fs)) for x in settings.me_lags_short_s)
        self.groups = {
            "E": np.concatenate([ev[e] for e in EVENTS if e in ev]),
            "L": ev.get("lick", np.zeros(0, int)),
            "V": np.concatenate([ev[e] for e in VALUE_EVENTS if e in ev] or [np.zeros(0, int)]),
            "M": me0 + np.arange(len(self.me_i)),
            "Ms": me0 + np.flatnonzero((self.me_i >= lo_s) & (self.me_i <= hi_s)),
            "L'": ev["lick"][self.lag_i >= -lead] if "lick" in ev else np.zeros(0, int),
            "M'": me0 + np.flatnonzero(self.me_i >= -lead),
        }
        self.event_cols = ev

    def cols(self, model: str) -> np.ndarray:
        toks = [t for t in model.split("+") if t and t != "I"]
        return np.sort(np.r_[np.concatenate([self.groups[t] for t in toks] or [np.zeros(0, int)]), self.icpt]
                       ).astype(int)

    def split(self, model: str, beta: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """``{event or 'ME': (lags, kernel)}`` plus ``'intercept'`` from one model's coefficients (in
        :meth:`cols` order); a block cut by the model (``Ms``, ``L'``, ``M'``) keeps only its lags."""
        cols = self.cols(model)
        pos = {c: k for k, c in enumerate(cols)}
        out = {}
        for e, c in self.event_cols.items():
            keep = [k for k, cc in enumerate(c) if cc in pos]
            if keep:
                out[e] = (self.kernel_t[keep], beta[[pos[c[k]] for k in keep]])
        keep = [k for k, cc in enumerate(self.groups["M"]) if cc in pos]
        if keep:
            out["ME"] = (self.me_t[keep], beta[[pos[self.groups["M"][k]] for k in keep]])
        out["intercept"] = beta[pos[self.icpt]]
        return out


def normal_eqs(S, M, Y):
    """``X'X`` and ``X'Y`` for ``X = [S | M]`` (sparse task design, dense ME lags; M-3's ``normal_eqs``,
    with ``Y`` a matrix of signals)."""
    StM = np.asarray(S.T @ M)
    G = np.block([[(S.T @ S).toarray(), StM], [StM.T, M.T @ M]])
    b = np.r_[np.asarray(S.T @ Y), M.T @ Y]
    return G, b


def solve(G, b, cols, ridge):
    """Ridge solution on a column subset (M-3's ``solve``) for every column of ``b``."""
    Gs = G[np.ix_(cols, cols)]
    return np.linalg.solve(Gs + ridge * np.eye(len(cols)), b[cols])


def _r2_in(G, b, yy, ysum, n, cols, beta):
    """In-sample R² from the Gram matrix: exact residual sum of squares (M-3's ``solve``)."""
    Gs = G[np.ix_(cols, cols)]
    rss = yy - 2 * np.einsum("ij,ij->j", beta, b[cols]) + np.einsum("ij,ij->j", beta, Gs @ beta)
    tss = yy - n * (ysum / n) ** 2
    return 1.0 - rss / tss


class Fitter:
    """All subset fits of one session's superset design for a matrix of signals ``Y``: in-sample R² from
    ``G``, cross-validated R² by ``n_folds`` contiguous blocks (training Gram = ``G`` - fold Gram; R²
    pooled over folds around each training fold's mean, M-14's convention), and the covariance terms of
    every pair of signals.

    Missing samples (review IMP-1 / IMP-2, Matt 2026-12-18): rows where ``M`` (lags off the grid, missing ME
    or signal) or ``Y`` is not finite are removed before anything is computed (``keep``, ``n_dropped``); the
    folds are contiguous blocks of the rows kept. :meth:`fitted` returns the whole session with NaN there."""

    def __init__(self, S, M, Y, settings: Settings, icpt: int, cv: bool = True, base: "Fitter" = None):
        """``base``: a fitter on the same ``S`` and ``Y`` whose task-design products are reused (the
        shifted-ME nulls change only ``M``); reused only when it kept the same rows."""
        M = np.asarray(M, float)
        Y = np.asarray(Y, float)
        Y2 = Y.reshape(len(Y), -1)
        keep = np.isfinite(Y2).all(1) & (np.isfinite(M).all(1) if M.ndim == 2 and M.shape[1] else True)
        self.n_full = len(Y)
        self.full = (S, M, Y)                                # whole-session inputs (ShiftNull's fallback)
        self.settings = settings
        self.keep = None if keep.all() else keep
        self.n_dropped = int((~keep).sum())
        if self.keep is not None:
            S, M, Y = S[np.flatnonzero(keep)], M[keep], Y[keep]
        if base is not None and not (base.n_full == self.n_full and (
                (base.keep is None and self.keep is None) or
                (base.keep is not None and self.keep is not None and np.array_equal(base.keep, self.keep)))):
            base = None
        self.S, self.M, self.Y = S, M, Y
        self.icpt = icpt
        self.ridge = settings.ridge
        self.n = len(self.Y)
        edges = np.linspace(0, self.n, settings.n_folds + 1).astype(int)
        self.spans = [(0, self.n)] + (list(zip(edges[:-1], edges[1:])) if cv else [])
        if base is not None:
            self._sparts = base._sparts[:len(self.spans)]
        else:
            self._sparts = [((S[a:z].T @ S[a:z]).toarray(), np.asarray(S[a:z].T @ self.Y[a:z]))
                            for a, z in self.spans]
        grams = []
        for (a, z), (SS, SY) in zip(self.spans, self._sparts):
            Ma, Ya = M[a:z], self.Y[a:z]
            SM = np.asarray(S[a:z].T @ Ma)
            grams.append((np.block([[SS, SM], [SM.T, Ma.T @ Ma]]), np.r_[SY, Ma.T @ Ya]))
        self.G, self.b = grams[0]
        self.yy = np.einsum("ij,ij->j", self.Y, self.Y)
        self.ysum = self.Y.sum(0)
        self.YY = self.Y.T @ self.Y
        self.folds = []
        for (a, z), (Gf, bf) in zip(self.spans[1:], grams[1:]):
            yf = self.Y[a:z]
            self.folds.append((Gf, bf, np.einsum("ij,ij->j", yf, yf), yf.sum(0), z - a))
        self._beta = {}

    def beta(self, cols_key, cols):
        if cols_key not in self._beta:
            self._beta[cols_key] = solve(self.G, self.b, cols, self.ridge)
        return self._beta[cols_key]

    def r2_in(self, key, cols):
        return _r2_in(self.G, self.b, self.yy, self.ysum, self.n, cols, self.beta(key, cols))

    def r2_cv(self, cols):
        sse = np.zeros(self.Y.shape[1])
        sst = np.zeros(self.Y.shape[1])
        I = self.ridge * np.eye(len(cols))
        for Gf, bf, yyf, sf, nf in self.folds:
            Gtr = (self.G - Gf)[np.ix_(cols, cols)]
            btr = (self.b - bf)[cols]
            beta = np.linalg.solve(Gtr + I, btr)
            Gfs = Gf[np.ix_(cols, cols)]
            sse += yyf - 2 * np.einsum("ij,ij->j", beta, bf[cols]) + np.einsum("ij,ij->j", beta, Gfs @ beta)
            ybar = (self.ysum - sf) / (self.n - nf)
            sst += yyf - 2 * ybar * sf + nf * ybar ** 2
        return 1.0 - sse / sst

    def fitted(self, cols, beta):
        """``X[:, cols] @ beta`` over the whole session (NaN on the rows removed as missing)."""
        nS = self.S.shape[1]
        cs, cm = cols[cols < nS], cols[cols >= nS] - nS
        out = np.asarray(self.S[:, cs] @ beta[:len(cs)])
        if len(cm):
            out = out + self.M[:, cm] @ beta[len(cs):]
        if self.keep is None:
            return out
        full = np.full((self.n_full,) + out.shape[1:], np.nan)
        full[self.keep] = out
        return full

    def cov_terms(self, cols, beta, i, j) -> dict:
        """Population covariance terms of signals ``i`` (DA) and ``j`` (NE) under one fit (M-6's
        ``cov_terms``, from the Gram matrix): ``cov_total, cov_fit, cov_res, cross, sd_da_res, sd_ne_res,
        r_res`` and the fits' in-sample R² ``r2_da``, ``r2_ne``."""
        n = self.n
        my = self.ysum / n
        if cols is None:                              # no fit: the z-scored pair is the residual
            ct = self.YY[i, j] / n - my[i] * my[j]
            vi, vj = self.YY[i, i] / n - my[i] ** 2, self.YY[j, j] / n - my[j] ** 2
            return dict(cov_total=ct, cov_fit=0.0, cov_res=ct, cross=0.0, sd_da_res=np.sqrt(vi),
                        sd_ne_res=np.sqrt(vj), r_res=ct / np.sqrt(vi * vj), r2_da=0.0, r2_ne=0.0)
        Gs = self.G[np.ix_(cols, cols)]
        g1 = self.G[self.icpt][cols]                   # column sums of X (intercept row of the Gram)
        mf = (g1 @ beta) / n
        GB = Gs @ beta
        cf = lambda a, c: beta[:, a] @ GB[:, c] / n - mf[a] * mf[c]          # noqa: E731
        cyf = lambda a, c: self.b[cols, a] @ beta[:, c] / n - my[a] * mf[c]  # noqa: E731 cov(y_a, f_c)
        cy = lambda a, c: self.YY[a, c] / n - my[a] * my[c]                  # noqa: E731
        c_fit = cf(i, j)
        c_res = cy(i, j) - cyf(i, j) - cyf(j, i) + c_fit
        v_i = cy(i, i) - 2 * cyf(i, i) + cf(i, i)
        v_j = cy(j, j) - 2 * cyf(j, j) + cf(j, j)
        cross = (cyf(j, i) - c_fit) + (cyf(i, j) - c_fit)
        return dict(cov_total=cy(i, j), cov_fit=c_fit, cov_res=c_res, cross=cross, sd_da_res=np.sqrt(v_i),
                    sd_ne_res=np.sqrt(v_j), r_res=c_res / np.sqrt(v_i * v_j),
                    r2_da=1.0 - v_i / cy(i, i), r2_ne=1.0 - v_j / cy(j, j))


# --------------------------------------------------------------------------------------
# random draws
# --------------------------------------------------------------------------------------
def _rng(settings: Settings, ses: str, stream: int) -> np.random.Generator:
    return np.random.default_rng([settings.seed, zlib.crc32(ses.encode()), stream])


def _n_st(rec: dict) -> int:
    """Grid samples from the stored photometry on (2026-12-21: the grid's lead before it is not data): the length
    every shift draw and sample count uses, as before the lead."""
    return int(rec["n"]) - fsn.n_lead(rec)


def _roll(x: np.ndarray, sh: int, rec: dict) -> np.ndarray:
    """Shift-null roll within the stored span (:func:`shared.fip_sessions.roll_stored`)."""
    return fsn.roll_stored(x, sh, rec)


def site_draws(recs: List[dict], settings: Settings) -> Dict[str, tuple]:
    """``{session: (ME shifts, shuffled RPE events)}`` for the site fits. ``draws="m3"``: M-3's one
    generator over the sessions in record order (per session the shifts, then the shuffles)."""
    lo = int(settings.min_shift_me_s * settings.fs)
    out = {}
    g = np.random.default_rng(settings.seed) if settings.draws == "m3" else None
    for rec in recs:
        pair = session_pair(rec, settings)
        r1 = g if g is not None else _rng(settings, rec["ses_idx"], 0)
        r2 = g if g is not None else _rng(settings, rec["ses_idx"], 1)
        shifts = r1.integers(lo, _n_st(rec) - lo, settings.n_shift_me)
        miss = _missing_value(rec, settings)
        shuffled = [tm.task_events(pair, SITE_EVENTS, rng=r2, missing_value=miss) for _ in range(settings.n_perm_rpe)]
        out[rec["ses_idx"]] = (shifts, shuffled)
    return out


def pair_draws(recs: List[dict], settings: Settings) -> Dict[str, tuple]:
    """``{session: (ME shifts, [band shifts per trace of settings.band_fits])}``. ``draws="m6"``:
    M-6's order (every session's ME shifts first, then per session the band shifts of each trace)."""
    lo = int(settings.min_shift_me_s * settings.fs)
    nb = len(settings.band_fits)
    if settings.draws == "m6":
        g = np.random.default_rng(settings.seed)
        me = [g.integers(lo, _n_st(r) - lo, settings.n_shift_me) for r in recs]
        band = [[su.circular_shifts(_n_st(r), settings.fs, settings.n_null_band, settings.min_shift_band_s, g)
                 for _ in range(nb)] for r in recs]
        return {r["ses_idx"]: (m, b) for r, m, b in zip(recs, me, band)}
    out = {}
    for r in recs:
        me = _rng(settings, r["ses_idx"], 2).integers(lo, _n_st(r) - lo, settings.n_shift_me)
        band = [su.circular_shifts(_n_st(r), settings.fs, settings.n_null_band, settings.min_shift_band_s,
                                   _rng(settings, r["ses_idx"], 3 + k)) for k in range(nb)]
        out[r["ses_idx"]] = (me, band)
    return out


# --------------------------------------------------------------------------------------
# per-session jobs (run in forked workers; inputs in the module global _G)
# --------------------------------------------------------------------------------------
_G: dict = {}

SITE_EVENTS = EVENTS + ["lick"] + VALUE_EVENTS
PAIR_EVENTS = EVENTS + ["lick"]
PRIMARY_MODELS = ["E", "L", "M", "E+L", "E+M", "L+M", "E+L+M"]
LEAD_MODELS = ["L'", "M'", "E+L'", "E+M'", "L'+M'", "E+L'+M'"]
SPAN_MODELS = ["Ms", "E+Ms", "L+Ms", "E+L+Ms"]
#: M-3's models: name -> tokens; its fits: task alone, + ME, + ME short
M3_MODELS = {"events": "E", "events + licks": "E+L", "events + RPE": "E+V"}
M3_FITS = {"task": "", "me": "+M", "me_short": "+Ms"}
RPE_MODELS = ["E", "E+V", "E+M", "E+V+M"]
SITE_MODELS = sorted(set(PRIMARY_MODELS + LEAD_MODELS + SPAN_MODELS + RPE_MODELS
                         + [t + f for t in M3_MODELS.values() for f in M3_FITS.values()]))
KERNEL_MODELS = ["E+L+M", "E+L'+M'"] + [t + f for t in M3_MODELS.values() for f in M3_FITS.values()]
#: steps for the split of the change in residual r: name -> (before, after)
DR_STEPS = {"task_to_task_me": ("E+L", "E+L+M"), "me_to_task_me": ("M", "E+L+M"),
            "raw_to_task": ("raw", "E+L"), "raw_to_me": ("raw", "M")}
PAIR_MODELS = PRIMARY_MODELS + LEAD_MODELS + ["Ms", "E+L+Ms"]


def _m3_measures(r2: Dict[str, float], me_null: List[dict], q_null: List[dict]) -> dict:
    """M-3's session measures (``task_regression._measure_names``) from R² by token model."""
    r = {}
    for m, tok in M3_MODELS.items():
        r[m] = r2[tok]
        r[f"{m} + ME"] = r2[tok + "+M"]
        r[f"{m} + ME short"] = r2[tok + "+Ms"]
        for span, key in (("", "+M"), (" short", "+Ms")):
            add = r2[tok + key] - r2[tok]
            null = np.median([d[tok + key] - d[tok] for d in me_null]) if me_null else np.nan
            r[f"ME added to {m}{span}"] = add
            r[f"ME added to {m}{span} null"] = null
            r[f"ME added to {m}{span} vs null"] = add - null
    r["ME only"] = r2["M"]
    r["ME only short"] = r2["Ms"]
    r["licks added"] = r2["E+L"] - r2["E"]
    r["licks added with ME"] = r2["E+L+M"] - r2["E+M"]
    for key, lab in (("", ""), ("+M", " with ME")):
        add = r2["E+V" + key] - r2["E" + key]
        null = np.median([d["E+V" + key] - d["E" + key] for d in q_null]) if q_null else np.nan
        r[f"RPE added{lab}"] = add
        r[f"RPE added{lab} null"] = null
        r[f"RPE added{lab} vs null"] = add - null
    return r


M3_MEASURES = list(_m3_measures({m: 0.0 for m in SITE_MODELS}, [], []))


def _r2_all(F: Fitter, D: Design, models: Sequence[str], how: str) -> Dict[str, np.ndarray]:
    """R² (array over signals) of every model, in sample or cross-validated."""
    return {m: (F.r2_in(m, D.cols(m)) if how == "in" else F.r2_cv(D.cols(m))) for m in models}


def _missing_value(rec: dict, settings: Settings) -> str:
    """``task_events``' ``missing_value`` for a session: ``"nan"`` (CHK-5 mask) only in sessions with RPE; a
    session without any model fit keeps zero weights (its RPE measures are NaN anyway)."""
    if settings.rpe_missing not in ("mask", "zero"):
        raise ValueError(f"rpe_missing must be 'mask' or 'zero', not {settings.rpe_missing!r}")
    return "nan" if settings.rpe_missing == "mask" and has_rpe(rec) else "zero"


def site_job(i: int) -> dict:
    """Variance section of one session: R² of every model (in sample and cross-validated) for each
    kept site, M-3's measures with their nulls, the lead and span variants, the kernels."""
    rec = _G["recs"][i]
    settings: Settings = _G["settings"]
    chans = _G["chans"][rec["ses_idx"]]
    shifts, shuffled = _G["draws"][rec["ses_idx"]]
    fs, how = settings.fs, settings.r2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pair = session_pair(rec, settings)
        rpe = has_rpe(rec)
        D = Design(settings, SITE_EVENTS)
        miss = _missing_value(rec, settings)
        S, no_value, n_no_value = tm.value_design(
            pair, settings.kernel_s, tm.task_events(pair, SITE_EVENTS, missing_value=miss))
        M = tm.lagged_columns(rec["me"], fs, settings.me_lags_s)
        Y = np.column_stack([rec["z"][c] for c in chans])
        # review CHK-5: samples reached by an outcome without a model RPE are missing for every model of this
        # section (they are compared on identical rows); the Fitter drops rows with a non-finite signal
        n_no_value_rows = int((no_value & np.isfinite(Y).all(1) & np.isfinite(M).all(1)).sum())
        Y[no_value] = np.nan
        F = Fitter(S, M, Y, settings, D.icpt, cv=True)
        r2_in = _r2_all(F, D, SITE_MODELS, "in")
        r2_cv = _r2_all(F, D, SITE_MODELS, "cv")
        r_use = r2_in if how == "in" else r2_cv
        me_models = [m for m in SITE_MODELS if any(t in ("M", "Ms") for t in m.split("+"))]
        me_null = []
        for sh in shifts:
            Fs = Fitter(S, tm.lagged_columns(_roll(rec["me"], sh, rec), fs, settings.me_lags_s), Y, settings,
                        D.icpt, cv=how == "cv", base=F)
            d = dict(r_use)
            d.update(_r2_all(Fs, D, me_models, how))
            me_null.append(d)
        q_null = []
        if rpe:
            for ev in shuffled:
                Sq, nv_q, _ = tm.value_design(pair, settings.kernel_s, ev)
                assert np.array_equal(nv_q, no_value)       # shuffles keep the missing events in place
                Fq = Fitter(Sq, M, Y, settings, D.icpt, cv=how == "cv")
                q_null.append(_r2_all(Fq, D, RPE_MODELS, how))
        betas = {m: F.beta(m, D.cols(m)) for m in KERNEL_MODELS}
        # share of the movement blocks' fitted variance carried by leads beyond the limit
        lead = int(round(settings.lead_limit_s * fs))
        cols = D.cols("E+L+M")
        pos = {c: k for k, c in enumerate(cols)}
        far = np.sort(np.r_[D.event_cols["lick"][D.lag_i < -lead], D.groups["M"][D.me_i < -lead]])
        mov = np.sort(np.r_[D.groups["L"], D.groups["M"]])
        B = betas["E+L+M"]
        lead_rows = []
        for j in range(len(chans)):
            f_mov = F.fitted(mov, B[[pos[c] for c in mov], j])
            f_far = F.fitted(far, B[[pos[c] for c in far], j])
            # over the rows the fit used (missing samples removed, review IMP-1 / IMP-2)
            lead_rows.append({"lead var / movement var": np.nanvar(f_far) / np.nanvar(f_mov),
                              "lead var / signal var": np.nanvar(f_far) / np.var(F.Y[:, j])})
        # side camera (whole frame) in place of the bottom camera, on the side set's site x sessions
        side = {}
        side_me = side_trace(rec, "side", settings)
        side_ch = set(_G.get("side_chans", {}).get(rec["ses_idx"], []))
        if side_me is not None and side_ch & set(chans):
            Fs = Fitter(S, tm.lagged_columns(side_me, fs, settings.me_lags_s), Y, settings, D.icpt, cv=True, base=F)
            side = _r2_all(Fs, D, ["M", "E+L+M"], how)
    rows = []
    for j, ch in enumerate(chans):
        row = dict(subject=rec["subject"], session=rec["ses_idx"], site=cfg.site_id(rec["subject"], ch),
                   channel=ch, region=cfg.region_of(ch), has_rpe=rpe, n_samples=_n_st(rec),
                   n_samples_missing=F.n_dropped - fsn.n_lead(rec), n_no_rpe_events=n_no_value, n_no_rpe_rows=n_no_value_rows)
        for m in SITE_MODELS:
            row[f"R2in[{m}]"] = r2_in[m][j]
            row[f"R2cv[{m}]"] = r2_cv[m][j]
        m3 = _m3_measures({m: v[j] for m, v in r_use.items()},
                          [{m: v[j] for m, v in d.items()} for d in me_null],
                          [{m: v[j] for m, v in d.items()} for d in q_null])
        if not rpe:
            m3.update({k: np.nan for k in m3 if "RPE" in k})
        row.update({f"m3|{k}": v for k, v in m3.items()})
        add = r_use["E+L+M"][j] - r_use["E+L"][j]
        null = np.median([d["E+L+M"][j] - d["E+L"][j] for d in me_null])
        row.update({"ME added last null": null, "ME added last vs null": add - null})
        row.update(lead_rows[j])
        if side and ch in side_ch:
            pre = f"R2{how}"
            row[f"side {pre}: M alone"] = side["M"][j]
            row[f"side {pre}: M added last"] = side["E+L+M"][j] - r_use["E+L"][j]
            row[f"bottom@side {pre}: M alone"] = r_use["M"][j]
            row[f"bottom@side {pre}: M added last"] = r_use["E+L+M"][j] - r_use["E+L"][j]
        rows.append(row)
    kern = []
    for m, Bm in betas.items():
        for j, ch in enumerate(chans):
            for name, val in D.split(m, Bm[:, j]).items():
                if name != "intercept":
                    kern.append(dict(subject=rec["subject"], session=rec["ses_idx"],
                                     site=cfg.site_id(rec["subject"], ch), region=cfg.region_of(ch),
                                     model=m, regressor=name, has_rpe=rpe, lag=val[0], weight=val[1]))
    return dict(rows=rows, kernels=kern)


def pair_job(i: int) -> dict:
    """Covariance section of one session: covariance terms of every block subset, both orders,
    ME-shift nulls, the split of the change in residual r, band r and cross-correlations."""
    rec = _G["precs"][i]
    settings: Settings = _G["settings"]
    roles = _G["roles"][rec["ses_idx"]]
    me_shifts, band_shifts = _G["pdraws"][rec["ses_idx"]]
    fs = settings.fs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pair = session_pair(rec, settings)
        D = Design(settings, PAIR_EVENTS)
        S = tm.event_design(pair, settings.kernel_s, tm.task_events(pair, PAIR_EVENTS))
        M = tm.lagged_columns(rec["me"], fs, settings.me_lags_s)
        # z-scored again, as task_model.task_residuals does (M-6)
        Y = np.column_stack([su.zscore(rec["z"][roles["da"]]), su.zscore(rec["z"][roles["ne"]])])
        F = Fitter(S, M, Y, settings, D.icpt, cv=True)
        terms = {"raw": F.cov_terms(None, None, 0, 1)}
        for m in PAIR_MODELS:
            cols = D.cols(m)
            terms[m] = F.cov_terms(cols, F.beta(m, cols), 0, 1)
            cv = F.r2_cv(cols)
            terms[m].update(r2cv_da=cv[0], r2cv_ne=cv[1])
        cf = {m: t["cov_fit"] for m, t in terms.items()}
        row = dict(subject=rec["subject"], session=rec["ses_idx"], n_samples=_n_st(rec),
                   n_samples_missing=F.n_dropped - fsn.n_lead(rec))     # the lead (no photometry) not counted
        row.update({"E first": cf["E"], "L after E": cf["E+L"] - cf["E"], "M after E+L": cf["E+L+M"] - cf["E+L"],
                    "M first": cf["M"], "L after M": cf["L+M"] - cf["M"],
                    "E after L+M": cf["E+L+M"] - cf["L+M"],
                    "task first": cf["E+L"], "ME after task": cf["E+L+M"] - cf["E+L"],
                    "ME first": cf["M"], "task after ME": cf["E+L+M"] - cf["M"],
                    "ME' first": cf["M'"], "ME' after task'": cf["E+L'+M'"] - cf["E+L'"],
                    "max_abs_cross": max(abs(terms[m]["cross"]) for m in ("E+L", "M", "E+L+M"))})
        null_after, null_first = [], []
        c_tm, c_m = D.cols("E+L+M"), D.cols("M")
        for sh in me_shifts:
            Fs = Fitter(S, tm.lagged_columns(_roll(rec["me"], sh, rec), fs, settings.me_lags_s), Y, settings,
                        D.icpt, cv=False, base=F)
            null_after.append(Fs.cov_terms(c_tm, Fs.beta("E+L+M", c_tm), 0, 1)["cov_fit"] - cf["E+L"])
            null_first.append(Fs.cov_terms(c_m, Fs.beta("M", c_m), 0, 1)["cov_fit"])
        for name, nul in (("ME after task", np.array(null_after)), ("ME first", np.array(null_first))):
            obs = row[name]
            row[f"{name} null"] = float(np.median(nul))
            row[f"{name} vs null"] = obs - float(np.median(nul))
            row[f"{name} p"] = st.shift_p(abs(obs), np.abs(nul))      # review CHK2-5: NaN-safe
        for step, (a, b) in DR_STEPS.items():
            ca, cb = terms[a]["cov_res"], terms[b]["cov_res"]
            sa = terms[a]["sd_da_res"] * terms[a]["sd_ne_res"]
            sb = terms[b]["sd_da_res"] * terms[b]["sd_ne_res"]
            row.update({f"dr[{step}]": cb / sb - ca / sa, f"num[{step}]": (cb - ca) / sa,
                        f"den[{step}]": cb * (1 / sb - 1 / sa), f"s_ratio[{step}]": sa / sb})
        traces = {}
        for name in settings.band_fits:
            if name == "raw":
                traces[name] = (Y[:, 0], Y[:, 1])
            else:
                cols = D.cols(name)
                B = F.beta(name, cols)
                traces[name] = (Y[:, 0] - F.fitted(cols, B[:, 0]), Y[:, 1] - F.fitted(cols, B[:, 1]))
        band_null = {}
        if settings.band_estimator not in BAND_ESTIMATORS:
            raise ValueError(f"band_estimator must be one of {BAND_ESTIMATORS}, not {settings.band_estimator!r}")
        est = {"filter": su.band_corr_with_null, "multitaper": su.band_corr_multitaper}
        st_ = fsn.stored_slice(rec)        # the stored span: the shifts wrap within it (2026-12-21, the grid's lead)
        for k, name in enumerate(settings.band_fits):
            a_, b_ = traces[name][0][st_], traces[name][1][st_]
            # main bands (Matt 2026-12-21): the filter, edge samples (lags off the grid, IMP-1) removed, as rerun 1;
            # "multitaper" (BAND-1) on request
            r, nul = est[settings.band_estimator](a_, b_, fs, list(settings.bands), settings.min_shift_band_s,
                                                  settings.n_null_band, None, band_shifts[k])
            s0, s1 = su.longest_common_run(a_, b_)
            both = np.isfinite(a_) & np.isfinite(b_)
            row[f"band_samples_{name}"] = int(both.sum())
            row[f"band_longest_run_{name}"] = int(s1 - s0)
            row[f"band_null_rejected_{name}"] = int(np.isnan(nul[0]).sum())  # shifts within min shift of identity (CHK2-6)
            band_null[name] = nul
            for kk, bn in enumerate(BAND_NAMES):
                row[f"r_{name}[{bn}]"] = r[kk]
                row[f"null_{name}_median[{bn}]"] = np.nanmedian(nul[kk]) if np.isfinite(nul[kk]).any() else np.nan
                row[f"p_{name}[{bn}]"] = st.shift_p(abs(r[kk]), np.abs(nul[kk]))
            if settings.slow_band is not None:
                # supplementary slow band: both estimators, the session r only (mouse level downstream, no per-session
                # claims)
                for e, fn in est.items():
                    rs, _ = fn(a_, b_, fs, [tuple(settings.slow_band)], settings.min_shift_band_s,
                               settings.n_null_band, None, band_shifts[k][:1])
                    row[f"slow_r_{name}[{e}]"] = rs[0]
        xc = {name: su.norm_xcorr(tr[1], tr[0], fs, maxlag=settings.maxlag_s)[1] for name, tr in traces.items()}
        cols = D.cols("E+L")
        B = F.beta("E+L", cols)
        fa, fb = F.fitted(cols, B[:, 0]), F.fitted(cols, B[:, 1])
        ok = np.isfinite(fa) & np.isfinite(fb)
        row["r_all_fit"] = np.corrcoef(fa[ok], fb[ok])[0, 1]
    models_rows = [dict(subject=rec["subject"], session=rec["ses_idx"], model=m, **t) for m, t in terms.items()]
    return dict(row=row, models=models_rows, band_null=band_null, xc=xc)


# --------------------------------------------------------------------------------------
# between-trial kernel (M-9), ITI licking and onsets, sample accounting
# --------------------------------------------------------------------------------------
ONSET_CLEAR_S = (-1.0, 2.0)
ONSET_LAGS = np.arange(-2.0, 3.0 + 1e-9, 1 / 20.0)


def kernel_basis(name: str, settings: Settings):
    """``(form, lags_s span, basis)`` of a kernel variant's basis name."""
    if name == "raw":
        return "raw", mk.ME_LAGS_S, None
    if name == "cos":
        return "cos", mk.COS_SPAN, (mk.COS_LAGS, mk.COS_B)
    lags, B = tm.raised_cosine_basis(settings.fs, settings.lead_basis_centres, settings.lead_basis_n)
    return "cos", (lags[0], lags[-1]), (lags, B)


def kernel_fits(rec, chans, traces, form, basis, masks, fit_set, fl) -> Tuple[list, list]:
    """:func:`shared.movement_kernel.session_fits` with a basis argument, plus the R² on the task
    period (go cue to outcome + 3 s of responded trials, lag-valid samples)."""
    X = mk.design(traces, form, basis=basis)
    okX = mk.finite_rows(X)
    tt = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    trial_of = np.searchsorted(fl["go_cue"].to_numpy(), tt, side="right")
    task0 = masks["task"] & masks["valid"]
    fs = rec["fs"]
    rows, kern = [], []
    for ch in chans:
        # missing samples (design or signal) are left out of the fit and every score (review IMP-1 / IMP-2)
        y = np.asarray(rec["z"][ch], float)
        ok = okX & np.isfinite(y)
        it, out, task, iti = masks[fit_set] & ok, masks["outcome"] & ok, task0 & ok, masks["iti"] & ok
        b = mk.fit(X, y, it)
        yhat = X @ b
        yo, yt = y[out], y[task]
        rows.append(dict(
            subject=rec["subject"], session=rec["ses_idx"], channel=ch, site=cfg.site_id(rec["subject"], ch),
            region=cfg.region_of(ch), fit_s=it.sum() / fs, outcome_s=out.sum() / fs, task_s=task.sum() / fs,
            missing_fit=int((masks[fit_set] & ~ok).sum()), missing_outcome=int((masks["outcome"] & ~ok).sum()),
            missing_task=int((task0 & ~ok).sum()),
            r2_fit_in=mk.r2(y[it], yhat[it]), r2_fit_cv=mk.cv_r2(X, y, it),
            r2_iti_in=mk.r2(y[iti], yhat[iti]),
            r2_transfer=mk.r2(yo, yhat[out]), r2_transfer_shape=np.corrcoef(yo, yhat[out])[0, 1] ** 2,
            offset_outcome=float(np.mean(yo - yhat[out])),
            r2_outcome_cv=mk.cv_r2(X, y, out, groups=trial_of),
            r2_task=mk.r2(yt, yhat[task]), r2_task_shape=np.corrcoef(yt, yhat[task])[0, 1] ** 2,
            offset_task=float(np.mean(yt - yhat[task]))))
        k = mk.kernel_of(b, form, len(traces), basis=basis)
        lags = (np.arange(int(round(mk.ME_LAGS_S[0] * fs)), int(round(mk.ME_LAGS_S[1] * fs)) + 1) / fs
                if form == "raw" else basis[0])
        kern.append(dict(subject=rec["subject"], session=rec["ses_idx"], channel=ch,
                         site=cfg.site_id(rec["subject"], ch), region=cfg.region_of(ch), lag=lags,
                         me=k[0], lick=k[1] if len(traces) > 1 else None))
    return rows, kern


def fit_set_masks(rec: dict, span, base: Dict[str, np.ndarray], name: str, settings: Settings
                  ) -> Dict[str, np.ndarray]:
    """``base`` (masks of :func:`shared.movement_kernel.session_masks` with the default gaps) with the
    between-trial fit sets ``iti_span`` and ``iti`` (lick-free) replaced by fit set ``name`` of
    :data:`KERNEL_FIT_SETS`. The task, outcome, non-outcome and valid masks stay the default's, so every
    fit set is scored on the same samples. ``"default"`` returns ``base`` itself."""
    after, before, keep = KERNEL_FIT_SETS[name]
    if (after, before, keep) == (mk.ITI_AFTER_S, mk.ITI_BEFORE_CUE_S, 1.0):
        return base
    _, alt = mk.session_masks(rec, span=span, iti_after_s=after, iti_before_cue_s=before)
    masks = dict(base)
    masks["iti_span"], masks["iti"] = alt["iti_span"], alt["iti"]
    if keep < 1.0:   # a random share of 60-s chunks (same draw for every channel and variant of a session)
        chunk = int(round(LESS_DATA_CHUNK_S * rec["fs"]))
        rg = _rng(settings, rec["ses_idx"], 100)
        n_st = _n_st(rec)          # chunks of the stored span, as before the grid's lead (never in a fit set)
        on = np.r_[np.zeros(fsn.n_lead(rec), bool), np.repeat(rg.random(n_st // chunk + 1) < keep, chunk)[:n_st]]
        masks["iti_span"], masks["iti"] = masks["iti_span"] & on, masks["iti"] & on
    return masks


def _lead_weight(lags, w, rng_s) -> float:
    sel = (np.asarray(lags) >= rng_s[0] - 1e-9) & (np.asarray(lags) <= rng_s[1] + 1e-9)
    return float(np.mean(np.asarray(w)[sel])) if sel.any() else np.nan


def onset_groups(rec, fl, masks, task_lickfree: bool = False):
    """ME onsets in the ITI (no lick, no go cue within ``ONSET_CLEAR_S``) and in the task period
    (M-9 step 1, section 1); with ``task_lickfree`` also the task-period onsets with no lick within
    ``ONSET_CLEAR_S`` (``"task, lick-free"``: lick-free like the ITI group; the go cue may be near)."""
    on = np.asarray(rec["me_onsets"] if rec["me_onsets"] is not None else [], float)
    idx = np.round((on - rec["t0"]) * rec["fs"]).astype(int)
    ok = (idx >= 0) & (idx < rec["n"])
    on, idx = on[ok], idx[ok]
    a, b = ONSET_CLEAR_S
    licks, cues = np.asarray(rec["licks"], float), fl["go_cue"].to_numpy(float)

    def clear(ev):
        ev = np.sort(ev[np.isfinite(ev)])
        return np.searchsorted(ev, on + b) == np.searchsorted(ev, on + a)

    out = {"ITI": on[masks["iti_span"][idx] & clear(licks) & clear(cues)], "task": on[masks["task"][idx]]}
    if task_lickfree:
        out["task, lick-free"] = on[masks["task"][idx] & clear(licks)]
    return out, len(on)


def iti_licks(rec, fl, masks) -> dict:
    """ITI minutes with and without the lick exclusion, licks and bouts in the ITI span (M-9 step 3,
    section 1; cosine-valid samples, S-4 v2 lick rule)."""
    span, free = masks["iti_span"], masks["iti"]
    rate = mk.lick_rate(rec, keep_choice=True)[0]
    t = s4.kept_licks(rec["licks"], rec["trials"], mk.LICK_REFRACTORY_S)
    idx = np.floor((t - rec["t0"]) * rec["fs"] + 0.5).astype(int)
    on = (idx >= 0) & (idx < rec["n"])
    in_span = np.zeros(len(t), bool)
    in_span[on] = span[idx[on]]
    start = np.r_[True, np.diff(t) > s4.BOUT_GAP_S] if len(t) else np.zeros(0, bool)
    bout_id = np.cumsum(start) - 1
    bout_len = np.bincount(bout_id[in_span], minlength=int(start.sum())) if len(t) else np.zeros(0)
    fs = rec["fs"]
    return dict(subject=rec["subject"], session=rec["ses_idx"], iti_span_min=span.sum() / fs / 60,
                iti_lickfree_min=free.sum() / fs / 60, excluded_min=(span.sum() - free.sum()) / fs / 60,
                licks_session=int(len(t)), licks_iti=int(in_span.sum()),
                bouts_start_iti=int((start & in_span).sum()),
                licks_per_iti_bout=float(bout_len[bout_len > 0].mean()) if (bout_len > 0).any() else np.nan,
                bins_iti=int(span.sum()), bins_iti_with_lick=int((span & (rate > 0)).sum()))


def kernel_job(i: int) -> dict:
    """Between-trial kernels of one session (every variant), ITI onsets and licking, and how many
    samples are filled or zero-padded."""
    rec = _G["recs"][i]
    settings: Settings = _G["settings"]
    chans = _G["chans"][rec["ses_idx"]]
    ses = rec["ses_idx"]
    rows, kerns, traces_out = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base_by, masks_by = {}, {}
        for bname in ("raw", "cos", "lead"):
            form, span, basis = kernel_basis(bname, settings)
            fl, base_by[bname] = mk.session_masks(rec, span=span)
            masks_by[bname] = fit_set_masks(rec, span, base_by[bname], settings.kernel_fit_set, settings)
        licks = {kc: mk.lick_rate(rec, keep_choice=kc)[0] for kc in (True, False)}
        rpe = has_rpe(rec)
        # the fit-set comparison: the same variants fit on each fit set, scored on the same samples
        fs_rows = []
        if not (settings.kernel_sessions == "with_rpe" and not rpe):
            for fs_name in settings.kernel_fit_set_checks:
                for v in settings.kernel_fit_set_variants:
                    source, form, fit_set, with_lick, bname = KERNEL_VARIANTS[v]
                    if source in SIDE_SOURCES:
                        continue
                    form, span, basis = kernel_basis(bname, settings)
                    m = fit_set_masks(rec, span, base_by[bname], fs_name, settings)
                    tr = [rec["me"], licks[True]] if with_lick else [rec["me"]]
                    r, k = kernel_fits(rec, chans, tr, form, basis, m, fit_set, fl)
                    fset, task = m[fit_set], m["task"] & m["valid"]
                    desc = dict(me_mean_fit=float(np.nanmean(rec["me"][fset])),
                                me_p95_fit=float(np.nanpercentile(rec["me"][fset], 95)),
                                lick_bins_fit=float(np.mean(licks[True][fset] > 0)),
                                me_mean_task=float(np.nanmean(rec["me"][task])),
                                me_p95_task=float(np.nanpercentile(rec["me"][task], 95)),
                                lick_bins_task=float(np.mean(licks[True][task] > 0)))
                    for x, kk in zip(r, k):
                        lw = settings.lead_weight_lags_s
                        fs_rows.append(dict(fit_set=fs_name, variant=v, **x, **desc,
                                            lick_lead_weight=(_lead_weight(kk["lag"], kk["lick"], lw)
                                                              if kk["lick"] is not None else np.nan),
                                            me_lead_weight=_lead_weight(kk["lag"], kk["me"], lw)))
        for v in settings.kernel_variants:
            source, form, fit_set, with_lick, bname = KERNEL_VARIANTS[v]
            if source in SIDE_SOURCES and ses not in _G["side_chans"]:
                continue
            if settings.kernel_sessions == "with_rpe" and v != "raw_me_lickfree" and not rpe:
                continue
            me = side_trace(rec, source, settings)
            if me is None:
                continue
            kc = settings.kernel_nonout_keep_choice if fit_set == "nonout" else True
            tr = [me, licks[kc]] if with_lick else [me]
            form, span, basis = kernel_basis(bname, settings)
            use = chans if source not in SIDE_SOURCES else _G["side_chans"][ses]
            r, k = kernel_fits(rec, use, tr, form, basis, masks_by[bname], fit_set, fl)
            rows += [dict(variant=v, **x) for x in r]
            kerns += [dict(variant=v, **x) for x in k]
        # M-9 step 1 section 1: ITI and task-period ME onsets (raw-lag masks)
        fl, m_raw = mk.session_masks(rec, span=mk.ME_LAGS_S)
        groups, n_on = onset_groups(rec, fl, m_raw, settings.onset_task_lickfree)
        for g, on in groups.items():
            if len(on):
                for name, x in [("ME", rec["me"])] + [(c, rec["z"][c]) for c in chans]:
                    p = s4.peri(np.asarray(x, float), rec["t0"], rec["fs"], on, np.full(len(on), np.inf), ONSET_LAGS)
                    traces_out.append(dict(subject=rec["subject"], session=ses, group=g, channel=name,
                                           n=len(on), trace=np.nanmean(p, axis=0)))
        n = rec["n"]
        on_idx = np.clip(np.round((np.asarray(rec["me_onsets"] if rec["me_onsets"] is not None else [])
                                   - rec["t0"]) * rec["fs"]).astype(int), 0, n - 1)
        counts = dict(subject=rec["subject"], session=ses, n_trials=len(fl), grid_s=_n_st(rec) / rec["fs"],  # stored span
                      iti_span_s=m_raw["iti_span"].sum() / rec["fs"], iti_s=m_raw["iti"].sum() / rec["fs"],
                      task_s=m_raw["task"].sum() / rec["fs"], n_onsets=n_on,
                      n_onsets_iti=len(groups["ITI"]), n_onsets_task=len(groups["task"]),
                      **({"n_onsets_task_lickfree": len(groups["task, lick-free"])}
                         if "task, lick-free" in groups else {}),
                      n_onsets_in_iti_any=int(m_raw["iti_span"][on_idx].sum()) if rec["me_onsets"] is not None else 0)
        licks_row = iti_licks(rec, *mk.session_masks(rec, span=mk.COS_SPAN))
        # samples the continuous model fits that hold no measured ME
        lo, hi = (int(round(x * settings.fs)) for x in settings.me_lags_s)
        me_raw = rec["me_raw"]
        empty = ~np.isfinite(me_raw) if me_raw is not None else np.zeros(n, bool)
        lag_empty = np.zeros(n, bool)                     # samples with any lag on an empty ME bin
        for k in np.flatnonzero(empty):
            lag_empty[max(0, k + lo):min(n, k + hi + 1)] = True
        edge = np.zeros(n, bool)
        edge[:max(hi, 0)] = True
        edge[n - max(-lo, 0):] = True
        st_ = fsn.stored_slice(rec)        # counted over the stored span (2026-12-21: the lead is not data)
        fill = dict(subject=rec["subject"], session=ses, n_samples=_n_st(rec), me_empty_bins=int(empty[st_].sum()),
                    samples_with_empty_lag=int(lag_empty[st_].sum()), edge_zero_padded=int(edge[st_].sum()),
                    signal_nan=int(sum((~np.isfinite(rec["z"][c][st_])).sum() for c in chans)))
    return dict(rows=rows, kernels=kerns, traces=traces_out, counts=counts, licks=licks_row, fill=fill,
                fit_sets=fs_rows)


# --------------------------------------------------------------------------------------
# effectors (M-14 section 3)
# --------------------------------------------------------------------------------------
EFF_TRACES = ["lick", "wpad", "side", "bottom"]


def eff_cv_r2_models(y, blocks, models, n_folds=5, ridge=1e-3):
    """5-fold contiguous-block CV R² of ``y`` on column subsets of ``[blocks..., intercept]`` (M-14's
    ``cv_r2_models``: ridge x mean diagonal, intercept unpenalised, SST around the training mean)."""
    X = np.hstack(blocks + [np.ones((len(y), 1))])
    n = len(y)
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    G = X.T @ X
    b = X.T @ y
    sse = {name: 0.0 for name in models}
    sst = 0.0
    for f in range(n_folds):
        te = slice(edges[f], edges[f + 1])
        Xt, yt = X[te], y[te]
        Gtr, btr = G - Xt.T @ Xt, b - Xt.T @ yt
        ntr = n - len(yt)
        ybar = (y.sum() - yt.sum()) / ntr
        sst += ((yt - ybar) ** 2).sum()
        for name, cols in models.items():
            Gs = Gtr[np.ix_(cols, cols)]
            reg = ridge * np.trace(Gs) / len(cols) * np.eye(len(cols))
            reg[-1, -1] = 0.0
            beta = np.linalg.solve(Gs + reg, btr[cols])
            sse[name] += ((yt - Xt[:, cols] @ beta) ** 2).sum()
    return {name: 1 - sse[name] / sst for name in models}


def eff_models(n_lag):
    cols = {tr: list(range(i * n_lag, (i + 1) * n_lag)) for i, tr in enumerate(EFF_TRACES)}
    icpt = [len(EFF_TRACES) * n_lag]
    models = {tr: cols[tr] + icpt for tr in EFF_TRACES}
    models["all"] = sum((cols[tr] for tr in EFF_TRACES), []) + icpt
    for tr in EFF_TRACES:
        models[f"all-{tr}"] = sum((cols[o] for o in EFF_TRACES if o != tr), []) + icpt
    models["me3"] = models["all-lick"]
    return models


def effector_job(i: int) -> dict:
    """M-14 section 3 for one session: common span of the three ME traces, ``floor_sd``; the one lick rate (per
    50 ms bin, review L-1; until 2026-12-19 Gaussian-smoothed); z cropped (not z-scored again)."""
    rec = _G["recs"][i]
    settings: Settings = _G["settings"]
    chans = _G["eff_chans"][rec["ses_idx"]]
    fs, n = settings.fs, rec["n"]
    t = s4.kept_licks(rec["licks"], rec["trials"], settings.eff_lick_refractory_s or 0)
    # shared.movement_traces' span, fill and scale (M-14's _extract), on this module's record
    shim = dict(ses_idx=rec["ses_idx"], subject_id=rec["subject"], n=n, n_lead=fsn.n_lead(rec), t0=rec["t0"],
                fs=rec["fs"], z=rec["z"],
                channels=list(chans), trials=rec["trials"], licks=t,
                me_raw_grid={"bottom": rec["me_raw"], "side": rec["side_raw"], "wpad": rec["wpad_raw"]})
    sp = mtr.traces_on_span(shim, EFF_TRACES, settings.me_norm, settings.eff_lick_sigma_s, float32=True,
                            lick_refractory_s=0)          # ``t`` is already the kept licks (review L-1)
    tr = {k: np.asarray(sp[k], float) for k in EFF_TRACES}
    blocks = [tm.lagged_columns(su.zscore(tr[a]), fs, settings.eff_lags_s) for a in EFF_TRACES]
    models = eff_models(blocks[0].shape[1])
    okB = np.all([np.isfinite(b_).all(1) for b_ in blocks], axis=0)
    rows = []
    for ch in chans:
        y = np.asarray(sp["z"][ch], float)
        # missing samples (lags off the span, empty ME bins, FIP gaps) are left out (review IMP-1 / IMP-2 / IMP-5)
        ok = okB & np.isfinite(y)
        yk = y[ok]
        r2 = eff_cv_r2_models(yk - yk.mean(), [b_[ok] for b_ in blocks], models, settings.n_folds, settings.eff_ridge)
        row = dict(ses_idx=rec["ses_idx"], subject_id=rec["subject"], channel=ch, region=cfg.region_of(ch),
                   site=cfg.site_id(rec["subject"], ch), n_used=sp["n_used"], n_grid=n,
                   n_internal_nan=sp["n_internal_nan"], n_samples_missing=int((~ok).sum()),
                   **{f"R2_{k}": v for k, v in r2.items()})
        for a in EFF_TRACES:
            row[f"unique_{a}"] = r2["all"] - r2[f"all-{a}"]
        rows.append(row)
    return dict(rows=rows)


# --------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------
def site_mouse(df: pd.DataFrame, cols: Sequence[str], keys=("region",), site_stat: str = "mean"):
    """Session rows -> site means (``site_stat="median"``: session medians) -> mouse means within ``keys``
    (M-9's ``site_mouse``)."""
    keys = list(keys)
    site = df.groupby(keys + ["subject", "site"])[list(cols)].agg(site_stat)
    return site, site.groupby(level=keys + ["subject"]).mean()


def summarise(mouse: pd.DataFrame, cols: Sequence[str], keys=("region",)) -> pd.DataFrame:
    """Mean, SEM, median, Wilcoxon p over mice and mice positive, per ``keys`` x measure."""
    rows = []
    keys = list(keys)
    for k, g in mouse.groupby(level=keys if len(keys) > 1 else keys[0]):
        k = k if isinstance(k, tuple) else (k,)
        for c in cols:
            v = g[c].to_numpy(float)
            m, p, n = st.wilcoxon_animals(v)
            rows.append(dict(zip(keys, k), measure=c, mean=m,
                             sem=np.nanstd(v, ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                             median=np.nanmedian(v) if n else np.nan, p=p, n_mice=n,
                             n_positive=int((v > 0).sum())))
    return pd.DataFrame(rows)


def _numbers_by_unit(sess: pd.DataFrame, measures: Sequence[str]) -> pd.DataFrame:
    """M-3's ``numbers_table``: per region x measure, mean, SEM, Wilcoxon p, positive, n over animals
    and over sites (site = mean of its sessions; animal = mean of its sites within region)."""
    site = sess.groupby(["region", "subject", "site", "channel"])[list(measures)].mean()
    animal = site.groupby(level=["region", "subject"]).mean()
    rows = []
    for region in REGIONS:
        if region not in animal.index.get_level_values("region"):
            continue
        for measure in measures:
            r = dict(region=region, measure=measure)
            for unit, tab in (("animals", animal), ("sites", site)):
                v = tab.xs(region, level="region")[measure]
                m, p, n = st.wilcoxon_animals(v)
                r.update({f"mean ({unit})": m,
                          f"sem ({unit})": v.std(ddof=1) / np.sqrt(v.notna().sum()) if n > 1 else np.nan,
                          f"p ({unit})": p, f"positive ({unit})": f"{int((v > 0).sum())}/{n}",
                          f"n ({unit})": n})
            rows.append(r)
    return pd.DataFrame(rows).set_index(["region", "measure"])


#: kernel model tokens -> (M-3 model, fit) names
KERNEL_NAMES = {t + f: (m, fit) for m, t in M3_MODELS.items() for fit, f in M3_FITS.items()}
KERNEL_NAMES["E+L'+M'"] = ("events + licks, leads <= limit", "me")


def kernel_tables(kern: pd.DataFrame) -> pd.DataFrame:
    """Kernels averaged within site, then within mouse (region): ``region, subject, model, fit,
    regressor, lag, weight`` (M-3's ``kernels_animals``; ``events + RPE`` only from sessions with RPE)."""
    rows = []
    kern = kern[~((kern["model"].str.contains("V")) & ~kern["has_rpe"])]
    for (region, model, reg), g in kern.groupby(["region", "model", "regressor"], sort=False):
        s_lab, s_mean = st.group_means(list(g["weight"]), list(g["site"]))
        a_lab, a_mean = st.group_means(list(s_mean), [s.split("|")[0] for s in s_lab])
        m, f = KERNEL_NAMES[model]
        for lab, w in zip(a_lab, a_mean):
            rows.append(pd.DataFrame(dict(region=region, subject=lab, model=m, fit=f, regressor=reg,
                                          lag=g["lag"].iloc[0], weight=w)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def variance_tables(rows: List[dict]) -> dict:
    """Session table with the block measures, its mouse summary, M-3's tables."""
    sess = pd.DataFrame(rows)
    for how in ("cv", "in"):
        full = sess[f"R2{how}[E+L+M]"]
        sess[f"R2{how}: all three"] = full
        for b in ("E", "L", "M"):
            rest = "+".join(x for x in ("E", "L", "M") if x != b)
            sess[f"R2{how}: {b} alone"] = sess[f"R2{how}[{b}]"]
            sess[f"R2{how}: {b} added last"] = full - sess[f"R2{how}[{rest}]"]
        # lead-limited movement blocks (L', M') and ME span -1...+2 s
        sess[f"R2{how}: M added last, leads <= limit"] = sess[f"R2{how}[E+L'+M']"] - sess[f"R2{how}[E+L']"]
        sess[f"R2{how}: L+M added last"] = full - sess[f"R2{how}[E]"]
        sess[f"R2{how}: L+M added last, leads <= limit"] = sess[f"R2{how}[E+L'+M']"] - sess[f"R2{how}[E]"]
        sess[f"R2{how}: M added last, -1...+2 s"] = sess[f"R2{how}[E+L+Ms]"] - sess[f"R2{how}[E+L]"]
        sess[f"R2{how}: M alone, -1...+2 s"] = sess[f"R2{how}[Ms]"]
        sess[f"R2{how}: full, leads <= limit"] = sess[f"R2{how}[E+L'+M']"]
        for tok, name in (("E", "events"), ("E+V", "events + RPE")):
            sess[f"R2{how}: task model {name}"] = sess[f"R2{how}[{tok}]"]
            sess[f"R2{how}: M added to {name}"] = sess[f"R2{how}[{tok}+M]"] - sess[f"R2{how}[{tok}]"]
        sess[f"R2{how}: task model events + licks"] = sess[f"R2{how}[E+L]"]
        sess[f"R2{how}: M added to events + licks"] = full - sess[f"R2{how}[E+L]"]
    meas = [c for c in sess.columns if c.startswith("R2cv: ") or c.startswith("R2in: ")]
    meas += ["ME added last null", "ME added last vs null", "lead var / movement var", "lead var / signal var"]
    meas += [c for c in sess if c.startswith(("side R2", "bottom@side R2"))]
    rpe_sess = sess[sess["has_rpe"]]
    for c in [c for c in sess if c.startswith("R2") and "[" in c and "V" in c]:
        sess.loc[~sess["has_rpe"], c] = np.nan
    site, mouse = site_mouse(sess, meas)
    m3 = sess[["subject", "session", "site", "channel", "region", "has_rpe"]
              + [f"m3|{m}" for m in M3_MEASURES]].rename(columns=lambda c: c.replace("m3|", ""))
    return dict(variance_sessions=sess, variance_summary=summarise(mouse, meas),
                m3_sessions=m3, m3_numbers=_numbers_by_unit(m3, M3_MEASURES), _variance_mouse=mouse,
                _n_rpe=len(rpe_sess))


COV_TERMS = ["cov_total", "cov_fit", "cov_res", "cross", "sd_da_res", "sd_ne_res", "r_res", "r2_da", "r2_ne",
             "r2cv_da", "r2cv_ne"]
ORDER_TERMS = {"task first (E -> L -> M)": ["E first", "L after E", "M after E+L"],
               "movement first (M -> L -> E)": ["M first", "L after M", "E after L+M"]}


def covariance_tables(out: List[dict], settings: Settings) -> dict:
    """Session, model and mouse tables of the covariance section; bands with the grand-mean null;
    cross-correlation curves per mouse."""
    sess = pd.DataFrame([o["row"] for o in out])
    models = pd.DataFrame([m for o in out for m in o["models"]])
    wide = models.pivot_table(index=["subject", "session"], columns="model",
                              values=[c for c in COV_TERMS if c in models], dropna=False)
    wide.columns = [f"{t}[{m}]" for t, m in wide.columns]
    wide = wide.reset_index().merge(sess, on=["subject", "session"])
    for m in ["raw"] + PAIR_MODELS:
        wide[f"sd_product[{m}]"] = wide[f"sd_da_res[{m}]"] * wide[f"sd_ne_res[{m}]"]
    cols = [c for c in wide.columns if c not in ("subject", "session")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        animals = st.animal_means(wide, cols, by_session=False)
    subjects = sess["subject"].tolist()
    band_rows, xc_rows = [], []
    lags = np.arange(-int(round(settings.maxlag_s * settings.fs)), int(round(settings.maxlag_s * settings.fs)) + 1) / settings.fs
    for name in settings.band_fits:
        labs, arr = st.group_means(sess[[f"r_{name}[{b}]" for b in BAND_NAMES]].to_numpy(), subjects)
        gm_null = np.nanmean(st.group_means([o["band_null"][name] for o in out], subjects)[1], axis=0)  # CHK2-6
        for k, b in enumerate(BAND_NAMES):
            m, p, n = st.wilcoxon_animals(arr[:, k])
            lo, hi = np.nanpercentile(gm_null[k], [2.5, 97.5])
            ps = sess[f"p_{name}[{b}]"]
            band_rows.append(dict(trace=name, band=b, f_lo_hz=settings.bands[k][0], f_hi_hz=settings.bands[k][1],
                                  r=m, null_2_5=lo, null_97_5=hi, p=p, positive=f"{int((arr[:, k] > 0).sum())}/{n}",
                                  n_mice=n, sessions_p_lt_05=f"{int((ps < 0.05).sum())}/{int(ps.notna().sum())}"))
        _, xc = st.group_means([o["xc"][name] for o in out], subjects)
        for s, y in zip(labs, xc):
            xc_rows.append(pd.DataFrame(dict(trace=name, subject=s, lag_s=lags, value=y)))
    meas = (["cov_total[raw]"] + [f"cov_fit[{m}]" for m in PAIR_MODELS] + [f"r_res[{m}]" for m in ["raw"] + PAIR_MODELS]
            + [c for terms in ORDER_TERMS.values() for c in terms]
            + ["task first", "ME after task", "ME first", "task after ME", "ME' first", "ME' after task'",
               "ME after task null", "ME after task vs null", "ME first null", "ME first vs null", "r_all_fit"]
            + [f"{k}[{s}]" for s in DR_STEPS for k in ("dr", "num", "den", "s_ratio")]
            + [f"r2cv_{s}[{m}]" for s in ("da", "ne") for m in PAIR_MODELS]
            + [f"r2_{s}[{m}]" for s in ("da", "ne") for m in PAIR_MODELS])
    rows = []
    for c in meas:
        v = animals[c]
        m, p, n = st.wilcoxon_animals(v)
        r = dict(measure=c, mean=m, sem=v.std(ddof=1) / np.sqrt(v.notna().sum()) if n > 1 else np.nan, p=p,
                 mice_positive=f"{int((v > 0).sum())}/{n}", n_mice=n, sessions_beyond_every_shift="")
        if c in ("ME after task", "ME first"):
            k = int((sess[f"{c} p"] <= 1 / (1 + settings.n_shift_me) + 1e-12).sum())
            r["sessions_beyond_every_shift"] = f"{k}/{len(sess)}"
        rows.append(r)
    slow_mice, slow_rows = [], []
    if settings.slow_band is not None:
        for name in settings.band_fits:
            for e in BAND_ESTIMATORS:
                col = f"slow_r_{name}[{e}]"
                if col not in sess:
                    continue
                labs_, arr_ = st.group_means(sess[[col]].to_numpy(), subjects)
                v = arr_[:, 0]
                slow_mice.append(pd.DataFrame(dict(trace=name, estimator=e, subject=labs_, r=v)))
                m, p, n = st.wilcoxon_animals(v)
                slow_rows.append(dict(trace=name, band=SLOW_BAND_NAME, estimator=e, r=m, p=p,
                                      positive=f"{int((v > 0).sum())}/{n}", n_mice=n,
                                      mice_abs_r_ge_min_effect=f"{int((np.abs(v) >= SLOW_BAND_MIN_EFFECT).sum())}/{n}"))
    return dict(covariance_sessions=sess, covariance_models=models, covariance_mice=animals.reset_index(),
                covariance_summary=pd.DataFrame(rows), bands=pd.DataFrame(band_rows),
                bands_slow_supp=pd.DataFrame(slow_rows),
                bands_slow_supp_mice=pd.concat(slow_mice, ignore_index=True) if slow_mice else pd.DataFrame(),
                xcorr=pd.concat(xc_rows, ignore_index=True))


KERNEL_FCOLS = ["r2_fit_in", "r2_fit_cv", "r2_iti_in", "r2_transfer", "r2_transfer_shape", "offset_outcome",
                "r2_outcome_cv", "r2_task", "r2_task_shape", "offset_task", "fit_s"]
#: measures of the fit-set comparison (session -> site -> mouse)
FITSET_COLS = ["fit_min", "r2_fit_cv", "r2_transfer", "r2_task", "offset_outcome", "offset_task",
               "lick_lead_weight", "me_lead_weight", "me_mean_fit", "me_p95_fit", "lick_bins_fit",
               "me_mean_task", "me_p95_task", "lick_bins_task"]
SIDE_SET_VARIANTS = ["me_lick_iti", "side_me_lick_iti", "me_lickfree", "side_me_lickfree", "wpad_me_lickfree"]


def kernel_tables_m9(out: List[dict], side_chans: dict) -> dict:
    """Fit rows (every variant; ``<variant>@side_set`` = the same site x sessions for every camera),
    mouse summaries, kernel shapes by mouse, ITI onset traces and counts, ITI licking."""
    fits = pd.DataFrame([r for o in out for r in o["rows"]])
    kern = pd.DataFrame([k for o in out for k in o["kernels"]])
    side_keys = {(s, cfg.site_id(s.split("_")[0], c)) for s, cs in side_chans.items() for c in cs}
    ext = [fits[~fits["variant"].str.startswith(("side_", "wpad_"))]]
    for v in SIDE_SET_VARIANTS:
        f = fits[fits["variant"] == v]
        ext.append(f[[(s, si) in side_keys for s, si in zip(f["session"], f["site"])]].assign(variant=v + "@side_set"))
    fits_all = pd.concat(ext, ignore_index=True)
    _, mouse = site_mouse(fits_all, KERNEL_FCOLS, ("variant", "region"))
    summ = summarise(mouse, KERNEL_FCOLS, ("variant", "region"))
    shapes = []
    for (v, region), g in kern.groupby(["variant", "region"]):
        for part in ("me", "lick"):
            gg = g[g[part].map(lambda x: x is not None and not (np.isscalar(x) and np.isnan(x)))]
            if gg.empty:
                continue
            ws = list(gg[part])
            s_lab, s_mean = st.group_means(ws, list(gg["site"]))
            a_lab, a_mean = st.group_means(list(s_mean), [s.split("|")[0] for s in s_lab])
            for lab, w in zip(a_lab, a_mean):
                shapes.append(pd.DataFrame(dict(variant=v, region=region, trace=part, subject=lab,
                                                lag=gg["lag"].iloc[0], weight=w)))
    traces = pd.DataFrame([t for o in out for t in o["traces"]])
    counts = pd.DataFrame([o["counts"] for o in out])
    licks = pd.DataFrame([o["licks"] for o in out])
    g = licks.groupby("subject")
    lmouse = g.agg(sessions=("session", "size"), iti_span_min=("iti_span_min", "sum"),
                   iti_lickfree_min=("iti_lickfree_min", "sum"), excluded_min=("excluded_min", "sum"),
                   licks_session=("licks_session", "sum"), licks_iti=("licks_iti", "sum"),
                   bouts_start_iti=("bouts_start_iti", "sum"), bins_iti=("bins_iti", "sum"),
                   bins_iti_with_lick=("bins_iti_with_lick", "sum"))
    lmouse["licks_per_iti_min"] = lmouse["licks_iti"] / lmouse["iti_span_min"]
    lmouse["frac_bins_with_lick"] = lmouse["bins_iti_with_lick"] / lmouse["bins_iti"]
    lmouse["frac_iti_licks_of_session"] = lmouse["licks_iti"] / lmouse["licks_session"]
    lmouse["frac_span_excluded"] = lmouse["excluded_min"] / lmouse["iti_span_min"]
    fill = pd.DataFrame([o["fill"] for o in out])
    res = dict(kernel_fits=fits_all, kernel_summary=summ, kernel_shapes=pd.concat(shapes, ignore_index=True),
               kernels_between_trial_sessions=kern,
               kernel_onset_traces=traces, kernel_iti_counts=counts, iti_licks_sessions=licks,
               iti_licks_mice=lmouse.reset_index(), missing_samples=fill, _kernel_mouse=mouse)
    fs_rows = [r for o in out for r in o.get("fit_sets", [])]
    if fs_rows:
        fsd = pd.DataFrame(fs_rows)
        fsd["fit_min"] = fsd["fit_s"] / 60.0
        # review FIG3-1 (Matt 2026-12-18): the session median per site for every fit-set measure, so one runaway
        # session fit (818586: task R^2 -8.2, -7.0) does not set a mouse's value; until 2026-12-19 the session mean
        _, fmouse = site_mouse(fsd, FITSET_COLS, ("fit_set", "variant", "region"), site_stat="median")
        res.update(kernel_fit_sets_sessions=fsd,
                   kernel_fit_sets=summarise(fmouse, FITSET_COLS, ("fit_set", "variant", "region")),
                   _fitset_mouse=fmouse)
    return res


def _paired_row(setting, region, measure, mouse, col_def, col_alt, label_def, label_alt):
    g = mouse.xs(region, level="region") if "region" in mouse.index.names else mouse
    d, a = g[col_def].astype(float), g[col_alt].astype(float)
    ok = d.notna() & a.notna()
    diff = (a - d)[ok]
    m, p, n = st.wilcoxon_animals(diff)
    return dict(setting=setting, region=region, measure=measure, default=label_def, alternative=label_alt,
                default_mean=d[ok].mean(), alternative_mean=a[ok].mean(), difference=m,
                difference_sem=diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan, p=p, n_mice=n,
                mice_alt_higher=f"{int((diff > 0).sum())}/{n}")


def sensitivity_table(var_mouse, kern_mouse, cov_mice, settings: Settings, fitset_mouse=None) -> pd.DataFrame:
    """One row per (choice, signal, measure): the default against the alternative, over mice."""
    how = settings.r2
    rows = []
    for region in [r for r in REGIONS if var_mouse is not None and r in var_mouse.index.get_level_values("region")]:
        R = lambda s: f"R2{how}: {s}"  # noqa: E731
        for name in ("events", "events + RPE"):
            rows.append(_paired_row("task model", region, "task R²", var_mouse, R("task model events + licks"),
                                    R(f"task model {name}"), "events + licks", name))
            rows.append(_paired_row("task model", region, "ME added to the task model", var_mouse,
                                    R("M added to events + licks"), R(f"M added to {name}"), "events + licks", name))
        rows.append(_paired_row("ME lag span", region, "ME alone", var_mouse, R("M alone"),
                                R("M alone, -1...+2 s"), "-1...+4 s", "-1...+2 s"))
        rows.append(_paired_row("ME lag span", region, "ME added last", var_mouse, R("M added last"),
                                R("M added last, -1...+2 s"), "-1...+4 s", "-1...+2 s"))
        lim = f"leads <= {settings.lead_limit_s:g} s"
        rows.append(_paired_row("kernel leads", region, "ME added last", var_mouse, R("M added last"),
                                R("M added last, leads <= limit"), "leads <= 1 s", lim))
        rows.append(_paired_row("kernel leads", region, "licks + ME added last", var_mouse, R("L+M added last"),
                                R("L+M added last, leads <= limit"), "leads <= 1 s", lim))
        rows.append(_paired_row("kernel leads", region, "full model R²", var_mouse, R("all three"),
                                R("full, leads <= limit"), "leads <= 1 s", lim))
        if "side R2cv: M alone" in var_mouse:
            pre = "side R2cv" if how == "cv" else "side R2in"
            rows.append(_paired_row("camera", region, "ME alone (side set)", var_mouse, f"bottom@{pre}: M alone",
                                    f"{pre}: M alone", "bottom", "side"))
            rows.append(_paired_row("camera", region, "ME added last (side set)", var_mouse,
                                    f"bottom@{pre}: M added last", f"{pre}: M added last", "bottom", "side"))
    if kern_mouse is not None:
        for region in REGIONS:
            for col in ("r2_fit_cv", "r2_transfer", "r2_task"):
                for v_def, v_alt, setting, ld, la in (
                        ("me_lick_iti", "me_lick_iti_lead", "kernel leads (between trials)", "leads <= 1.36 s",
                         f"leads <= {settings.lead_limit_s:g} s"),
                        ("me_lick_iti@side_set", "side_me_lick_iti@side_set", "camera (between trials)", "bottom", "side")):
                    try:
                        a = kern_mouse.xs(v_def, level="variant").xs(region, level="region")[col]
                        b = kern_mouse.xs(v_alt, level="variant").xs(region, level="region")[col]
                    except KeyError:
                        continue
                    df = pd.DataFrame({"d": a, "a": b})
                    rows.append(_paired_row(setting, region, col, df, "d", "a", ld, la))
    if fitset_mouse is not None:
        fm = fitset_mouse
        sets = fm.index.get_level_values("fit_set").unique()
        ref = settings.kernel_fit_set
        lim = f"leads <= {settings.lead_limit_s:g} s"
        for region in REGIONS:
            for col in ("r2_fit_cv", "r2_transfer", "r2_task", "offset_outcome", "offset_task"):
                for alt in [x for x in sets if x != ref]:
                    try:
                        a = fm.xs((ref, "me_lick_iti", region), level=("fit_set", "variant", "region"))[col]
                        b = fm.xs((alt, "me_lick_iti", region), level=("fit_set", "variant", "region"))[col]
                    except KeyError:
                        continue
                    rows.append(_paired_row("kernel fit set (between trials)", region, col,
                                            pd.DataFrame({"d": a, "a": b}), "d", "a", ref, alt))
                # the lead check on every fit set other than the run's own (that one is above)
                for fs_name in [x for x in sets if x != ref]:
                    try:
                        a = fm.xs((fs_name, "me_lick_iti", region), level=("fit_set", "variant", "region"))[col]
                        b = fm.xs((fs_name, "me_lick_iti_lead", region), level=("fit_set", "variant", "region"))[col]
                    except KeyError:
                        continue
                    rows.append(_paired_row(f"kernel leads (between trials, {fs_name} fit set)", region, col,
                                            pd.DataFrame({"d": a, "a": b}), "d", "a", "leads <= 1.36 s", lim))
    if cov_mice is not None:
        cm = cov_mice.set_index("subject")
        rows.append(_paired_row("kernel leads", "DA–NE", "cov shared with ME, ME first", cm, "ME first", "ME' first",
                                "leads <= 1 s", f"leads <= {settings.lead_limit_s:g} s"))
        rows.append(_paired_row("kernel leads", "DA–NE", "cov shared with ME, after task", cm, "ME after task",
                                "ME' after task'", "leads <= 1 s", f"leads <= {settings.lead_limit_s:g} s"))
        rows.append(_paired_row("ME lag span", "DA–NE", "residual r, task + ME removed", cm, "r_res[E+L+M]",
                                "r_res[E+L+Ms]", "-1...+4 s", "-1...+2 s"))
    return pd.DataFrame(rows)


def effector_tables(out: List[dict]) -> dict:
    reg = pd.DataFrame([r for o in out for r in o["rows"]])
    cols = [c for c in reg if c.startswith("R2_") or c.startswith("unique_")]
    df = reg.rename(columns={"subject_id": "subject", "ses_idx": "session"})
    _, mouse = site_mouse(df, cols)
    return dict(effectors_sessions=reg, effectors_summary=summarise(mouse, cols))


# --------------------------------------------------------------------------------------
# examples
# --------------------------------------------------------------------------------------
WIN_S = 30.0


def example_session(rec: dict, ch: str, settings: Settings) -> pd.DataFrame:
    """One session's 30-s window (from 2 s before the first go cue at or after the median go cue):
    the signal, ME, and the E+L+M fit split by block (each block's columns times its weights)."""
    pair = session_pair(rec, settings)
    D = Design(settings, PAIR_EVENTS)
    S = tm.event_design(pair, settings.kernel_s, tm.task_events(pair, PAIR_EVENTS))
    M = tm.lagged_columns(rec["me"], settings.fs, settings.me_lags_s)
    y = rec["z"][ch]
    F = Fitter(S, M, y[:, None], settings, D.icpt, cv=False)
    cols = D.cols("E+L+M")
    B = F.beta("E+L+M", cols)[:, 0]
    pos = {c: k for k, c in enumerate(cols)}
    part = {}
    for blk in ("E", "L", "M"):
        c = np.sort(D.groups[blk])
        part[blk] = F.fitted(c, B[[pos[x] for x in c]])
    t = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    cues = pair["trials"][CUE].to_numpy()
    start = cues[cues >= np.nanmedian(cues)][0] - 2.0
    w = (t >= start) & (t < start + WIN_S)
    df = pd.DataFrame(dict(time=t[w] - start, signal=y[w], me=rec["me"][w], fit=F.fitted(cols, B)[w],
                           task_events=part["E"][w], licks=part["L"][w], me_part=part["M"][w]))
    df.attrs.update(session=rec["ses_idx"], channel=ch, start=start)
    fl = s4.trial_flags(pair["trials"])
    ev = []
    for name, times in (("go cue", fl["go_cue"]), ("outcome", fl["outcome"]), ("lick", pair["licks"])):
        tt = np.asarray(times, float)
        tt = tt[(tt >= start) & (tt < start + WIN_S)] - start
        ev += [dict(event=name, time=x) for x in tt]
    df.attrs["events"] = pd.DataFrame(ev)
    return df


def slow_example(rec: dict, roles: dict, settings: Settings) -> pd.DataFrame:
    """DA and NE of one session low-passed below 1/120 Hz (the slow part of the coupling; display only). Each finite
    run demeaned and filtered on a 120-s mirrored extension (review BAND-1; before 2026-12-19 sosfiltfilt's default
    padding). On the stored span only: the lead before it (``fip_sessions.GRID_LEAD_S``) is not data, and the time
    axis starts at the first stored sample as before 2026-12-21."""
    rec = fsn.crop_to_stored(rec)
    sos = sps.butter(2, (1 / 120) / (settings.fs / 2), "low", output="sos")
    t = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    out = pd.DataFrame(dict(time_min=(t - t[0]) / 60,
                            da=su.sosfiltfilt_even_runs(sos, su.zscore(rec["z"][roles["da"]]), 120.0, settings.fs),
                            ne=su.sosfiltfilt_even_runs(sos, su.zscore(rec["z"][roles["ne"]]), 120.0, settings.fs)))
    out.attrs["session"] = rec["ses_idx"]
    return out


# --------------------------------------------------------------------------------------
# fit window (A-4) and reverse model (A-3): fits on a subset of samples, tested on another
# --------------------------------------------------------------------------------------
class MaskedFit:
    """Ridge fits of ``Y`` on column subsets of ``X = [S | M]`` (``S`` sparse, ``M`` dense) using only the
    samples in ``rows``. Held-out R² over ``n_folds`` contiguous blocks of those samples, pooled over the
    blocks around their pooled mean (the between-trial kernel's rule, :func:`shared.movement_kernel.cv_r2`);
    the full fit predicts any other samples (the transfer R²)."""

    def __init__(self, S, M, Y, rows, n_folds: int, ridge: float, sst: str = "pooled"):
        """``sst``: "pooled" (around the pooled held-out mean; the kernel rule) or "train" (around each training
        fold's mean; the variance section's rule, used by the reverse-model fairness rows)."""
        self.sst = sst
        self.S = spm.csr_matrix(S)
        self.M = np.asarray(M, float)
        self.Y = np.asarray(Y, float).reshape(len(Y), -1)
        self.nS = self.S.shape[1]
        self.ridge = ridge
        # missing samples (review IMP-1 / IMP-2): rows with a non-finite regressor or signal are not used
        ok = np.isfinite(self.M).all(1) & np.isfinite(self.Y).all(1)
        rows = np.asarray(rows, bool)
        self.n_dropped = int((rows & ~ok).sum())
        self.ok = ok
        self.idx = np.flatnonzero(rows & ok)
        self.parts = []
        for p in np.array_split(self.idx, n_folds):
            Sp, Mp, Yp = self.S[p], self.M[p], self.Y[p]
            SM = np.asarray(Sp.T @ Mp)
            G = np.block([[(Sp.T @ Sp).toarray(), SM], [SM.T, Mp.T @ Mp]])
            b = np.r_[np.asarray(Sp.T @ Yp), Mp.T @ Yp]
            self.parts.append((G, b, np.einsum("ij,ij->j", Yp, Yp), Yp.sum(0), len(p)))
        self.G = sum(p[0] for p in self.parts)
        self.b = sum(p[1] for p in self.parts)
        yr = self.Y[self.idx]
        self.tss = ((yr - yr.mean(0)) ** 2).sum(0)
        self.yy = np.einsum("ij,ij->j", yr, yr)

    def beta(self, cols, G=None, b=None):
        G = self.G if G is None else G
        b = self.b if b is None else b
        return np.linalg.solve(G[np.ix_(cols, cols)] + self.ridge * np.eye(len(cols)), b[cols])

    def r2_cv(self, cols):
        sse = np.zeros(self.Y.shape[1])
        sst = np.zeros(self.Y.shape[1])
        ysum, n = sum(p[3] for p in self.parts), len(self.idx)
        for G, b, yy, sf, nf in self.parts:
            beta = self.beta(cols, self.G - G, self.b - b)
            sse += yy - 2 * np.einsum("ij,ij->j", beta, b[cols]) + np.einsum("ij,ij->j", beta, G[np.ix_(cols, cols)] @ beta)
            ybar = (ysum - sf) / (n - nf)
            sst += yy - 2 * ybar * sf + nf * ybar ** 2
        return 1.0 - sse / (self.tss if self.sst == "pooled" else sst)

    def r2_in(self, cols):
        beta = self.beta(cols)
        rss = (self.yy - 2 * np.einsum("ij,ij->j", beta, self.b[cols])
               + np.einsum("ij,ij->j", beta, self.G[np.ix_(cols, cols)] @ beta))
        return 1.0 - rss / self.tss

    def predict(self, cols, beta, rows, keep=None) -> np.ndarray:
        """``X[rows][:, cols] @ beta``; with ``keep`` (a subset of ``cols``) only those columns' terms."""
        cols = np.asarray(cols)
        use = cols if keep is None else np.asarray(keep)
        pos = {c: k for k, c in enumerate(cols)}
        bb = beta[[pos[c] for c in use]]
        on_s = use < self.nS
        out = np.asarray(self.S[rows][:, use[on_s]] @ bb[on_s])
        if (~on_s).any():
            out = out + self.M[rows][:, use[~on_s] - self.nS] @ bb[~on_s]
        return out


def _transfer(y: np.ndarray, yhat: np.ndarray) -> dict:
    """R² around the test samples' mean, R² after removing the mean offset (``1 - var(y - yhat) / var(y)``),
    squared r and offset (observed - predicted), per column. The offset-free R² is the fair transfer measure
    of a fit with task-event kernels: in trial every sample lies under a go-cue or outcome kernel, so the
    intercept and the event kernels' level are not separately identified (the ridge splits them) and the
    intercept that predicts between trials is arbitrary."""
    y = y.reshape(len(y), -1)
    yhat = yhat.reshape(len(yhat), -1)
    ok = np.isfinite(y).all(1) & np.isfinite(yhat).all(1)   # missing samples out of the score (review IMP-2)
    y, yhat = y[ok], yhat[ok]
    tss = ((y - y.mean(0)) ** 2).sum(0)
    e = y - yhat
    r2 = 1.0 - (e ** 2).sum(0) / tss
    r2_free = 1.0 - ((e - e.mean(0)) ** 2).sum(0) / tss
    shape = np.array([np.corrcoef(y[:, j], yhat[:, j])[0, 1] ** 2 for j in range(y.shape[1])])
    return dict(r2=r2, r2_offset_free=r2_free, r2_shape=shape, offset=e.mean(0))


def window_sets(rec: dict, span, settings: Settings, between_gaps: Optional[Tuple[float, float]] = None
                ) -> Tuple[pd.DataFrame, dict, dict]:
    """Between-trial and in-trial fit sets of one session for a lag span.

    ``between``: the between-trial fit set ``settings.window_between_set`` (:data:`KERNEL_FIT_SETS`; default
    outcome + 3 s (go cue + 3 s without a response) to the next go cue - 0.5 s, licks kept, lag-valid).
    ``in_trial``: its complement among the lag-valid samples from the first go cue - 0.5 s on, i.e. the
    next go cue - 0.5 s to the outcome + 3 s of every trial (go cue + 3 s without a response). Samples
    before the first go cue - 0.5 s are in neither. ``between_gaps`` = (s after the outcome, s before the next
    go cue) replaces the between-trial set by a narrower one (the clean sensitivity); ``in_trial`` stays the default
    set's complement, so the samples in the gaps are then in neither. Returns ``(flags, masks, seconds)``; ``seconds``
    splits ``in_trial`` into the task period (go cue to outcome + 3 s, responded trials), the 0.5 s before
    each go cue, the no-response trials (go cue to + 3 s) and the rest (overlaps resolved in that order).
    """
    after, before, keep = KERNEL_FIT_SETS[settings.window_between_set]
    if keep < 1.0:
        raise ValueError("the window fit sets need a between-trial set with every chunk kept")
    fl, base = mk.session_masks(rec, span=span, iti_after_s=after, iti_before_cue_s=before)
    n, t0, fs = rec["n"], rec["t0"], rec["fs"]
    t = t0 + np.arange(n) / fs
    cues = fl["go_cue"].to_numpy(float)
    between = base["iti_span"]
    in_trial = base["valid"] & ~between & (t >= np.nanmin(cues) - before)
    if between_gaps is not None:
        between = mk.session_masks(rec, span=span, iti_after_s=between_gaps[0],
                                   iti_before_cue_s=between_gaps[1])[1]["iti_span"]
    resp = fl["responded"].to_numpy() & np.isfinite(fl["outcome"].to_numpy())
    resp = resp | fl["auto_water_no_response"].to_numpy()   # not a no-response cue (review CHK2-2)
    task = in_trial & base["task"]
    pre = in_trial & ~task & mk.ranges_mask(n, t0, fs, cues - before, cues)
    nores = in_trial & ~task & ~pre & mk.ranges_mask(n, t0, fs, cues[~resp], cues[~resp] + after)
    rest = in_trial & ~task & ~pre & ~nores
    sec = dict(between_s=between.sum() / fs, in_trial_s=in_trial.sum() / fs, in_task_s=task.sum() / fs,
               in_precue_s=pre.sum() / fs, in_noresponse_s=nores.sum() / fs, in_other_s=rest.sum() / fs,
               # over the stored span (2026-12-21: the grid's lead before the stored photometry is not counted)
               neither_s=(base["valid"] & ~between & ~in_trial & fsn.stored_mask(rec)).sum() / fs,
               invalid_s=(~base["valid"] & fsn.stored_mask(rec)).sum() / fs,
               grid_s=_n_st(rec) / fs, n_trials=len(fl), n_responded=int(resp.sum()))
    return fl, dict(between=between, in_trial=in_trial, valid=base["valid"]), sec


#: window fits: name -> (fit set, with task-event kernels)
WINDOW_FITS = {"between": ("between", False), "in_trial_move": ("in_trial", False),
               "in_trial_move_events": ("in_trial", True)}
WINDOW_TESTS = ("between", "in_trial")


def window_job(i: int) -> dict:
    """A-4 for one session: the movement kernel (ME + lick rate on raised cosines) fit between trials, in
    trial, and in trial with task-event kernels; each scored on its own set (held out) and on the other
    (transfer; with events, only the movement part and the intercept predict)."""
    rec = _G["recs"][i]
    settings: Settings = _G["settings"]
    chans = _G["chans"][rec["ses_idx"]]
    source, form, _, with_lick, bname = KERNEL_VARIANTS[settings.window_variant]
    form, span, basis = kernel_basis(bname, settings)
    rows, kern = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cl = KERNEL_FIT_SETS[settings.window_clean_set]
        bsets = {"default": window_sets(rec, span, settings),
                 "clean": window_sets(rec, span, settings, between_gaps=(cl[0], cl[1]))}
        sec = dict(bsets["default"][2], between_clean_s=bsets["clean"][2]["between_s"])
        me = side_trace(rec, source, settings)
        tr = [me, mk.lick_rate(rec, keep_choice=True)[0]] if with_lick else [me]
        Mv = mk.design(tr, form, basis=basis)[:, 1:]           # intercept dropped: it is in S
        pair = session_pair(rec, settings)
        Se = tm.event_design(pair, settings.kernel_s, tm.task_events(pair, EVENTS))
        icpt = Se.shape[1] - 1
        S1 = Se[:, [icpt]]
        Y = np.column_stack([rec["z"][c] for c in chans])        # missing samples: MaskedFit leaves them out
        for bset, fit, (fset, events) in [(b, f, v) for b in bsets for f, v in WINDOW_FITS.items()]:
            sets = bsets[bset][1]
            S = Se if events else S1
            F = MaskedFit(S, Mv, Y, sets[fset], settings.n_folds, settings.ridge)
            nS = S.shape[1]
            cols = np.arange(nS + Mv.shape[1])
            move = np.r_[nS - 1, nS + np.arange(Mv.shape[1])]   # intercept + movement columns
            beta = F.beta(cols)
            cv, r_in = F.r2_cv(cols), F.r2_in(cols)
            extra = {}
            if events:
                ev_cv = F.r2_cv(np.arange(nS))
                part = _transfer(Y[sets[fset]], F.predict(cols, beta, sets[fset], keep=move))
                extra = dict(r2_events_only=ev_cv, r2_move_added_last=cv - ev_cv, r2_move_part_in=part["r2"])
            for test in WINDOW_TESTS:
                if test == fset:
                    res = dict(r2=cv, r2_in=r_in, r2_offset_free=cv, r2_shape=np.full(len(chans), np.nan),
                               offset=np.full(len(chans), np.nan), **extra)
                    how = "held out"
                else:
                    res = _transfer(Y[sets[test]], F.predict(cols, beta, sets[test], keep=move if events else None))
                    how = "transfer"
                for j, ch in enumerate(chans):
                    rows.append(dict(subject=rec["subject"], session=rec["ses_idx"], channel=ch,
                                     site=cfg.site_id(rec["subject"], ch), region=cfg.region_of(ch),
                                     between_set=bset, fit=fit, test=test, how=how, n_fit=int((sets[fset] & F.ok).sum()), n_test=int((sets[test] & F.ok).sum()),
                                     n_fit_missing=int((sets[fset] & ~F.ok).sum()), n_test_missing=int((sets[test] & ~F.ok).sum()),
                                     **{k: float(v[j]) for k, v in res.items()}))
            k = beta[nS:]
            for j, ch in enumerate(chans if bset == "default" else []):
                kk = mk.kernel_of(np.r_[0.0, k[:, j]], form, len(tr), basis=basis)
                kern.append(dict(subject=rec["subject"], session=rec["ses_idx"], channel=ch,
                                 site=cfg.site_id(rec["subject"], ch), region=cfg.region_of(ch), fit=fit,
                                 lag=basis[0], me=kk[0], lick=kk[1] if len(tr) > 1 else None))
    sec.update(subject=rec["subject"], session=rec["ses_idx"], n_channels=len(chans))
    return dict(rows=rows, kernels=kern, sets=sec)


def window_tables(out: List[dict]) -> dict:
    """A-4 tables: per fit x test x site-session rows, their session -> site -> mouse summary (``kernel_window``),
    the fit-set sample accounting, kernel shapes by mouse."""
    rows = pd.DataFrame([r for o in out for r in o["rows"]])
    cols = ["r2", "r2_offset_free", "r2_in", "r2_shape", "offset", "r2_events_only", "r2_move_added_last", "r2_move_part_in",
            "n_fit", "n_test"]
    cols = [c for c in cols if c in rows]
    # the clean between-trial set (sensitivity): every cell on both sets, and clean - default over mice
    _, mouse_all = site_mouse(rows, cols, ("between_set", "fit", "test", "region"))
    summ_all = summarise(mouse_all, cols, ("between_set", "fit", "test", "region"))
    clean_rows = []
    for (fit, test, region), g in mouse_all.xs("default", level="between_set").groupby(level=["fit", "test", "region"]):
        try:
            c = mouse_all.xs(("clean", fit, test, region), level=("between_set", "fit", "test", "region"))
        except KeyError:
            continue
        d = g.droplevel(["fit", "test", "region"])
        for m in ("r2", "r2_offset_free"):
            clean_rows.append(_paired_row("between-trial set", region, f"{fit} -> {test}: {m}",
                                          pd.DataFrame({"d": d[m], "a": c[m]}), "d", "a", "default", "clean"))
    rows_default = rows[rows["between_set"] == "default"]
    _, mouse = site_mouse(rows_default, cols, ("fit", "test", "region"))
    summ = summarise(mouse, cols, ("fit", "test", "region"))
    sets = pd.DataFrame([o["sets"] for o in out])
    kern = pd.DataFrame([k for o in out for k in o["kernels"]])
    shapes = []
    for (fit, region), g in kern.groupby(["fit", "region"]):
        for part in ("me", "lick"):
            gg = g[g[part].map(lambda x: x is not None)]
            if gg.empty:
                continue
            s_lab, s_mean = st.group_means(list(gg[part]), list(gg["site"]))
            a_lab, a_mean = st.group_means(list(s_mean), [s.split("|")[0] for s in s_lab])
            for lab, w in zip(a_lab, a_mean):
                shapes.append(pd.DataFrame(dict(fit=fit, region=region, trace=part, subject=lab,
                                                lag=gg["lag"].iloc[0], weight=w)))
    # paired contrasts over mice: each transfer against the held-out R² of the set it is tested on
    pairs = []
    for region in REGIONS:
        try:
            g = mouse.xs(region, level="region")
        except KeyError:
            continue
        def col(fit, test, c="r2"):
            return g.xs((fit, test), level=("fit", "test"))[c]
        for a, b, lab in (
                (("between", "in_trial"), ("in_trial_move_events", "in_trial"),
                 "in trial: between-trial kernel (transfer) vs in-trial kernel + events (held out)"),
                (("between", "in_trial"), ("in_trial_move", "in_trial"),
                 "in trial: between-trial kernel (transfer) vs in-trial kernel (held out)"),
                (("in_trial_move_events", "between"), ("between", "between"),
                 "between trials: in-trial kernel + events (transfer) vs between-trial kernel (held out)"),
                (("in_trial_move", "between"), ("between", "between"),
                 "between trials: in-trial kernel (transfer) vs between-trial kernel (held out)"),
                (("in_trial_move", "between"), ("in_trial_move_events", "between"),
                 "between trials: in-trial kernel without vs with events (both transfer)")):
            for c in ("r2", "r2_offset_free"):
                df = pd.DataFrame({"d": col(*b, c), "a": col(*a, c)})
                pairs.append(_paired_row(f"fit window ({c})", region, lab, df, "d", "a", f"{b[0]} -> {b[1]}",
                                         f"{a[0]} -> {a[1]}"))
    shapes = pd.concat(shapes, ignore_index=True) if shapes else pd.DataFrame()
    return dict(kernel_window_sessions=rows, kernel_window=summ, kernel_window_sets=sets,
                kernel_window_shapes=shapes, kernel_window_shape_compare=shape_compare(shapes),
                kernel_window_contrasts=pd.DataFrame(pairs), kernel_window_by_set=summ_all,
                kernel_window_clean_vs_default=pd.DataFrame(clean_rows), _window_mouse=mouse)


def shape_compare(shapes: pd.DataFrame, ref: str = "between") -> pd.DataFrame:
    """Kernel shapes of each in-trial fit against the between-trial fit: per mouse the correlation over lags and the
    largest |difference| in weight; over mice the mean and range of r, the largest |difference| of the mouse-mean
    kernels and the mouse-mean weight of each fit at lag 0 (nearest lag) and at its largest |weight|."""
    if shapes.empty:
        return pd.DataFrame()
    out = []
    for (region, trace), g in shapes.groupby(["region", "trace"]):
        piv = {f: gg.pivot_table(index="subject", columns="lag", values="weight") for f, gg in g.groupby("fit")}
        if ref not in piv:
            continue
        R = piv[ref]
        lags = R.columns.to_numpy(float)
        i0 = int(np.argmin(np.abs(lags)))
        for fit, P in piv.items():
            P = P.loc[R.index.intersection(P.index)]
            Rr = R.loc[P.index]
            r = np.array([np.corrcoef(P.loc[m], Rr.loc[m])[0, 1] for m in P.index])
            dm = np.abs(P.mean() - Rr.mean())
            mm = P.mean().to_numpy(float)
            k = int(np.argmax(np.abs(mm)))
            out.append(dict(region=region, trace=trace, fit=fit, against=ref, n_mice=len(P),
                            r_mean=float(np.mean(r)), r_min=float(np.min(r)), r_max=float(np.max(r)),
                            max_abs_diff_mouse_mean=float(dm.max()), lag_of_max_diff=float(lags[int(np.argmax(dm.to_numpy()))]),
                            max_abs_diff_per_mouse_median=float(np.median(np.abs(P.to_numpy() - Rr.to_numpy()).max(1))),
                            weight_at_0=float(mm[i0]), lag_0=float(lags[i0]),
                            peak_weight=float(mm[k]), peak_lag=float(lags[k])))
    return pd.DataFrame(out)


# ---- the reverse model ----
REV_TARGET_LABEL = {"me": "ME", "sqrt": "sqrt(ME)", "log1p": "log(1+ME)"}
REV_SIG = {"D": "DA", "N": "NE"}


def rev_targets(me: np.ndarray, settings: Settings) -> np.ndarray:
    """The ME targets of ``settings.rev_targets`` as columns (ME is >= 0 on the floor_sd scale)."""
    me = np.asarray(me, float)
    f = {"me": lambda x: x, "sqrt": lambda x: np.sqrt(np.clip(x, 0, None)), "log1p": lambda x: np.log1p(np.clip(x, 0, None))}
    return np.column_stack([f[t](me) for t in settings.rev_targets])


class RevDesign:
    """Columns of the reverse design ``[S | M]``: S = FIR kernels of go cue, rewarded and unrewarded outcome
    (``E``) and licks (``L``) + intercept (:func:`shared.task_model.event_design`), M = lagged copies of each
    signal in ``tokens`` (``D`` DA, ``N`` NE; ``rev_sig_lags_s``). Models are ``+``-joined tokens."""

    def __init__(self, settings: Settings, tokens: Sequence[str]):
        fs = settings.fs
        self.n_k = len(np.arange(int(round(settings.kernel_s[0] * fs)), int(round(settings.kernel_s[1] * fs))))
        self.sig_i = np.arange(int(round(settings.rev_sig_lags_s[0] * fs)), int(round(settings.rev_sig_lags_s[1] * fs)) + 1)
        self.sig_t = self.sig_i / fs
        nl = len(self.sig_i)
        self.icpt = 4 * self.n_k
        me0 = self.icpt + 1
        self.groups = {"E": np.arange(3 * self.n_k), "L": np.arange(3 * self.n_k, 4 * self.n_k)}
        for k, tok in enumerate(tokens):
            self.groups[tok] = me0 + k * nl + np.arange(nl)
        self.tokens = list(tokens)

    def cols(self, model: str) -> np.ndarray:
        toks = [t for t in model.split("+") if t and t != "I"]
        return np.sort(np.r_[np.concatenate([self.groups[t] for t in toks] or [np.zeros(0, int)]), self.icpt]).astype(int)


def rev_models(tokens: Sequence[str]) -> List[str]:
    """Every model the measures need: E, L, E+L, and each signal alone, with E+L, and (two signals) both."""
    m = ["E", "L", "E+L"]
    for t in tokens:
        m += [t, f"E+L+{t}", f"L+{t}"]
    if len(tokens) == 2:
        m += ["+".join(tokens), "E+L+" + "+".join(tokens)]
    return m


def rev_measures(r2: Dict[str, np.ndarray], tokens: Sequence[str]) -> Dict[str, np.ndarray]:
    """Named measures from R² by model: base (E+L), E and L alone, each signal alone, added to E+L, and
    (two signals) added last on E+L+the other and both together."""
    out = {"base E+L": r2["E+L"], "E alone": r2["E"], "L alone": r2["L"]}
    for t in tokens:
        s = REV_SIG[t]
        out[f"{s} alone"] = r2[t]
        out[f"{s} added to E+L"] = r2[f"E+L+{t}"] - r2["E+L"]
    if len(tokens) == 2:
        full = r2["E+L+" + "+".join(tokens)]
        out["full E+L+DA+NE"] = full
        out["DA+NE alone"] = r2["+".join(tokens)]
        out["DA+NE added to E+L"] = full - r2["E+L"]
        for t in tokens:
            other = [x for x in tokens if x != t][0]
            out[f"{REV_SIG[t]} added last"] = full - r2[f"E+L+{other}"]
    return out


def _rev_null_measures(t: str, tokens) -> List[str]:
    s = REV_SIG[t]
    return [f"{s} alone", f"{s} added to E+L"] + ([f"{s} added last"] if len(tokens) == 2 else [])


def _cv_r2_grams(G, b, folds, ysum, n, cols, ridge):
    """:meth:`Fitter.r2_cv` from given Gram matrices (whole session ``G``, ``b``; ``folds`` = (Gf, bf, yyf, sf, nf))."""
    sse = np.zeros(b.shape[1])
    sst = np.zeros(b.shape[1])
    I = ridge * np.eye(len(cols))
    for Gf, bf, yyf, sf, nf in folds:
        beta = np.linalg.solve((G - Gf)[np.ix_(cols, cols)] + I, (b - bf)[cols])
        sse += yyf - 2 * np.einsum("ij,ij->j", beta, bf[cols]) + np.einsum("ij,ij->j", beta, Gf[np.ix_(cols, cols)] @ beta)
        ybar = (ysum - sf) / (n - nf)
        sst += yyf - 2 * ybar * sf + nf * ybar ** 2
    return 1.0 - sse / sst


class ShiftNull:
    """Circular-shift null of one signal block of a reverse-model :class:`Fitter`: per shift only the products of
    the shifted block are recomputed (fold by fold; the whole-session Gram is their sum), so the same cross-validated
    R² as a new :class:`Fitter` on the shifted design costs a fraction of it."""

    def __init__(self, F: "Fitter", S, M, block: np.ndarray, settings: Settings):
        self.F, self.ridge = F, settings.ridge
        self.nS = S.shape[1]
        self.block = np.asarray(block)                     # columns of M that are shifted
        self.other = np.setdiff1d(np.arange(M.shape[1]), self.block)
        self.spans = F.spans[1:]
        # the fitter's own rows (missing samples removed, review IMP-1 / IMP-2)
        self.Sf = [F.S[a:z] for a, z in self.spans]
        self.Yf = [F.Y[a:z] for a, z in self.spans]
        self.Of = [F.M[a:z][:, self.other] for a, z in self.spans]
        self.base = [(Gf.copy(), bf.copy()) for Gf, bf, *_ in F.folds]
        self.n_refit = 0                                   # shifts whose shifted block has a missing sample

    def r2(self, x_shifted_lags: np.ndarray, models_cols: Dict[str, np.ndarray], how: str = "cv"):
        nS, bl, ot = self.nS, self.nS + self.block, self.nS + self.other
        x = np.asarray(x_shifted_lags, float)
        if self.F.keep is not None:
            x = x[self.F.keep]
        if not np.isfinite(x).all():
            # a missing sample shifted onto a kept row: refit on the rows where the shifted design is complete
            self.n_refit += 1
            S0, M0, Y0 = self.F.full
            M2 = np.array(M0, float, copy=True)
            M2[:, self.block] = x_shifted_lags
            F2 = Fitter(S0, M2, Y0, self.F.settings, self.F.icpt, cv=True)
            return {m: (F2.r2_in(m, cols) if how == "in" else F2.r2_cv(cols)) for m, cols in models_cols.items()}
        x_shifted_lags = x
        folds = []
        for (Gf0, bf0), Sf, Yf, Of, (a, z), fold in zip(self.base, self.Sf, self.Yf, self.Of, self.spans, self.F.folds):
            Df = x_shifted_lags[a:z]
            Gf, bf = Gf0.copy(), bf0.copy()
            SD = np.asarray(Sf.T @ Df)
            DD, DO = Df.T @ Df, Df.T @ Of
            Gf[np.ix_(np.arange(nS), bl)] = SD
            Gf[np.ix_(bl, np.arange(nS))] = SD.T
            Gf[np.ix_(bl, bl)] = DD
            Gf[np.ix_(bl, ot)] = DO
            Gf[np.ix_(ot, bl)] = DO.T
            bf[bl] = Df.T @ Yf
            folds.append((Gf, bf, fold[2], fold[3], fold[4]))
        G = sum(f[0] for f in folds)
        b = sum(f[1] for f in folds)
        if how == "in":
            out = {}
            for m, cols in models_cols.items():
                beta = solve(G, b, cols, self.ridge)
                out[m] = _r2_in(G, b, self.F.yy, self.F.ysum, self.F.n, cols, beta)
            return out
        return {m: _cv_r2_grams(G, b, folds, self.F.ysum, self.F.n, cols, self.ridge) for m, cols in models_cols.items()}


class MaskedShiftNull:
    """:class:`ShiftNull` for a :class:`MaskedFit` (fit on a subset of samples, folds = contiguous blocks of that
    subset); cross-validated R² with the SST around the training mean (``MaskedFit(..., sst="train")``)."""

    def __init__(self, F: "MaskedFit", block: np.ndarray, n_folds: int):
        self.F, self.nS = F, F.nS
        self.block = np.asarray(block)
        self.other = np.setdiff1d(np.arange(F.M.shape[1]), self.block)
        self.rows = np.array_split(F.idx, n_folds)
        self.Sf = [F.S[p] for p in self.rows]
        self.Yf = [F.Y[p] for p in self.rows]
        self.Of = [F.M[p][:, self.other] for p in self.rows]

    def r2(self, x_shifted_lags: np.ndarray, models_cols: Dict[str, np.ndarray]):
        nS, bl, ot = self.nS, self.nS + self.block, self.nS + self.other
        if not np.isfinite(np.asarray(x_shifted_lags, float)[self.F.idx]).all():
            # a missing sample shifted onto a used row: refit on the rows where the shifted design is complete
            M2 = self.F.M.copy()
            M2[:, self.block] = x_shifted_lags
            rows = np.zeros(len(M2), bool)
            rows[self.F.idx] = True
            F2 = MaskedFit(self.F.S, M2, self.F.Y, rows, len(self.rows), self.F.ridge, sst=self.F.sst)
            return {m: F2.r2_cv(cols) for m, cols in models_cols.items()}
        folds = []
        for part, Sf, Yf, Of, p in zip(self.F.parts, self.Sf, self.Yf, self.Of, self.rows):
            Df = x_shifted_lags[p]
            Gf, bf = part[0].copy(), part[1].copy()
            SD = np.asarray(Sf.T @ Df)
            DO = Df.T @ Of
            Gf[np.ix_(np.arange(nS), bl)] = SD
            Gf[np.ix_(bl, np.arange(nS))] = SD.T
            Gf[np.ix_(bl, bl)] = Df.T @ Df
            Gf[np.ix_(bl, ot)] = DO
            Gf[np.ix_(ot, bl)] = DO.T
            bf[bl] = Df.T @ Yf
            folds.append((Gf, bf, part[2], part[3], part[4]))
        G = sum(f[0] for f in folds)
        b = sum(f[1] for f in folds)
        ysum = sum(f[3] for f in folds)
        return {m: _cv_r2_grams(G, b, folds, ysum, len(self.F.idx), cols, self.F.ridge)
                for m, cols in models_cols.items()}


def _lp_noise(rng, n, fs, cutoff_hz=iso.NOISE_LOWPASS_HZ):
    """Unit-SD Gaussian noise low-passed like the signals (2nd-order Butterworth, zero-phase)."""
    sos = sps.butter(2, cutoff_hz, btype="low", fs=fs, output="sos")
    x = sps.sosfiltfilt(sos, rng.standard_normal(n))
    return x / x.std()


def signal_reliability(x: np.ndarray, fs: float) -> dict:
    """Lag-1 autocorrelation, share of variance (Welch, 1024 samples) at 1-3 Hz, and roughness (variance of the second
    difference / (6 x variance), 1 for white noise) of a grid signal (the checker's measures). With missing
    samples (review IMP-2), on the longest finite run."""
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        a, z = max(su.finite_runs(x), key=lambda r: r[1] - r[0])
        x = x[a:z]
    x = x - x.mean()
    f, P = sps.welch(x, fs=fs, nperseg=1024)
    band = (f >= 1) & (f <= 3)
    return dict(lag1_ac=float((x[1:] * x[:-1]).mean() / x.var()),
                frac_var_1_3hz=float(np.trapezoid(P[band], f[band]) / np.trapezoid(P, f)),
                roughness=float(np.var(np.diff(x, 2)) / (6 * x.var())))


def rev_fairness(rec, u, S, D: "RevDesign", M, Y, settings: Settings) -> List[dict]:
    """DA vs NE on a pair unit (ME target): each signal added last (a) on all samples, (b) between trials, (c) on
    lick-free samples, (d) both, (e) with both signals residualised on E+L first; NE degraded with low-passed noise;
    NE before the iso correction (A-1 cache); reliability measures of each signal. Fits on a subset of samples
    use contiguous blocks of that subset with the SST around the training mean (the variance section's rule)."""
    fs, n = settings.fs, rec["n"]
    y = Y[:, :1]
    c = {m: D.cols(m) for m in ("E+L", "E+L+D", "E+L+N", "E+L+D+N", "N", "D")}

    def measures(r2):
        return {"base E+L": r2["E+L"], "DA added to E+L": r2["E+L+D"] - r2["E+L"],
                "NE added to E+L": r2["E+L+N"] - r2["E+L"], "DA added last": r2["E+L+D+N"] - r2["E+L+N"],
                "NE added last": r2["E+L+D+N"] - r2["E+L+D"], "full": r2["E+L+D+N"],
                "DA alone": r2["D"], "NE alone": r2["N"]}

    rows = []
    base = dict(subject=rec["subject"], session=rec["ses_idx"])
    _, sets, _ = window_sets(rec, settings.rev_window_span, settings)
    licks = filtered_licks(rec, settings)
    a, b_ = settings.rev_lickfree_s
    near = mk.ranges_mask(n, rec["t0"], fs, licks - b_, licks - a + 1e-9)   # a lick in [t + a, t + b]
    valid = sets["valid"]
    # over the stored span: the grid's lead (option iii) has no photometry, so its rows never enter these fits (their
    # lagged DA / NE are missing), and it is not counted in n_samples either
    configs = {"all samples": fsn.stored_mask(rec), "between trials": sets["between"],
               "lick-free": valid & ~near & fsn.stored_mask(rec),
               "between trials, lick-free": sets["between"] & ~near}
    for name, rows_m in configs.items():
        F = MaskedFit(S, M, y, rows_m, settings.n_folds, settings.ridge, sst="train")
        r2 = {m: float(F.r2_cv(cc)[0]) for m, cc in c.items()}
        rows.append(dict(base, row=name, n_samples=int(rows_m.sum()), **measures(r2)))
    # (e) both signals residualised on E + L (+ intercept), in sample, then lagged
    SS = (S.T @ S).toarray() + settings.ridge * np.eye(S.shape[1])
    Mr = []
    for t in ("D", "N"):
        x = np.asarray(rec["z"][u[t]], float)
        fin = np.isfinite(x)
        if fin.all():
            r = x - np.asarray(S @ np.linalg.solve(SS, np.asarray(S.T @ x)))
        else:   # missing samples (review IMP-2): fit on the finite ones, residual missing elsewhere
            Sf = S[np.flatnonzero(fin)]
            SSf = (Sf.T @ Sf).toarray() + settings.ridge * np.eye(S.shape[1])
            r = np.where(fin, x - np.asarray(S @ np.linalg.solve(SSf, np.asarray(Sf.T @ x[fin]))), np.nan)
        Mr.append(tm.lagged_columns(r, fs, settings.rev_sig_lags_s))
    Fr = Fitter(S, np.hstack(Mr), y, settings, D.icpt, cv=True)
    rows.append(dict(base, row="signals residualised on E+L", n_samples=_n_st(rec),
                     **measures({m: float(Fr.r2_cv(cc)[0]) for m, cc in c.items()})))
    # NE degraded with independent low-passed noise (noise power = ratio x NE power)
    ne = np.asarray(rec["z"][u["N"]], float)          # missing samples stay missing (review IMP-2)
    rng = _rng(settings, rec["ses_idx"], 300)
    nl = len(D.sig_i)
    for ratio in settings.rev_noise_ratios:
        Md = M.copy()
        noise = np.r_[np.full(fsn.n_lead(rec), np.nan), _lp_noise(rng, _n_st(rec), fs)]   # drawn on the stored span
        Md[:, nl:2 * nl] = tm.lagged_columns(ne + np.sqrt(ratio) * np.nanstd(ne) * noise, fs,
                                             settings.rev_sig_lags_s)
        Fd = Fitter(S, Md, y, settings, D.icpt, cv=True)
        rows.append(dict(base, row=f"NE + noise, reliability {1 / (1 + ratio):.2g}", n_samples=_n_st(rec),
                         **measures({m: float(Fd.r2_cv(cc)[0]) for m, cc in c.items()})))
    # NE before the iso correction
    rel = {"DA": signal_reliability(rec["z"][u["D"]], fs), "NE": signal_reliability(ne, fs)}
    def _r(a, b):                                   # Pearson r over the samples where both are present
        a, b = np.asarray(a, float), np.asarray(b, float)
        ok = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[ok], b[ok])[0, 1])

    corr_me = {"DA": _r(rec["z"][u["D"]], rec["me"]), "NE": _r(ne, rec["me"])}
    if settings.rev_uncorrected_ne:
        g = iso.on_grid(rec, settings.iso_cache_dir, channels=[u["N"]]).get(u["N"])
        if g is not None:
            unc = su.zscore(g["g_unc"])
            Mu = M.copy()
            Mu[:, nl:2 * nl] = tm.lagged_columns(unc, fs, settings.rev_sig_lags_s)
            Fu = Fitter(S, Mu, y, settings, D.icpt, cv=True)
            rows.append(dict(base, row="NE uncorrected (bleach-only, 3 Hz)", n_samples=_n_st(rec),
                             **measures({m: float(Fu.r2_cv(cc)[0]) for m, cc in c.items()})))
            rel["NE uncorrected"] = signal_reliability(unc, fs)
            corr_me["NE uncorrected"] = _r(unc, rec["me"])
        else:
            rows.append(dict(base, row="NE uncorrected (bleach-only, 3 Hz)", n_samples=0, missing=True))
    for sig, r in rel.items():
        rows.append(dict(base, row=f"reliability: {sig}", r_with_me=corr_me.get(sig, np.nan), **r))
    return rows


def reverse_rigorous_job(i: int) -> List[dict]:
    """On request only: the pair unit's DA added last and NE added last, for the whole-session fit and for the fit
    made and scored between trials only, against ``settings.rev_n_shift_last`` circular shifts of the tested signal
    (the other signal, E and L kept; the same shifts for both fits); per shift only the full model is refitted,
    through :class:`ShiftNull` / :class:`MaskedShiftNull`."""
    rec = _G["rrecs"][i]
    settings: Settings = _G["settings"]
    fs, how = settings.fs, settings.r2
    lo = int(settings.rev_min_shift_s * fs)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = next((x for x in _G["rev_units"][rec["ses_idx"]] if x["unit"] == "pair"), None)
        if u is None:
            return out
        pair = session_pair(rec, settings)
        S = tm.event_design(pair, settings.kernel_s, tm.task_events(pair, PAIR_EVENTS))
        Y = rev_targets(rec["me"], settings)
        tokens = ["D", "N"]
        D = RevDesign(settings, tokens)
        M = np.hstack([tm.lagged_columns(rec["z"][u[t]], fs, settings.rev_sig_lags_s) for t in tokens])
        full = "E+L+D+N"
        keep = ("E+L+D", "E+L+N", full)
        nl = len(D.sig_i)
        # fit (a): whole session (the reverse section's fit); fit (b): fit and scored between trials only (the
        # fairness row "between trials": MaskedFit on the lag-valid between-trial set, SST around the training mean)
        Fa = Fitter(S, M, Y, settings, D.icpt, cv=True)
        between = window_sets(rec, settings.rev_window_span, settings)[1]["between"]
        Fb = MaskedFit(S, M, Y, between, settings.n_folds, settings.ridge, sst="train")
        fits = {"whole session": (Fa, {m: (Fa.r2_in(m, D.cols(m)) if how == "in" else Fa.r2_cv(D.cols(m)))
                                       for m in keep}),
                "between trials": (Fb, {m: Fb.r2_cv(D.cols(m)) for m in keep})}
        for fit, (F, r) in fits.items():
            for k, t in enumerate(tokens):
                other = tokens[1 - k]
                obs = r[full] - r[f"E+L+{other}"]
                blk = np.arange(k * nl, (k + 1) * nl)
                sn = ShiftNull(F, S, M, blk, settings) if fit == "whole session" else \
                    MaskedShiftNull(F, blk, settings.n_folds)
                shifts = _rng(settings, rec["ses_idx"], 210 + k).integers(lo, _n_st(rec) - lo,
                                                                          settings.rev_n_shift_last)
                nul = []
                for sh in shifts:
                    x = tm.lagged_columns(_roll(rec["z"][u[t]], sh, rec), fs, settings.rev_sig_lags_s)
                    v = sn.r2(x, {full: D.cols(full)}, how) if fit == "whole session" else sn.r2(x, {full: D.cols(full)})
                    nul.append(v[full] - r[f"E+L+{other}"])
                nul = np.array(nul)
                for j, target in enumerate(settings.rev_targets):
                    out.append(dict(subject=rec["subject"], session=rec["ses_idx"], target=REV_TARGET_LABEL[target],
                                    fit=fit, n_fit_samples=int(_n_st(rec) if fit == "whole session" else between.sum()),
                                    measure=f"{REV_SIG[t]} added last", observed=float(obs[j]),
                                    null_median=float(np.nanmedian(nul[:, j])),
                                    null_p95=float(np.nanquantile(nul[:, j], 0.95)), null_max=float(np.nanmax(nul[:, j])),
                                    p=st.shift_p(obs[j], nul[:, j]),        # NaN-aware (review of group 1)
                                    n_shifts=int(np.isfinite(nul[:, j]).sum())))
    return out


def reverse_rigorous_tables(rows: pd.DataFrame, settings: Settings) -> Dict[str, pd.DataFrame]:
    """Per target and measure: sessions above every shift and with p < 0.05 (counts), the smallest possible p."""
    summ = []
    for (fit, target, measure), g in rows.groupby(["fit", "target", "measure"], sort=False):
        ns = int(g["n_shifts"].iloc[0])
        m = g.groupby("subject")["observed"].mean()
        summ.append(dict(fit=fit, target=target, measure=measure, n_shifts=ns,
                         mouse_mean=float(m.mean()), mouse_sem=float(m.std(ddof=1) / np.sqrt(len(m))),
                         mice_positive=int((m > 0).sum()), smallest_possible_p=1 / (1 + ns),
                         n_sessions=len(g), n_mice=g["subject"].nunique(),
                         sessions_above_every_shift=int((g["p"] <= 1 / (1 + ns) + 1e-12).sum()),
                         sessions_p_lt_05=int((g["p"] < 0.05).sum()), sessions_p_lt_01=int((g["p"] < 0.01).sum()),
                         median_session_p=float(g["p"].median()), max_session_p=float(g["p"].max()),
                         median_observed=float(g["observed"].median()), median_null_p95=float(g["null_p95"].median())))
    return dict(reverse_rigorous_sessions=rows, reverse_rigorous=pd.DataFrame(summ))


def reverse_job(i: int) -> dict:
    """A-3 for one session: ME (and its sqrt / log(1+ME)) from task events, licks and lagged DA / NE, on
    every unit of the session (the pair rule's DA + NE, and each site-rule channel alone); circular-shift
    nulls of each signal; on pair units the 2 x 2 fit / test window table."""
    rec = _G["rrecs"][i]
    settings: Settings = _G["settings"]
    units = _G["rev_units"][rec["ses_idx"]]
    fs, how = settings.fs, settings.r2
    rows, win_rows, fair_rows = [], [], []
    lo = int(settings.rev_min_shift_s * fs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pair = session_pair(rec, settings)
        S = tm.event_design(pair, settings.kernel_s, tm.task_events(pair, PAIR_EVENTS))
        Y = rev_targets(rec["me"], settings)
        lag = {}
        for u in units:
            for t in ("D", "N"):
                ch = u.get(t)
                if ch is not None and ch not in lag:
                    lag[ch] = tm.lagged_columns(rec["z"][ch], fs, settings.rev_sig_lags_s)
        shifts = {t: _rng(settings, rec["ses_idx"], 200 + k).integers(lo, _n_st(rec) - lo, settings.rev_n_shift)
                  for k, t in enumerate(("D", "N"))}
        base_F = None
        for u in units:
            tokens = [t for t in ("D", "N") if u.get(t) is not None]
            D = RevDesign(settings, tokens)
            M = np.hstack([lag[u[t]] for t in tokens])
            F = Fitter(S, M, Y, settings, D.icpt, cv=True, base=base_F)
            base_F = base_F or F
            models = rev_models(tokens)
            r_in = {m: F.r2_in(m, D.cols(m)) for m in models}
            r_cv = {m: F.r2_cv(D.cols(m)) for m in models}
            r_use = r_in if how == "in" else r_cv
            nulls = {}
            nl = len(D.sig_i)
            for k, t in enumerate(tokens):
                need = {m: D.cols(m) for m in models if t in m.split("+")}
                sn = ShiftNull(F, S, M, np.arange(k * nl, (k + 1) * nl), settings)
                vals = []
                for sh in shifts[t]:
                    d = dict(r_use)
                    d.update(sn.r2(tm.lagged_columns(_roll(rec["z"][u[t]], sh, rec), fs, settings.rev_sig_lags_s),
                                   need, how))
                    vals.append(rev_measures(d, tokens))
                nulls[t] = vals
            m_cv, m_in = rev_measures(r_cv, tokens), rev_measures(r_in, tokens)
            m_use = m_in if how == "in" else m_cv
            for j, target in enumerate(settings.rev_targets):
                row = dict(subject=rec["subject"], session=rec["ses_idx"], unit=u["unit"], site=u["site"],
                           region=u["region"], target=REV_TARGET_LABEL[target], n_samples=_n_st(rec),
                           n_samples_missing=F.n_dropped - fsn.n_lead(rec))
                row.update({f"R2cv: {k}": v[j] for k, v in m_cv.items()})
                row.update({f"R2in: {k}": v[j] for k, v in m_in.items()})
                for t in tokens:
                    for name in _rev_null_measures(t, tokens):
                        nul = np.array([d[name][j] for d in nulls[t]])
                        obs = m_use[name][j]
                        row[f"{name} null"] = float(np.median(nul))
                        row[f"{name} vs null"] = obs - float(np.median(nul))
                        row[f"{name} p"] = st.shift_p(obs, nul)     # NaN-aware (review of group 1)
                rows.append(row)
            if u["unit"] == "pair" and settings.rev_window:
                win_rows += rev_window_fits(rec, S, D, M, Y, tokens, settings)
            if u["unit"] == "pair" and settings.rev_fairness:
                fair_rows += rev_fairness(rec, u, S, D, M, Y, settings)
    return dict(rows=rows, window=win_rows, fairness=fair_rows)


def rev_window_fits(rec, S, D: RevDesign, M, Y, tokens, settings: Settings) -> List[dict]:
    """The reverse model's 2 x 2: fit between trials (L + signal), in trial (L + signal) and in trial with the
    task events (E + L + signal); each scored on its own set (held out) and the other (transfer; with events,
    only the lick, signal and intercept terms predict)."""
    bsets = {"default": window_sets(rec, settings.rev_window_span, settings)[1],
             "clean": window_sets(rec, settings.rev_window_span, settings, between_gaps=settings.rev_clean_gaps_s)[1]}
    out = []
    for bset, fit, (fset, events) in [(b, f, v) for b in bsets for f, v in WINDOW_FITS.items()]:
        sets = bsets[bset]
        F = MaskedFit(S, M, Y, sets[fset], settings.n_folds, settings.ridge)
        pre = "E+L" if events else "L"
        for label, model in [("base", pre)] + [(f"+{REV_SIG[t]}", f"{pre}+{t}") for t in tokens]:
            cols = D.cols(model)
            beta = F.beta(cols)
            keep = cols[~np.isin(cols, D.groups["E"])]
            for test in WINDOW_TESTS:
                if test == fset:
                    cv = F.r2_cv(cols)
                    res = dict(r2=cv, r2_in=F.r2_in(cols), r2_offset_free=cv)
                    how = "held out"
                else:
                    res = _transfer(Y[sets[test]], F.predict(cols, beta, sets[test], keep=keep if events else None))
                    how = "transfer"
                for j, target in enumerate(settings.rev_targets):
                    out.append(dict(subject=rec["subject"], session=rec["ses_idx"], target=REV_TARGET_LABEL[target],
                                    between_set=bset, fit=fit, test=test, how=how, model=label, n_fit=int(sets[fset].sum()),
                                    n_test=int(sets[test].sum()), **{k: float(v[j]) for k, v in res.items()}))
    return out


def reverse_tables(out: List[dict], settings: Settings) -> dict:
    """Session rows -> (site) -> mouse summaries of the reverse model, per unit (pair; site rule by region) and
    target; the window table with each signal's increment over the base."""
    sess = pd.DataFrame([r for o in out for r in o["rows"]])
    meas = [c for c in sess.columns if c.startswith(("R2cv: ", "R2in: ")) or c.endswith(" null")
            or c.endswith(" vs null")]
    _, mouse = site_mouse(sess, meas, ("unit", "region", "target"))
    summ = summarise(mouse, meas, ("unit", "region", "target"))
    res = dict(reverse_sessions=sess, reverse_summary=summ, _reverse_mouse=mouse)
    # per measure: how many sessions exceed every shift and how many have a shift p < 0.05 (counts, not a test;
    # the test is the Wilcoxon over mice)
    nb = []
    for (unit, region, target), g in sess.groupby(["unit", "region", "target"]):
        for c in [c for c in g if c.endswith(" p")]:
            v = g[c].dropna()
            ns = settings.rev_n_shift
            p_min = 1.0 / (1 + ns)
            if len(v):
                nb.append(dict(unit=unit, region=region, target=target, measure=c[:-2], n_shifts=ns,
                               smallest_possible_p=p_min, sessions_above_every_shift=int((v <= p_min + 1e-12).sum()),
                               sessions_p_lt_05=int((v < 0.05).sum()), median_session_p=float(v.median()),
                               n_sessions=len(v)))
    res["reverse_null_sessions"] = pd.DataFrame(nb)
    fr = [r for o in out for r in o.get("fairness", [])]
    if fr:
        fd = pd.DataFrame(fr)
        fd["site"] = fd["subject"] + "|pair"
        fcols = [c for c in ("base E+L", "DA added to E+L", "NE added to E+L", "DA added last", "NE added last", "full",
                             "DA alone", "NE alone", "n_samples", "lag1_ac", "frac_var_1_3hz", "roughness", "r_with_me")
                 if c in fd]
        _, fmouse = site_mouse(fd, fcols, ("row",))
        fsum = summarise(fmouse, fcols, ("row",))
        cnt = fd.groupby("row").apply(lambda g: pd.Series(dict(
            sessions=int(g["n_samples"].gt(0).sum()) if "n_samples" in g else len(g),
            sessions_ne_gt_da=int((g["NE added last"] > g["DA added last"]).sum()) if "NE added last" in g else np.nan)))
        res.update(reverse_fairness_sessions=fd, reverse_fairness=fsum, reverse_fairness_counts=cnt.reset_index(),
                   _reverse_fairness_mouse=fmouse)
    w = [r for o in out for r in o.get("window", [])]
    if w:
        wd = pd.DataFrame(w)
        wide = wd.pivot_table(index=["subject", "session", "target", "between_set", "fit", "test", "how"],
                              columns="model", values=["r2", "r2_offset_free"])
        wide.columns = [m if v == "r2" else f"{m} (offset-free)" for v, m in wide.columns]
        wide = wide.reset_index()
        for suf in ("", " (offset-free)"):
            for s in ("DA", "NE"):
                if f"+{s}{suf}" in wide:
                    wide[f"{s} increment{suf}"] = wide[f"+{s}{suf}"] - wide[f"base{suf}"]
        wide["site"] = wide["subject"] + "|pair"
        wcols = [c for c in wide.columns if c.split(" (")[0] in ("base", "+DA", "+NE", "DA increment", "NE increment")]
        _, wall = site_mouse(wide, wcols, ("between_set", "target", "fit", "test"))
        wmouse = wall.xs("default", level="between_set")
        crow = []
        for (target, fit, test), g in wmouse.groupby(level=["target", "fit", "test"]):
            try:
                c = wall.xs(("clean", target, fit, test), level=("between_set", "target", "fit", "test"))
            except KeyError:
                continue
            d = g.droplevel(["target", "fit", "test"])
            for m in ("DA increment", "NE increment", "DA increment (offset-free)", "NE increment (offset-free)",
                      "base", "base (offset-free)"):
                if m in d:
                    r = _paired_row("between-trial set", target, f"{fit} -> {test}: {m}",
                                    pd.DataFrame({"d": d[m], "a": c[m]}), "d", "a", "default", "clean")
                    crow.append(r)
        res.update(reverse_window_sessions=wd, reverse_window=summarise(wmouse, wcols, ("target", "fit", "test")),
                   reverse_window_by_set=summarise(wall, wcols, ("between_set", "target", "fit", "test")),
                   reverse_window_clean_vs_default=pd.DataFrame(crow), _reverse_window_mouse=wmouse)
    return res


def rev_units(sel: dict, recs: List[dict]) -> Dict[str, List[dict]]:
    """Units per session: the pair rule's DA + NE (``unit="pair"``), and each site-rule latNAcc / PL channel
    alone (``unit="site"``; medNAcc left out)."""
    roles = {r.ses_idx: (r.da, r.ne) for r in sel["pairs"].itertuples()}
    out = {}
    for rec in recs:
        ses, subj = rec["ses_idx"], rec["subject"]
        u = []
        if ses in roles:
            da, ne = roles[ses]
            u.append(dict(unit="pair", D=da, N=ne, site=f"{subj}|pair", region="DA+NE"))
        for ch in sel["chans"].get(ses, []):
            reg = cfg.region_of(ch)
            if reg == "latNAcc":
                u.append(dict(unit="site", D=ch, N=None, site=cfg.site_id(subj, ch), region=reg))
            elif reg == "PL":
                u.append(dict(unit="site", D=None, N=ch, site=cfg.site_id(subj, ch), region=reg))
        if u:
            out[ses] = u
    return out


def reverse_example(rec: dict, roles: dict, settings: Settings, win_s: float = 60.0) -> pd.DataFrame:
    """One pair session: ME, DA, NE and the reverse model's in-sample prediction (E+L+D+N) with its parts over
    ``win_s`` s (from 2 s before the first go cue at or after the median go cue)."""
    pair = session_pair(rec, settings)
    S = tm.event_design(pair, settings.kernel_s, tm.task_events(pair, PAIR_EVENTS))
    D = RevDesign(settings, ["D", "N"])
    M = np.hstack([tm.lagged_columns(rec["z"][roles[k]], settings.fs, settings.rev_sig_lags_s) for k in ("da", "ne")])
    F = Fitter(S, M, rec["me"][:, None], settings, D.icpt, cv=False)
    cols = D.cols("E+L+D+N")
    B = F.beta("E+L+D+N", cols)[:, 0]
    pos = {c: k for k, c in enumerate(cols)}
    part = {b: F.fitted(np.sort(D.groups[b]), B[[pos[x] for x in np.sort(D.groups[b])]]) for b in ("E", "L", "D", "N")}
    t = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    cues = pair["trials"][CUE].to_numpy()
    start = cues[cues >= np.nanmedian(cues)][0] - 2.0
    w = (t >= start) & (t < start + win_s)
    df = pd.DataFrame(dict(time=t[w] - start, me=rec["me"][w], fit=F.fitted(cols, B)[w], da=rec["z"][roles["da"]][w],
                           ne=rec["z"][roles["ne"]][w], **{f"part_{b}": v[w] for b, v in part.items()}))
    fl = s4.trial_flags(pair["trials"])
    ev = []
    for name, times in (("go cue", fl["go_cue"]), ("outcome", fl["outcome"]), ("lick", pair["licks"])):
        tt = np.asarray(times, float)
        tt = tt[(tt >= start) & (tt < start + win_s)] - start
        ev += [dict(event=name, time=x) for x in tt]
    df.attrs.update(session=rec["ses_idx"], da=roles["da"], ne=roles["ne"], start=start, events=pd.DataFrame(ev))
    return df


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
def _pool(fn, n, n_jobs, progress: int = 20):
    """``[fn(i) for i in range(n)]`` in forked workers (order kept), printing a progress line every ``progress``
    sessions."""
    t0, out = time.time(), []
    it = (mp.get_context("fork").Pool(min(n_jobs, n)) if n_jobs > 1 and n > 1 else None)
    try:
        gen = it.imap(fn, range(n), chunksize=1) if it is not None else (fn(i) for i in range(n))
        for k, r in enumerate(gen, 1):
            out.append(r)
            if progress and (k % progress == 0 or k == n):
                print(f"    {fn.__name__}: {k}/{n} sessions, {time.time() - t0:.0f} s", flush=True)
    finally:
        if it is not None:
            it.close()
            it.join()
    return out


def _limit_threads():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1)
    except ImportError:  # pragma: no cover
        return None


def run(settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
        table_dir: str = TABLE_DIR, sections: Optional[Sequence[str]] = None, n_jobs: int = 4,
        sessions: Optional[Sequence[str]] = None, cache_dir: Optional[str] = None,
        verbose: bool = True) -> dict:
    """Every section's tables (tidy DataFrames) and a ``counts`` table.

    ``sections``: names of :data:`SECTIONS` (default :data:`DEFAULT_SECTIONS`, i.e. all but ``reverse_rigorous``,
    which runs only when named and with ``settings.rev_n_shift_last`` > 0). ``sessions``: restrict to these
    ``ses_idx`` (selection is still made on the whole asset). ``cache_dir``: where the read records
    are cached. ``table_dir`` is unused here (the trial table is stage 4's) and kept for the common
    entry-point signature.
    """
    t_start = time.time()
    secs = list(DEFAULT_SECTIONS) if sections is None else list(sections)
    bad = set(secs) - set(SECTIONS)
    if bad:
        raise ValueError(f"unknown sections {sorted(bad)}; valid: {list(SECTIONS)}")
    _limit_threads()
    log: list = []
    sel = select(settings, data_dir, me_root, log=log)
    need_site = bool({"variance", "sensitivity", "supporting", "kernel", "effectors", "kernel_window"} & set(secs))
    need_pair = bool({"covariance", "sensitivity", "supporting"} & set(secs))
    recs = load(settings, sel, data_dir, me_root, sessions, n_jobs, cache_dir, "session", log)
    for r in recs:
        if r["me_status"] != "ok":
            _log_row(log, f"  dropped, ME not usable on the grid: {r['ses_idx']} ({r['me_status']})", sessions=1)
    recs = [r for r in recs if r["me_status"] == "ok"]
    res: dict = {}
    site_recs = [r for r in recs if r["ses_idx"] in sel["chans"]]
    _G.clear()
    _G.update(settings=settings, chans=sel["chans"], side_chans=sel["side_chans"])
    if need_site:
        _log_row(log, "variance / kernel: sessions with a kept site", sessions=len(site_recs),
                 mice=len({r["subject"] for r in site_recs}),
                 sites=len({cfg.site_id(r["subject"], c) for r in site_recs for c in sel["chans"][r["ses_idx"]]}),
                 rows=sum(len(sel["chans"][r["ses_idx"]]) for r in site_recs))
        _G.update(recs=site_recs)
    if {"variance", "sensitivity", "supporting"} & set(secs):
        _G["draws"] = site_draws(site_recs, settings)
        t = time.time()
        out = _pool(site_job, len(site_recs), n_jobs)
        v = variance_tables([r for o in out for r in o["rows"]])
        res.update({k: x for k, x in v.items()})
        kern = pd.DataFrame([k for o in out for k in o["kernels"]])
        res["kernels_continuous"] = kernel_tables(kern)
        _log_row(log, "variance: site x session fits", sessions=len(site_recs),
                 mice=res["variance_sessions"]["subject"].nunique(), sites=res["variance_sessions"]["site"].nunique(),
                 rows=len(res["variance_sessions"]))
        _log_row(log, "variance: site x session fits with RPE values (RPE measures)",
                 sessions=res["variance_sessions"].loc[res["variance_sessions"]["has_rpe"], "session"].nunique(),
                 mice=res["variance_sessions"].loc[res["variance_sessions"]["has_rpe"], "subject"].nunique(),
                 rows=int(res["variance_sessions"]["has_rpe"].sum()))
        for region in REGIONS:
            g = res["variance_sessions"][res["variance_sessions"]["region"] == region]
            _log_row(log, f"variance: {region}", sessions=g["session"].nunique(), mice=g["subject"].nunique(),
                     sites=g["site"].nunique(), rows=len(g))
        side_rows = res["variance_sessions"].filter(like="side R2").notna().any(axis=1)
        g = res["variance_sessions"][side_rows]
        _log_row(log, "variance: side-camera rows (both cameras usable)", sessions=g["session"].nunique(),
                 mice=g["subject"].nunique(), sites=g["site"].nunique(), rows=len(g))
        # example session: NE (PL) ME added last closest to the median
        vs = res["variance_sessions"]
        g = vs[vs["region"] == "PL"] if (vs["region"] == "PL").any() else vs
        d = g[f"R2{settings.r2}: M added last"].to_numpy()
        row = g.iloc[int(np.argmin(np.abs(d - np.median(d))))]
        rec = next(r for r in site_recs if r["ses_idx"] == row["session"])
        res["example"] = example_session(rec, row["channel"], settings)
        if verbose:
            print(f"  variance: {len(site_recs)} sessions in {time.time() - t:.0f} s", flush=True)
    if need_pair:
        t = time.time()
        if settings.pair_grid == "pair":
            precs = load(settings, sel, data_dir, me_root, sessions, n_jobs, cache_dir, "pair", log)
            precs = [r for r in precs if r["me_status"] == "ok"]
        else:
            precs = [r for r in recs if r["ses_idx"] in set(sel["pairs"]["ses_idx"])]
        if settings.draws == "m6":
            precs = sorted(precs, key=lambda r: r["ses_idx"])
        roles = {r.ses_idx: {"da": r.da, "ne": r.ne} for r in sel["pairs"].itertuples()}
        _log_row(log, "covariance: DA + NE sessions read", sessions=len(precs), mice=len({r["subject"] for r in precs}))
        _G.update(precs=precs, roles=roles, pdraws=pair_draws(precs, settings))
        out = _pool(pair_job, len(precs), n_jobs)
        res.update(covariance_tables(out, settings))
        cs = res["covariance_sessions"]
        d = (cs["ME after task"]).to_numpy()
        ex = precs[int(np.argmin(np.abs(d - np.median(d))))]
        res["slow_example"] = slow_example(ex, roles[ex["ses_idx"]], settings)
        if verbose:
            print(f"  covariance: {len(precs)} sessions in {time.time() - t:.0f} s", flush=True)
    if {"kernel", "sensitivity", "supporting"} & set(secs):
        t = time.time()
        out = _pool(kernel_job, len(site_recs), n_jobs)
        k = kernel_tables_m9(out, sel["side_chans"])
        res.update(k)
        _log_row(log, f"kernel: fit set of the ITI variants = {settings.kernel_fit_set} "
                      f"{KERNEL_FIT_SETS[settings.kernel_fit_set]}")
        for v, g in res["kernel_fits"].groupby("variant", sort=False):
            _log_row(log, f"kernel {v}: site x session fits", sessions=g["session"].nunique(),
                     mice=g["subject"].nunique(), sites=g["site"].nunique(), rows=len(g))
        if "kernel_fit_sets_sessions" in res:
            for (fs_name, v), g in res["kernel_fit_sets_sessions"].groupby(["fit_set", "variant"], sort=False):
                _log_row(log, f"kernel fit set {fs_name} {KERNEL_FIT_SETS[fs_name]}, {v}: site x session fits",
                         sessions=g["session"].nunique(), mice=g["subject"].nunique(), sites=g["site"].nunique(),
                         rows=len(g))
        if verbose:
            print(f"  kernel: {len(site_recs)} sessions in {time.time() - t:.0f} s", flush=True)
    if "effectors" in secs:
        t = time.time()
        eff_ok = sel["eff_ok"]
        slog = []
        _, _, eff_chans = mtr.effector_selection(sel["table"], {"bottom": sel["me_ok"], "side": sel["side_ok"],
                                                                 "wpad": eff_ok}, regions=REGIONS,
                                                 min_sessions=settings.sites_min, log=slog)
        erecs = [r for r in recs if r["ses_idx"] in eff_chans and r["side_raw"] is not None
                 and r["wpad_raw"] is not None]
        want = set(eff_chans) if sessions is None else set(eff_chans) & set(sessions)
        for s in sorted(want - {r["ses_idx"] for r in erecs}):
            _log_row(log, f"  effectors: dropped {s} (side or whisker-pad ME not read)", sessions=1)
        erecs.sort(key=lambda r: (r["subject"], r["ses_idx"]))
        _G.update(recs=erecs, eff_chans=eff_chans)
        out = _pool(effector_job, len(erecs), n_jobs)
        res.update(effector_tables(out))
        e = res["effectors_sessions"]
        _log_row(log, "effectors: site rule over sessions with bottom, side and whisker-pad ME",
                 sessions=e["ses_idx"].nunique(), mice=e["subject_id"].nunique(), sites=e["site"].nunique(),
                 rows=len(e))
        if verbose:
            print(f"  effectors: {len(erecs)} sessions in {time.time() - t:.0f} s", flush=True)
    if "kernel_window" in secs:
        t = time.time()
        _G.update(recs=site_recs, chans=sel["chans"])
        out = _pool(window_job, len(site_recs), n_jobs)
        res.update(window_tables(out))
        after, before, _ = KERNEL_FIT_SETS[settings.window_between_set]
        _log_row(log, f"kernel_window: between-trial set = {settings.window_between_set} (outcome + {after:g} s to next "
                      f"go cue - {before:g} s, lag-valid); in trial = its complement from the first go cue - {before:g} s")
        ks = res["kernel_window_sessions"]
        for (bset, fit, test), g in ks.groupby(["between_set", "fit", "test"], sort=False):
            _log_row(log, f"kernel_window ({bset} between set) {fit} -> {test}: site x session fits",
                     sessions=g["session"].nunique(), mice=g["subject"].nunique(), sites=g["site"].nunique(), rows=len(g))
        sw = res["kernel_window_sets"]
        for c in ("between_s", "between_clean_s", "in_trial_s", "in_task_s", "in_precue_s", "in_noresponse_s", "in_other_s",
                  "neither_s", "invalid_s", "grid_s"):
            _log_row(log, f"kernel_window samples: {c[:-2]} (rows = samples at 20 Hz, all sessions)",
                     sessions=len(sw), mice=sw["subject"].nunique(), rows=int(round(sw[c].sum() * settings.fs)))
        if verbose:
            print(f"  kernel_window: {len(site_recs)} sessions in {time.time() - t:.0f} s", flush=True)
    if "reverse" in secs:
        t = time.time()
        units = rev_units(sel, recs)
        rrecs = [r for r in recs if r["ses_idx"] in units]
        _G.update(rrecs=rrecs, rev_units=units)
        out = _pool(reverse_job, len(rrecs), n_jobs)
        res.update(reverse_tables(out, settings))
        rs = res["reverse_sessions"]
        rs1 = rs[rs["target"] == REV_TARGET_LABEL[settings.rev_targets[0]]]
        for (unit, region), g in rs1.groupby(["unit", "region"], sort=False):
            _log_row(log, f"reverse {unit} rule, {region}: unit x session fits", sessions=g["session"].nunique(),
                     mice=g["subject"].nunique(), sites=g["site"].nunique(), rows=len(g))
        if "reverse_window_sessions" in res:
            w = res["reverse_window_sessions"]
            w = w[(w["target"] == REV_TARGET_LABEL[settings.rev_targets[0]]) & (w["model"] == "base")]
            for (bset, fit, test), g in w.groupby(["between_set", "fit", "test"], sort=False):
                _log_row(log, f"reverse window ({bset} between set) {fit} -> {test} (pair rule): sessions; rows = test "
                              f"samples", sessions=g["session"].nunique(), mice=g["subject"].nunique(),
                         rows=int(g["n_test"].sum()))
        if "reverse_fairness_sessions" in res:
            fd = res["reverse_fairness_sessions"]
            for row, g in fd.groupby("row", sort=False):
                ok = g[g["n_samples"].fillna(0) > 0] if "n_samples" in g else g
                _log_row(log, f"reverse fairness: {row} (pair rule); rows = samples", sessions=ok["session"].nunique(),
                         mice=ok["subject"].nunique(), rows=int(ok["n_samples"].sum()) if "n_samples" in ok else np.nan)
        # example: the pair session whose full cross-validated R² (ME) is closest to the median
        pr = rs1[rs1["unit"] == "pair"]
        if len(pr):
            d = pr["R2cv: full E+L+DA+NE"].to_numpy()
            row = pr.iloc[int(np.argmin(np.abs(d - np.median(d))))]
            rec = next(r for r in rrecs if r["ses_idx"] == row["session"])
            u = next(x for x in units[row["session"]] if x["unit"] == "pair")
            res["reverse_example"] = reverse_example(rec, {"da": u["D"], "ne": u["N"]}, settings)
        if verbose:
            print(f"  reverse: {len(rrecs)} sessions in {time.time() - t:.0f} s", flush=True)
    if "reverse_rigorous" in secs:
        if not settings.rev_n_shift_last:
            raise ValueError("section reverse_rigorous needs settings.rev_n_shift_last > 0 (CLI: --rigorous-null)")
        t = time.time()
        units = rev_units(sel, recs)
        rrecs = [r for r in recs if r["ses_idx"] in units and any(x["unit"] == "pair" for x in units[r["ses_idx"]])]
        _G.update(rrecs=rrecs, rev_units=units)
        out = _pool(reverse_rigorous_job, len(rrecs), n_jobs)
        res.update(reverse_rigorous_tables(pd.DataFrame([r for o in out for r in o]), settings))
        g = res["reverse_rigorous_sessions"]
        _log_row(log, f"reverse_rigorous (on request): pair sessions, {settings.rev_n_shift_last} shifts per signal",
                 sessions=g["session"].nunique(), mice=g["subject"].nunique())
        _log_row(log, f"reverse_rigorous run time {time.time() - t:.0f} s")
        if verbose:
            print(f"  reverse_rigorous: {len(rrecs)} sessions in {time.time() - t:.0f} s", flush=True)
    if "sensitivity" in secs:
        res["sensitivity"] = sensitivity_table(res.get("_variance_mouse"), res.get("_kernel_mouse"),
                                               res.get("covariance_mice"), settings, res.get("_fitset_mouse"))
    _log_row(log, f"run time {time.time() - t_start:.0f} s")
    res["counts"] = pd.DataFrame(log)
    return res


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _axes(ax, n=1, size=(4.0, 3.2)):
    if ax is not None:
        return ax.figure, np.atleast_1d(ax)
    fig, axs = plt.subplots(1, n, figsize=(size[0] * n, size[1]), squeeze=False)
    return fig, axs[0]


def _mean_sem(ax, x, arr, color, label=None, ls="-"):
    arr = np.asarray(arr, float)
    m = np.nanmean(arr, 0)
    s = np.nanstd(arr, 0, ddof=1) / np.sqrt(np.sum(np.isfinite(arr), 0)) if len(arr) > 1 else np.zeros_like(m)
    ax.plot(x, m, color=color, lw=sty.GROUP_LINEWIDTH, ls=ls, label=label)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, lw=0)


def _strip(ax, groups: Dict[str, np.ndarray], colors, ylabel, seed=0):
    rng = np.random.default_rng(seed)
    for k, (lab, v) in enumerate(groups.items()):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        c = colors[k] if isinstance(colors, (list, tuple)) else colors
        ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=c, alpha=0.7, lw=0)
        if len(v):
            ax.errorbar(k + 0.25, v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, fmt="o",
                        color="k", ms=4, capsize=2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(list(groups), rotation=30, ha="right")
    ax.axhline(0, color=NEUTRAL, lw=0.6, ls=":")
    ax.set_ylabel(ylabel)
    _style(ax)


def _mouse_col(tables, col, region):
    m = tables["_variance_mouse"]
    return m.xs(region, level="region")[col].to_numpy(float)


def plot_example(tables, ax=None):
    """One session: ME, the signal with the full fit, and the fit split into its three blocks."""
    ex = tables["example"]
    if ax is None:
        fig, ax = plt.subplots(3, 1, figsize=(9, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 2, 2]))
    else:
        fig = ax[0].figure
    t = ex["time"]
    ax[0].plot(t, ex["me"], color=EVENT_COLOR["ME"], lw=0.8)
    ax[0].set_ylabel("ME (SD above floor)")
    ax[1].plot(t, ex["signal"], color="k", lw=0.9, label="signal")
    ax[1].plot(t, ex["fit"], color="#D55E00", lw=1.0, label="fit: events + licks + ME")
    ax[1].set_ylabel(f"{SIG_LABEL.get(cfg.region_of(ex.attrs['channel']), '')} (z)")
    ax[1].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    for col, blk in (("task_events", "E"), ("licks", "L"), ("me_part", "M")):
        ax[2].plot(t, ex[col], color=BLOCK_COLOR[blk], lw=1.0, label=f"{BLOCK_LABEL[blk]} part")
    ax[2].set_ylabel("fitted part (z)")
    ax[2].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ev = ex.attrs["events"]
    for a in ax:
        for _, e in ev[ev["event"] != "lick"].iterrows():
            a.axvline(e["time"], color=EVENT_COLOR["go cue"] if e["event"] == "go cue" else "#E69F00",
                      lw=0.6, alpha=0.7)
        _style(a)
    lk = ev[ev["event"] == "lick"]["time"]
    ax[0].plot(lk, np.full(len(lk), np.nanmax(ex["me"]) * 1.05), "|", color=EVENT_COLOR["lick"], ms=5)
    ax[2].set_xlabel("time (s); blue lines go cue, orange outcome, green ticks licks")
    ax[0].set_title(f"{ex.attrs['session']}, {ex.attrs['channel']}", fontsize=9)
    fig.tight_layout()
    return fig


def plot_variance(tables, ax=None, how=None):
    """R² of each block alone and added last (mice), NE and DA."""
    how = how or ("cv" if any(c.startswith("R2cv: ") for c in tables["_variance_mouse"]) else "in")
    regions = [r for r in ("PL", "latNAcc") if r in tables["_variance_mouse"].index.get_level_values("region")]
    fig, axs = _axes(ax, len(regions), (4.6, 3.6))
    for a, region in zip(axs, regions):
        groups = {}
        for b in ("E", "L", "M"):
            groups[f"{BLOCK_LABEL[b]} alone"] = _mouse_col(tables, f"R2{how}: {b} alone", region)
            groups[f"{BLOCK_LABEL[b]} added last"] = _mouse_col(tables, f"R2{how}: {b} added last", region)
        groups["all three"] = _mouse_col(tables, f"R2{how}: all three", region)
        colors = [BLOCK_COLOR[b] for b in ("E", "E", "L", "L", "M", "M")] + ["0.3"]
        _strip(a, groups, colors, f"R² ({'cross-validated' if how == 'cv' else 'in sample'})")
        n = len(groups["all three"])
        a.set_title(f"{SIG_LABEL[region]}, {n} mice", fontsize=10)
    fig.tight_layout()
    return fig


def _pivot(g):
    w = g.pivot_table(index="subject", columns="lag", values="weight")
    return w.columns.to_numpy(float), w.to_numpy(float)


def plot_kernels(tables, ax=None, model="events + licks", fit="me"):
    """Fitted kernels of the default model (mouse mean ± SEM)."""
    k = tables["kernels_continuous"]
    k = k[(k["model"] == model) & (k["fit"] == fit)]
    regions = [r for r in ("PL", "latNAcc") if r in set(k["region"])]
    fig, axs = _axes(ax, len(regions), (4.4, 3.4))
    for a, region in zip(axs, regions):
        g = k[k["region"] == region]
        for reg, gg in g.groupby("regressor", sort=False):
            _mean_sem(a, *_pivot(gg), EVENT_COLOR.get(reg, "k"), reg)
        a.axhline(0, color=NEUTRAL, lw=0.6, ls=":")
        a.axvline(0, color=NEUTRAL, lw=0.6, ls=":")
        a.set_xlabel("lag (s; + = signal after the event / ME)")
        a.set_ylabel("weight (z per event or per SD of ME)")
        a.set_title(f"{SIG_LABEL[region]}, {g['subject'].nunique()} mice", fontsize=10)
        _style(a)
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def plot_covariance(tables, ax=None):
    """DA–NE covariance shared by the fitted parts, in both orders over the three blocks (mice)."""
    cm = tables["covariance_mice"]
    fig, axs = _axes(ax, 2, (4.4, 3.6))
    for a, (title, terms) in zip(axs, ORDER_TERMS.items()):
        groups = {"total": cm["cov_total[raw]"]}
        groups.update({t: cm[t] for t in terms})
        groups["all three"] = cm["cov_fit[E+L+M]"]
        groups["residual"] = cm["cov_res[E+L+M]"]
        cols = ["0.3"] + [BLOCK_COLOR[t[0]] for t in terms] + ["0.3", "0.6"]
        _strip(a, groups, cols, "DA–NE covariance (z²)")
        a.set_title(f"{title}, {len(cm)} mice", fontsize=10)
    fig.tight_layout()
    return fig


def plot_residual_r(tables, ax=None):
    """DA–NE correlation of the residuals after each fit (mice, lines join a mouse)."""
    cm = tables["covariance_mice"]
    fig, axs = _axes(ax, 1, (5.2, 3.6))
    a = axs[0]
    names = {"raw": "raw", "M": "− ME", "E+L": "− task", "E+L+M": "− task − ME", "E": "− events",
             "L+M": "− licks − ME"}
    vals = np.column_stack([cm[f"r_res[{m}]"] for m in names])
    for row in vals:
        a.plot(range(len(names)), row, color="0.7", lw=0.7)
    a.errorbar(range(len(names)), vals.mean(0), vals.std(0, ddof=1) / np.sqrt(len(vals)), fmt="o-", color="k", ms=4)
    a.set_xticks(range(len(names)))
    a.set_xticklabels(list(names.values()), rotation=30, ha="right")
    a.axhline(0, color=NEUTRAL, lw=0.6, ls=":")
    a.set_ylabel("DA–NE r of the residuals")
    a.set_title(f"{len(cm)} mice", fontsize=10)
    _style(a)
    fig.tight_layout()
    return fig


def plot_timescales(tables, ax=None):
    """DA–NE r by frequency band, raw and after each fit, with the shifted-NE null (2.5-97.5 %)."""
    b = tables["bands"]
    fig, axs = _axes(ax, 1, (5.6, 3.6))
    a = axs[0]
    cols = {"raw": "k", "E+L": BLOCK_COLOR["E"], "E+L+M": BLOCK_COLOR["M"]}
    styles = {"raw": "o-", "E+L": "o-", "E+L+M": "s--"}
    labs = {"raw": "raw", "E+L": "task residual", "E+L+M": "task + ME residual"}
    for k, (name, g) in enumerate(b.groupby("trace", sort=False)):
        x = np.arange(len(g)) + (k - 1) * 0.15
        a.plot(x, g["r"], styles.get(name, "o-"), color=cols.get(name, "k"), label=labs.get(name, name), ms=4)
        a.vlines(x, g["null_2_5"], g["null_97_5"], color=cols.get(name, "k"), alpha=0.35, lw=4)
    a.set_xticks(range(len(BAND_NAMES)))
    a.set_xticklabels(BAND_NAMES, rotation=30, ha="right")
    a.axhline(0, color=NEUTRAL, lw=0.6, ls=":")
    a.set_ylabel("DA–NE r in band (mean of mice)")
    a.legend(frameon=False, fontsize=8)
    a.set_title(f"bars: shifted-NE null, {int(b['n_mice'].iloc[0])} mice", fontsize=9)
    _style(a)
    fig.tight_layout()
    return fig


def plot_slow_band_supp(tables, ax=None):
    """Supplement (Matt 2026-12-21): DA-NE r in the 2-10 min band per mouse, raw and both residuals, the filter estimate
    (edge samples removed) beside the multitaper (a control for the filter's edge dependence); dotted lines at
    |r| = :data:`SLOW_BAND_MIN_EFFECT`, the smallest effect worth reporting. Mouse level only."""
    d = tables.get("bands_slow_supp_mice")
    fig, axs = _axes(ax, 1, (5.0, 3.4))
    a = axs[0]
    if d is None or not len(d):
        return fig
    labs = {"raw": "raw", "E+L": "task residual", "E+L+M": "task + ME residual"}
    traces = [t for t in labs if t in set(d["trace"])]
    cols = {"filter": "k", "multitaper": "0.55"}
    for i, t in enumerate(traces):
        for j, e in enumerate(BAND_ESTIMATORS):
            g = d[(d["trace"] == t) & (d["estimator"] == e)]
            x = i + (j - 0.5) * 0.3
            a.scatter(np.full(len(g), x), g["r"], s=12, color=cols[e], lw=0, alpha=0.8,
                      label=e if i == 0 else None)
            a.plot([x - 0.1, x + 0.1], [g["r"].mean()] * 2, color=cols[e], lw=2)
    for y in (-SLOW_BAND_MIN_EFFECT, SLOW_BAND_MIN_EFFECT):
        a.axhline(y, color=NEUTRAL, lw=0.6, ls=":")
    a.axhline(0, color=NEUTRAL, lw=0.6)
    a.set_xticks(range(len(traces)))
    a.set_xticklabels([labs[t] for t in traces])
    a.set_ylabel(f"DA–NE r, {SLOW_BAND_NAME} (per mouse)")
    a.legend(frameon=False, fontsize=8, title="estimator", title_fontsize=8)
    a.set_title(f"supplement: {SLOW_BAND_NAME} band, {d['subject'].nunique()} mice; dotted: |r| = "
                f"{SLOW_BAND_MIN_EFFECT:g}", fontsize=9)
    _style(a)
    fig.tight_layout()
    return fig


def plot_between_trial_kernel(tables, ax=None, variants=("me_lick_iti", "me_lick_iti_lead")):
    """ME and lick-rate kernels fit between trials (mouse mean ± SEM), default and lead-limited."""
    s = tables["kernel_shapes"]
    fig, axs = _axes(ax, 2, (4.4, 3.4))
    for a, part in zip(axs, ("me", "lick")):
        for region in ("PL", "latNAcc"):
            for v, ls in zip(variants, ("-", "--")):
                g = s[(s["variant"] == v) & (s["region"] == region) & (s["trace"] == part)]
                if g.empty:
                    continue
                vlab = {"me_lick_iti": "leads to 1.36 s", "me_lick_iti_lead": "leads <= 0.15 s"}.get(v, v)
                _mean_sem(a, *_pivot(g), REGION_COLOR[region],
                          f"{SIG_LABEL[region]}, {vlab} ({g['subject'].nunique()} mice)", ls)
        a.axhline(0, color=NEUTRAL, lw=0.6, ls=":")
        a.axvline(0, color=NEUTRAL, lw=0.6, ls=":")
        a.set_xlabel("lag (s; + = signal after movement)")
        a.set_ylabel("weight (z per SD)" if part == "me" else "weight (z per lick/s)")
        a.set_title("ME kernel" if part == "me" else "lick-rate kernel", fontsize=10)
        _style(a)
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


#: R² period markers of the kernel figures: greys and shapes, so they do not reuse the DA / NE colours
PERIOD_STYLE = (("r2_fit_cv", "between trials, held out", "0.1", "o"),
                ("r2_task", "task period (go cue to outcome + 3 s)", "0.45", "s"),
                ("r2_transfer", "outcome period (0 to 2 s)", "0.7", "^"))


def plot_kernel_r2(tables, ax=None, variants=("me_lick_iti", "me_iti", "me_lickfree", "me_lick_nonout",
                                               "me_lick_iti_lead")):
    """Between-trial kernel: held-out R² between trials, R² on the task period and on the outcome period."""
    m = tables["_kernel_mouse"]
    fig, axs = _axes(ax, 2, (5.2, 3.8))
    for a, region in zip(axs, ("PL", "latNAcc")):
        n_mice = 0
        for k, (col, lab, c, mk_) in enumerate(PERIOD_STYLE):
            for i, v in enumerate(variants):
                try:
                    vals = m.xs(v, level="variant").xs(region, level="region")[col].to_numpy(float)
                except KeyError:
                    continue
                n_mice = max(n_mice, int(np.isfinite(vals).sum()))
                x = i + (k - 1) * 0.25
                a.scatter(np.full(len(vals), x), vals, s=8, color=c, alpha=0.5, lw=0, marker=mk_)
                a.errorbar(x, np.nanmean(vals), np.nanstd(vals, ddof=1) / np.sqrt(len(vals)), fmt=mk_, color=c,
                           ms=4, label=lab if i == 0 else None)
        a.set_xticks(range(len(variants)))
        a.set_xticklabels(variants, rotation=30, ha="right", fontsize=8)
        a.axhline(0, color=NEUTRAL, lw=0.6, ls=":")
        a.set_ylabel("R² (mean ± SEM over mice)")
        a.set_title(f"{SIG_LABEL[region]}, {n_mice} mice", fontsize=10)
        _style(a)
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def plot_kernel_fit_sets(tables, ax=None, variant="me_lick_iti"):
    """Between-trial kernel fit on each fit set (default, 4.5 s gap, less data, clean): held-out, task and
    outcome R², offsets, and the lick kernel's mean weight at lags -1.0 to -0.5 s. Mouse means ± SEM."""
    fm = tables["_fitset_mouse"]
    sets = [x for x in KERNEL_FIT_SETS if x in fm.index.get_level_values("fit_set")]
    lab = {"default": "default\n3.0 / 0.5 s", "gap_4.5": "gap\n4.5 / 0.5 s", "less_data": "default,\n35 % chunks",
           "clean": "clean\n6.4 / 1.4 s"}
    if ax is None:
        fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.6), squeeze=False)
    else:
        axs = np.asarray(ax).reshape(2, 3)
        fig = axs[0, 0].figure
    for row, region in zip(axs, ("PL", "latNAcc")):
        try:
            g = fm.xs((variant, region), level=("variant", "region"))
        except KeyError:
            continue
        n = g.groupby(level="fit_set").size().max()
        panels = ((row[0], PERIOD_STYLE, "R² (mean ± SEM over mice)"),
                  (row[1], (("offset_task", "task period", "0.45", "s"),
                            ("offset_outcome", "outcome period", "0.7", "^")), "observed − predicted (z)"),
                  (row[2], (("lick_lead_weight", "lick kernel, lags −1.0 to −0.5 s", "0.3", "D"),),
                   "mean weight (z per lick/s)"))
        for a, cols, ylab in panels:
            for k, (col, clab, c, mk_) in enumerate(cols):
                for i, fs_name in enumerate(sets):
                    vals = g.xs(fs_name, level="fit_set")[col].to_numpy(float)
                    x = i + (k - (len(cols) - 1) / 2) * 0.22
                    a.scatter(np.full(len(vals), x), vals, s=8, color=c, alpha=0.5, lw=0, marker=mk_)
                    a.errorbar(x, np.nanmean(vals), np.nanstd(vals, ddof=1) / np.sqrt(np.isfinite(vals).sum()),
                               fmt=mk_, color=c, ms=4, label=clab if i == 0 else None)
            a.set_xticks(range(len(sets)))
            a.set_xticklabels([lab.get(x, x) for x in sets], fontsize=7)
            a.axhline(0, color=NEUTRAL, lw=0.6, ls=":")
            a.set_ylabel(ylab, fontsize=8)
            a.set_title(f"{SIG_LABEL[region]}, {n} mice", fontsize=9)
            _style(a)
            if region == "PL":
                a.legend(frameon=False, fontsize=6)
    fig.suptitle(f"Between-trial kernel ({variant}) by fit set (s after outcome / s before next cue)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_sensitivity(tables, ax=None):
    """Each choice against the default: difference over mice (alternative − default), mean ± SEM."""
    s = tables["sensitivity"]
    s = s[s["region"] != "medNAcc"].reset_index(drop=True)   # 2 mice: in the table, not drawn
    fig, axs = _axes(ax, 1, (8.5, 0.28 * len(s) + 1.2))
    a = axs[0]
    y = np.arange(len(s))[::-1]
    col = [REGION_COLOR.get(r, "0.3") for r in s["region"]]
    sem = s["difference_sem"] if "difference_sem" in s else np.zeros(len(s))
    for yy, d, e, c in zip(y, s["difference"], sem, col):
        a.errorbar(d, yy, xerr=e, fmt="o", color=c, ms=3.5, elinewidth=0.8, capsize=1.5, zorder=3)
    a.axvline(0, color=NEUTRAL, lw=0.6, ls=":")
    a.set_yticks(y)
    a.set_yticklabels([f"{r.setting}: {r.region}, {r.measure} ({r.alternative} − {r.default})"
                       for r in s.itertuples()], fontsize=6)
    # mice higher with the alternative (of n) and p at the right edge of each row
    for yy, r in zip(y, s.itertuples()):
        a.annotate(f"{r.mice_alt_higher} mice, p {r.p:.2g}", (1.01, yy), xycoords=("axes fraction", "data"),
                   fontsize=5.5, va="center", color="0.3")
    a.set_xlabel("difference (alternative − default), mean ± SEM over mice")
    _style(a)
    fig.tight_layout()
    return fig


def plot_supporting(tables, ax=None):
    """Shifted-ME nulls (ME added last against its null), RPE added against shuffled RPE, and the split
    of the change in residual r into numerator and denominator parts."""
    fig, axs = _axes(ax, 3, (4.0, 3.4))
    vm = tables["_variance_mouse"]
    how = "cv" if any(c.startswith("R2cv: ") for c in vm) else "in"
    g = {}
    for region in ("PL", "latNAcc"):
        g[f"{region}: observed"] = _mouse_col(tables, f"R2{how}: M added last", region)
        g[f"{region}: null"] = _mouse_col(tables, "ME added last null", region)
    _strip(axs[0], g, [REGION_COLOR["PL"], NULL_COLOR, REGION_COLOR["latNAcc"], NULL_COLOR], "ME added last, R²")
    axs[0].set_title("ME against shifted ME", fontsize=9)
    num = tables["m3_numbers"]
    g = {}
    m3 = tables["m3_sessions"]
    _, mouse = site_mouse(m3.assign(), ["RPE added", "RPE added null", "RPE added with ME"])
    for region in ("PL", "latNAcc"):
        x = mouse.xs(region, level="region")
        g[f"{region}: RPE added"] = x["RPE added"]
        g[f"{region}: null"] = x["RPE added null"]
    _strip(axs[1], g, [REGION_COLOR["PL"], NULL_COLOR, REGION_COLOR["latNAcc"], NULL_COLOR], "RPE added, R²")
    axs[1].set_title("RPE events against shuffled RPE", fontsize=9)
    cm = tables["covariance_mice"]
    g = {"Δr": cm["dr[task_to_task_me]"], "numerator": cm["num[task_to_task_me]"],
         "denominator": cm["den[task_to_task_me]"]}
    _strip(axs[2], g, ["0.3", BLOCK_COLOR["M"], "0.6"], "change in residual r")
    axs[2].set_title("removing ME after the task", fontsize=9)
    del num
    fig.tight_layout()
    return fig


def plot_iti(tables, ax=None):
    """Between-trial ME onsets: ME and the signals around onsets in the ITI and in the task period."""
    tr = tables["kernel_onset_traces"]
    fig, axs = _axes(ax, 3, (3.6, 3.2))
    for a, ch in zip(axs, ("ME", "PL", "latNAcc")):
        for grp, ls in (("ITI", "-"), ("task", "--"), ("task, lick-free", ":")):
            g = tr[(tr["group"] == grp) & ((tr["channel"] == "ME") if ch == "ME"
                                          else tr["channel"].map(lambda c: None if c == "ME" else cfg.region_of(c)) == ch)]
            if g.empty:
                continue
            _, arr = st.group_means(list(g["trace"]), list(g["subject"]))
            n_on = int(g.drop_duplicates("session")["n"].sum())
            glab = "ITI (lick-free)" if grp == "ITI" else grp
            _mean_sem(a, ONSET_LAGS, arr, EVENT_COLOR["ME"] if ch == "ME" else REGION_COLOR[ch],
                      f"{glab}: {n_on} onsets, {g['subject'].nunique()} mice", ls)
        a.axvline(0, color=NEUTRAL, lw=0.6, ls=":")
        a.set_xlabel("time from ME onset (s)")
        a.set_ylabel("ME (SD above floor)" if ch == "ME" else "signal (z)")
        a.set_title("ME" if ch == "ME" else SIG_LABEL[ch], fontsize=10)
        _style(a)
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def plot_effectors(tables, ax=None):
    """M-14 section 3: unique cross-validated R² of each movement trace (mice)."""
    e = tables["effectors_sessions"].rename(columns={"subject_id": "subject"})
    _, mouse = site_mouse(e, [f"unique_{a}" for a in EFF_TRACES] + ["R2_all"])
    fig, axs = _axes(ax, 2, (4.2, 3.4))
    colors = {"lick": EVENT_COLOR["lick"], "wpad": "#CC79A7", "side": "#E69F00", "bottom": "0.3"}
    for a, region in zip(axs, ("PL", "latNAcc")):
        x = mouse.xs(region, level="region")
        names = {"lick": "lick rate", "wpad": "whisker pad", "side": "side frame", "bottom": "bottom frame"}
        g = {f"unique: {names.get(t, t)}": x[f"unique_{t}"] for t in EFF_TRACES}
        g["all (R²)"] = x["R2_all"]
        _strip(a, g, [colors[t] for t in EFF_TRACES] + ["0.5"], "cross-validated R²")
        a.set_title(f"{SIG_LABEL[region]}, {len(x)} mice", fontsize=10)
    fig.tight_layout()
    return fig


#: cells of the 2 x 2 window tables (fit, test) -> label
WINDOW_CELLS = (("between", "between", "between →\nbetween\n(held out)"),
                ("between", "in_trial", "between →\nin trial"),
                ("in_trial_move", "in_trial", "in trial →\nin trial\n(held out)"),
                ("in_trial_move", "between", "in trial →\nbetween"),
                ("in_trial_move_events", "in_trial", "in trial + events\n→ in trial\n(held out)"),
                ("in_trial_move_events", "between", "in trial + events\n→ between"))
WINDOW_FIT_STYLE = {"between": ("k", "-", "fit between trials"),
                    "in_trial_move": ("#999999", "--", "fit in trial (movement only)"),
                    "in_trial_move_events": ("#E69F00", "-", "fit in trial (movement + task events)")}


def _cells(ax, get, cells=WINDOW_CELLS, ylabel="R²"):
    """Mouse values of each window cell: filled = R², open = offset-free R² (transfer cells only)."""
    for i, (fit, test, _) in enumerate(cells):
        for k, (c, fill) in enumerate((("r2", True), ("r2_offset_free", False))):
            if test == WINDOW_FITS[fit][0] and not fill:
                continue
            v = np.asarray(get(fit, test, c), float)
            v = v[np.isfinite(v)]
            x = i + (k - 0.5) * 0.3 if test != WINDOW_FITS[fit][0] else i
            ax.scatter(np.full(len(v), x) + 0.06, v, s=10, color="0.45", alpha=0.7, lw=0)
            if len(v):
                ax.errorbar(x, v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, fmt="o", ms=4.5,
                            color="k", mfc="k" if fill else "white", capsize=2)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([c[2] for c in cells], fontsize=6.5)
    ax.axhline(0, color=NEUTRAL, lw=0.6, ls=":")
    ax.set_ylabel(ylabel)
    _style(ax)


def plot_kernel_window(tables, ax=None):
    """A-4: the movement kernel (ME + lick rate) fit between trials, in trial, and in trial with task-event
    kernels, scored on its own samples (held out) and on the other set (transfer). Mouse means ± SEM; filled R²,
    open the offset-free R² of the transfer cells."""
    m = tables["_window_mouse"]
    regions = [r for r in ("PL", "latNAcc") if r in m.index.get_level_values("region")]
    fig, axs = _axes(ax, len(regions), (6.4, 3.8))
    for a, region in zip(axs, regions):
        g = m.xs(region, level="region")
        _cells(a, lambda f, t, c: g.xs((f, t), level=("fit", "test"))[c], ylabel="R² (mean ± SEM over mice)")
        n = g.xs(("between", "between"), level=("fit", "test")).shape[0]
        a.set_title(f"{SIG_LABEL[region]}, {n} mice; filled R², open offset-free R²", fontsize=9)
        lo = np.nanmin(g["r2"].to_numpy(float))
        if lo < -1.0:
            a.set_ylim(-1.0, None)
            a.annotate(f"axis cut at −1 (lowest mouse {lo:.2f})", (0.01, 0.01), xycoords="axes fraction", fontsize=6)
    fig.tight_layout()
    return fig


def plot_kernel_window_shapes(tables, ax=None):
    """A-4: ME and lick-rate kernels fit between trials, in trial, and in trial with task events (mouse
    mean ± SEM), NE and DA."""
    s = tables["kernel_window_shapes"]
    if ax is None:
        fig, axs = plt.subplots(2, 2, figsize=(9.0, 6.4), squeeze=False)
    else:
        axs = np.asarray(ax).reshape(2, 2)
        fig = axs[0, 0].figure
    for r, part in enumerate(("me", "lick")):
        for c, region in enumerate(("PL", "latNAcc")):
            a = axs[r, c]
            for fit, (col, ls, lab) in WINDOW_FIT_STYLE.items():
                g = s[(s["fit"] == fit) & (s["region"] == region) & (s["trace"] == part)]
                if g.empty:
                    continue
                _mean_sem(a, *_pivot(g), col, f"{lab} ({g['subject'].nunique()} mice)", ls)
            a.axhline(0, color=NEUTRAL, lw=0.6, ls=":")
            a.axvline(0, color=NEUTRAL, lw=0.6, ls=":")
            a.set_xlabel("lag (s; + = signal after movement)")
            a.set_ylabel("weight (z per SD)" if part == "me" else "weight (z per lick/s)")
            a.set_title(f"{SIG_LABEL[region]}: {'ME' if part == 'me' else 'lick-rate'} kernel", fontsize=10)
            _style(a)
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def plot_reverse_example(tables, ax=None):
    """A-3, raw first: one pair session, ME with the reverse model's in-sample prediction (events + licks + DA +
    NE), DA, NE, and the prediction split into its four parts."""
    ex = tables["reverse_example"]
    if ax is None:
        fig, ax = plt.subplots(4, 1, figsize=(10, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.2, 1.2, 2]))
    else:
        fig = ax[0].figure
    t = ex["time"]
    ax[0].plot(t, ex["me"], color=EVENT_COLOR["ME"], lw=0.9, label="ME")
    ax[0].plot(t, ex["fit"], color="#E69F00", lw=1.0, label="prediction: events + licks + DA + NE")
    ax[0].set_ylabel("ME (SD above floor)")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax[1].plot(t, ex["da"], color=SIG_COLOR["da"], lw=0.9)
    ax[1].set_ylabel("DA (z)")
    ax[2].plot(t, ex["ne"], color=SIG_COLOR["ne"], lw=0.9)
    ax[2].set_ylabel("NE (z)")
    for col, lab, c in (("part_E", "task events", BLOCK_COLOR["E"]), ("part_L", "licks", BLOCK_COLOR["L"]),
                        ("part_D", "DA", SIG_COLOR["da"]), ("part_N", "NE", SIG_COLOR["ne"])):
        ax[3].plot(t, ex[col], color=c, lw=1.0, label=f"{lab} part")
    ax[3].set_ylabel("fitted part (ME units)")
    ax[3].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
    ev = ex.attrs["events"]
    for a in ax:
        for _, e in ev[ev["event"] != "lick"].iterrows():
            a.axvline(e["time"], color=EVENT_COLOR["go cue"] if e["event"] == "go cue" else "#E69F00", lw=0.6, alpha=0.7)
        _style(a)
    lk = ev[ev["event"] == "lick"]["time"]
    ax[0].plot(lk, np.full(len(lk), np.nanmax(ex["me"]) * 1.05), "|", color=EVENT_COLOR["lick"], ms=5)
    ax[3].set_xlabel("time (s); blue lines go cue, orange outcome, green ticks licks")
    fig.suptitle(f"{ex.attrs['session']}: DA {ex.attrs['da']}, NE {ex.attrs['ne']} (reverse model, in sample)",
                 fontsize=9)
    fig.tight_layout()
    return fig


def plot_reverse_r2(tables, ax=None, target="ME"):
    """A-3: per-session cross-validated R² of ME (pair rule: base, DA alone, NE alone, full); each signal added
    to events + licks and added last, against its shifted-signal null (mice; pair rule); each signal on its own
    site rule."""
    rs = tables["reverse_sessions"]
    rs = rs[rs["target"] == target]
    m = tables["_reverse_mouse"]
    fig, axs = _axes(ax, 3, (4.4, 3.8))
    pr = rs[rs["unit"] == "pair"]
    groups = {k: pr[f"R2cv: {k}"] for k in ("base E+L", "DA alone", "NE alone", "full E+L+DA+NE")}
    _strip(axs[0], groups, ["0.4", SIG_COLOR["da"], SIG_COLOR["ne"], "0.1"], "cross-validated R² of ME")
    axs[0].set_title(f"pair rule: {len(pr)} sessions (dots), {pr['subject'].nunique()} mice", fontsize=9)
    pm = m.xs(("pair", "DA+NE", target), level=("unit", "region", "target"))
    g, cols = {}, []
    for s, c in (("DA", SIG_COLOR["da"]), ("NE", SIG_COLOR["ne"])):
        for k in (f"{s} added to E+L", f"{s} added last"):
            g[k] = pm[f"R2cv: {k}"]
            g[f"{k}: null"] = pm[f"{k} null"]
            cols += [c, NULL_COLOR]
    _strip(axs[1], g, cols, "cross-validated R² of ME")
    axs[1].set_title(f"pair rule, {len(pm)} mice; grey: shifted-signal null", fontsize=9)
    g, cols = {}, []
    for region, s in (("latNAcc", "DA"), ("PL", "NE")):
        try:
            sm = m.xs(("site", region, target), level=("unit", "region", "target"))
        except KeyError:
            continue
        for k in (f"{s} alone", f"{s} added to E+L"):
            g[f"{s} ({len(sm)} mice): {k.split(' ', 1)[1]}"] = sm[f"R2cv: {k}"]
            cols.append(SIG_COLOR["da" if s == "DA" else "ne"])
    _strip(axs[2], g, cols, "cross-validated R² of ME")
    axs[2].set_title("site rule (each signal on its own sessions)", fontsize=9)
    fig.tight_layout()
    return fig


def plot_reverse_window(tables, ax=None, target="ME"):
    """A-3 x A-4: ME's R² gained by adding DA or NE to licks (between trials) or to licks / events + licks (in
    trial), fit between trials or in trial and scored on each set. Mouse means ± SEM; filled R², open offset-free."""
    wm = tables["_reverse_window_mouse"].xs(target, level="target")
    fig, axs = _axes(ax, 3, (6.0, 3.8))
    for a, s in zip(axs[:2], ("DA", "NE")):
        _cells(a, lambda f, t, c: wm.xs((f, t), level=("fit", "test"))[f"{s} increment" + ("" if c == "r2" else " (offset-free)")],
               ylabel=f"R² of ME gained by {s}")
        a.set_title(f"{s} added (pair rule, {wm.xs(('between', 'between'), level=('fit', 'test')).shape[0]} mice)", fontsize=9)
    _cells(axs[2], lambda f, t, c: wm.xs((f, t), level=("fit", "test"))["base" + ("" if c == "r2" else " (offset-free)")],
           ylabel="R² of ME, base (licks / events + licks)")
    axs[2].set_title("base model", fontsize=9)
    lo = np.nanmin(wm.filter(like="base").to_numpy(float))
    if lo < -1.0:
        axs[2].set_ylim(-1.0, None)
        axs[2].annotate(f"axis cut at −1 (lowest mouse {lo:.2f})", (0.01, 0.01), xycoords="axes fraction", fontsize=6)
    fig.tight_layout()
    return fig


FIGURES = {
    "example": ("variance", plot_example), "variance": ("variance", plot_variance),
    "kernels": ("variance", plot_kernels), "covariance": ("covariance", plot_covariance),
    "residual_r": ("covariance", plot_residual_r), "timescales": ("covariance", plot_timescales),
    "timescales_slow_supp": ("covariance", plot_slow_band_supp),
    "between_trial_kernel": ("kernel", plot_between_trial_kernel), "kernel_r2": ("kernel", plot_kernel_r2),
    "kernel_fit_sets": ("kernel", plot_kernel_fit_sets),
    "sensitivity": ("sensitivity", plot_sensitivity), "supporting": ("supporting", plot_supporting),
    "iti_onsets": ("supporting", plot_iti), "effectors": ("effectors", plot_effectors),
    "kernel_window": ("kernel_window", plot_kernel_window),
    "kernel_window_shapes": ("kernel_window", plot_kernel_window_shapes),
    "reverse_example": ("reverse", plot_reverse_example), "reverse_r2": ("reverse", plot_reverse_r2),
    "reverse_window": ("reverse", plot_reverse_window),
}


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def _to_disk(v):
    if isinstance(v, pd.DataFrame):
        v = v.copy()
        for c in v.columns:
            if v[c].dtype == object and v[c].map(lambda x: isinstance(x, np.ndarray)).any():
                v[c] = v[c].map(lambda x: None if x is None else np.asarray(x).tolist())
    return v


def main(out_dir: str = OUT_DIR, settings: Settings = Settings(), data_dir: str = DATA_DIR,
         me_root: str = ME_ROOT, table_dir: str = TABLE_DIR, sections: Optional[Sequence[str]] = None,
         n_jobs: int = 4, sessions: Optional[Sequence[str]] = None, name: str = NAME,
         figures: bool = True, overwrite: bool = False) -> dict:
    """Run, then write ``<out_dir>/<name>/``: one CSV per table (array columns as JSON lists in
    ``.parquet`` instead), the PNGs and ``settings.json``. Refuses to write into a folder that already holds a
    stage output (``settings.json`` or a CSV) unless ``overwrite`` is True; the read-record cache is not an output."""
    matplotlib.use("Agg")
    out = os.path.join(out_dir, name)
    if not overwrite and os.path.isdir(out) and any(
            f == "settings.json" or f.endswith((".csv", ".parquet", ".png")) for f in os.listdir(out)):
        raise FileExistsError(f"{out} already holds stage outputs; pass overwrite=True (--overwrite) to replace them")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "settings.json"), "w") as fh:
        fh.write(settings.to_json())
    res = run(settings, data_dir, me_root, table_dir, sections, n_jobs, sessions,
              cache_dir=os.path.join(out_dir, name, "cache"))
    for k, v in res.items():
        if k.startswith("_") or not isinstance(v, pd.DataFrame):
            continue
        v = _to_disk(v)
        if any(v[c].map(lambda x: isinstance(x, list)).any() for c in v.columns if v[c].dtype == object):
            v.to_parquet(os.path.join(out, f"{k}.parquet"))
        else:
            v.to_csv(os.path.join(out, f"{k}.csv"), index=isinstance(v.index, pd.MultiIndex))
    for k in ("_variance_mouse", "_kernel_mouse", "_fitset_mouse", "_window_mouse", "_reverse_mouse",
              "_reverse_window_mouse", "_reverse_fairness_mouse"):
        if k in res:
            res[k].to_csv(os.path.join(out, f"{k[1:]}.csv"))
    if figures:
        secs = list(DEFAULT_SECTIONS) if sections is None else list(sections)
        for fname, (sec, fn) in FIGURES.items():
            if sec not in secs:
                continue
            try:
                fig = fn(res)
            except KeyError as e:   # a table the figure needs was not run
                print(f"  figure {fname} skipped: {e!r}")
                continue
            fig.savefig(os.path.join(out, f"{fname}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
    print(res["counts"].to_string(index=False))
    return res


# Usage
# -----
# Command line (from code/dane):
#   python -m analysis.encoding_model                          # default settings, every section
#   python -m analysis.encoding_model --sections variance covariance --n-jobs 4
#   python -m analysis.encoding_model --legacy M-3 --name encoding_model_legacy_m3
#   python -m analysis.encoding_model --sessions 800886_2025-08-18 --name test
# Notebook:
#   (code/dane on sys.path; the module analysis/encoding_model.py imported as em)
#   res = em.run(em.Settings(), sections=["variance"])        # tables only, nothing written
#   fig = em.plot_variance(res)
#   res = em.main("/root/capsule/scratch/dane/reorg", em.LEGACY_M6, sections=["covariance"])
# Arguments:
#   --sections   any of variance, covariance, kernel, sensitivity, supporting, effectors, kernel_window,
#                reverse (default all of these), reverse_rigorous (on request only, needs --rigorous-null);
#                sensitivity and supporting need the site, pair and kernel fits, so they run those too
#   --legacy     M-3, M-6, M-9 or M-14 (the old module's choices; default: the agreed defaults)
#   --n-jobs     worker processes (<= 4 on the shared machine), --sessions ses_idx values to restrict to
#   --rigorous-null [N]  on request only, not part of a standard run: adds section reverse_rigorous, DA added last
#                and NE added last (pair rule, whole-session fit) against N circular shifts per session (default
#                200; the standard reverse section uses rev_n_shift = 10 for every null). Tables reverse_rigorous,
#                reverse_rigorous_sessions. E.g.
#                python -m analysis.encoding_model --sections reverse_rigorous --rigorous-null --out-dir ... --n-jobs 12
#   --kernel-fit-set  default, clean, gap_4.5 or less_data: the between-trial fit set (KERNEL_FIT_SETS)
#   --data-dir / --me-root / --out-dir as the constants above; --name the output folder name
#   --overwrite  needed to write into an existing <out-dir>/<name>/ with outputs (the default out-dir is the stage's
#                stored folder, /root/capsule/scratch/dane/reorg/encoding_model/: a run without --out-dir and
#                without --overwrite stops before computing anything)
# Output: <out-dir>/<name>/ (default /root/capsule/scratch/dane/reorg/encoding_model/): one CSV (or parquet
# for tables with array columns) per table of run(), counts.csv, the PNGs of FIGURES, settings.json,
# and cache/ with the read session records.
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Stage 3: encoding model (task events, licks, ME)")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--sections", nargs="*", default=None, choices=list(SECTIONS))
    p.add_argument("--legacy", default=None, choices=list(LEGACY))
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--sessions", nargs="*", default=None)
    p.add_argument("--name", default=NAME)
    p.add_argument("--kernel-fit-set", default=None, choices=list(KERNEL_FIT_SETS))
    p.add_argument("--overwrite", action="store_true", help="replace the outputs in an existing <out-dir>/<name>/")
    p.add_argument("--rigorous-null", nargs="?", type=int, const=200, default=0, metavar="N_SHIFTS",
                   help="on request only: add section reverse_rigorous (DA / NE added last against N_SHIFTS shifts, "
                        "default 200)")
    a = p.parse_args()
    st_ = LEGACY[a.legacy] if a.legacy else Settings()
    if a.kernel_fit_set:
        st_ = dataclasses.replace(st_, kernel_fit_set=a.kernel_fit_set)
    if a.rigorous_null:
        st_ = dataclasses.replace(st_, rev_n_shift_last=a.rigorous_null)
        a.sections = list(a.sections or DEFAULT_SECTIONS)
        if "reverse_rigorous" not in a.sections:
            a.sections.append("reverse_rigorous")
    main(a.out_dir, st_, a.data_dir, a.me_root, TABLE_DIR, a.sections, a.n_jobs, a.sessions, a.name,
         overwrite=a.overwrite)
