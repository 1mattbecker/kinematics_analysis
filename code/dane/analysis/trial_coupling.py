"""Stage 5: do DA and NE co-vary, trial by trial, beyond what task and movement predict?

DA is dLight in lateral nucleus accumbens (latNAcc), NE is GCaMP in LC axons in prelimbic cortex (PL), movement
is video motion energy (ME, bottom camera, whole frame, SDs above the session floor) and lick counts. The unit
is one DA-NE pair: a session with DA and NE recorded on the same side (pair rule, :mod:`shared.pairs`). The
quantity is the within-session, within-outcome correlation of DA's and NE's response sizes across trials.

This entry point replaces two analyses that asked the same question with different windows and covariates:
``rpe_coding`` sections 3-5 (M-7: ``tuning``, ``trial_coupling``, ``coupling_controls``, ``baselines``; table
path ``pair_wide``) and the ``fip_15`` coupling steps (``task_coupling``, ``task_coupling_timing``). Both are one
engine here (:func:`coupling_sessions`): for every pair session, measure, window, baseline convention, outcome
split, covariate set and detrend window, the correlation without and with the covariates on the same trials.

Sections (``SECTIONS``; status in brackets)
-------------------------------------------
``raw``          [primary]     DA against NE response size in one session per mouse; the per-session
                               within-outcome correlation, its distribution.
``triple``       [primary]     the within-outcome correlation of the pre-cue levels, of the raw post-outcome
                               levels and of the changes (post - pre), and with each signal's own pre-cue level
                               partialled out; the exact split of the change correlation into
                               post x post - post x pre - pre x post + pre x pre terms.
``removal``      [primary]     the correlation given movement (ME post level + ME pre-cue level; licks), RT,
                               RPE, position in session (drift), each alone and together, as the share removed,
                               on identical trials; bootstrap over mice.
``windows``      [primary]     the same in every window: 0-2 s (primary), 0-0.5 and 0.5-2 s (its split), 0.33-1,
                               0.33-1.5 s and the data-driven window (sensitivity).
``sensitivity``  [sensitivity] RT in the nuisance set; ME as one "change" covariate (legacy) and as the post level
                               alone (fip_15); slow drift removed (50-trial running median); side camera.
``timing``       [supporting]  DA reward-peak / dip time against NE's peak time (fip_15 step 2), the go-cue and
                               choice-lick peak latencies (step 1) and what the go-cue latency measures.
``precue``       [supporting]  pre-cue level coupling trial by trial, given value and position, and over 20-trial
                               means; pre-cue level against Q_sum (M-7 section 5).
``tuning``       [supporting]  DA's against NE's outcome and RPE coefficients (M-7 section 3).
``all_trials``   [supporting]  the coupling over all trials, and given outcome (+ RPE, + movement) (M-7 section 4
                               residual; fip_15 step 1 "outcome" sets).
``covariates``   [supporting]  within-outcome correlations among DA, NE, ME and licks (the suppression effect).

Data and selection
------------------
Per-trial values come from the S-4 trial table (:mod:`shared.trial_table`, read only): window means of the
z-scored dF/F (20 Hz, 3 Hz zero-phase low-pass upstream) after the outcome (= the choice lick), raw
(``post``) and minus the pre-cue level (``change``; pre-cue level = mean over -1-0 s before the go cue); ME on
``floor_sd``; lick counts per window (40 ms refractory filter). Timing reads the session grid
(:mod:`shared.fip_sessions`, stored rows, every channel of the session). Pair rule: same-side latNAcc DA + PL NE,
one side per mouse, >= 3 sessions. Pooling: session -> mouse (one pair per mouse) -> Wilcoxon over mice; mice
positive. Default trial set (``row_rule="analysis"``): kept trials (responded, no auto water, not the trial after
it), ``poor_model_fit`` sessions out, RPE present, no flat-RPE session, DA and NE pre-cue and every window value
finite, bottom-camera ME usable with every window value finite, lick counts finite. Every covariate set of a
group is fit on the same trials. ``counts`` has n at every filter.

``LEGACY_M7``, ``LEGACY_FIP15`` and ``LEGACY_FIP15_STEP2`` reproduce the old modules (equivalence:
``docs/dane_reorg/equiv_trial_coupling.py``). Results: ``docs/dane_results/stage5_trial_coupling.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from shared import paths as _paths
from shared import config as cfg
from shared import fip_sessions as fsn
from shared import stats as st
from shared import style as sty
from shared import task_model as tm
from shared import trial_table as s4
from shared.pairs import pair_filter
from shared.selection import session_table_from_asset
from shared.signal import running_median_detrend

__all__ = ["Settings", "LEGACY_M7", "LEGACY_FIP15", "LEGACY_FIP15_STEP2", "LEGACY", "SECTIONS", "run", "main",
           "build_pair_trials", "coupling_sessions", "summarize", "shared_fraction", "triple_decomposition",
           "tuning", "baselines", "latency_vs_rt", "outcome_timing", "covariate_correlations",
           "plot_raw", "plot_triple", "plot_removal", "plot_windows", "plot_sensitivity", "plot_timing",
           "plot_precue", "plot_tuning", "plot_all_trials", "plot_covariates"]

NAME = "trial_coupling"
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = s4.TABLE_DIR
OUT_DIR = _paths.REORG
POOR_FIT_FALLBACK = DATA_DIR

SECTIONS = {
    "raw": "primary",
    "triple": "primary",
    "removal": "primary",
    "windows": "primary",
    "sensitivity": "sensitivity",
    "timing": "supporting",
    "precue": "supporting",
    "tuning": "supporting",
    "all_trials": "supporting",
    "covariates": "supporting",
}
ENGINE_SECTIONS = {"raw", "removal", "windows", "sensitivity", "timing", "all_trials"}

ALL_WINDOWS = ("full_0_2", "early_0_0.5", "late_0.5_2", "rachel_0.33_1", "rachel_0.33_1.5", "data_A")
WINDOW_LABEL = {"full_0_2": "0–2 s", "early_0_0.5": "0–0.5 s", "late_0.5_2": "0.5–2 s",
                "rachel_0.33_1": "0.33–1 s", "rachel_0.33_1.5": "0.33–1.5 s", "data_A": "data-driven"}
CONV_LABEL = {"pre": "pre-cue level", "post": "post-outcome level", "change": "change (post − pre)",
              "post_adj": "post, own pre-cue partialled", "timing": "timing"}

# generic covariate names -> trial columns (``{w}`` = the measure's window)
COV_COLUMNS = {
    "me_post": "me_{w}", "me_pre": "me_pre", "me_change": "me_{w}_change", "licks": "licks_{w}",
    "mes_post": "mes_{w}", "mes_pre": "mes_pre", "rt": "rt", "rpe": "RPE_earned", "trial_frac": "trial_frac",
    "outcome": "rew", "rpe_x_rew": "rpe_x_rew", "rpe_x_unrew": "rpe_x_unrew", "da_pre": "da_pre", "ne_pre": "ne_pre",
}
ME_COVS = {"me_post", "me_pre", "me_change"}
SIDE_COVS = {"mes_post", "mes_pre"}
OUTCOMES = ("rewarded", "unrewarded")
SPLITS3 = ("total", "rewarded", "unrewarded")
RPE_COVS = ("outcome", "rpe_x_rew", "rpe_x_unrew")


def _cs(name, covs, splits=None, detrends=None, timing=True):
    """One covariate set: ``(name, covs, splits or None = the group's, detrends or None = (0,), timing)``;
    ``timing`` = also fit to the timing measures."""
    return (name, tuple(covs), None if splits is None else tuple(splits),
            None if detrends is None else tuple(detrends), timing)


# the agreed covariate sets (2026-12-10): ME as two terms, licks, RT, RPE, drift, together without and with RT
MOVE = ("me_post", "me_pre", "licks")
DEFAULT_GROUPS = (
    ("removal", True, (
        _cs("none", (), detrends=(0, 50)),
        _cs("me", ("me_post", "me_pre"), timing=False),
        _cs("licks", ("licks",), timing=False),
        _cs("movement", MOVE, detrends=(0, 50)),
        _cs("rt", ("rt",)),
        _cs("rpe", ("rpe",)),
        _cs("drift", ("trial_frac",)),
        _cs("together", MOVE + ("rpe", "trial_frac"), detrends=(0, 50)),
        _cs("together_rt", MOVE + ("rpe", "trial_frac", "rt")),
        # sensitivity: the legacy ME measures
        _cs("me_change", ("me_change",), timing=False),
        _cs("me_change_licks", ("me_change", "licks"), timing=False),
        _cs("me_level", ("me_post",), timing=False),
        _cs("me_level_licks", ("me_post", "licks"), timing=False),
        _cs("me_pre_only", ("me_pre",), timing=False),
    )),
    ("side_camera", True, (
        _cs("none", (), timing=False),
        _cs("me", ("mes_post", "mes_pre"), timing=False),
        _cs("movement", ("mes_post", "mes_pre", "licks"), timing=False),
    )),
    ("all_trials", True, (
        _cs("none", (), splits=("total",), timing=False),
        _cs("outcome", ("outcome",), splits=("total",), timing=False),
        _cs("outcome_rpe", RPE_COVS, splits=("total",), timing=False),
        _cs("outcome_movement", ("outcome",) + MOVE, splits=("total",), timing=False),
        _cs("outcome_rpe_movement", RPE_COVS + MOVE, splits=("total",), timing=False),
    )),
)


# --------------------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """Every analytic choice of stage 5. ``LEGACY_*`` reproduce the old modules."""

    # --- selection and trials ---
    pair_min_sessions: int = 3               #: pair rule: same-side DA + NE sessions a mouse needs
    row_rule: str = "analysis"               #: "analysis" (default), "m7" (rpe_coding table path), "kept" (fip_15)
    drop_poor_fit: bool = True               #: poor_model_fit sessions out (row rules "analysis", "m7")
    min_rpe_sd: float = 0.05                 #: sessions with a flatter within-outcome RPE are out ("analysis", "m7")
    windows: Tuple[str, ...] = ALL_WINDOWS   #: S-4 windows, s from the outcome; the first is primary
    data_a_licks: str = "licks_data_A_ME_bottom"   #: lick count used with the data-driven window
    # --- the engine ---
    conventions: Tuple[str, ...] = ("pre", "post", "change", "post_adj")   #: of the size measures
    groups: tuple = DEFAULT_GROUPS           #: (group, same_rows, covariate sets) (``_cs``)
    splits: Tuple[str, ...] = OUTCOMES       #: default splits of a covariate set
    min_n: int = 11                          #: trials a session needs in a split
    min_n_add_k: bool = True                 #: ... plus one per covariate (fip_15); False = M-7's rule
    me_mask: bool = True                     #: ME sets use only trials with usable bottom ME (fip_15's me_usable)
    rpe_drop_poor_fit: bool = True           #: RPE sets drop poor_model_fit sessions (fip_15 step 2)
    timing_measures: Tuple[str, ...] = ("lat_out", "lat_fall")  #: of lat_cue, lat_choice, lat_out, lat_fall
    lat_cov_window: str = "full_0_2"         #: covariate window of the timing measures
    # --- summaries ---
    n_boot: int = 2000                       #: bootstrap over mice for the share removed
    seed: int = 0
    # --- timing (fip_15 steps 1-2) ---
    fs: float = 20.0
    latency_win: Tuple[float, float] = (0.0, 1.5)       #: go-cue peak search, s from the go cue (end excluded)
    choice_lat_win: Tuple[float, float] = (0.0, 1.5)    #: NE / choice-lick peak search, s from the choice lick
    min_peak_z: float = 1.0                  #: peak - pre-cue level a latency needs
    peri_lags: Tuple[float, float] = (-0.5, 2.0)        #: peri-choice traces, s (end excluded)
    reward_peak_win: Tuple[float, float] = (0.2, 1.0)   #: DA reward peak, rewarded trials
    dip_win: Tuple[float, float] = (0.2, 1.2)           #: DA dip, unrewarded trials
    dip_min_depth: float = 0.5               #: dip minimum this far below the pre-cue level
    fall_win: Tuple[float, float] = (0.1, 1.5)          #: DA dip onset (sensitivity)
    slope_max_rt: float = 1.0                #: latency-on-RT slope uses RT below this
    cue_mode_cut: float = 0.15               #: DA go-cue peak < this after the choice lick = cue mode
    # --- supporting ---
    tuning_nuisance: Tuple[str, ...] = ("trial_frac",)   #: nuisance of the RPE fits behind ``tuning``
    bl_window: int = 20                      #: running mean of the pre-cue levels, trials
    n_q_bins: int = 5
    example_n: int = 1                       #: example sessions per mouse in ``raw`` (most trials)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1)

    @property
    def primary(self) -> str:
        return self.windows[0]


#: rpe_coding sections 3-5, table path (step 2): change values, 6 windows, M-7's rows, pooled residual
LEGACY_M7 = Settings(
    row_rule="m7", conventions=("change",), splits=SPLITS3, min_n_add_k=False, me_mask=False,
    rpe_drop_poor_fit=False, timing_measures=(), tuning_nuisance=("rt", "trial_frac"),
    windows=("early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1", "rachel_0.33_1.5", "data_A"),
    groups=(
        ("coupling", False, (
            _cs("none", (), splits=SPLITS3),
            _cs("residual", RPE_COVS, splits=("total",)),
        )),
        ("controls", True, (
            _cs("outcome + RPE", RPE_COVS, splits=("total",)),
            _cs("+ response time", RPE_COVS + ("rt",), splits=("total",)),
            _cs("+ trial position", RPE_COVS + ("trial_frac",), splits=("total",)),
            _cs("+ both baselines", RPE_COVS + ("da_pre", "ne_pre"), splits=("total",)),
        )),
    ))

_W4 = ("rachel_0.33_1", "early_0_0.5", "late_0.5_2", "full_0_2")
#: task_coupling (fip_15 coupling step 1): kept trials, raw ME level, latencies from the go cue and choice lick
LEGACY_FIP15 = Settings(
    row_rule="kept", conventions=("change",), windows=_W4, splits=SPLITS3, rpe_drop_poor_fit=False,
    timing_measures=("lat_cue", "lat_choice"), tuning_nuisance=("rt", "trial_frac"),
    groups=(
        ("coupling", False, (
            _cs("none", ()),
            _cs("rt", ("rt",)), _cs("licks", ("licks",)), _cs("me", ("me_post",)),
            _cs("behaviour", ("rt", "licks", "me_post")),
            _cs("rpe", ("rpe",), splits=OUTCOMES), _cs("all", ("rt", "licks", "me_post", "rpe"), splits=OUTCOMES),
            _cs("outcome", ("outcome",), splits=("total",)),
            _cs("outcome_behaviour", ("outcome", "rt", "licks", "me_post"), splits=("total",)),
        )),
    ))

#: task_coupling_timing (fip_15 coupling step 2): within outcome, detrended, reward peak / dip timing
LEGACY_FIP15_STEP2 = Settings(
    row_rule="kept", conventions=("change",), windows=_W4, splits=OUTCOMES,
    timing_measures=("lat_out", "lat_fall"), tuning_nuisance=("rt", "trial_frac"),
    groups=(
        ("coupling", False, (
            _cs("none", (), detrends=(0, 50, 20)),
            _cs("me_win", ("me_post",), detrends=(0, 50)),
            _cs("licks", ("licks",), detrends=(0, 50)),
            _cs("movement", ("me_post", "licks"), detrends=(0, 50, 20)),
            _cs("rt", ("rt",), detrends=(0, 50)),
            _cs("rpe", ("rpe",), detrends=(0, 50)),
            _cs("movement_rpe", ("me_post", "licks", "rpe"), detrends=(0, 50)),
            _cs("movement_rt_rpe", ("me_post", "licks", "rt", "rpe"), detrends=(0, 50)),
            _cs("me_pre", ("me_pre",), detrends=(0, 50)),
            _cs("me_both", ("me_post", "me_pre"), detrends=(0, 50)),
        )),
    ))

LEGACY = {"m7": LEGACY_M7, "fip15": LEGACY_FIP15, "fip15_step2": LEGACY_FIP15_STEP2}

# ---- labels and colours (signal colours from shared.style, as stage 1) ----
DA_COLOR = sty.region_color["latNAcc"]
NE_COLOR = sty.region_color["PL"]
ME_COLOR = "0.25"
OUT_COLOR = {"rewarded": "#E69F00", "unrewarded": "#9b9b9b", "total": "k"}
SET_LABEL = {"none": "none", "me": "ME (post + pre-cue)", "licks": "licks", "movement": "ME + licks",
             "rt": "RT", "rpe": "RPE", "drift": "position in session", "together": "all, no RT",
             "together_rt": "all + RT", "me_change": "ME change (1 term)", "me_change_licks": "ME change + licks",
             "me_level": "ME post level only", "me_level_licks": "ME post level + licks",
             "me_pre_only": "ME pre-cue only", "outcome": "outcome", "outcome_rpe": "outcome + RPE",
             "outcome_movement": "outcome + ME + licks", "outcome_rpe_movement": "outcome + RPE + ME + licks"}
PRIMARY_SETS = ("me", "licks", "movement", "rt", "rpe", "drift", "together", "together_rt")


def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def _quiet():
    ctx = warnings.catch_warnings()
    ctx.__enter__()
    for msg in ("Mean of empty slice", "Degrees of freedom <= 0", "Sample size too small", "Exact p-value",
                "invalid value encountered", "An input array is constant"):
        warnings.filterwarnings("ignore", message=msg)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    return ctx


class Counts:
    """n at every filter: section, step, sessions, mice, trials."""

    def __init__(self):
        self.rows = []

    def add(self, section, step, d=None, sessions=np.nan, mice=np.nan, trials=np.nan):
        if d is not None:
            sessions, mice, trials = d["session"].nunique(), d["subject"].nunique(), len(d)
        self.rows.append(dict(section=section, step=step, sessions=sessions, mice=mice, trials=trials))

    def frame(self):
        return pd.DataFrame(self.rows, columns=["section", "step", "sessions", "mice", "trials"])


# ======================================================================================
# selection and the per-trial pair table
# ======================================================================================
def poor_fit_sessions(roots, fallback=POOR_FIT_FALLBACK):
    """Sessions flagged ``poor_model_fit`` in ``df_sess_<subject>.csv`` of ``roots`` (else of ``fallback``);
    a session counts as flagged if any of its rows is True (moved from ``rpe_coding.poor_fit_sessions``)."""
    for src in (_roots(roots), [fallback] if fallback else []):
        files = [os.path.join(r, f) for r in src if os.path.isdir(r)
                 for f in sorted(os.listdir(r)) if f.startswith("df_sess_") and f.endswith(".csv")]
        tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit")) for f in files]
        tabs = [t for t in tabs if "poor_model_fit" in t]
        if tabs:
            d = pd.concat(tabs, ignore_index=True)
            flag = d.groupby("ses_idx")["poor_model_fit"].apply(lambda x: bool(x.fillna(False).astype(bool).any()))
            return set(flag.index[flag])
    return set()


def select_pairs(table, settings, subjects=None, counts=None):
    """Pair rule on the session table. Returns ``(roles, animals)``: ``{ses_idx: (da, ne, side)}``."""
    counts = Counts() if counts is None else counts
    counts.add("selection", "session table", sessions=table["ses_idx"].nunique(), mice=table["subject_id"].nunique())
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
        counts.add("selection", "subjects requested", sessions=table["ses_idx"].nunique(),
                   mice=table["subject_id"].nunique())
    kept, animals = pair_filter(table, settings.pair_min_sessions)
    counts.add("selection", "same-side DA + NE pairs (session x side)", sessions=int(animals[["L", "R"]].sum().sum()),
               mice=len(animals))
    for subj, r in animals[~animals["kept"]].iterrows():
        counts.add("selection", f"  mouse {subj} dropped: {r['n_used']} pair sessions < {settings.pair_min_sessions}",
                   sessions=int(r["n_used"]), mice=1)
    counts.add("selection", f"pair rule: one side per mouse, >= {settings.pair_min_sessions} sessions",
               sessions=len(kept), mice=kept["subject_id"].nunique())
    roles = {s: (cfg.fip_key(d), cfg.fip_key(n), side)
             for s, d, n, side in zip(kept["ses_idx"], kept["da"], kept["ne"], kept["side"])}
    return roles, animals


def build_pair_trials(roles, table_dir=TABLE_DIR, settings=Settings(), poor_fit=(), counts=None):
    """One row per kept trial of every pair session (no other filter): behaviour, DA / NE pre-cue level and window
    values (``<sig>_<w>`` = change, ``<sig>_<w>_post`` = raw level), bottom ME (``me_<w>`` raw level, ``me_pre``,
    ``me_<w>_change``), side ME (``mes_*``), lick counts, ``trial_frac`` (position over every trial of the
    session), ``poor_fit``, ``flat_rpe``, ``me_usable`` (fip_15's rule), ``mes_usable``."""
    counts = Counts() if counts is None else counts
    trials, signals = s4.load(table_dir)
    trials = trials.sort_values(["ses_idx", "trial"]).reset_index(drop=True)
    k = trials.groupby("ses_idx").cumcount()
    n = trials.groupby("ses_idx")["trial"].transform("size")
    trials["trial_frac"] = k / np.maximum(n - 1, 1)
    trials = trials.rename(columns={"ses_idx": "session"})
    trials["subject"] = trials["subject"].astype(str)
    signals = signals.rename(columns={"ses_idx": "session"})
    t = trials[trials["session"].isin(roles)]
    counts.add("trials", "S-4 trials of the pair sessions", t)
    t = t[t["kept"]].copy()
    counts.add("trials", "kept (responded, no auto water, not the trial after it)", t)
    windows = list(dict.fromkeys(list(settings.windows) + list(ALL_WINDOWS)))
    t["side"] = t["session"].map({s: r[2] for s, r in roles.items()})
    sig_rows = []
    for sig, idx in (("da", 0), ("ne", 1)):
        keep = pd.DataFrame([(s, r[idx]) for s, r in roles.items()], columns=["session", "signal"])
        v = signals.merge(keep, on=["session", "signal"])
        v = v[["session", "trial", "baseline_precue"] + windows + [f"{w}_bs" for w in windows]]
        v.columns = (["session", "trial", f"{sig}_pre"] + [f"{sig}_{w}_post" for w in windows]
                     + [f"{sig}_{w}" for w in windows])
        sig_rows.append(v)
    for trace, pfx in (("ME_bottom", "me"), ("ME_side", "mes")):
        v = signals[(signals["signal"] == trace) & signals["session"].isin(roles)]
        v = v[["session", "trial", "baseline_precue"] + windows + [f"{w}_bs" for w in windows]]
        v.columns = (["session", "trial", f"{pfx}_pre"] + [f"{pfx}_{w}" for w in windows]
                     + [f"{pfx}_{w}_change" for w in windows])
        sig_rows.append(v)
    for v in sig_rows:
        t = t.merge(v, on=["session", "trial"], how="left")
    t["licks_data_A"] = t[settings.data_a_licks]
    t["rew"] = t["rewarded"].astype(float)
    t["rpe_x_rew"] = t["RPE_earned"] * t["rewarded"]
    t["rpe_x_unrew"] = t["RPE_earned"] * (~t["rewarded"])
    t["poor_fit"] = t["session"].isin(set(poor_fit))
    r = t[t["RPE_earned"].notna() & ~t["poor_fit"]]
    sd = r.groupby(["session", "rewarded"])["RPE_earned"].std().unstack().min(axis=1)
    t["flat_rpe"] = t["session"].isin(set(sd.index[sd < settings.min_rpe_sd]))
    t["me_usable"] = t["me_bottom_ok"].fillna(False).astype(bool) & t["me_rachel_0.33_1"].notna()
    t["mes_usable"] = t["me_side_ok"].fillna(False).astype(bool) & t["mes_rachel_0.33_1"].notna()
    return t.sort_values(["session", "trial"]).reset_index(drop=True)


def select_rows(T, settings, counts=None, section="trials"):
    """The trial set of ``settings.row_rule``, with n at every step."""
    counts = Counts() if counts is None else counts
    rule = settings.row_rule
    d = T
    if rule == "kept":
        return d.copy()
    if rule not in ("analysis", "m7"):
        raise ValueError(f"unknown row_rule {rule!r}")
    if settings.drop_poor_fit:
        bad = d["poor_fit"]
        counts.add(section, f"  poor_model_fit sessions out ({d.loc[bad, 'session'].nunique()})", d[~bad])
        d = d[~bad]
    d = d[d["RPE_earned"].notna()]
    counts.add(section, "  RPE_earned present", d)
    d = d[~d["flat_rpe"]]
    counts.add(section, f"  no flat-RPE session (within-outcome SD < {settings.min_rpe_sd})", d)
    vals = ["da_pre", "ne_pre"] + [f"{s}_{w}" for s in ("da", "ne") for w in ALL_WINDOWS]
    d = d.dropna(subset=vals)
    counts.add(section, "  DA and NE pre-cue and every window value finite", d)
    if rule == "m7":
        return d.copy()
    d = d[d["me_bottom_ok"].fillna(False).astype(bool)]
    counts.add(section, "  bottom-camera ME usable (ME screen)", d)
    d = d.dropna(subset=["me_pre"] + [f"me_{w}" for w in ALL_WINDOWS])
    counts.add(section, "  ME pre-cue and every window value finite", d)
    d = d.dropna(subset=["rt"] + [f"licks_{w}" for w in ALL_WINDOWS])
    counts.add(section, "  RT and lick counts finite (= the analysis set)", d)
    for out in OUTCOMES:
        counts.add(section, f"    {out}", d[d["rewarded"] == (out == "rewarded")])
    return d.copy()


# ======================================================================================
# timing measures from the session grid (fip_15 steps 1-2)
# ======================================================================================
def _peak_latency(M, lags):
    """Per row: time of the maximum, the maximum, and whether it is on the first or last lag; rows with any
    non-finite value get NaN / NaN / False (moved from ``task_responses.peak_latency``)."""
    ok = np.isfinite(M).all(1)
    k = np.full(len(M), -1)
    k[ok] = np.argmax(M[ok], 1)
    lat = np.where(k >= 0, lags[np.clip(k, 0, None)], np.nan)
    peak = np.where(ok, np.nanmax(np.where(ok[:, None], M, 0), 1), np.nan) if len(M) else np.zeros(0)
    edge = (k == 0) | (k == len(lags) - 1)
    return lat, peak, edge


def _grid_chunk(args):
    """Worker: read a chunk of sessions (every channel, stored rows; as ``task_responses._load_chunk``) and
    return per session the go-cue and choice-lick peak latencies and the peri-choice traces of DA and NE."""
    rows, roots, jobs, s = args
    recs = fsn.load_sessions(rows, roots, fs=s["fs"], window="stored", me_root=None,
                             trial_cols=fsn.TRIAL_COLS, verbose=False)
    recs = {r["ses_idx"]: r for r in recs}
    fs = s["fs"]
    cue_lags = np.arange(s["latency_win"][0], s["latency_win"][1] - 1e-9, 1 / fs)
    ch_lags = np.arange(s["choice_lat_win"][0], s["choice_lat_win"][1] - 1e-9, 1 / fs)
    peri_lags = np.round(np.arange(s["peri_lags"][0], s["peri_lags"][1] - 1e-9, 1 / fs), 4)
    out = {}
    for ses, (chans, cue, choice, nxt) in jobs.items():
        rec = recs[ses]
        res = {}
        for sig, ch in zip(("da", "ne"), chans):
            x = np.asarray(rec["z"][ch], float)
            for lat, times, lags in (("cue", cue, cue_lags), ("choice", choice, ch_lags)):
                C = s4.peri(x, rec["t0"], rec["fs"], times, nxt, lags)
                res[f"{sig}_lat_{lat}"] = _peak_latency(C, lags)
            res[f"{sig}_peri"] = s4.peri(x, rec["t0"], rec["fs"], choice, nxt, peri_lags)
        out[ses] = res
    return out


def add_grid_timing(T, roles, table, data_dir, settings, n_jobs=4):
    """Adds ``<sig>_lat_<cue|choice>`` and ``<sig>_ok_<cue|choice>`` (peak - pre-cue >= ``min_peak_z``, not on an
    edge) to ``T`` (sorted by session, trial) and returns ``(T, P)``, ``P`` = peri-choice traces of DA and NE."""
    T = T.sort_values(["session", "trial"]).reset_index(drop=True)
    s = dataclasses.asdict(settings)
    ses = sorted(T["session"].unique())
    rows = table[table["ses_idx"].isin(ses)][["ses_idx", "subject_id", "channel"]]
    chunks = []
    for i in range(n_jobs):
        sub = ses[i::n_jobs]
        if not sub:
            continue
        jobs = {}
        for x in sub:
            g = T[T["session"] == x]
            jobs[x] = (roles[x][:2], g["go_cue"].to_numpy(), g["choice_time"].to_numpy(), g["next_cue"].to_numpy())
        chunks.append((rows[rows["ses_idx"].isin(sub)], _roots(data_dir), jobs, s))
    res = {}
    with ProcessPoolExecutor(min(n_jobs, len(chunks))) as ex:
        for part in ex.map(_grid_chunk, chunks):
            res.update(part)
    peri_lags = np.round(np.arange(settings.peri_lags[0], settings.peri_lags[1] - 1e-9, 1 / settings.fs), 4)
    P = {sig: np.full((len(T), len(peri_lags)), np.nan) for sig in ("da", "ne")}
    cols = {f"{sig}_{k}_{lat}": (np.full(len(T), np.nan) if k == "lat" else np.zeros(len(T), bool))
            for sig in ("da", "ne") for k in ("lat", "ok") for lat in ("cue", "choice")}
    for x, idx in T.groupby("session").indices.items():
        r = res[x]
        for sig in ("da", "ne"):
            P[sig][idx] = r[f"{sig}_peri"]
            pre = T[f"{sig}_pre"].to_numpy()[idx]
            for lat in ("cue", "choice"):
                lt, pk, edge = r[f"{sig}_lat_{lat}"]
                cols[f"{sig}_lat_{lat}"][idx] = lt
                cols[f"{sig}_ok_{lat}"][idx] = np.isfinite(lt) & ~edge & (pk - pre >= settings.min_peak_z)
    for c, v in cols.items():
        T[c] = v.astype(bool) if "_ok_" in c else v
    P["lags"] = peri_lags
    return T, P


def _search(M, lags, win, fn):
    """Time, value and edge flag of the max (``fn`` = argmax) or min of ``M`` in ``win`` (end excluded); rows with
    a non-finite sample in the window get NaN (moved from ``task_coupling_timing._search``)."""
    sel = (lags >= win[0] - 1e-9) & (lags < win[1] - 1e-9)
    L, W = lags[sel], M[:, sel]
    ok = np.isfinite(W).all(1)
    k = np.full(len(W), -1)
    k[ok] = fn(W[ok], 1)
    t = np.where(ok, L[np.clip(k, 0, None)], np.nan)
    v = np.where(ok, W[np.arange(len(W)), np.clip(k, 0, None)], np.nan)
    edge = ok & ((k == 0) | (k == len(L) - 1))
    return t, v, edge


def outcome_timing(T, P, settings):
    """DA reward-peak (rewarded) and dip (unrewarded) times, the dip onset, and the outcome-timing pair with NE's
    peak from the choice lick (moved from ``task_coupling_timing.outcome_timing``)."""
    T = T.copy()
    L = P["lags"]
    at_choice = P["da"][:, np.argmin(np.abs(L))]
    t, v, edge = _search(P["da"], L, settings.reward_peak_win, np.argmax)
    T["da_rew_peak_t"], T["da_rew_peak_v"], T["da_rew_peak_edge"] = t, v, edge
    T["da_ok_rew"] = T["rewarded"] & np.isfinite(t) & ~edge & (v - T["da_pre"].to_numpy() >= settings.min_peak_z)
    t, v, edge = _search(P["da"], L, settings.dip_win, np.argmin)
    T["da_dip_t"], T["da_dip_v"], T["da_dip_edge"] = t, v, edge
    T["da_at_choice"] = at_choice
    T["da_dip_depth"] = at_choice - v
    T["da_dip_below_pre"] = v - T["da_pre"].to_numpy()
    T["da_ok_dip"] = (~T["rewarded"]) & np.isfinite(t) & ~edge & (T["da_dip_below_pre"] <= -settings.dip_min_depth)
    sel = (L >= settings.fall_win[0] - 1e-9) & (L < settings.fall_win[1] - 1e-9)
    below = P["da"][:, sel] <= T["da_pre"].to_numpy()[:, None]
    k = np.where(below.any(1), below.argmax(1), -1)
    T["da_fall_t"] = np.where(k >= 0, L[sel][np.clip(k, 0, None)], np.nan)
    T["da_ok_fall"] = (~T["rewarded"]) & (k > 0)
    T["da_lat_out"] = np.where(T["rewarded"], T["da_rew_peak_t"], T["da_dip_t"])
    T["da_ok_out"] = T["da_ok_rew"] | T["da_ok_dip"]
    T["ne_lat_out"] = T["ne_lat_choice"]
    T["ne_ok_out"] = T["ne_ok_choice"]
    return T


def latency_vs_rt(T, settings):
    """Per session x signal x outcome: the go-cue latency against RT (OLS slope on RT < ``slope_max_rt``,
    Spearman rho), share of maxima before the choice lick, cue-mode share, medians (moved from
    ``task_coupling.latency_vs_rt``)."""
    def _slope(x, y):
        if len(x) < settings.min_n or np.ptp(x) == 0:
            return np.nan
        return float(np.polyfit(x, y, 1)[0])
    rows = []
    for (subj, ses), g in T.groupby(["subject", "session"]):
        for sig in ("da", "ne"):
            for out, m in (("rewarded", g["rewarded"]), ("unrewarded", ~g["rewarded"])):
                d = g[m & g[f"{sig}_ok_cue"]]
                s = d[d["rt"] < settings.slope_max_rt]
                dc = g[m & g[f"{sig}_ok_choice"]]
                rows.append(dict(
                    subject=subj, session=ses, sig=sig, outcome=out, n_trials=int(m.sum()),
                    n_cue=len(d), n_slope=len(s), n_choice=len(dc),
                    slope=_slope(s["rt"].to_numpy(), s[f"{sig}_lat_cue"].to_numpy()),
                    rho=(stats.spearmanr(s["rt"], s[f"{sig}_lat_cue"])[0] if len(s) >= settings.min_n else np.nan),
                    before_choice=(d[f"{sig}_lat_cue"] < d["rt"]).mean() if len(d) else np.nan,
                    cue_mode=(d[f"{sig}_lat_cue"] - d["rt"] < settings.cue_mode_cut).mean() if len(d) else np.nan,
                    med_lat_cue=d[f"{sig}_lat_cue"].median(), med_rt=d["rt"].median(),
                    med_lat_from_choice=(d[f"{sig}_lat_cue"] - d["rt"]).median(),
                    med_lat_choice=dc[f"{sig}_lat_choice"].median()))
    S = pd.DataFrame(rows)
    cols = ["slope", "rho", "before_choice", "cue_mode", "med_lat_cue", "med_rt", "med_lat_from_choice",
            "med_lat_choice"]
    A = S.groupby(["sig", "outcome", "subject"])[cols].mean().reset_index()
    rows = []
    for (sig, out), g in A.groupby(["sig", "outcome"]):
        r = dict(sig=sig, outcome=out, n_animals=len(g),
                 n_sessions=int(S[(S.sig == sig) & (S.outcome == out)]["slope"].notna().sum()))
        for c in cols:
            v = g[c].dropna()
            r[c] = v.mean()
            r[f"{c}_sem"] = v.std(ddof=1) / np.sqrt(len(v))
        v = g["slope"].dropna()
        r["slope_p_vs0"] = stats.wilcoxon(v).pvalue
        r["slope_p_vs1"] = stats.wilcoxon(v - 1).pvalue
        r["slope_animals_gt_0.5"] = f"{int((v > 0.5).sum())}/{len(v)}"
        rows.append(r)
    return S, A, pd.DataFrame(rows)


def timing_describe(T, settings):
    """The outcome-timing measures, raw: percentiles of the kept DA reward-peak, DA dip and NE peak times, and per
    mouse the slope of the time from the go cue on RT (1 = locked to the choice lick)."""
    rows = []
    specs = [("DA reward peak", "da_rew_peak_t", "da_ok_rew", True), ("DA dip", "da_dip_t", "da_ok_dip", False),
             ("NE peak, rewarded", "ne_lat_choice", "ne_ok_choice", True),
             ("NE peak, unrewarded", "ne_lat_choice", "ne_ok_choice", False)]
    for name, col, ok, rew in specs:
        d = T[T[ok] & (T["rewarded"] == rew)]
        q = np.nanpercentile(d[col], [10, 25, 50, 75, 90]) if len(d) else [np.nan] * 5
        sl = []
        for subj, g in d.groupby("subject"):
            per = [np.polyfit(h["rt"], h[col] + h["rt"], 1)[0] for _, h in g.groupby("session")
                   if len(h) >= settings.min_n and np.ptp(h["rt"]) > 0]
            sl.append(np.mean(per) if per else np.nan)
        sl = np.asarray(sl, float)
        rows.append(dict(measure=name, trials=len(d), sessions=d["session"].nunique(), mice=d["subject"].nunique(),
                         p10=q[0], p25=q[1], p50=q[2], p75=q[3], p90=q[4],
                         slope_from_cue_on_rt=np.nanmean(sl),
                         slope_sem=np.nanstd(sl, ddof=1) / np.sqrt(np.isfinite(sl).sum())))
    return pd.DataFrame(rows)


# ======================================================================================
# the engine: raw and partial correlation per session
# ======================================================================================
def _resid(y, X):
    X1 = np.column_stack([np.ones(len(y)), X]) if X.shape[1] else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return y - X1 @ beta


def _rank(c):
    return stats.rankdata(c)


def pcorr(M, k, rank=False, detrend=0, min_n=11, add_k=True, own=False):
    """Raw and partial correlation of the first two columns of ``M`` (trials x columns, trial order).

    Columns: ``x, y``, then ``k`` covariates, then (``own``) the pre-cue levels of ``x`` and of ``y``. Rows with a
    non-finite value are dropped; ``detrend`` (running-median window, 0 = none) is applied to every column, then
    ranks (``rank``; covariates too, as the old partial Spearman); fewer than ``min_n`` (+ ``k`` with ``add_k``)
    rows give NaN. ``raw`` = r(x, y) (``own``: of x and y each residualised on its own pre-cue level); ``partial``
    = after the ``k`` covariates as well (moved from ``task_coupling_timing._pcorr``). Returns (raw, partial, n).
    """
    d = M[np.isfinite(M).all(1)]
    if detrend and len(d):
        d = np.column_stack([running_median_detrend(d[:, j], detrend) for j in range(d.shape[1])])
        d = d[np.isfinite(d).all(1)]
    n = len(d)
    if n < min_n + (k if add_k else 0):
        return np.nan, np.nan, n
    if rank:
        d = np.column_stack([_rank(d[:, j]) for j in range(d.shape[1])])
    x, y = d[:, 0], d[:, 1]
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, n
    C = d[:, 2:2 + k]
    if own:
        px, py = d[:, 2 + k:3 + k], d[:, 3 + k:4 + k]
        x0, y0 = _resid(x, px), _resid(y, py)
        raw = np.corrcoef(x0, y0)[0, 1]
        if not k:
            return raw, raw, n
        rx, ry = _resid(x, np.column_stack([C, px])), _resid(y, np.column_stack([C, py]))
    else:
        raw = np.corrcoef(x, y)[0, 1]
        if not k:
            return raw, raw, n
        rx, ry = _resid(x, C), _resid(y, C)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return raw, np.nan, n
    return raw, float(np.corrcoef(rx, ry)[0, 1]), n


def _measures(settings):
    """(name, window, conventions, rank, validity columns, outcomes)."""
    m = [(f"size_{w}", w, settings.conventions, False, (), None) for w in settings.windows]
    lw = settings.lat_cov_window
    spec = {"lat_cue": (("da_ok_cue", "ne_ok_cue"), None), "lat_choice": (("da_ok_choice", "ne_ok_choice"), None),
            "lat_out": (("da_ok_out", "ne_ok_out"), None),
            "lat_fall": (("da_ok_fall", "ne_ok_choice"), ("unrewarded",))}
    for name in settings.timing_measures:
        ok, outs = spec[name]
        m.append((name, lw, ("timing",), True, ok, outs))
    return m


TIMING_XY = {"lat_cue": ("da_lat_cue", "ne_lat_cue"), "lat_choice": ("da_lat_choice", "ne_lat_choice"),
             "lat_out": ("da_lat_out", "ne_lat_out"), "lat_fall": ("da_fall_t", "ne_lat_choice")}


def _xy(measure, w, conv):
    if conv == "timing":
        return TIMING_XY[measure]
    if conv == "pre":
        return "da_pre", "ne_pre"
    if conv == "post" or conv == "post_adj":
        return f"da_{w}_post", f"ne_{w}_post"
    return f"da_{w}", f"ne_{w}"


def _cov_cols(covs, w):
    return [COV_COLUMNS[c].format(w=w) for c in covs]


def _session_job(args):
    """Worker: every coefficient of a chunk of sessions."""
    chunk, s = args
    settings = Settings(**{k: v for k, v in s.items()})
    rows = []
    for (subj, ses), g in chunk:
        rows += _session_rows(subj, ses, g, settings)
    return rows


def _session_rows(subj, ses, g, settings):
    rows = []
    for name, w, convs, rank, ok, outs in _measures(settings):
        gv = g[g[list(ok)].all(axis=1)] if ok else g
        for group, same_rows, sets in settings.groups:
            sets = [c for c in sets if (c[4] or name.startswith("size"))]
            if not sets:
                continue
            base = gv
            # on identical rows, every set of the group needs the trials of its largest set, so a session enters
            # all sets or none
            kmax = max(len(c[1]) for c in sets)
            if same_rows:
                union = list(dict.fromkeys(cc for c in sets for cc in c[1]))
                base = gv.dropna(subset=_cov_cols(union, w)) if union else gv
                if settings.me_mask and set(union) & ME_COVS:
                    base = base[base["me_usable"]]
                if set(union) & SIDE_COVS:
                    base = base[base["mes_usable"]]
                if settings.rpe_drop_poor_fit and "rpe" in union:
                    base = base[~base["poor_fit"]]
            for cs, covs, csplits, cdet, _ in sets:
                splits = csplits if csplits is not None else settings.splits
                detrends = cdet if cdet is not None else (0,)
                ccols = _cov_cols(covs, w)
                for split in splits:
                    if outs is not None and split not in outs:
                        continue
                    if split == "total":
                        d = base
                    else:
                        d = base[base["rewarded"] == (split == "rewarded")]
                    if not same_rows:
                        if settings.me_mask and set(covs) & ME_COVS:
                            d = d[d["me_usable"]]
                        if set(covs) & SIDE_COVS:
                            d = d[d["mes_usable"]]
                        if settings.rpe_drop_poor_fit and "rpe" in covs:
                            d = d[~d["poor_fit"]]
                    for conv in convs:
                        a, b = _xy(name, w, conv)
                        own = conv == "post_adj"
                        cols = [a, b] + ccols + (["da_pre", "ne_pre"] if own else [])
                        M = d[cols].to_numpy(float)
                        for dt in detrends:
                            if same_rows:
                                mn = settings.min_n + (kmax if settings.min_n_add_k else 0)
                                raw, part, n = pcorr(M, len(ccols), rank, dt, mn, False, own)
                            else:
                                raw, part, n = pcorr(M, len(ccols), rank, dt, settings.min_n, settings.min_n_add_k,
                                                     own)
                            rows.append(dict(subject=subj, session=ses, group=group, measure=name, window=w,
                                             conv=conv, split=split, covset=cs, detrend=dt, raw=raw,
                                             partial=part, n=n))
    return rows


def coupling_sessions(R, settings, n_jobs=4):
    """Per session x group x measure x convention x split x covariate set x detrend: ``raw`` and ``partial``
    correlation and the trials used (``n``). ``R`` = the trial set (sorted by session, trial)."""
    R = R.sort_values(["session", "trial"])
    groups = list(R.groupby(["subject", "session"]))
    s = dataclasses.asdict(settings)
    s["groups"] = settings.groups
    if n_jobs <= 1:
        rows = _session_job((groups, s))
    else:
        chunks = [(groups[i::n_jobs], s) for i in range(n_jobs) if groups[i::n_jobs]]
        rows = []
        with ProcessPoolExecutor(len(chunks)) as ex:
            for part in ex.map(_session_job, chunks):
                rows += part
    C = pd.DataFrame(rows)
    return C.sort_values(["subject", "session"], kind="stable").reset_index(drop=True)


KEYS = ["group", "measure", "conv", "split", "covset", "detrend"]


def summarize(C, keys=KEYS):
    """Mouse means of raw and partial (sessions with a finite partial); Wilcoxon over mice of each and of their
    difference; share remaining; mice > 0 (moved from ``task_coupling_timing.summarize``)."""
    C = C.dropna(subset=["partial"])
    A = C.groupby(keys + ["subject"]).agg(raw=("raw", "mean"), partial=("partial", "mean"), n=("n", "sum"),
                                          n_sessions=("session", "nunique")).reset_index()
    rows = []
    for key, g in A.groupby(keys):
        mr, pr, n = st.wilcoxon_animals(g["raw"])
        mp, pp, _ = st.wilcoxon_animals(g["partial"])
        diff = g["partial"] - g["raw"]
        pc = stats.wilcoxon(diff).pvalue if len(diff) > 1 and np.any(diff != 0) else np.nan
        rows.append(dict(zip(keys, key), n_mice=n, n_sessions=int(g["n_sessions"].sum()),
                         n_trials=int(g["n"].sum()), raw=mr, raw_p=pr, partial=mp, partial_p=pp,
                         raw_sem=g["raw"].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                         partial_sem=g["partial"].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                         remaining=mp / mr if mr else np.nan, p_change=pc,
                         mice_raw_pos=f"{int((g['raw'] > 0).sum())}/{n}",
                         mice_partial_pos=f"{int((g['partial'] > 0).sum())}/{n}"))
    S = pd.DataFrame(rows)
    if len(S):
        S["window"] = S["measure"].map(lambda m: m[5:] if m.startswith("size_") else "")
    return A, S


def shared_fraction(A, keys=KEYS, n_boot=2000, seed=0):
    """Share of the coupling the covariates remove, 1 - mean(partial) / mean(raw) over mice, with a 95 %
    bootstrap interval over mice (moved from ``task_coupling_timing.shared_fraction``)."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in A[A["covset"] != "none"].groupby(keys):
        r, p = g["raw"].to_numpy(), g["partial"].to_numpy()
        idx = rng.integers(0, len(g), (n_boot, len(g)))
        boot = 1 - p[idx].mean(1) / r[idx].mean(1)
        rows.append(dict(zip(keys, key), n_mice=len(g), raw=r.mean(), partial=p.mean(),
                         fraction=1 - p.mean() / r.mean(), ci_lo=np.percentile(boot, 2.5),
                         ci_hi=np.percentile(boot, 97.5)))
    F = pd.DataFrame(rows)
    if len(F):
        F["window"] = F["measure"].map(lambda m: m[5:] if m.startswith("size_") else "")
    return F


# ======================================================================================
# section 2: the pre / post / change triple, decomposed
# ======================================================================================
def triple_decomposition(R, settings):
    """Per session x window x outcome: r of the pre-cue levels, of the post levels, of the changes, of the post
    levels each residualised on its own pre-cue level, and the exact split of r(change):

        r_change = t_post_post - t_post_pre - t_pre_post + t_pre_pre,   t_ab = cov(DA_a, NE_b) / (sd ΔDA · sd ΔNE)

    (``t_post_pre`` = DA post with NE pre). ``t_pre_pre`` is what the co-varying pre-cue levels add to the change
    correlation."""
    rows = []
    for (subj, ses), g in R.groupby(["subject", "session"]):
        for out in OUTCOMES:
            h = g[g["rewarded"] == (out == "rewarded")]
            for w in settings.windows:
                M = h[[f"da_{w}_post", f"ne_{w}_post", "da_pre", "ne_pre"]].to_numpy(float)
                M = M[np.isfinite(M).all(1)]
                if len(M) < settings.min_n:
                    continue
                xp, yp, xq, yq = M.T
                dx, dy = xp - xq, yp - yq
                S = np.std(dx, ddof=1) * np.std(dy, ddof=1)

                def cv(a, b):
                    return np.cov(a, b, ddof=1)[0, 1] / S
                rx, ry = _resid(xp, xq[:, None]), _resid(yp, yq[:, None])
                rows.append(dict(subject=subj, session=ses, window=w, split=out, n=len(M),
                                 r_pre=np.corrcoef(xq, yq)[0, 1], r_post=np.corrcoef(xp, yp)[0, 1],
                                 r_change=np.corrcoef(dx, dy)[0, 1], r_post_adj=np.corrcoef(rx, ry)[0, 1],
                                 t_post_post=cv(xp, yp), t_post_pre=cv(xp, yq), t_pre_post=cv(xq, yp),
                                 t_pre_pre=cv(xq, yq),
                                 g_da=np.polyfit(xq, xp, 1)[0], g_ne=np.polyfit(yq, yp, 1)[0],
                                 sd_ratio_da=np.std(xq, ddof=1) / np.std(dx, ddof=1),
                                 sd_ratio_ne=np.std(yq, ddof=1) / np.std(dy, ddof=1)))
    D = pd.DataFrame(rows)
    cols = ["r_pre", "r_post", "r_change", "r_post_adj", "t_post_post", "t_post_pre", "t_pre_post", "t_pre_pre",
            "g_da", "g_ne", "sd_ratio_da", "sd_ratio_ne"]
    A = D.groupby(["window", "split", "subject"])[cols].mean().reset_index()
    rows = []
    for (w, out), g in A.groupby(["window", "split"]):
        for c in cols:
            m, p, n = st.wilcoxon_animals(g[c])
            rows.append(dict(window=w, split=out, term=c, mean=m, sem=g[c].std(ddof=1) / np.sqrt(n), p=p, n_mice=n,
                             n_pos=int((g[c] > 0).sum()),
                             n_sessions=int(D[(D.window == w) & (D.split == out)]["session"].nunique()),
                             n_trials=int(D[(D.window == w) & (D.split == out)]["n"].sum())))
    S = pd.DataFrame(rows)
    # share of the change correlation that is the pre x pre term, and change minus own-pre-partialled, per mouse
    A["pre_share"] = A["t_pre_pre"] / A["r_change"]
    A["change_minus_post_adj"] = A["r_change"] - A["r_post_adj"]
    return D, A, S


# ======================================================================================
# supporting: tuning (M-7 section 3), pre-cue levels (section 5), covariate correlations
# ======================================================================================
TERMS = ["reward", "rpe_rew", "rpe_unrew"]


def _corr(df, a, b, min_n=11):
    """Pearson r of two columns over complete rows (NaN below ``min_n`` rows); as ``rpe_coding._corr``."""
    d = df[[a, b]].dropna()
    if len(d) < min_n:
        return np.nan, np.nan
    res = stats.pearsonr(d[a], d[b])
    return float(res[0]), float(res[1])


def rpe_terms(R, windows, nuisance):
    """Outcome and RPE terms of DA and NE per session and window (``shared.task_model.fit_rpe_terms``; moved from
    ``rpe_coding.rpe_terms``)."""
    rows = []
    for (subj, sess), g in R.groupby(["subject", "session"]):
        for sig in ("da", "ne"):
            for w in windows:
                s = tm.fit_rpe_terms(g, f"{sig}_{w}", "RPE_earned", list(nuisance))
                rows.append(dict(subject=subj, session=sess, sig=sig, window=w, **s))
    return pd.DataFrame(rows)


def tuning(R, settings):
    """M-7 section 3: DA's vs NE's outcome and RPE coefficients: trial level (r of the two signals' outcome + RPE
    predictions within session), session level (Spearman, centred within mouse), mouse level (moved from
    ``rpe_coding.tuning``). Returns ``(trial_sessions, trial_animals, coef, summary)``."""
    windows = list(settings.windows)
    nuisance = list(settings.tuning_nuisance)
    rpe_sess = rpe_terms(R, windows, nuisance)
    coef = rpe_sess.pivot_table(index=["subject", "session", "window"], columns="sig", values=TERMS)
    rows = []
    for (subj, sess), g in R.groupby(["subject", "session"]):
        g = g.dropna(subset=nuisance)
        r = g["rewarded"].to_numpy(float)
        rpe = g["RPE_earned"].to_numpy(float)
        X = np.c_[r, rpe * r, rpe * (1 - r)]
        d = dict(subject=subj, session=sess)
        for w in windows:
            pred = {sig: X @ coef.loc[(subj, sess, w), [(t, sig) for t in TERMS]].to_numpy(float)
                    for sig in ("da", "ne")}
            d[w] = _corr(pd.DataFrame(pred), "da", "ne")[0]
        rows.append(d)
    trial_sess = pd.DataFrame(rows)
    trial_animal = st.animal_means(trial_sess, windows, by_session=False)
    coef_centred = coef - coef.groupby(level=["subject", "window"]).transform("mean")
    coef_animal = coef.groupby(level=["subject", "window"]).mean()
    rows = []
    for w in windows:
        m, p, n = st.wilcoxon_animals(trial_animal[w])
        rows.append(dict(window=w, level="trial", term="outcome + RPE fit", r=m, p=p, n=n))
        for level, tbl in (("session (within animal)", coef_centred), ("animal", coef_animal)):
            t = tbl.xs(w, level="window")
            for term in TERMS:
                rr, pp = stats.spearmanr(t[(term, "da")], t[(term, "ne")])
                rows.append(dict(window=w, level=level, term=term, r=rr, p=pp, n=len(t)))
    coef_flat = coef.copy()
    coef_flat.columns = [f"{t}_{s}" for t, s in coef_flat.columns]
    return trial_sess, trial_animal.reset_index(), coef_flat.reset_index(), pd.DataFrame(rows)


BL_COLS = ["da_value", "ne_value", "r_raw", "r_resid", "r_slow"]


def baselines(K, settings, counts=None):
    """M-7 section 5: pre-cue levels against ``Q_sum`` (Spearman) and the DA-NE pre-cue level r trial by trial,
    after ``Q_sum`` + position, and as a ``bl_window``-trial running mean, on every kept trial with both levels and
    ``Q_sum`` (moved from ``rpe_coding.baselines``). Returns ``(sessions, animals, summary, by_value)``."""
    counts = Counts() if counts is None else counts
    bl = K.dropna(subset=["da_pre", "ne_pre", "Q_sum"]).copy()
    counts.add("precue", "kept trials with both pre-cue levels and Q_sum", bl)
    W = settings.bl_window
    for sig in ("da", "ne"):
        bl[f"{sig}_pre_resid"] = tm.residualize(bl, f"{sig}_pre", ["Q_sum", "trial_frac"])
        bl[f"{sig}_pre_c"] = bl.groupby("session")[f"{sig}_pre"].transform(lambda x: x - x.mean())
        bl[f"{sig}_pre_slow"] = bl.groupby("session")[f"{sig}_pre_c"].transform(
            lambda x: x.rolling(W, center=True, min_periods=W // 2).mean())
    rows = []
    for (subj, sess), g in bl.groupby(["subject", "session"]):
        rows.append(dict(subject=subj, session=sess,
                         da_value=stats.spearmanr(g.da_pre, g.Q_sum)[0],
                         ne_value=stats.spearmanr(g.ne_pre, g.Q_sum)[0],
                         r_raw=_corr(g, "da_pre", "ne_pre")[0],
                         r_resid=_corr(g, "da_pre_resid", "ne_pre_resid")[0],
                         r_slow=_corr(g, "da_pre_slow", "ne_pre_slow")[0]))
    sess = pd.DataFrame(rows)
    animal = st.animal_means(sess, BL_COLS, by_session=False)
    rows = []
    for c in animal:
        m, p, n = st.wilcoxon_animals(animal[c])
        rows.append(dict(measure=c, mean=m, p=p, n_positive=int((animal[c] > 0).sum()), n=n))
    bl["q_bin"] = bl.groupby("session")["Q_sum"].transform(
        lambda x: pd.qcut(x.rank(method="first"), settings.n_q_bins, labels=False))
    by_value = bl.groupby(["subject", "session", "q_bin"])[["da_pre", "ne_pre"]].mean() \
                 .groupby(level=["subject", "q_bin"]).mean()
    return sess, animal.reset_index(), pd.DataFrame(rows), by_value.reset_index()


def covariate_correlations(R, settings, conv="change", me_mask=True):
    """Median over sessions of the within-outcome Pearson r between DA, NE, the window's ME level and lick count,
    per window (moved from ``task_coupling_timing.covariate_correlations``; ``conv`` picks DA / NE's values)."""
    rows = []
    for w in settings.windows:
        a, b = _xy(f"size_{w}", w, conv)
        cols = {a: "DA", b: "NE", f"me_{w}": "ME", f"licks_{w}": "licks"}
        for out in OUTCOMES:
            d = R[(R["rewarded"] == (out == "rewarded"))]
            if me_mask:
                d = d[d["me_usable"]]
            Rs = [g[list(cols)].rename(columns=cols).corr().stack() for _, g in d.groupby("session")
                  if len(g) >= settings.min_n]
            med = pd.concat(Rs, axis=1).median(axis=1)
            for (x, y), v in med.items():
                if x < y:
                    rows.append(dict(window=w, conv=conv, split=out, pair=f"{x}–{y}", median_r=v,
                                     n_sessions=len(Rs)))
    return pd.DataFrame(rows)


# ======================================================================================
# run
# ======================================================================================
def headline(out, settings):
    """The numbers the results document quotes."""
    rows = []
    w0 = settings.primary
    S = out.get("coupling_summary")
    F = out.get("coupling_fraction")
    if S is not None and len(S):
        for _, r in S[(S["detrend"] == 0) & (S["covset"] == "none")].iterrows():
            rows.append(dict(section="coupling", group=r["group"], measure=r["measure"], conv=r["conv"],
                             split=r["split"], what="r, no covariate", value=r["raw"], p=r["raw_p"],
                             mice_pos=r["mice_raw_pos"], n_mice=r["n_mice"], n_sessions=r["n_sessions"],
                             n_trials=r["n_trials"]))
        for _, r in S[S["covset"] != "none"].iterrows():
            rows.append(dict(section="coupling", group=r["group"], measure=r["measure"], conv=r["conv"],
                             split=r["split"], what=f"partial r | {r['covset']}" + (f", detrend {r['detrend']}"
                                                                                    if r["detrend"] else ""),
                             value=r["partial"], p=r["partial_p"], mice_pos=r["mice_partial_pos"],
                             n_mice=r["n_mice"], n_sessions=r["n_sessions"], n_trials=r["n_trials"]))
    if F is not None and len(F):
        for _, r in F.iterrows():
            rows.append(dict(section="share removed", group=r["group"], measure=r["measure"], conv=r["conv"],
                             split=r["split"], what=f"share removed | {r['covset']}" + (
                                 f", detrend {r['detrend']}" if r["detrend"] else ""),
                             value=r["fraction"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], n_mice=r["n_mice"]))
    T3 = out.get("triple_summary")
    if T3 is not None and len(T3):
        for _, r in T3.iterrows():
            rows.append(dict(section="triple", measure=f"size_{r['window']}", split=r["split"], what=r["term"],
                             value=r["mean"], p=r["p"], mice_pos=f"{r['n_pos']}/{r['n_mice']}", n_mice=r["n_mice"],
                             n_sessions=r["n_sessions"], n_trials=r["n_trials"]))
    B = out.get("precue_summary")
    if B is not None and len(B):
        for _, r in B.iterrows():
            rows.append(dict(section="precue", what=r["measure"], value=r["mean"], p=r["p"],
                             mice_pos=f"{r['n_positive']}/{r['n']}", n_mice=r["n"]))
    H = pd.DataFrame(rows)
    if len(H):
        H["primary_window"] = H["measure"].fillna("").eq(f"size_{w0}")
    return H


def run(settings=Settings(), data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR, sections=None, n_jobs=4,
        subjects=None, verbose=True):
    """Compute the requested ``sections`` (default: all). Returns a dict of tidy DataFrames, including ``counts``
    and ``headline``; no plotting. ``me_root`` is not read (the ME values come from the S-4 table); it is kept
    for the common signature."""
    sections = list(SECTIONS) if sections is None else list(sections)
    unknown = set(sections) - set(SECTIONS)
    if unknown:
        raise ValueError(f"unknown sections {sorted(unknown)}; valid: {list(SECTIONS)}")
    t_start = time.time()
    counts = Counts()
    out = {}
    ctx = _quiet()
    try:
        table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
        roles, animals = select_pairs(table, settings, subjects, counts)
        out["pair_rule"] = animals.reset_index()
        poor = poor_fit_sessions(data_dir) if settings.drop_poor_fit or settings.rpe_drop_poor_fit else set()
        T = build_pair_trials(roles, table_dir, settings, poor, counts)
        counts.add("trials", f"poor_model_fit sessions among the pair sessions: {len(poor & set(T['session']))}",
                   sessions=len(poor & set(T["session"])))
        if "timing" in sections:
            t0 = time.time()
            T, P = add_grid_timing(T, roles, table, data_dir, settings, n_jobs)
            T = outcome_timing(T, P, settings)
            if verbose:
                print(f"  grid timing: {T['session'].nunique()} sessions ({time.time() - t0:.0f} s)", flush=True)
            out["peri_choice"] = _peri_tidy(T, P)
        counts.add("trials", f"trial set ({settings.row_rule})", T)
        R = select_rows(T, settings, counts)
        out["analysis_trials"] = R[_trial_cols(R)]
        engine = set(sections) & ENGINE_SECTIONS
        if engine:
            s_eng = settings
            if "timing" not in sections:
                s_eng = dataclasses.replace(settings, timing_measures=())
            elif not (set(sections) & (ENGINE_SECTIONS - {"timing"})):
                s_eng = dataclasses.replace(settings, windows=())
            t0 = time.time()
            C = coupling_sessions(R, s_eng, n_jobs)
            A, S = summarize(C)
            F = shared_fraction(A, n_boot=settings.n_boot, seed=settings.seed)
            out.update(coupling_sessions=C, coupling_mice=A, coupling_summary=S, coupling_fraction=F)
            if verbose:
                print(f"  engine: {len(C)} coefficients ({time.time() - t0:.0f} s)", flush=True)
            for grp in C["group"].unique():
                c = C[(C["group"] == grp) & (C["covset"] == "none") & (C["detrend"] == 0)]
                for split, h in c.groupby("split"):
                    for meas, hh in h.groupby("measure"):
                        hh = hh[hh["conv"] == hh["conv"].iloc[0]].dropna(subset=["partial"])
                        counts.add("engine", f"group {grp}, {meas}, {split}: sessions with a coefficient "
                                             f"(no covariate)", sessions=hh["session"].nunique(),
                                   mice=hh["subject"].nunique(), trials=int(hh["n"].sum()))
        if "raw" in sections:
            out["raw_examples"] = _examples(R, settings)
        if "triple" in sections:
            D, A3, S3 = triple_decomposition(R, settings)
            out.update(triple_sessions=D, triple_mice=A3, triple_summary=S3)
        if "precue" in sections:
            K = T[~T["poor_fit"]] if settings.drop_poor_fit else T
            sess, animal, summ, by_value = baselines(K, settings, counts)
            out.update(precue_sessions=sess, precue_mice=animal, precue_summary=summ, precue_by_value=by_value)
        if "tuning" in sections:
            ts, ta, coef, tsum = tuning(R, settings)
            out.update(tuning_sessions=ts, tuning_mice=ta, tuning_coef=coef, tuning_summary=tsum)
        if "covariates" in sections:
            out["covariate_correlations"] = pd.concat(
                [covariate_correlations(R, settings, c) for c in ("change", "post")], ignore_index=True)
        if "timing" in sections:
            S_lat, A_lat, lat_sum = latency_vs_rt(T, settings)
            out.update(latency_rt_sessions=S_lat, latency_rt_mice=A_lat, latency_rt_summary=lat_sum,
                       timing_describe=timing_describe(T, settings))
            _timing_counts(T, settings, counts)
        out["headline"] = headline(out, settings)
    finally:
        ctx.__exit__(None, None, None)
    out["counts"] = counts.frame()
    out["sections"] = pd.DataFrame([dict(section=k, status=v, computed=k in sections) for k, v in SECTIONS.items()])
    if verbose:
        print(f"{NAME}: computed {sections} in {time.time() - t_start:.0f} s")
    return out


def _trial_cols(R):
    keep = ["subject", "session", "trial", "rewarded", "rt", "RPE_earned", "Q_sum", "trial_frac", "da_pre", "ne_pre",
            "me_pre"]
    keep += [c for c in R.columns if c.startswith(("da_", "ne_", "me_", "licks_")) and not c.startswith("me_side")]
    return [c for c in dict.fromkeys(keep) if c in R.columns and (R[c].dtype != object or c in ("subject", "session"))]


def _examples(R, settings):
    """One session per mouse (the one with the most trials in the trial set): DA and NE in the primary window."""
    w = settings.primary
    n = R.groupby(["subject", "session"]).size().reset_index(name="n")
    pick = n.sort_values(["subject", "n", "session"], ascending=[True, False, True]).groupby("subject") \
            .head(settings.example_n)
    d = R.merge(pick[["subject", "session"]], on=["subject", "session"])
    return d[["subject", "session", "trial", "rewarded", "da_pre", "ne_pre", f"da_{w}_post", f"ne_{w}_post",
              f"da_{w}", f"ne_{w}"]].assign(window=w)


def _peri_tidy(T, P):
    """Mouse-mean peri-choice traces of DA and NE by outcome (session -> mouse)."""
    rows = []
    for sig in ("da", "ne"):
        for out in OUTCOMES:
            m = (T["rewarded"] == (out == "rewarded")).to_numpy()
            df = pd.DataFrame(P[sig][m])
            ses_mean = df.groupby([T["subject"].to_numpy()[m], T["session"].to_numpy()[m]]).mean()
            mm = ses_mean.groupby(level=0).mean()
            for subj, v in mm.iterrows():
                rows += [dict(sig=sig, split=out, subject=subj, lag=lag, value=val)
                         for lag, val in zip(P["lags"], v.to_numpy())]
    return pd.DataFrame(rows)


def _timing_counts(T, settings, counts):
    for out in OUTCOMES:
        m = T["rewarded"] == (out == "rewarded")
        counts.add("timing", f"{out} kept trials", T[m])
        if out == "rewarded":
            counts.add("timing", "  DA reward peak valid (window, edge, peak − pre ≥ 1)", T[T["da_ok_rew"]])
        else:
            counts.add("timing", f"  DA dip valid (window, edge, min − pre ≤ −{settings.dip_min_depth:g})",
                       T[T["da_ok_dip"]])
            counts.add("timing", "  DA dip onset valid", T[T["da_ok_fall"]])
        counts.add("timing", "  NE peak from the choice lick valid", T[m & T["ne_ok_choice"]])
        counts.add("timing", "  timing pair valid", T[m & T["da_ok_out"] & T["ne_ok_out"]])
    for lat in ("cue", "choice"):
        counts.add("timing", f"both {lat} latencies valid (all outcomes)", T[T[f"da_ok_{lat}"] & T[f"ne_ok_{lat}"]])


# ======================================================================================
# plots
# ======================================================================================
def _ax(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _mice_strip(ax, A, x, col, color, jitter=0.08, size=14, marker="o", label=None):
    v = A[col].to_numpy(float)
    xs = x + np.linspace(-jitter, jitter, len(v)) if len(v) > 1 else np.full(len(v), x)
    ax.scatter(xs, v, s=size, color=color, alpha=0.7, lw=0, marker=marker, label=label)
    if np.isfinite(v).sum():
        f = v[np.isfinite(v)]
        ax.errorbar(x + 2.2 * jitter, f.mean(), f.std(ddof=1) / np.sqrt(len(f)) if len(f) > 1 else 0, fmt="o",
                    color="k", ms=4, lw=1.2, zorder=5)


def plot_raw(tables, ax=None, conv="change"):
    """DA against NE response size, one session per mouse (rewarded orange, unrewarded grey), with the within-outcome
    r; last panel: per-session within-outcome r (removal group, no covariate) for every session, by mouse."""
    E = tables["raw_examples"]
    w = E["window"].iloc[0]
    xa, ya = (f"da_{w}", f"ne_{w}") if conv == "change" else (f"da_{w}_post", f"ne_{w}_post")
    mice = sorted(E["subject"].unique())
    nc = 4
    nr = int(np.ceil((len(mice) + 1) / nc))
    if ax is None:
        fig, axes = plt.subplots(nr, nc, figsize=(4.0 * nc, 3.6 * nr), squeeze=False)
    else:
        fig, axes = ax.figure, np.atleast_2d(ax)
    axes = axes.ravel()
    for i, subj in enumerate(mice):
        a = axes[i]
        d = E[E["subject"] == subj]
        txt = []
        for out in OUTCOMES:
            h = d[d["rewarded"] == (out == "rewarded")]
            a.scatter(h[xa], h[ya], s=5, alpha=0.45, color=OUT_COLOR[out], lw=0)
            r = np.corrcoef(h[xa], h[ya])[0, 1] if len(h) > 2 else np.nan
            txt.append(f"{out[:5]}. r={r:.2f} (n={len(h)})")
        a.set_title(f"mouse {subj}\n{d['session'].iloc[0]}", fontsize=8)
        a.text(0.02, 0.98, "\n".join(txt), transform=a.transAxes, va="top", fontsize=7)
        a.set_xlabel(f"DA, {WINDOW_LABEL.get(w, w)} {CONV_LABEL[conv]} (z)", fontsize=7)
        a.set_ylabel(f"NE (z)", fontsize=7)
        _ax(a)
    a = axes[len(mice)]
    C = tables["coupling_sessions"]
    c = C[(C["group"] == "removal") & (C["covset"] == "none") & (C["detrend"] == 0) & (C["conv"] == conv)
          & (C["measure"] == f"size_{w}")]
    for k, out in enumerate(OUTCOMES):
        h = c[c["split"] == out]
        for j, subj in enumerate(mice):
            v = h[h["subject"] == subj]["raw"].to_numpy()
            a.scatter(np.full(len(v), j) + (k - 0.5) * 0.3, v, s=8, color=OUT_COLOR[out], alpha=0.7, lw=0,
                      label=out if j == 0 else None)
    a.axhline(0, color="0.6", lw=0.8)
    n_ses = c.groupby("subject")["session"].nunique() if "session" in c else c.groupby("subject").size()
    a.set_xticks(range(len(mice)))
    a.set_xticklabels([f"{m} (n={int(n_ses.get(m, 0))})" for m in mice], rotation=90, fontsize=6)
    a.set(ylabel="per-session r (within outcome)",
          title=f"every session, {CONV_LABEL[conv]}\n(n = sessions per mouse)")
    a.legend(fontsize=7, frameon=False)
    _ax(a)
    for b in axes[len(mice) + 1:]:
        b.axis("off")
    fig.suptitle(f"Raw: DA vs NE response size, {WINDOW_LABEL.get(w, w)} after the outcome, "
                 f"one session per mouse (most trials)", y=1.0)
    fig.tight_layout()
    return fig


def plot_triple(tables, ax=None, window=None):
    """Within-outcome r of the pre-cue levels, the post levels, the changes and the post levels with each own pre
    partialled (mouse dots, mean ± SEM); right: the four terms of r(change)."""
    A = tables["triple_mice"]
    window = window or ("full_0_2" if "full_0_2" in set(A["window"]) else A["window"].iloc[0])
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1, 1.1]))
    else:
        fig, axes = ax.figure, ax
    cols = [("r_pre", "pre-cue\nlevels"), ("r_post", "post\nlevels"), ("r_change", "changes\n(post − pre)"),
            ("r_post_adj", "post, own\npre partialled")]
    a = axes[0]
    for k, out in enumerate(OUTCOMES):
        g = A[(A["window"] == window) & (A["split"] == out)]
        for j, (c, _) in enumerate(cols):
            _mice_strip(a, g, j * 2.5 + k, c, OUT_COLOR[out], label=out if j == 0 else None)
    a.axhline(0, color="0.6", lw=0.8)
    a.set_xticks([j * 2.5 + 0.5 for j in range(len(cols))])
    a.set_xticklabels([c[1] for c in cols], fontsize=8)
    n_m = A.loc[A["window"] == window, "subject"].nunique()
    a.set(ylabel="DA–NE r within outcome (mouse mean)",
          title=f"the triple, {WINDOW_LABEL.get(window, window)}\n"
                f"dots: mice; black: mean ± SEM over mice (n = {n_m})")
    a.legend(fontsize=8, frameon=False)
    _ax(a)
    a = axes[1]
    terms = [("t_post_post", "+ post×post"), ("t_post_pre", "− DApost×NEpre"), ("t_pre_post", "− DApre×NEpost"),
             ("t_pre_pre", "+ pre×pre"), ("r_change", "= r(change)")]
    for k, out in enumerate(OUTCOMES):
        g = A[(A["window"] == window) & (A["split"] == out)]
        for j, (c, lab) in enumerate(terms):
            sign = -1 if c in ("t_post_pre", "t_pre_post") else 1
            v = sign * g[c].to_numpy(float)
            a.bar(j * 2.5 + k, v.mean(), 0.9, color=OUT_COLOR[out], alpha=0.75,
                  yerr=v.std(ddof=1) / np.sqrt(len(v)), capsize=2, label=out if j == 0 else None)
    a.axhline(0, color="0.6", lw=0.8)
    a.set_xticks([j * 2.5 + 0.5 for j in range(len(terms))])
    a.set_xticklabels([t[1] for t in terms], fontsize=8)
    a.set(ylabel="contribution to r(change)", title="r(change) split exactly into four covariance terms\n"
                                                    "(each / sd ΔDA · sd ΔNE; signed as it enters); "
                                                    f"bars: mean ± SEM over mice (n = {n_m})")
    _ax(a)
    fig.tight_layout()
    return fig


#: y range of the share-removed panels; intervals beyond it are clipped and marked with an arrow
FRACTION_YLIM = (-0.8, 1.3)


def _clipped_errorbar(a, x, y, lo, hi, ylim, color, label=None):
    """Point with a [lo, hi] interval, clipped to ``ylim``; a clipped end gets an arrow marker."""
    x, y, lo, hi = (np.asarray(v, float) for v in (x, y, lo, hi))
    yc = np.clip(y, *ylim)
    loc, hic = np.clip(lo, *ylim), np.clip(hi, *ylim)
    a.errorbar(x, yc, [yc - loc, hic - yc], fmt="o", color=color, ms=4, lw=1, label=label)
    for cond, yv, mk in ((lo < ylim[0], ylim[0], "v"), (hi > ylim[1], ylim[1], "^"),
                         (y < ylim[0], ylim[0], "v"), (y > ylim[1], ylim[1], "^")):
        if cond.any():
            a.plot(x[cond], np.full(cond.sum(), yv), mk, color=color, ms=5, clip_on=False)


def _frac_rows(F, group, window, conv, sets, detrend=0):
    return F[(F["group"] == group) & (F["measure"] == f"size_{window}") & (F["conv"] == conv)
             & (F["covset"].isin(sets)) & (F["detrend"] == detrend)]


def plot_removal(tables, ax=None, window=None, convs=("change", "post", "post_adj")):
    """Top: per convention, mouse-mean r without (open) and with (filled) each covariate set, same trials; bottom:
    the share removed, 1 − mean partial / mean raw, 95 % bootstrap over mice."""
    A, F = tables["coupling_mice"], tables["coupling_fraction"]
    window = window or "full_0_2"
    sets = list(PRIMARY_SETS)
    if ax is None:
        fig, axes = plt.subplots(2, len(convs), figsize=(6.2 * len(convs), 8.4), squeeze=False)
    else:
        fig, axes = ax.figure, ax
    for i, conv in enumerate(convs):
        a = axes[0, i]
        for k, out in enumerate(OUTCOMES):
            for j, cs in enumerate(sets):
                g = A[(A["group"] == "removal") & (A["measure"] == f"size_{window}") & (A["conv"] == conv)
                      & (A["split"] == out) & (A["covset"] == cs) & (A["detrend"] == 0)]
                x0 = j * 2 + k * 0.7
                a.plot([x0, x0 + 0.3], [g["raw"].mean(), g["partial"].mean()], color=OUT_COLOR[out], lw=1.5)
                a.scatter([x0], [g["raw"].mean()], facecolors="none", edgecolors=OUT_COLOR[out], s=22)
                a.scatter([x0 + 0.3], [g["partial"].mean()], color=OUT_COLOR[out], s=22,
                          label=out if j == 0 else None)
        a.axhline(0, color="0.6", lw=0.8)
        a.set_xticks([j * 2 + 0.5 for j in range(len(sets))])
        a.set_xticklabels([SET_LABEL[s] for s in sets], rotation=35, ha="right", fontsize=8)
        a.set(ylabel="DA–NE r (mean of mice)", title=f"{CONV_LABEL[conv]}, {WINDOW_LABEL.get(window, window)}\n"
                                                     "open: no covariate; filled: given the set (same trials)")
        if i == 0:
            a.legend(fontsize=8, frameon=False)
        _ax(a)
        a = axes[1, i]
        for k, out in enumerate(OUTCOMES):
            f = _frac_rows(F, "removal", window, conv, sets).set_index("covset")
            f = f[f["split"] == out].reindex(sets)
            x = np.arange(len(sets)) + (k - 0.5) * 0.3
            _clipped_errorbar(a, x, f["fraction"], f["ci_lo"], f["ci_hi"], FRACTION_YLIM, OUT_COLOR[out], label=out)
        a.axhline(0, color="0.6", lw=0.8)
        a.axhline(1, color="0.8", lw=0.8, ls="--")
        a.set_xticks(range(len(sets)))
        a.set_xticklabels([SET_LABEL[s] for s in sets], rotation=35, ha="right", fontsize=8)
        a.set(ylabel="share removed (95% bootstrap over mice)", ylim=FRACTION_YLIM,
              title="arrows: interval clipped at the axis (see coupling_fraction.csv)")
        a.title.set_fontsize(8)
        _ax(a)
    fig.tight_layout()
    return fig


def plot_windows(tables, ax=None, convs=("change", "post", "post_adj")):
    """Mouse-mean r by window, without covariates (open) and given everything except RT (filled)."""
    S = tables["coupling_summary"]
    wins = [w for w in ALL_WINDOWS if f"size_{w}" in set(S["measure"])]
    if ax is None:
        fig, axes = plt.subplots(1, len(convs), figsize=(5.6 * len(convs), 4.3), squeeze=False)
        axes = axes[0]
    else:
        fig, axes = ax.figure, ax
    for i, conv in enumerate(convs):
        a = axes[i]
        for k, out in enumerate(OUTCOMES):
            g = S[(S["group"] == "removal") & (S["conv"] == conv) & (S["split"] == out) & (S["covset"] == "together")
                  & (S["detrend"] == 0)].set_index("window").reindex(wins)
            x = np.arange(len(wins)) + (k - 0.5) * 0.25
            a.errorbar(x, g["raw"], g["raw_sem"], fmt="o", mfc="white", color=OUT_COLOR[out], ms=5, lw=1,
                       label=f"{out}, no covariate")
            a.errorbar(x + 0.08, g["partial"], g["partial_sem"], fmt="o", color=OUT_COLOR[out], ms=5, lw=1,
                       label=f"{out}, all but RT")
        a.axhline(0, color="0.6", lw=0.8)
        a.axvspan(-0.5, 2.5, color="0.93", zorder=-1)
        a.set_xticks(range(len(wins)))
        a.set_xticklabels([WINDOW_LABEL[w] for w in wins], rotation=25, fontsize=8)
        a.set(ylabel="DA–NE r within outcome (mean ± SEM, mice)",
              title=f"{CONV_LABEL[conv]}\n(shaded: primary 0–2 s and its split)")
        if i == 0:
            a.legend(fontsize=7, frameon=False)
        _ax(a)
    fig.tight_layout()
    return fig


SENS = [("removal", "movement", 0, "ME 2 terms + licks"), ("removal", "together", 0, "all, no RT"),
        ("removal", "together_rt", 0, "all + RT"), ("removal", "me_change_licks", 0, "ME change + licks (legacy)"),
        ("removal", "me_level_licks", 0, "ME post level + licks (fip_15)"),
        ("removal", "movement", 50, "ME + licks, detrended"), ("removal", "together", 50, "all, detrended"),
        ("side_camera", "movement", 0, "side camera ME + licks")]


def plot_sensitivity(tables, ax=None, window=None, conv="change"):
    """Share removed under each alternative (95 % bootstrap over mice), and the raw r detrended vs not."""
    F, S = tables["coupling_fraction"], tables["coupling_summary"]
    window = window or "full_0_2"
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[2, 1]))
    else:
        fig, axes = ax.figure, ax
    a = axes[0]
    for k, out in enumerate(OUTCOMES):
        for j, (grp, cs, dt, lab) in enumerate(SENS):
            f = F[(F["group"] == grp) & (F["covset"] == cs) & (F["detrend"] == dt) & (F["conv"] == conv)
                  & (F["measure"] == f"size_{window}") & (F["split"] == out)]
            if not len(f):
                continue
            r = f.iloc[0]
            _clipped_errorbar(a, [j + (k - 0.5) * 0.3], [r["fraction"]], [r["ci_lo"]], [r["ci_hi"]], FRACTION_YLIM,
                              OUT_COLOR[out], label=out if j == 0 else None)
    a.axhline(0, color="0.6", lw=0.8)
    a.set_xticks(range(len(SENS)))
    a.set_xticklabels([s[3] for s in SENS], rotation=30, ha="right", fontsize=8)
    a.set(ylabel="share removed", title=f"sensitivity, {CONV_LABEL[conv]}, {WINDOW_LABEL.get(window, window)} "
                                         "(arrows: interval clipped at the axis)", ylim=FRACTION_YLIM)
    a.legend(fontsize=8, frameon=False)
    _ax(a)
    a = axes[1]
    for k, out in enumerate(OUTCOMES):
        for j, (grp, dt) in enumerate((("removal", 0), ("removal", 50), ("side_camera", 0))):
            g = S[(S["group"] == grp) & (S["covset"] == "none") & (S["detrend"] == dt) & (S["conv"] == conv)
                  & (S["measure"] == f"size_{window}") & (S["split"] == out)]
            if len(g):
                a.errorbar(j + (k - 0.5) * 0.3, g["raw"].iloc[0], g["raw_sem"].iloc[0], fmt="o", color=OUT_COLOR[out],
                           ms=5)
    a.set_xticks(range(3))
    a.set_xticklabels(["raw", "detrended\n(50 trials)", "side-camera\nsessions"], fontsize=8)
    a.axhline(0, color="0.6", lw=0.8)
    a.set(ylabel="r, no covariate (mean ± SEM)", title="the coupling itself")
    _ax(a)
    fig.tight_layout()
    return fig


def plot_timing(tables, ax=None):
    """Peri-choice DA and NE by outcome with the timing windows; the timing coupling raw and given behaviour."""
    PC, S = tables["peri_choice"], tables["coupling_summary"]
    if ax is None:
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    else:
        fig, axes = ax.figure, ax
    for i, sig in enumerate(("da", "ne")):
        a = axes[i]
        for out in OUTCOMES:
            g = PC[(PC["sig"] == sig) & (PC["split"] == out)].pivot(index="subject", columns="lag", values="value")
            mu, se = g.mean(), g.std(ddof=1) / np.sqrt(len(g))
            a.plot(mu.index, mu, color=OUT_COLOR[out], label=f"{out} ({len(g)} mice)")
            a.fill_between(mu.index, mu - se, mu + se, color=OUT_COLOR[out], alpha=0.25, lw=0)
        if sig == "da":
            # each window box next to the feature it bounds: the reward peak at the top, the dip at the bottom
            a.axvspan(0.2, 1.0, ymin=0.92, color=OUT_COLOR["rewarded"], alpha=0.5, label="reward-peak window")
            a.axvspan(0.2, 1.2, ymax=0.08, color="0.4", alpha=0.4, label="dip window")
        else:
            a.axvspan(0.0, 1.5, ymin=0.92, color="0.4", alpha=0.4, label="NE peak window")
        a.axvline(0, color="k", lw=0.6)
        a.set(xlabel="time from choice lick (s)", ylabel="z (dF/F, 3 Hz low-pass)",
              title=f"{'DA' if sig == 'da' else 'NE'} around the choice lick")
        a.legend(fontsize=7, frameon=False)
        _ax(a)
    a = axes[2]
    sets = ["none", "movement", "rt", "rpe", "together", "together_rt"]
    meas = [m for m in ("lat_out", "lat_fall", "lat_cue", "lat_choice") if m in set(S["measure"])]
    xt = []
    for j, m in enumerate(meas):
        for k, out in enumerate(OUTCOMES):
            g = S[(S["group"] == "removal") & (S["measure"] == m) & (S["split"] == out) & (S["detrend"] == 0)
                  & S["covset"].isin(sets)].set_index("covset").reindex(sets)
            if g["partial"].notna().sum() == 0:
                continue
            x = j * 2.2 + k + np.linspace(-0.3, 0.3, len(sets))
            a.errorbar(x, g["partial"], g["partial_sem"], fmt="o", color=OUT_COLOR[out], ms=4, lw=1,
                       label=out if j == 0 else None)
        xt.append(j * 2.2 + 0.5)
    a.axhline(0, color="0.6", lw=0.8)
    a.set_xticks(xt)
    a.set_xticklabels([{"lat_out": "reward peak / dip\nvs NE peak", "lat_fall": "dip onset vs NE\n(unrewarded)",
                        "lat_cue": "go-cue latency", "lat_choice": "choice-lick latency"}[m] for m in meas], fontsize=8)
    a.set(ylabel="Spearman ρ (mean ± SEM, mice)",
          title="timing coupling; dots left→right: " + ", ".join(SET_LABEL[s] for s in sets))
    a.title.set_fontsize(8)
    a.legend(fontsize=7, frameon=False)
    _ax(a)
    fig.tight_layout()
    return fig


def plot_precue(tables, ax=None):
    """Pre-cue level coupling (trial by trial, given value and position, 20-trial means) and the pre-cue levels by
    Q_sum quintile."""
    Am, bv = tables["precue_mice"], tables["precue_by_value"]
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    else:
        fig, axes = ax.figure, ax
    a = axes[0]
    for j, (c, lab) in enumerate((("r_raw", "trial by trial"), ("r_resid", "| Q_sum, position"),
                                  ("r_slow", "20-trial means"))):
        _mice_strip(a, Am, j, c, "0.35")
    a.axhline(0, color="0.6", lw=0.8)
    a.set_xticks(range(3))
    a.set_xticklabels(["trial by trial", "| Q_sum, position", "20-trial means"], fontsize=8)
    a.set(ylabel="DA–NE pre-cue level r (mice)", title="pre-cue level coupling")
    _ax(a)
    a = axes[1]
    for sig, col in (("da_pre", DA_COLOR), ("ne_pre", NE_COLOR)):
        g = bv.pivot(index="subject", columns="q_bin", values=sig)
        a.errorbar(g.columns, g.mean(), g.std(ddof=1) / np.sqrt(len(g)), color=col, marker="o",
                   label=("DA" if sig == "da_pre" else "NE") + f" ({len(g)} mice)")
    a.set_xticks(sorted(bv["q_bin"].unique()))
    a.set(xlabel="Q_sum quintile within session (0 = lowest)", ylabel="pre-cue level (z)", title="pre-cue level by value")
    a.legend(fontsize=8, frameon=False)
    _ax(a)
    fig.tight_layout()
    return fig


def plot_tuning(tables, ax=None):
    """Trial-level r of DA's and NE's outcome + RPE predictions by window; session-level coefficients (centred within
    mouse) for the primary window."""
    tm_, coef = tables["tuning_mice"], tables["tuning_coef"]
    wins = [w for w in ALL_WINDOWS if w in tm_.columns]
    if ax is None:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.0))
    else:
        fig, axes = ax.figure, ax
    a = axes[0]
    for j, w in enumerate(wins):
        _mice_strip(a, tm_, j, w, "0.35")
    a.set_xticks(range(len(wins)))
    a.set_xticklabels([WINDOW_LABEL[w] for w in wins], rotation=25, fontsize=8)
    a.set(ylabel="r of the two predictions", title="trial level: outcome + RPE fits of DA and NE")
    _ax(a)
    c = coef[coef["window"] == wins[0]].copy()
    for j, t in enumerate(TERMS):
        a = axes[j + 1]
        x = c[f"{t}_da"] - c.groupby("subject")[f"{t}_da"].transform("mean")
        y = c[f"{t}_ne"] - c.groupby("subject")[f"{t}_ne"].transform("mean")
        a.scatter(x, y, s=10, color="0.35", alpha=0.7, lw=0)
        rho = stats.spearmanr(x, y, nan_policy="omit")[0]
        a.set(xlabel=f"DA {t} (centred in mouse)", ylabel=f"NE {t}", title=f"sessions, {WINDOW_LABEL[wins[0]]}: ρ={rho:.2f}")
        _ax(a)
    fig.tight_layout()
    return fig


def plot_all_trials(tables, ax=None, window=None, conv="change"):
    """Coupling over all trials (both outcomes) without and with outcome (+ RPE, + movement)."""
    A = tables["coupling_mice"]
    window = window or "full_0_2"
    sets = ["outcome", "outcome_rpe", "outcome_movement", "outcome_rpe_movement"]
    if ax is None:
        fig, a = plt.subplots(figsize=(7, 4.2))
    else:
        fig, a = ax.figure, ax
    for j, cs in enumerate(sets):
        g = A[(A["group"] == "all_trials") & (A["covset"] == cs) & (A["conv"] == conv)
              & (A["measure"] == f"size_{window}") & (A["detrend"] == 0)]
        for _, r in g.iterrows():
            a.plot([j * 2, j * 2 + 0.6], [r["raw"], r["partial"]], color="0.75", lw=0.7)
        a.scatter(np.full(len(g), j * 2), g["raw"], facecolors="none", edgecolors="0.3", s=16)
        a.scatter(np.full(len(g), j * 2 + 0.6), g["partial"], color="0.3", s=16)
        a.plot([j * 2, j * 2 + 0.6], [g["raw"].mean(), g["partial"].mean()], color="k", lw=2, marker="o", ms=4)
    a.axhline(0, color="0.6", lw=0.8)
    a.set_xticks([j * 2 + 0.3 for j in range(len(sets))])
    a.set_xticklabels([SET_LABEL[s] for s in sets], rotation=20, fontsize=8)
    a.set(ylabel="DA–NE r, all trials (open) → given set (filled)",
          title=f"all trials, {CONV_LABEL[conv]}, {WINDOW_LABEL.get(window, window)}")
    _ax(a)
    fig.tight_layout()
    return fig


def plot_covariates(tables, ax=None, conv="change"):
    """Median within-session r among DA, NE, ME and licks by window and outcome."""
    Cc = tables["covariate_correlations"]
    Cc = Cc[Cc["conv"] == conv]
    pairs = ["DA–NE", "DA–licks", "DA–ME", "ME–NE", "NE–licks", "ME–licks"]
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), sharey=True)
    else:
        fig, axes = ax.figure, ax
    for i, out in enumerate(OUTCOMES):
        a = axes[i]
        g = Cc[Cc["split"] == out].pivot(index="window", columns="pair", values="median_r")
        g = g.reindex([w for w in ALL_WINDOWS if w in g.index])
        for j, p in enumerate([p for p in pairs if p in g.columns]):
            a.plot(range(len(g)), g[p], marker="o", label=p, color=f"C{j}")
        a.set_xticks(range(len(g)))
        a.set_xticklabels([WINDOW_LABEL[w] for w in g.index], rotation=25, fontsize=8)
        a.axhline(0, color="0.6", lw=0.8)
        a.set(title=f"{out}: median within-session r ({CONV_LABEL[conv]} for DA, NE)", ylabel="median r")
        a.legend(fontsize=7, frameon=False, ncol=2)
        _ax(a)
    fig.tight_layout()
    return fig


FIGURES = {
    "raw": [("fig_raw", plot_raw)],
    "triple": [("fig_triple", plot_triple)],
    "removal": [("fig_removal", plot_removal),
                ("fig_removal_033_1", lambda t: plot_removal(t, window="rachel_0.33_1"))],
    "windows": [("fig_windows", plot_windows)],
    "sensitivity": [("fig_sensitivity", plot_sensitivity)],
    "timing": [("fig_timing", plot_timing)],
    "precue": [("fig_precue", plot_precue)],
    "tuning": [("fig_tuning", plot_tuning)],
    "all_trials": [("fig_all_trials", plot_all_trials)],
    "covariates": [("fig_covariates", plot_covariates)],
}
#: sections whose figure needs the engine's removal group
_NEEDS = {"raw": ("coupling_sessions",), "removal": ("coupling_mice",), "windows": ("coupling_summary",),
          "sensitivity": ("coupling_fraction",), "timing": ("peri_choice",), "all_trials": ("coupling_mice",)}


def write_tables(tables, folder):
    for name, t in tables.items():
        if not isinstance(t, pd.DataFrame):
            continue
        t = t.copy()
        for c in t.columns:
            if t[c].dtype == object:
                t[c] = t[c].astype(str)
        t.to_parquet(os.path.join(folder, f"{name}.parquet"), index=False)
        if len(t) <= 20000:
            t.to_csv(os.path.join(folder, f"{name}.csv"), index=False)


def main(out_dir=OUT_DIR, settings=Settings(), data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR,
         sections=None, n_jobs=4, subjects=None, name=NAME, verbose=True):
    """Run, then write ``<out_dir>/<name>/``: tables (parquet; small ones also CSV), PNG figures, settings.json.
    Returns the tables."""
    matplotlib.use("Agg")
    t0 = time.time()
    # <out_dir>/<name>/ once, as the other entry points; an out_dir that already is that folder is not nested again
    folder = out_dir if os.path.basename(os.path.normpath(out_dir)) == name else os.path.join(out_dir, name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "settings.json"), "w") as fh:
        fh.write(settings.to_json())
    tables = run(settings, data_dir, me_root, table_dir, sections, n_jobs, subjects, verbose)
    write_tables(tables, folder)
    done = tables["sections"].loc[tables["sections"]["computed"], "section"]
    for sec in done:
        for fname, fn in FIGURES[sec]:
            ctx = _quiet()
            try:
                fig = fn(tables)
                fig.savefig(os.path.join(folder, f"{fname}.png"), dpi=150, bbox_inches="tight")
                plt.close(fig)
            finally:
                ctx.__exit__(None, None, None)
            if verbose:
                print("saved", os.path.join(folder, f"{fname}.png"))
    if verbose:
        h = tables["headline"]
        if len(h):
            sel = h[h["primary_window"] & (h["section"] != "coupling")] if "primary_window" in h else h
            with pd.option_context("display.width", 220, "display.max_colwidth", 60, "display.max_rows", 200):
                print(sel.head(120).to_string(float_format=lambda v: f"{v:.4g}"))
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
#     python -m analysis.trial_coupling                                    # every section, default settings
#     python -m analysis.trial_coupling --legacy m7                        # rpe_coding sections 3-5 (table path)
#     python -m analysis.trial_coupling --legacy fip15 --sections removal timing
#     python -m analysis.trial_coupling --sections raw triple removal windows sensitivity
#     python -m analysis.trial_coupling --subjects 800886 818586           # a subset of mice
#     python -m analysis.trial_coupling --data-dir /data/DANE_bilateral --table-dir /scratch/dane/s4/trial_table \
#         --out-dir /scratch --n-jobs 4
#
# From Python or a notebook:
#
#     from analysis import trial_coupling as tcp
#     tables = tcp.run()                                   # tidy tables, no plotting
#     tables = tcp.run(tcp.LEGACY_M7, sections=["removal", "tuning", "precue"])
#     fig = tcp.plot_triple(tables)                        # one figure
#     tcp.main(out_dir="/scratch")                         # tables + figures + settings.json
#
# ``sections``: any of raw, triple, removal, windows, sensitivity, timing, precue, tuning, all_trials, covariates
# (default: all). ``timing`` reads the session grid (about a minute with 4 workers); the others read only the S-4
# trial table. ``subjects``: subject ids (default: all). ``data_dir``: the FIP asset root (DANE_bilateral; session
# table, poor_model_fit flags, grid); ``table_dir``: the S-4 trial table (read only); ``me_root`` is accepted for
# the common signature but not read. Settings are the ``Settings`` dataclass (``--legacy`` = one of ``LEGACY``).
# Outputs go to ``<out_dir>/trial_coupling/`` (default /root/capsule/scratch/dane/reorg/): one parquet per table
# (small ones also CSV; ``counts`` holds n at every filter, ``headline`` the quoted numbers), fig_<section>.png,
# settings.json.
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
    p.add_argument("--legacy", choices=list(LEGACY), help="the old modules' choices")
    p.add_argument("--name", default=NAME)
    p.add_argument("--n-jobs", type=int, default=4)
    a = p.parse_args()
    main(a.out_dir, LEGACY[a.legacy] if a.legacy else Settings(), a.data_dir, a.me_root, a.table_dir, a.sections,
         a.n_jobs, a.subjects, a.name)
