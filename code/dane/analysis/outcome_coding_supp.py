"""Stage 4, supporting section: how much within-outcome RPE information ME carries next to DA and NE.

Companion of :mod:`analysis.outcome_coding` (stage 4 of ``docs/dane_consolidation.md``; results in
``docs/dane_results/stage4_outcome_coding.md``, section "Supporting: RPE decoding (M-11)"). Kept in a
second file by the README's file-size rule; same import rule (``shared/*`` and external libraries only).
It replaces ``analysis/rpe_decoding.py`` (M-11, ``docs/dane_ports/m11_rpe_decoding_raw.md``);
equivalence: ``docs/dane_reorg/equiv_outcome_coding_supp.py``.

The one statement stage 4 takes from it: ME carries within-outcome RPE information beyond DA and NE
together (M-11: +0.047 in within-block r, 10/10 mice, rewarded trials).

Since 2026-12-16 (I-3, I-4 of ``docs/dane_movement_plan.md``) it also holds stage 4's RPE-grouped traces and
the omission floor, on stage 4's long frame (``shared.stage4_trials``), all ``supporting``:

``rachel_psth``    Rachel's recipe (was ``fig/wip_2026_12_14/rpe_rachel_psth.py``): six RPE groups
                   (``rpe_group``, ``Settings.rpe_grouping``), choice-aligned, as recorded and minus the 1 s before
                   the go cue; pre-cue level by group; site x session x group cells >= 5 trials; site and
                   session -> site -> mouse units; the high- minus low-expectation offset in windows.
``rpe_thirds``     stage 4's within-outcome RPE thirds (``rpe_bin``), outcome- and go-cue-aligned, raw and minus
                   the pre-cue level, and go-cue traces minus the between-trial movement kernel's prediction (was
                   ``fig/wip_2026_12_14/rpe_psth.py``).
``rpe_panels``     the computation of paper panels 6c, 6d, 7c (``p6c_*``, ``p6d_*``, ``p7c_*``); the panel scripts
                   only read these tables.
``omission_floor`` "fixed response added to the baseline" (slope 1) against "common floor" (slope 0): per mouse,
                   post-outcome measures on starting levels (the level before the outcome, the held-out tail,
                   the pre-cue level) in quintiles within mouse; session -> site -> mouse; Wilcoxon against 0, 1
                   and the slope of the level before; the variance and timing checks; the time-since-reward view
                   (was ``panel_floor.py`` and ``docs/dane_ports/m12l3_*``).

Since 2026-12-17 (I-9) also a control, ``supporting``, on stage 6 section 5's rows (stage 4's trial set) and the
record cache:

``switch``         switch against stay (was ``fig/paper_2026_12/panel_switch.py``): stage 4's trial model with a
                   switch term and switch x reward (+ movement), per site x session cells with >= 5 switches;
                   the same with the previous outcome and the held-out past-reward tail (control sets); outcome-
                   aligned traces after a stay and a switch; per mouse a logistic model of the next switch on the
                   outcome response beyond expected reward, rewards 1 and 2 back and position (+ movement). The
                   pre-cue part (level before the go cue on expected reward + switch) is stage 6's
                   ``switch_precue`` (``precue_state_supp``). ``fig/paper_2026_12/panel_switch.py`` only reads these
                   tables (``switch_*``).

Sections (all ``supporting``)
-----------------------------
``raw``         RPE within outcome per mouse; per session, RPE quintiles within outcome and the
                mean window value per quintile; within-session Spearman rho of each window value
                with RPE within outcome (session -> mouse mean, Wilcoxon over mice).
``decoding``    per session, five contiguous blocks of trials as folds: ridge regression of RPE
                within rewarded trials (``rpe_rew``), within unrewarded trials (``rpe_unrew``), on
                all trials (``rpe_pooled``); logistic regression of the outcome (AUC - 0.5).
                Feature sets ME, DA, NE, DA+NE, DA+ME, NE+ME, DA+NE+ME. Two held-out scores per
                session: ``block_r`` (mean over the five test blocks of Pearson r, or AUC - 0.5)
                and ``pooled_r2`` (the five blocks' predictions pooled; R^2 around the session
                mean, or AUC - 0.5). Session -> mouse mean; Wilcoxon over mice; unique parts
                (full minus the set without one signal) as paired contrasts over mice.
``secondary_me`` the decoders with the side-camera whole frame and whisker pad as ME, each against
                the bottom camera on the same sessions.

Trial set (default ``trial_set="stage4"``): stage 4's pair set (section 9 of the stage): sessions
of the pair rule (same-side latNAcc DA + PL NE, one hemisphere per mouse, >= 3 pair sessions) with
usable bottom-camera ME (``shared.motion_energy.me_sessions``), within stage 4's trial set (site
rule counting only sessions with usable bottom-camera ME; kept trials; ``poor_model_fit`` sessions
out; RPE and lick measures present; no flat-RPE session; session x outcome cells >= 20 trials);
DA, NE and ME need the pre-cue level and the early, late and full windows (and rt and the window
lick counts, as stage 4's long frame); cells checked again. ``trial_set="m11"``: M-11's set (pair
rule, ``me_bottom_ok``, poor fits out, kept trials, finite RPE and the six change features).

Conventions (``Settings.conventions``; the first is primary): ``post`` = the window levels
(early 0-0.5 s, late 0.5-2 s after the outcome) as features (stage 4's display convention, default);
``change`` = window minus pre-cue level (M-11's ``*_bs``); ``pre`` = the pre-cue level alone;
``post_pre`` = the window levels and the pre-cue level as separate features (the decoding form of
stage 4's ``post_adj``, the pre-cue level as a covariate).
Score (``Settings.score``): ``block_r`` (default) or ``pooled_r2`` (M-11's first score); both are in
every table (column ``score_type``).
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
from typing import Dict, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from shared import paths as _paths
from shared import config as cfg  # noqa: E402
from shared import movement_kernel as mk  # noqa: E402
from shared import stage4_trials as s4t  # noqa: E402
from shared import style as sty  # noqa: E402
from shared import switch as swr  # noqa: E402
from shared import trial_model as trm  # noqa: E402
from shared import trial_table as s4  # noqa: E402
from shared.motion_energy import me_sessions  # noqa: E402
from shared.pairs import pair_filter  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402
from shared.sites import select_sites_with_me  # noqa: E402
from shared.stats import wilcoxon_animals  # noqa: E402

__all__ = ["Settings", "LEGACY", "SECTIONS", "select", "raw_tables", "rho_summary", "decode_session",
           "decode_all", "summarise", "run", "main", "plot_rpe_distributions", "plot_raw_binned",
           "plot_decoding", "plot_unique", "plot_me_traces"]

NAME = "outcome_coding/supp"
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = s4.TABLE_DIR
OUT_DIR = _paths.REORG
SECTIONS = {"raw": "supporting", "decoding": "supporting", "secondary_me": "supporting",
            "rachel_psth": "supporting", "rpe_thirds": "supporting", "rpe_panels": "supporting",
            "omission_floor": "supporting", "switch": "supporting"}
#: sections on the pair set (M-11's decoding) and on stage 4's own rows (I-3, I-4)
DECODING_SECTIONS = ("raw", "decoding", "secondary_me")
RPE_SECTIONS = ("rachel_psth", "rpe_thirds", "rpe_panels", "omission_floor")
#: controls on stage 6 section 5's rows and the record cache (I-9): switch against stay
CONTROL_SECTIONS = ("switch",)
#: M-9's session records (S-4's grid; read-only cache), as stage 4
RECORDS_CACHE = _paths.RECORDS_PATH
#: stage 6's outputs: section 5's rows carry the held-out tail (``tail_cue``, ``tail_win``)
S6_DIR = os.path.join(_paths.REORG, "precue_state")

SIGNALS = ("DA", "NE", "ME")
FEATURE_SETS = {
    "ME": ("ME",), "DA": ("DA",), "NE": ("NE",),
    "DA+NE": ("DA", "NE"), "DA+ME": ("DA", "ME"), "NE+ME": ("NE", "ME"),
    "DA+NE+ME": ("DA", "NE", "ME"),
}
FULL = "DA+NE+ME"
TARGETS = ("rpe_rew", "rpe_unrew", "rpe_pooled", "outcome")
TARGET_LABEL = {"rpe_rew": "RPE, rewarded trials", "rpe_unrew": "RPE, unrewarded trials",
                "rpe_pooled": "RPE, all trials", "outcome": "outcome (AUC − 0.5)"}
#: paired contrasts over mice: name -> (set a, set b), a - b
CONTRASTS = {
    "ME - DA": ("ME", "DA"), "ME - NE": ("ME", "NE"), "NE - DA": ("NE", "DA"),
    "ME unique (full - DA+NE)": (FULL, "DA+NE"),
    "DA unique (full - NE+ME)": (FULL, "NE+ME"),
    "NE unique (full - DA+ME)": (FULL, "DA+ME"),
}
UNIQUE = {"ME": "ME unique (full - DA+NE)", "DA": "DA unique (full - NE+ME)", "NE": "NE unique (full - DA+ME)"}
#: feature columns of each convention: window key -> S-4 signals column
CONV_COLUMNS = {
    "post": {"early": "early_0_0.5", "late": "late_0.5_2"},
    "change": {"early": "early_0_0.5_bs", "late": "late_0.5_2_bs"},
    "pre": {"level": "baseline_precue"},
    "post_pre": {"early": "early_0_0.5", "late": "late_0.5_2", "level": "baseline_precue"},
}
#: conventions with a raw look of their own (post_pre's columns are post's and pre's)
RAW_CONVENTIONS = ("post", "change", "pre")
CONV_LABEL = {"post": "post-outcome level", "change": "change (window − pre-cue)", "pre": "pre-cue level",
              "post_pre": "post level + pre-cue level"}
SCORE_LABEL = {"block_r": "within-block r (AUC − 0.5 for outcome)",
               "pooled_r2": "pooled out-of-fold R² (AUC − 0.5 for outcome)"}
SCORE_COL = {"pooled_r2": "score", "block_r": "score_fold"}       # the old module's column names
#: S-4 lick measures stage 4 requires (``outcome_coding.LICK_MEASURES``)
LICK_MEASURES = ["licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration"]
BASE_WINDOWS = ["early_0_0.5", "late_0.5_2", "full_0_2"]

#: signal colours from shared.style (DA latNAcc blue, NE PL vermillion); ME dark grey as in stage 4
COLOR = {"DA": sty.region_color["latNAcc"], "NE": sty.region_color["PL"], "ME": "#444444",
         "ME_side": "#777777", "ME_whiskerpad": "#AAAAAA",
         # combinations: none of them a signal colour or an outcome colour
         "DA+NE": "#882255", "DA+ME": "#44AA99", "NE+ME": "#999933", "DA+NE+ME": "#000000"}
OUTCOME_COLOR = {True: "#E69F00", False: "0.55"}


@dataclass(frozen=True)
class Settings:
    """Every analytic choice of the decoding supplement."""
    #: "stage4" (stage 4's pair set) or "m11" (M-11's selection)
    trial_set: str = "stage4"
    #: feature conventions (first = primary): post, change, pre
    conventions: Tuple[str, ...] = ("post", "change", "pre", "post_pre")
    #: headline score: "block_r" or "pooled_r2" (both always computed)
    score: str = "block_r"
    me_trace: str = "ME_bottom"
    me_secondary: Tuple[str, ...] = ("ME_side", "ME_whiskerpad")
    expectation: str = "RPE_earned"
    pair_min_sessions: int = 3
    #: stage 4 trial-set rules (trial_set="stage4" only)
    min_rpe_sd: float = 0.05
    min_cell: int = 20
    #: decoders
    n_folds: int = 5
    ridge_alpha: float = 1.0          # on z-scored features; with <= 6 features and > 100 trials, ~OLS
    logit_c: float = 1.0
    min_trials: int = 30              # per decoded subset
    min_class: int = 10               # per class, outcome decoding
    #: raw look: RPE quantile bins within outcome, per session
    n_bins: int = 5
    # ---- RPE sections (rachel_psth, rpe_thirds, rpe_panels, omission_floor) on stage 4's own rows ----
    #: stage 4's trial-set rules not above (shared.stage4_trials; same values as outcome_coding.Settings)
    side_trace: str = "ME_side"
    n_lags: int = 6
    records_cache: Optional[str] = RECORDS_CACHE
    #: stage 6 outputs read for the held-out tail (rpe_panels 7c, omission_floor)
    s6_dir: str = S6_DIR
    #: six RPE groups: "outcome_first" (fe60110, default) or "legacy_rpe_cut" (Rachel's edges on RPE alone)
    rpe_grouping: str = "outcome_first"
    group_min_trials: int = 5                # per site x session x group (Rachel's rule)
    rachel_regions: Tuple[str, ...] = ("latNAcc", "PL", "ME")
    rachel_lags: Tuple[float, float] = (-1.0, 4.0)       # s from the choice
    rachel_pre: Tuple[float, float] = (-1.0, 0.0)        # s from the go cue (her baseline)
    #: windows after the choice for the high - low expectation offset (figure plan gap 5)
    offset_windows: Tuple[Tuple[str, float, float], ...] = (("0-0.5 s", 0.0, 0.5), ("0.5-1 s", 0.5, 1.0),
                                                            ("1.5-2 s", 1.5, 2.0), ("3-4 s", 3.0, 4.0))
    thirds_lags: Tuple[float, float] = (-2.0, 3.0)       # stage 4's cue and choice lags
    panel_region: str = "PL"                 # rows of 6c and 6d (the NE traces of Fig 6b)
    panel_window: Tuple[float, float] = (0.0, 2.0)
    #: lick rate of 6c: samples of a centred running mean; 0 (default since 2026-12-17, I-9) = licks per 50 ms bin, not
    #: smoothed (one rule with stage 6's T5); ``LEGACY_LICK_SMOOTH``: 10 (0.5 s), which shows licks up to 0.25 s before
    #: the choice lick when averaged around it
    lick_smooth: int = 0
    #: omission floor
    floor_window: Tuple[float, float] = (0.0, 2.0)       # s from the outcome, cut at the next go cue
    dip_window: Tuple[float, float] = (0.7, 1.2)         # m12l3's dip window
    floor_bins: int = 5                      # quantile bins of the starting level within mouse x outcome
    floor_terciles: int = 3                  # tail terciles, then Q_chosen terciles within them
    floor_starts: Tuple[str, ...] = ("before", "tail", "precue")
    floor_min_sd_trials: int = 5             # trials per session x bin for a within-session SD
    #: level just before the outcome (s from the outcome); (-0.2, 0) is S-4's ``baseline_preoutcome`` (used as
    #: stored), any other window is the mean of the trace in it
    floor_level_window: Tuple[float, float] = (-0.2, 0.0)
    floor_half_depth: float = 0.5            # "width": time below this fraction of the way from level to minimum
    floor_min_fit_trials: int = 20           # trials per site x session for the trial-level and gain regressions
    floor_gain_ks: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.56, 0.79, 1.0)   # fixed gains of the subtracted start
    floor_translation_k: float = 0.79        # simulation B: the real omission traces translated by k x tail
    floor_sd_lags: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.2, 1.5, 1.9)  # lags of the trace-SD reference
    floor_dff: bool = True                   # read each session's dF/F mean and SD (the dF/F check)
    #: time since the last reward (water delivered, review H-1; s, outcome to go cue): group edges; traces; pooling within mouse
    gap_edges: Tuple[float, ...] = (4.5, 8.5, 21.0, 44.0, 600.0)
    gap_lags: Tuple[float, float] = (-2.0, 4.0)
    gap_min_trials: int = 30                 # trials per mouse x group (summed over its sites and sessions)
    gap_pooling: str = "session_site_mouse"  # or "pooled" (site-trials of a mouse pooled, m12l3)
    gap_tail_col: str = "tail_win"           # the tail subtracted in the tail-removed traces
    gap_cell_min_trials: Tuple[int, ...] = (0, 30)   # sensitivity: per site x session x group cell instead
    # ---- switch against stay (I-9; supporting, a control; was fig/paper_2026_12/panel_switch.py) ----
    switch_regions: Tuple[str, ...] = ("latNAcc", "PL")
    switch_windows: Tuple[str, ...] = ("full_0_2", "early_0_0.5", "late_0.5_2")
    switch_conventions: Tuple[str, ...] = ("post", "change")
    switch_min_trials: int = 50              # stage 4's gate per site and session
    switch_min: int = 5                      # switch trials of a site and session for the switch sets
    switch_min_outcome: int = 2              # ... in each outcome, for the switch x reward term
    switch_min_next: int = 15                # switches after the outcome, per mouse, for the next-switch model
    switch_move: Tuple[str, ...] = ("me_post", "me_pre", "licks")   # stage 4's movement set (window ME, pre ME, licks)
    switch_trace_lags: Tuple[float, float] = (-2.0, 4.0)            # s from the outcome, cut at the next go cue
    switch_min_trace_trials: int = 3         # trials of a site x session x outcome x choice type for its trace
    # checks after the independent check (I-9 fix round, 2026-12-17): Q_chosen bin edges for the matched contrast,
    # the Q_chosen limit of the "low expected reward" rows for the trials-since-switch terms
    switch_q_edges: Tuple[float, ...] = (0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5)
    switch_low_q: float = 0.3
    switch_min_matched: int = 3              # matched switch trials of a site x session for its matched contrast
    switch_checks: bool = True               # run the checks (new tables ``switch_check_*`` etc. only)

    @property
    def primary_convention(self) -> str:
        return self.conventions[0]


#: M-11 (``analysis/rpe_decoding.py``): its own selection, change features, pooled R^2 first
LEGACY = Settings(trial_set="m11", conventions=("change",), score="pooled_r2")
#: the RPE grouping before fe60110 (Rachel's edges cut on RPE alone)
LEGACY_RPE_GROUPING = Settings(rpe_grouping="legacy_rpe_cut")
#: the lick rate of 6c before 2026-12-17 (I-9): a 0.5 s centred running mean
LEGACY_LICK_SMOOTH = Settings(lick_smooth=10)


def _count(log, step, sessions, mice, trials=np.nan, rewarded=np.nan):
    log.append(dict(step=step, sessions=sessions, mice=mice, trials=trials, rewarded=rewarded))


def _count_df(log, step, df):
    _count(log, step, df["ses_idx"].nunique(), df["subject"].nunique(), len(df),
           int(df["rewarded"].sum()) if "rewarded" in df and len(df) else np.nan)


# ======================================================================================
# selection
# ======================================================================================
def poor_fit_sessions(data_dir: str = DATA_DIR) -> set:
    """Sessions flagged ``poor_model_fit`` (any row True) in the asset's ``df_sess_<subject>.csv``
    (``df_sess_agg.csv`` left out; it holds the same flags)."""
    files = [os.path.join(data_dir, f) for f in sorted(os.listdir(data_dir))
             if f.startswith("df_sess_") and f.endswith(".csv") and f != "df_sess_agg.csv"]
    tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit")) for f in files]
    tabs = [t for t in tabs if "poor_model_fit" in t]
    if not tabs:
        return set()
    d = pd.concat(tabs, ignore_index=True)
    flag = d.groupby("ses_idx")["poor_model_fit"].apply(lambda x: bool(x.fillna(False).astype(bool).any()))
    return set(flag.index[flag])


def _feature_cols(sig: str, conv: str) -> list:
    return [f"{sig}_{conv}_{k}" for k in CONV_COLUMNS[conv]]


def _wide(tr: pd.DataFrame, signals: pd.DataFrame, roles: pd.DataFrame, s: Settings, columns: Sequence[str],
          base: Sequence[str] = ()) -> pd.DataFrame:
    """One row per trial of ``tr``: ``<name>_<conv>_<key>`` for DA, NE, ME (bottom) and the secondary ME
    traces, plus ``<name>_raw_<col>`` for each S-4 column in ``base``."""
    sg = signals[signals["ses_idx"].isin(tr["ses_idx"].unique())]
    da, ne = sg["ses_idx"].map(roles["da"]), sg["ses_idx"].map(roles["ne"])
    name = np.select([sg["signal"].eq(da), sg["signal"].eq(ne), sg["signal"].isin([s.me_trace, *s.me_secondary])],
                     ["DA", "NE", sg["signal"]], default="")
    sg = sg.assign(name=name)
    sg = sg[sg["name"] != ""]
    sg = sg.assign(name=sg["name"].replace({s.me_trace: "ME"}))
    cols = list(dict.fromkeys(list(columns) + list(base)))
    w = sg.pivot_table(index=["ses_idx", "trial"], columns="name", values=cols, aggfunc="first")
    named = {}
    for col, n in w.columns:
        names = [f"{n}_{conv}_{k}" for conv in s.conventions for k, v in CONV_COLUMNS[conv].items() if v == col]
        names += [f"{n}_raw_{col}"] if col in base else []
        for x in names:
            named[x] = w[(col, n)].to_numpy()
    w = pd.DataFrame(named, index=w.index)
    keep = ["subject", "ses_idx", "trial", "rewarded", s.expectation, "Q_chosen"]
    keep += [c for c in ("rt", *(f"licks_{x}" for x in BASE_WINDOWS)) if c in tr and c not in keep]
    return tr[keep].merge(w.reset_index(), on=["ses_idx", "trial"], how="left")


def select(trials: pd.DataFrame, signals: pd.DataFrame, s: Settings = Settings(), data_dir: str = DATA_DIR,
           me_root: str = ME_ROOT, subjects: Optional[Sequence[str]] = None
           ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The analysed trials. Returns ``(wide, roles, counts)``; ``wide`` has one row per trial with
    ``subject, ses_idx, trial, rewarded, <expectation>, Q_chosen`` and the feature columns of every
    convention for DA, NE, ME and the secondary ME traces (NaN where a trace is missing)."""
    log = []
    table = session_table_from_asset(data_dir)
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(x) for x in subjects])]
    _count(log, "session table", table["ses_idx"].nunique(), table["subject_id"].nunique())
    kept, animals = pair_filter(table, s.pair_min_sessions)
    for subj, r in animals[~animals["kept"]].iterrows():
        _count(log, f"  dropped animal {subj}: {r['n_used']} pair sessions < {s.pair_min_sessions}",
               int(r["n_used"]), 1)
    _count(log, f"pair rule (same-side DA+NE, one side, >= {s.pair_min_sessions} sessions)",
           kept["ses_idx"].nunique(), kept["subject_id"].nunique())
    roles = kept.set_index("ses_idx")[["subject_id", "side", "da", "ne"]]
    tr = trials[trials["ses_idx"].isin(roles.index)].copy()
    _count_df(log, "  of which in the S-4 table (all trials)", tr)
    poor = poor_fit_sessions(data_dir)
    conv_cols = [v for c in s.conventions for v in CONV_COLUMNS[c].values()]

    if s.trial_set == "m11":
        me_ses = tr.groupby("ses_idx")["me_bottom_ok"].all()
        tr = tr[tr["ses_idx"].map(me_ses)]
        _count_df(log, "with usable bottom-camera ME", tr)
        dropped = sorted(set(tr["ses_idx"]) & poor)
        tr = tr[~tr["ses_idx"].isin(poor)]
        _count_df(log, f"poor_model_fit sessions out ({len(dropped)} dropped)", tr)
        for x in dropped:
            _count(log, f"  dropped poor fit {x}", 1, np.nan)
        tr = tr[tr["kept"]]
        _count_df(log, "kept trials (responded, no auto water, not after it)", tr)
        wide = _wide(tr, signals, roles, s, conv_cols)
        need = [s.expectation] + [c for sig in SIGNALS for c in _feature_cols(sig, s.primary_convention)]
        wide = wide[wide[need].notna().all(axis=1)].reset_index(drop=True)
        _count_df(log, "finite RPE and DA, NE, bottom ME in both windows", wide)
    elif s.trial_set == "stage4":
        # stage 4's site rule with ME (a mouse's sites count only sessions with usable bottom-camera ME)
        me_ok = set(me_sessions(me_root, "BottomCamera"))
        rmap = dict(cfg.REGION_MAP)
        rmap[s.me_trace] = "ME"
        _, _, chans = select_sites_with_me(
            table, me_ok, need_me=True, me_channel=s.me_trace, region_map=rmap,
            channel_order=list(cfg.CHANNEL_ORDER) + [cfg.fip_key(s.me_trace)],
            regions=list(cfg.REGION_ORDER) + ["ME"])
        site_me = {ses for ses, cs in chans.items() if cfg.fip_key(s.me_trace) in {cfg.fip_key(c) for c in cs}}
        tr = tr[tr["ses_idx"].isin(me_ok)]
        _count_df(log, "with usable bottom-camera ME (ME screen)", tr)
        tr = tr[tr["ses_idx"].isin(site_me)]
        _count_df(log, "  in stage 4's site rule with ME (ME site kept)", tr)
        tr = tr[tr["kept"]]
        _count_df(log, "kept trials (responded, no auto water, not after auto water)", tr)
        dropped = sorted(set(tr["ses_idx"]) & poor)
        tr = tr[~tr["ses_idx"].isin(poor)]
        _count_df(log, f"poor_model_fit sessions out ({len(dropped)} dropped: {', '.join(dropped) or 'none'})", tr)
        tr = tr.dropna(subset=[s.expectation] + LICK_MEASURES)
        _count_df(log, f"with {s.expectation} and the lick measures", tr)
        sd = tr.groupby(["ses_idx", "rewarded"])[s.expectation].std().unstack().min(axis=1)
        flat = set(sd.index[~(sd >= s.min_rpe_sd)])
        tr = tr[~tr["ses_idx"].isin(flat)]
        _count_df(log, f"RPE not flat (within-outcome SD >= {s.min_rpe_sd}; {len(flat)} sessions out)", tr)
        tr = tr[tr.groupby(["ses_idx", "rewarded"])["trial"].transform("size") >= s.min_cell]
        _count_df(log, f"session x outcome cells >= {s.min_cell} trials", tr)
        wide = _wide(tr, signals, roles, s, conv_cols, base=["baseline_precue"] + BASE_WINDOWS)
        need = [s.expectation, "rt"] + [f"licks_{x}" for x in BASE_WINDOWS] + \
            [f"{sig}_raw_{c}" for sig in SIGNALS for c in ["baseline_precue"] + BASE_WINDOWS]
        wide = wide[wide[need].notna().all(axis=1)]
        _count_df(log, "DA, NE, bottom ME: pre-cue level and early, late, full windows; rt, window licks", wide)
        wide = wide[wide.groupby(["ses_idx", "rewarded"])["trial"].transform("size") >= s.min_cell]
        wide = wide.reset_index(drop=True)
        _count_df(log, f"cells still >= {s.min_cell} trials = trial set", wide)
    else:
        raise ValueError(f"trial_set {s.trial_set!r}")
    for t_ in s.me_secondary:
        cols = [c for conv in s.conventions for c in _feature_cols(t_, conv)]
        sub = wide[wide[cols].notna().all(axis=1)] if all(c in wide for c in cols) else wide.iloc[:0]
        _count_df(log, f"  of which with {t_}", sub)
    for subj, g in wide.groupby("subject"):
        _count(log, f"  {subj}: sessions / trials (rewarded)", g["ses_idx"].nunique(), 1, len(g),
               int(g["rewarded"].sum()))
    for c in [f"{t_}_{conv}_{k}" for t_ in s.me_secondary for conv in s.conventions for k in CONV_COLUMNS[conv]]:
        if c not in wide:
            wide[c] = np.nan
    return wide, roles, pd.DataFrame(log)


# ======================================================================================
# raw
# ======================================================================================
def raw_tables(wide: pd.DataFrame, s: Settings = Settings(), traces: Optional[Sequence[str]] = None
               ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Binned means (RPE quantiles within outcome, per session) and within-session Spearman rho,
    for every convention. Returns ``bins`` and ``rho``."""
    traces = list(traces or ("DA", "NE", "ME", *s.me_secondary))
    bins, rho = [], []
    for (subj, ses), g in wide.groupby(["subject", "ses_idx"]):
        for rew, h in g.groupby("rewarded"):
            if len(h) < 2 * s.n_bins:
                continue
            q = pd.qcut(h[s.expectation].rank(method="first"), s.n_bins, labels=False)
            for conv in [c for c in s.conventions if c in RAW_CONVENTIONS]:
                for tr_ in traces:
                    for k in CONV_COLUMNS[conv]:
                        col = f"{tr_}_{conv}_{k}"
                        v = h[col]
                        if v.notna().sum() < 2 * s.n_bins:
                            continue
                        m = h.assign(_b=q).groupby("_b").agg(rpe=(s.expectation, "mean"), val=(col, "mean"))
                        for b, r in m.iterrows():
                            bins.append(dict(convention=conv, subject=subj, ses_idx=ses, trace=tr_, window=k,
                                             rewarded=rew, bin=b, rpe=r["rpe"], value=r["val"]))
                        ok = v.notna()
                        rho.append(dict(convention=conv, subject=subj, ses_idx=ses, trace=tr_, window=k,
                                        rewarded=rew, n=int(ok.sum()),
                                        rho=sps.spearmanr(h.loc[ok, s.expectation], v[ok]).statistic))
    return pd.DataFrame(bins), pd.DataFrame(rho)


def rho_summary(rho: pd.DataFrame) -> pd.DataFrame:
    """Mouse means of within-session rho; Wilcoxon over mice; mice with rho > 0."""
    rows = []
    for (conv, tr_, k, rew), g in rho.groupby(["convention", "trace", "window", "rewarded"], sort=True):
        m = g.groupby("subject")["rho"].mean()
        mean, p, n = wilcoxon_animals(m.to_numpy())
        rows.append(dict(convention=conv, trace=tr_, window=k, outcome="rewarded" if rew else "unrewarded",
                         sessions=g["ses_idx"].nunique(), mice=n, mean_rho=mean, mice_pos=int((m > 0).sum()), p=p))
    return pd.DataFrame(rows)


# ======================================================================================
# decoding
# ======================================================================================
def _folds(n, k):
    return np.array_split(np.arange(n), k)


def _cv_predict(X, y, kind, s: Settings):
    """Out-of-fold predictions over contiguous folds (rows already in trial order)."""
    pred = np.full(len(y), np.nan)
    for test in _folds(len(y), s.n_folds):
        train = np.setdiff1d(np.arange(len(y)), test)
        mu, sd = X[train].mean(0), X[train].std(0)
        sd[sd == 0] = 1.0
        Xtr, Xte = (X[train] - mu) / sd, (X[test] - mu) / sd
        if kind == "reg":
            pred[test] = Ridge(alpha=s.ridge_alpha).fit(Xtr, y[train]).predict(Xte)
        else:
            if len(np.unique(y[train])) < 2:
                return None
            pred[test] = LogisticRegression(C=s.logit_c).fit(Xtr, y[train]).decision_function(Xte)
    return pred


def _score_pooled(y, pred, kind):
    """Pooled out-of-fold score: R^2 around the session mean (regression), AUC - 0.5 (outcome)."""
    if pred is None:
        return np.nan
    if kind == "reg":
        return 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return roc_auc_score(y, pred) - 0.5


def _score_block(y, pred, kind, s: Settings):
    """Mean over test blocks of the within-block score: Pearson r (regression) or AUC - 0.5.

    Ignores offsets between blocks (a block whose mean RPE drifted away from the training blocks'
    is not penalised), which the pooled R^2 does penalise.
    """
    if pred is None:
        return np.nan
    vals = []
    for test in _folds(len(y), s.n_folds):
        yt, pt = y[test], pred[test]
        if kind == "reg":
            if np.std(yt) > 0 and np.std(pt) > 0:
                vals.append(np.corrcoef(yt, pt)[0, 1])
        elif len(np.unique(yt)) == 2:
            vals.append(roc_auc_score(yt, pt) - 0.5)
    return float(np.mean(vals)) if vals else np.nan


def decode_session(g: pd.DataFrame, s: Settings = Settings(), conv: str = "post", me: str = "ME") -> pd.DataFrame:
    """Scores of every target x feature set for one session. ``me``: the column stem used as ME
    (``"ME"`` = bottom camera, or a secondary trace)."""
    g = g.sort_values("trial")
    rows = []
    subsets = {"rpe_rew": g[g["rewarded"]], "rpe_unrew": g[~g["rewarded"]], "rpe_pooled": g, "outcome": g}
    for target, h in subsets.items():
        kind = "clf" if target == "outcome" else "reg"
        y = h["rewarded"].to_numpy(float) if kind == "clf" else h[s.expectation].to_numpy(float)
        if len(h) < s.min_trials or (kind == "clf" and min(y.sum(), len(y) - y.sum()) < s.min_class):
            continue
        for fs, sigs in FEATURE_SETS.items():
            cols = [c for sig in sigs for c in _feature_cols(me if sig == "ME" else sig, conv)]
            pred = _cv_predict(h[cols].to_numpy(float), y, kind, s)
            rows.append(dict(target=target, feature_set=fs, n_trials=len(h),
                             pooled_r2=_score_pooled(y, pred, kind), block_r=_score_block(y, pred, kind, s)))
    out = pd.DataFrame(rows)
    out.insert(0, "ses_idx", g["ses_idx"].iat[0])
    out.insert(0, "subject", g["subject"].iat[0])
    return out


def _decode_job(args):
    g, s, conv, me, label = args
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return decode_session(g, s, conv, me).assign(convention=conv, me_trace=label)


def decode_all(wide: pd.DataFrame, s: Settings, jobs: Sequence[Tuple[str, str, str, Optional[set]]],
               n_jobs: int = 4) -> pd.DataFrame:
    """Decode every session for each job ``(convention, ME column stem, label, sessions or None)``."""
    tasks = []
    for conv, me, label, sessions in jobs:
        w = wide if sessions is None else wide[wide["ses_idx"].isin(sessions)]
        tasks += [(g, s, conv, me, label) for _, g in w.groupby("ses_idx")]
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=min(n_jobs, 4)) as ex:
            out = list(ex.map(_decode_job, tasks, chunksize=4))
    else:
        out = [_decode_job(t) for t in tasks]
    return pd.concat(out, ignore_index=True)


def summarise(scores: pd.DataFrame, col: str = "block_r"
              ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mouse means per target x set, fraction of the full model, tests over mice (one convention and
    ME trace). Returns ``(mouse, summary, tests)`` as M-11's ``summarise``."""
    an = scores.groupby(["subject", "target", "feature_set"]).agg(
        score=(col, "mean"), sessions=("ses_idx", "nunique")).reset_index()
    full = an[an["feature_set"] == FULL].set_index(["subject", "target"])["score"]
    an["frac_full"] = an["score"] / an.set_index(["subject", "target"]).index.map(full).to_numpy()
    rows = []
    for (t, fs), g in an.groupby(["target", "feature_set"]):
        mean, p, n = wilcoxon_animals(g["score"].to_numpy())
        rows.append(dict(target=t, feature_set=fs, mice=n,
                         sessions=int(scores[(scores.target == t) & (scores.feature_set == fs)]["ses_idx"].nunique()),
                         mean_score=mean, sem=g["score"].std(ddof=1) / np.sqrt(n),
                         mice_pos=int((g["score"] > 0).sum()), p_vs_0=p,
                         frac_full_of_means=mean / an[(an.target == t) & (an.feature_set == FULL)]["score"].mean(),
                         frac_full_median=g["frac_full"].median()))
    summary = pd.DataFrame(rows)
    piv = an.pivot_table(index=["target", "subject"], columns="feature_set", values="score")
    trows = []
    for t, g in piv.groupby(level="target"):
        for name, (a, b) in CONTRASTS.items():
            d = (g[a] - g[b]).dropna()
            mean, p, n = wilcoxon_animals(d.to_numpy())
            trows.append(dict(target=t, contrast=name, mice=n, mean_diff=mean, mice_pos=int((d > 0).sum()), p=p,
                              per_mouse=" ".join(f"{s_}:{v:+.3f}" for (_, s_), v in d.items())))
    return an, summary, pd.DataFrame(trows)


def summarise_all(scores: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """:func:`summarise` for every convention x ME trace x score type, stacked."""
    out = {"mouse": [], "summary": [], "tests": []}
    for (conv, me), sc in scores.groupby(["convention", "me_trace"], sort=False):
        for st_ in ("block_r", "pooled_r2"):
            an, summ, tests = summarise(sc, st_)
            for k, v in zip(out, (an, summ, tests)):
                out[k].append(v.assign(convention=conv, me_trace=me, score_type=st_))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


# ======================================================================================
# run
# ======================================================================================
def _secondary_sessions(wide: pd.DataFrame, t_: str, conv: str) -> list:
    """Sessions where the trace is present on every analysed trial."""
    cols = _feature_cols(t_, conv)
    ses = wide.loc[wide[cols].notna().all(axis=1), "ses_idx"].unique()
    return [x for x in ses if wide.loc[wide.ses_idx == x, cols].notna().all().all()]


def headline(T: dict, s: Settings) -> pd.DataFrame:
    """The ME-unique contrast (and DA, NE unique, ME alone) for the primary score, every convention."""
    te = T["tests"]
    te = te[(te["me_trace"] == s.me_trace) & (te["contrast"].isin(list(UNIQUE.values())))]
    return te.drop(columns="per_mouse").sort_values(["score_type", "convention", "target", "contrast"])


# ======================================================================================
# RPE sections on stage 4's own rows (I-3, I-4): Rachel's PSTH recipe, PSTHs by RPE third,
# the analysis behind paper panels 6c / 6d / 7c, and the omission floor
# ======================================================================================
#: Rachel's six RPE groups: labels (her ``RPE-binned3`` edges) and colours (unrewarded dark -> light grey, rewarded
#: light -> dark gold as RPE rises)
GROUP_LABELS = ["-1 to -0.67", "-0.67 to -0.33", "-0.33 to 0", "0 to 0.33", "0.33 to 0.67", "0.67 to 1"]
GROUP_COLORS = ["#2b2b2b", "#6e6e6e", "#b0b0b0", "#ecd28f", "#c9962b", "#7a5400"]
#: Rachel's edges cut on RPE alone (the grouping before ``fe60110``)
LEGACY_EDGES = np.r_[np.arange(-1, 0.99, 1 / 3), 1.001]
RPE_GROUPINGS = ("outcome_first", "legacy_rpe_cut")
REG_SIGNAL = {"latNAcc": "DA", "PL": "NE", "ME": "ME"}
THIRD_COLOR = {True: ["#F0D9A0", "#D9A93C", "#8C6200"], False: ["#C8C8C8", "#8C8C8C", "#3A3A3A"]}
#: 6d: lowest and highest group of each outcome
P6D_PICK = {0: ("unrewarded", "low"), 2: ("unrewarded", "high"), 3: ("rewarded", "low"), 5: ("rewarded", "high")}
#: omission floor: the starting levels (column of the trial rows) and the post-outcome measures
FLOOR_START_COL = {"before": "preout", "tail": "tail_win", "precue": "pre"}
FLOOR_START_LABEL = {"before": "level just before the outcome (−0.2–0 s)",
                     "tail": "held-out tail at the outcome (stage 6 tail_win)",
                     "precue": "pre-cue level (−1–0 s before the go cue)"}
FLOOR_MEASURES = ["minimum", "dip_mean", "maximum", "mean_0_2", "drop", "change", "t_min", "t_max", "dur_below0",
                  "width_half"]
FLOOR_LABEL = {"minimum": "minimum 0–2 s", "dip_mean": "mean in the dip window", "maximum": "maximum 0–2 s",
               "mean_0_2": "mean 0–2 s", "drop": "minimum − level before", "change": "mean 0–2 s − level before",
               "t_min": "time of the minimum (s)", "t_max": "time of the maximum (s)",
               "dur_below0": "time below 0 z in 0–2 s (s)", "width_half": "time below half depth in 0–2 s (s)"}
#: the slope test: (signal, outcome) -> measures; DA unrewarded is the question, the rest are the control
FLOOR_TESTS = {("DA", "unrewarded"): ["minimum", "dip_mean", "mean_0_2"],
               ("DA", "rewarded"): ["maximum", "mean_0_2"],
               ("NE", "unrewarded"): ["maximum", "mean_0_2"],
               ("NE", "rewarded"): ["maximum", "mean_0_2"],
               ("ME", "unrewarded"): ["mean_0_2"], ("ME", "rewarded"): ["mean_0_2"]}
GAP_LABELS = ["4.5–8.5 s", "8.5–21 s", "21–44 s", "> 44 s"]
GAP_COLORS = ["#440154", "#31688e", "#35b779", "#b5de2b"]


def rpe_group(rpe, rewarded, rule: str = "outcome_first") -> np.ndarray:
    """Six RPE groups 0..5 (float, NaN where none).

    ``outcome_first`` (default since ``fe60110``): sorted by outcome first, 0-2 unrewarded and 3-5 rewarded, thirds
    of RPE within the outcome (unrewarded RPE = -Q_chosen in [-1, 0], rewarded RPE = 1 - Q_chosen in [0, 1]);
    right-closed, the lowest value included. ``legacy_rpe_cut``: Rachel's ``RPE-binned3`` edges cut on RPE alone
    (right-closed); it puts unrewarded trials with Q_chosen = 0 (RPE exactly 0) into the lowest rewarded group,
    because the computed edge at 0 is -2e-16. It would leave out a trial with RPE exactly -1 (not right-closed at the
    lowest edge), but stage 4 has none (lowest unrewarded RPE -0.99999999998). On stage 4's rows the two rules group
    every row; they differ by 1,565 DA, 518 NE and 1,124 ME site-trials (legacy group 3 -> group 2), and Rachel's
    >= 5-trial cell rule then drops 88 DA site-trials under the legacy cut against 68 under this one.
    """
    rpe, rewarded = np.asarray(rpe, float), np.asarray(rewarded, bool)
    if rule == "legacy_rpe_cut":
        return np.asarray(pd.cut(rpe, LEGACY_EDGES, right=True, labels=False), float)
    if rule != "outcome_first":
        raise ValueError(f"rpe_grouping must be one of {RPE_GROUPINGS}, not {rule!r}")
    third = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    un = pd.cut(rpe, third - 1.0, right=True, labels=False, include_lowest=True)
    rw = pd.cut(rpe, third, right=True, labels=False, include_lowest=True)
    return np.where(rewarded, rw + 3, un).astype(float)


def _grid(ab, step: float = 0.05) -> np.ndarray:
    return np.round(np.arange(ab[0], ab[1] + 1e-9, step), 3)


def _nanmean0(m) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m, 0)


def _rcount(rows: list, section: str, step: str, d: pd.DataFrame, excluded: str = "",
            before: Optional[pd.DataFrame] = None) -> None:
    """Counts per region: mice, sites, sessions, trials (unique session x trial), site-trial rows; with ``before``,
    the site-trial rows of that region the step removed."""
    for reg, g in d.groupby("region"):
        ex = excluded
        if before is not None:
            ex = f"{int((before['region'] == reg).sum()) - len(g)} site-trial rows" + (f"; {excluded}" if excluded else "")
        rows.append(dict(section=section, step=step, region=reg, signal=REG_SIGNAL.get(reg, reg),
                         mice=g["subject"].nunique(), sites=g["site"].nunique() if "site" in g else np.nan,
                         sessions=g["ses_idx"].nunique(), trials=g.drop_duplicates(["ses_idx", "trial"]).shape[0],
                         site_trials=len(g), excluded=ex))


def _to_mouse(ses: pd.DataFrame, keys: Sequence[str], value_cols: Sequence[str], trial_col: str = "trials",
              site_col: str = "site") -> pd.DataFrame:
    """Session rows -> site means -> mouse means of ``value_cols`` per ``keys``; trials summed, sessions and sites
    counted per mouse (``fig/paper_2026_12/common.to_mouse``)."""
    keys = list(keys)
    site = ses.groupby(keys + ["mouse", site_col])[list(value_cols)].mean()
    mouse = site.groupby(level=keys + ["mouse"]).mean()
    agg = ses.groupby(keys + ["mouse"]).agg(trials=(trial_col, "sum"), sessions=("session", "nunique"),
                                            sites=(site_col, "nunique"))
    return mouse.join(agg).reset_index()


def _trace_rows(ses_rows: list, keys: Sequence[str], lg: np.ndarray) -> pd.DataFrame:
    """Session-level traces (dicts with ``keys``, mouse, site, session, trials, trace, n_at) -> mouse-level long table
    (session -> site -> mouse; ``common.trace_rows``)."""
    x = pd.DataFrame(ses_rows)
    keys = list(keys)
    out = []
    for k, g in x.groupby(keys + ["mouse"], sort=True):
        site = g.groupby("site")["trace"].apply(lambda v: _nanmean0(np.vstack(v.to_numpy())))
        val = _nanmean0(np.vstack(site.to_numpy()))
        n_at = np.sum(np.vstack(g["n_at"].to_numpy()), 0)
        out.append(pd.DataFrame(dict(zip(keys + ["mouse"], k), time_s=lg, value=val, trials_at_time=n_at,
                                     trials=int(g["trials"].sum()), sessions=g["session"].nunique(),
                                     sites=g["site"].nunique())))
    return pd.concat(out, ignore_index=True)


def _window_mean(tr: pd.DataFrame, a: float, b: float, keys: Sequence[str], time_col: str = "time_s",
                 mouse_col: str = "mouse") -> pd.DataFrame:
    sel = (tr[time_col] >= a - 1e-9) & (tr[time_col] < b - 1e-9)
    return tr[sel].groupby(list(keys) + [mouse_col])["value"].mean().reset_index()


def _paired(w: pd.DataFrame, by: str, hi, lo, keys: Sequence[str], value: str = "value", label: str = "",
            mouse_col: str = "mouse") -> list:
    """Per mouse ``value`` at ``by == hi`` minus at ``by == lo``, per ``keys``: mean, mice positive, Wilcoxon p."""
    rows = []
    for k, g in (w.groupby(list(keys)) if keys else [((), w)]):
        p = g.pivot_table(index=mouse_col, columns=by, values=value)
        if hi not in p or lo not in p:
            continue
        dlt = (p[hi] - p[lo]).dropna()
        m, pv, n = wilcoxon_animals(dlt.to_numpy())
        rows.append(dict(**dict(zip(keys, k if isinstance(k, tuple) else (k,))), contrast=f"{hi} minus {lo}",
                         measure=label or value, mean=m, mice_positive=int((dlt > 0).sum()), mice=n, p_wilcoxon=pv))
    return rows


# ---- per-session work ---------------------------------------------------------------
def kernel_prediction(rec: dict, chans: Sequence[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Stage 3 section 5's default between-trial kernel (= stage 4's ``iti_me_lick``: bottom ME + lick rate with the
    choice lick kept, 12 raised cosines, ridge fit on ``iti_span``), fit per site x session; ``{channel: (observed
    (missing samples NaN), prediction)}`` over the whole session (``rpe_psth.kernel_cue``, ``common.kernel_prediction``)."""
    Y = np.column_stack([np.asarray(rec["z"][c], float) for c in chans])
    lick = mk.lick_rate(rec, keep_choice=True)[0]
    _, masks = mk.session_masks(rec, span=mk.COS_SPAN)
    X = mk.design([np.asarray(rec["me"], float), lick], "cos")
    # missing samples (lags off the grid, FIP gaps, empty ME bins) out of the fit; observed and prediction stay
    # missing there (review IMP-1 / IMP-2)
    P = X @ mk.fit(X, Y, masks["iti_span"] & mk.finite_rows(X, Y))
    return {c: (Y[:, j], P[:, j]) for j, c in enumerate(chans)}


def _signal(rec, sig, reg):
    x = rec["me"] if reg == "ME" else rec["z"].get(sig)
    return None if x is None else np.asarray(x, float)


def _rachel_session(rec, g, sd) -> list:
    """Rachel's recipe for one session: choice-aligned, continuous; raw and minus the mean of the 1 s before the go
    cue; session mean per (site, group) cell (``rpe_rachel_psth.traces``)."""
    lg = _grid(sd["rachel_lags"])
    pre_lags = np.round(np.arange(sd["rachel_pre"][0], sd["rachel_pre"][1] - 1e-9, 0.05), 3)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for (sig, reg, site, subj), gg in g.groupby(["signal", "region", "site", "subject"]):
            x = _signal(rec, sig, reg)
            if x is None:
                continue
            inf = np.full(len(gg), np.inf)
            mat = s4.peri(x, rec["t0"], rec["fs"], gg["choice_time"].to_numpy(float), inf, lg)
            pre = np.nanmean(s4.peri(x, rec["t0"], rec["fs"], gg["go_cue"].to_numpy(float), inf, pre_lags), 1)
            b = gg["bin"].to_numpy(int)
            for k in np.unique(b):
                sel = b == k
                for kind, m in (("raw", mat[sel]), ("baselined", mat[sel] - pre[sel, None])):
                    rows.append(dict(region=reg, subject=subj, site=site, ses_idx=rec["ses_idx"], bin=int(k),
                                     kind=kind, n=int(sel.sum()), trace=np.nanmean(m, 0), pre=np.nanmean(pre[sel])))
    return rows


def _thirds_session(rec, g, sd, kp) -> list:
    """Stage 4's within-outcome RPE thirds: outcome- and go-cue-aligned matrices as in stage 4's grid (cut at the
    next go cue; outcome-aligned samples before the go cue blanked; float32), raw and minus the pre-cue level; the
    go-cue-aligned kernel residual and prediction for DA and NE (``rpe_psth.traces``)."""
    fl = s4.trial_flags(rec["trials"])
    go, out, nxt = (fl[c].to_numpy(float) for c in ("go_cue", "outcome", "next_cue"))
    lc = _grid(sd["thirds_lags"])
    lch = _grid(sd["thirds_lags"])
    pre_sel = (lc >= -1.0 - 1e-9) & (lc < 0.0 - 1e-9)
    pos = pd.Series(np.arange(len(fl)), index=fl["trial"].to_numpy())
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for (sig, reg, site, subj), gs in g.groupby(["signal", "region", "site", "subject"]):
            x = _signal(rec, sig, reg)
            if x is None:
                continue
            cue = s4.peri(x, rec["t0"], rec["fs"], go, nxt, lc)
            ch = s4.peri(x, rec["t0"], rec["fs"], out, nxt, lch)
            ch[(out[:, None] + lch[None, :]) < go[:, None] - 1e-9] = np.nan
            cue, ch = cue.astype(np.float32), ch.astype(np.float32)
            mats_all = [("outcome", ch), ("cue", cue)]
            if reg != "ME":
                Y, P = kp[sig]
                mats_all += [("cue_resid", s4.peri(Y - P, rec["t0"], rec["fs"], go, nxt, lc)),
                             ("cue_pred", s4.peri(P, rec["t0"], rec["fs"], go, nxt, lc))]
            for (rew, b), gg in gs.groupby(["rewarded", "rpe_bin"]):
                idx = pos.reindex(gg["trial"].to_numpy()).dropna().astype(int).to_numpy()
                if not len(idx):
                    continue
                pre = np.nanmean(cue[idx][:, pre_sel], 1)
                for align, mat in mats_all:
                    raw = mat[idx]
                    p0 = np.nanmean(raw[:, pre_sel], 1) if align.startswith("cue") else pre
                    for kind, m in (("raw", raw), ("baselined", raw - p0[:, None])):
                        rows.append(dict(region=reg, subject=subj, site=site, ses_idx=rec["ses_idx"],
                                         rewarded=bool(rew), rpe_bin=int(b), kind=kind, align=align, n=len(idx),
                                         trace=np.nanmean(m, 0), frac=np.mean(np.isfinite(m), 0)))
    return rows


def _lick_rate_smoothed(rec, k: int) -> np.ndarray:
    """The one lick rate (:func:`shared.movement_kernel.lick_rate`: S-4 v2 licks, choice lick kept, per 50 ms bin);
    a causal running mean of ``k`` samples when k > 1 (review L-1; until 2026-12-19 centred)."""
    return mk.lick_rate(rec, keep_choice=True, smooth_samples=k)[0]


def _p6c_session(rec, g, sd) -> Tuple[list, list]:
    """6c: lick rate and ME choice-aligned by RPE group, each (session, trial) once."""
    lg = _grid(sd["rachel_lags"])
    series = (("lick rate", _lick_rate_smoothed(rec, sd["lick_smooth"])), ("ME", np.asarray(rec["me"], float)))
    rows, rpe = [], []
    subj = str(rec["subject"])
    for b, gb in g.groupby("bin"):
        rpe.append(dict(mouse=subj, session=rec["ses_idx"], rpe_bin=int(b), trials=len(gb),
                        rpe=gb[sd["expectation"]].mean(), rewarded_share=gb["rewarded"].mean()))
        inf = np.full(len(gb), np.inf)
        for meas, x in series:
            M = s4.peri(x, rec["t0"], rec["fs"], gb["choice_time"].to_numpy(float), inf, lg)
            rows.append(dict(measure=meas, rpe_bin=int(b), mouse=subj, site=subj, session=rec["ses_idx"],
                             trials=len(gb), trace=_nanmean0(M), n_at=np.isfinite(M).sum(0)))
    return rows, rpe


def _p6d_session(rec, g, sd, kp) -> Tuple[list, list]:
    """6d: choice-aligned NE (observed), the kernel's prediction and the remainder, lowest and highest group of each
    outcome."""
    lg = _grid(sd["rachel_lags"])
    rows, binrows = [], []
    subj = str(rec["subject"])
    for (sig, site, b), gg in g.groupby(["signal", "site", "bin"]):
        outcome, level = P6D_PICK[int(b)]
        inf = np.full(len(gg), np.inf)
        ct = gg["choice_time"].to_numpy(float)
        Mo = s4.peri(np.asarray(rec["z"][sig], float), rec["t0"], rec["fs"], ct, inf, lg)
        Mp = s4.peri(kp[sig][1], rec["t0"], rec["fs"], ct, inf, lg)
        Mp[~np.isfinite(Mo)] = np.nan
        binrows.append(dict(mouse=subj, site=site, session=rec["ses_idx"], rpe_bin=int(b), outcome=outcome,
                            bin=level, trials=len(gg), rpe=gg[sd["expectation"]].mean(),
                            rewarded_share=gg["rewarded"].mean()))
        for kind, M in zip(("observed", "predicted", "remainder"), (Mo, Mp, Mo - Mp)):
            rows.append(dict(outcome=outcome, bin=level, rpe_bin=int(b), trace_kind=kind, mouse=subj, site=site,
                             session=rec["ses_idx"], trials=len(gg), trace=_nanmean0(M), n_at=np.isfinite(M).sum(0)))
    return rows, binrows


def _floor_session(rec, g, sd) -> Tuple[pd.DataFrame, np.ndarray]:
    """Per trial (FIP rows): the signal 0-2 s after the outcome as recorded, cut at the next go cue: minimum, maximum,
    their times, the mean in the dip window, time below 0 z and below ``floor_half_depth`` of the way from the level
    before the outcome to the minimum; the percentile of the minimum in the session's own distribution of that
    signal (all samples) and the session's 1st, 5th, 10th percentiles. Also the traces (float32, rows as the frame)."""
    win = _grid((sd["floor_window"][0], sd["floor_window"][1] - 0.05))
    dip = (win >= sd["dip_window"][0] - 1e-9) & (win < sd["dip_window"][1] - 1e-9)
    lw = tuple(sd["floor_level_window"])
    out, Ms = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for sig, gg in g.groupby("signal"):
            x = np.asarray(rec["z"][sig], float)
            M = s4.peri(x, rec["t0"], rec["fs"], gg["outcome"].to_numpy(float), gg["next_cue"].to_numpy(float), win)
            fin = np.isfinite(M)
            anyf = fin.any(1)
            lo = np.where(fin, M, np.inf)
            hi = np.where(fin, M, -np.inf)
            imin, imax = lo.argmin(1), hi.argmax(1)
            mn = np.where(anyf, lo.min(1), np.nan)
            mx = np.where(anyf, hi.max(1), np.nan)
            if lw == (-0.2, 0.0):
                before = gg["preout"].to_numpy(float)           # S-4 baseline_preoutcome
            else:
                lg = _grid((lw[0], lw[1] - 0.05))
                before = np.nanmean(s4.peri(x, rec["t0"], rec["fs"], gg["outcome"].to_numpy(float),
                                            np.full(len(gg), np.inf), lg), 1)
            thr = before - sd["floor_half_depth"] * (before - mn)
            step = 1.0 / rec["fs"]
            srt = np.sort(x[np.isfinite(x)])
            pct = np.where(anyf, np.searchsorted(srt, mn) / len(srt) * 100, np.nan)
            p1, p5, p10 = np.nanpercentile(x, [1, 5, 10])
            out.append(pd.DataFrame(dict(
                ses_idx=rec["ses_idx"], trial=gg["trial"].to_numpy(), site=gg["site"].to_numpy(), minimum=mn,
                maximum=mx, t_min=np.where(anyf, win[imin], np.nan), t_max=np.where(anyf, win[imax], np.nan),
                dip_mean=np.nanmean(np.where(dip[None, :], M, np.nan), 1),
                dur_below0=np.where(anyf, (fin & (M < 0)).sum(1) * step, np.nan),
                width_half=np.where(anyf & np.isfinite(thr), (fin & (M < thr[:, None])).sum(1) * step, np.nan),
                n_samples=fin.sum(1), level_before=before, pct_min=pct, ses_p1=p1, ses_p5=p5, ses_p10=p10)))
            Ms.append(M.astype(np.float32))
    if not out:
        return pd.DataFrame(), np.zeros((0, len(win)), np.float32)
    return pd.concat(out, ignore_index=True), np.vstack(Ms)


def _dff_session(args) -> list:
    """One session's dF/F mean and SD per channel (the asset's ``data`` over the stored window; the z the sections
    use is (dF/F - mean) / SD)."""
    sel, data_dir = args
    from shared import fip_sessions as fsn
    with threadpool_limits(1):
        rec = fsn.load_sessions(sel, [data_dir], fs=s4.FS, window="stored", me_root=None, onset_fs=None,
                                verbose=False)[0]
    return [dict(ses_idx=rec["ses_idx"], signal=c, dff_mean=float(np.nanmean(np.asarray(v, float))),
                 dff_sd=float(np.nanstd(np.asarray(v, float)))) for c, v in rec["dff"].items()]


def _gap_session(rec, g, sd, tail_col: str) -> list:
    """Sums and counts of outcome-aligned traces (cut at the next go cue) per (site, outcome, gap group, kind):
    ``raw`` and ``tc`` (minus the trial's tail, one number per trial) (``m12l3_reward_time_traces.one_session``)."""
    lg = _grid(sd["gap_lags"])
    fl = s4.trial_flags(rec["trials"]).set_index("trial")
    out = []
    for (sig, site), r in g.groupby(["signal", "site"]):
        x = np.asarray(rec["z"][sig], float)
        tr = fl.loc[r["trial"].to_numpy()]
        m = s4.peri(x, rec["t0"], rec["fs"], tr["outcome"].to_numpy(), tr["next_cue"].to_numpy(), lg)
        mt_ = m - r[tail_col].to_numpy(float)[:, None]
        for (cur, gap), ix in r.groupby(["cur", "gap"]).indices.items():
            for kind, M in (("raw", m), ("tc", mt_)):
                out.append(dict(subject=str(r["subject"].iloc[0]), region=r["region"].iloc[0], site=site,
                                ses_idx=rec["ses_idx"], cur=cur, gap=int(gap), kind=kind, s=np.nansum(M[ix], 0),
                                n=np.isfinite(M[ix]).sum(0), trials=len(ix)))
    return out


def _rpe_session(args) -> dict:
    """All per-session work of the RPE sections for one record (one BLAS thread)."""
    rec, parts, sd = args
    with threadpool_limits(1):
        res = {}
        chans = sorted({c for k in ("thirds", "p6d") if k in parts for c in
                        parts[k].loc[parts[k]["region"] != "ME", "signal"].unique()})
        kp = kernel_prediction(rec, chans) if chans else {}
        if "rachel" in parts:
            res["rachel"] = _rachel_session(rec, parts["rachel"], sd)
        if "thirds" in parts:
            res["thirds"] = _thirds_session(rec, parts["thirds"], sd, kp)
        if "p6c" in parts:
            res["p6c"] = _p6c_session(rec, parts["p6c"], sd)
        if "p6d" in parts:
            res["p6d"] = _p6d_session(rec, parts["p6d"], sd, kp)
        if "floor" in parts:
            res["floor"] = _floor_session(rec, parts["floor"], sd)
        if "gap" in parts:
            res["gap"] = _gap_session(rec, parts["gap"], sd, sd["gap_tail_col"])
        return res


def _map_sessions(recs, parts_by_ses: Dict[str, dict], sd: dict, n_jobs: int) -> Dict[str, list]:
    jobs = [(r, parts_by_ses[r["ses_idx"]], sd) for r in recs if r["ses_idx"] in parts_by_ses]
    res: Dict[str, list] = {}
    with ProcessPoolExecutor(n_jobs) as ex:
        for r in ex.map(_rpe_session, jobs, chunksize=2):
            for k, v in r.items():
                res.setdefault(k, []).append(v)
    return res


# ---- rows ---------------------------------------------------------------------------
def group_rows(d: pd.DataFrame, s, counts: list, regions: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Stage 4's long frame with Rachel's six RPE groups (``s.rpe_grouping``), rows with a group, choice and go-cue
    time, and (site, session, group) cells with >= ``s.group_min_trials`` trials (Rachel's rule)."""
    d = d if regions is None else d[d["region"].isin(list(regions))]
    d = d.copy()
    _rcount(counts, "groups", "stage 4 long frame (shared.stage4_trials), these regions", d)
    d["bin"] = rpe_group(d[s.expectation], d["rewarded"], s.rpe_grouping)
    d0 = d
    d = d.dropna(subset=["bin", "choice_time", "go_cue"]).copy()
    d["bin"] = d["bin"].astype(int)
    _rcount(counts, "groups", f"with an RPE group ({s.rpe_grouping}), choice and go-cue time", d, before=d0)
    d0 = d
    n = d.groupby(["site", "ses_idx", "bin"])["trial"].transform("size")
    d = d[n >= s.group_min_trials].copy()
    _rcount(counts, "groups", f"site x session x group cells with >= {s.group_min_trials} trials (Rachel's rule)", d,
            before=d0)
    d["subject"] = d["subject"].astype(str)
    return d


def reward_gaps(trials: pd.DataFrame) -> pd.DataFrame:
    """Every trial with ``s_lastR`` (seconds from the outcome of the most recent earlier rewarded trial to this go
    cue; ``rewarded`` of the trial table = water delivered, earned or auto water, review H-1) and ``n_back``
    (``m12l3_response_by_reward_time.trial_times``)."""
    T = trials[["ses_idx", "trial", "go_cue", "outcome", "rewarded"]].sort_values(["ses_idx", "trial"])
    T = T.reset_index(drop=True)
    rew = T["rewarded"].to_numpy(bool)
    T["_tw"] = np.where(rew, T["outcome"], np.nan)
    T["_iw"] = np.where(rew, T.groupby("ses_idx").cumcount(), np.nan)
    g = T.groupby("ses_idx")
    last_t = g["_tw"].transform(lambda x: x.shift(1).ffill())
    last_i = g["_iw"].transform(lambda x: x.shift(1).ffill())
    T["s_lastR"] = T["go_cue"] - last_t
    T["n_back"] = g.cumcount() - last_i
    return T[["ses_idx", "trial", "s_lastR", "n_back"]]


def floor_rows(d: pd.DataFrame, s, counts: list) -> pd.DataFrame:
    """Stage 4's long frame (DA, NE, ME) with stage 6 section 5's held-out tail (``tail_win`` at the outcome + 1 s,
    ``tail_cue``) and its covariate flag ``s5_ok``; rows with every section 5 covariate."""
    s5 = pd.read_parquet(os.path.join(s.s6_dir, "s5_rows.parquet"),
                         columns=["ses_idx", "trial", "site", "pre", "tail_cue", "tail_win", "s5_ok"])
    x = d.merge(s5.rename(columns={"pre": "pre_s6"}), on=["ses_idx", "trial", "site"], how="left", validate="1:1")
    if not np.allclose(x["pre"], x["pre_s6"], equal_nan=True):
        raise ValueError("stage 6's s5_rows are not stage 4's rows (pre-cue levels differ)")
    _rcount(counts, "omission_floor", "stage 4 long frame, with stage 6's section 5 columns merged", x)
    x0 = x
    x = x[x["s5_ok"].fillna(False).astype(bool)].copy()
    _rcount(counts, "omission_floor", "with every stage 6 section 5 covariate (s5_ok)", x, before=x0)
    x["subject"] = x["subject"].astype(str)
    x["outcome_name"] = np.where(x["rewarded"], "rewarded", "unrewarded")
    x["signal_name"] = x["region"].map(REG_SIGNAL)
    return x.drop(columns="pre_s6")


# ---- summaries ----------------------------------------------------------------------
def rachel_tables(rows: list, s) -> Dict[str, pd.DataFrame]:
    """Session-level rows -> site traces (Rachel's unit), mouse traces (session -> site -> mouse), pre-cue level by
    group at both levels, counts per region x group."""
    lg = _grid(s.rachel_lags)
    x = pd.DataFrame(rows).sort_values(["ses_idx", "region", "site", "bin", "kind"], kind="stable")
    keys = ["region", "bin", "kind"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        site = x.groupby(keys + ["subject", "site"])["trace"].apply(lambda v: np.nanmean(np.stack(v.to_numpy()), 0))
        mouse = site.groupby(level=keys + ["subject"]).apply(lambda v: np.nanmean(np.stack(v.to_numpy()), 0))
    st_ = pd.concat([pd.DataFrame(dict(zip(keys + ["subject", "site"], k), lag_s=lg, value=v))
                     for k, v in site.items()], ignore_index=True)
    mo = pd.concat([pd.DataFrame(dict(zip(keys + ["subject"], k), lag_s=lg, value=v))
                    for k, v in mouse.items()], ignore_index=True)
    raw = x[x["kind"] == "raw"]
    pre = raw.groupby(["region", "bin", "subject", "site"])["pre"].mean().reset_index()
    pre_m = pre.groupby(["region", "bin", "subject"])["pre"].mean().reset_index()
    n = raw.groupby(["region", "bin"]).agg(trials=("n", "sum"), sessions=("ses_idx", "nunique"),
                                           sites=("site", "nunique"), mice=("subject", "nunique")).reset_index()
    return dict(rachel_traces_site=st_, rachel_traces_mouse=mo, rachel_precue_site=pre, rachel_precue_mouse=pre_m,
                rachel_bin_counts=n)


def rachel_offset(T: dict, s) -> pd.DataFrame:
    """High minus low expectation (rewarded: group 3 - 5; unrewarded: 0 - 2) per mouse, on the raw traces: the
    pre-cue level, and the mean in each ``s.offset_windows`` window after the choice (figure plan gap 5)."""
    mo, pre = T["rachel_traces_mouse"], T["rachel_precue_mouse"]
    rows = []
    for reg in sorted(mo["region"].unique()):
        for outcome, (hi_exp, lo_exp) in (("rewarded", (3, 5)), ("unrewarded", (0, 2))):
            vals = {"pre-cue (−1–0 s before the go cue)": pre[pre["region"] == reg].pivot(
                index="subject", columns="bin", values="pre")}
            raw = mo[(mo["region"] == reg) & (mo["kind"] == "raw")]
            for name, a, b in s.offset_windows:
                w = raw[(raw["lag_s"] >= a - 1e-9) & (raw["lag_s"] < b - 1e-9)]
                vals[f"{name} after the choice"] = w.groupby(["subject", "bin"])["value"].mean().unstack()
            for name, p in vals.items():
                if hi_exp not in p or lo_exp not in p:
                    continue
                dlt = (p[hi_exp] - p[lo_exp]).dropna()
                m, pv, n = wilcoxon_animals(dlt.to_numpy())
                rows.append(dict(region=reg, signal=REG_SIGNAL[reg], outcome=outcome, window=name,
                                 contrast=f"group {hi_exp} (high expectation) minus group {lo_exp}", mean=m,
                                 mice_positive=int((dlt > 0).sum()), mice=n, p_wilcoxon=pv,
                                 high=float(p[hi_exp].mean()), low=float(p[lo_exp].mean())))
    return pd.DataFrame(rows)


def thirds_tables(rows: list, s) -> Dict[str, pd.DataFrame]:
    lc = _grid(s.thirds_lags)
    x = pd.DataFrame(rows).sort_values(["ses_idx", "region", "site"], kind="stable")
    keys = ["region", "rewarded", "rpe_bin", "kind", "align"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        site = x.groupby(keys + ["subject", "site"])["trace"].apply(lambda v: np.nanmean(np.stack(v), 0))
        mouse = site.groupby(level=keys + ["subject"]).apply(lambda v: np.nanmean(np.stack(v), 0))
        fsite = x.groupby(keys + ["subject", "site"])["frac"].apply(lambda v: np.nanmean(np.stack(v), 0))
        fmouse = fsite.groupby(level=keys + ["subject"]).apply(lambda v: np.nanmean(np.stack(v), 0))
    out = [pd.DataFrame(dict(zip(keys + ["subject"], k), lag_s=lc, value=v, frac=fmouse[k])) for k, v in mouse.items()]
    tr = pd.concat(out, ignore_index=True)
    n = x[x["align"] == "outcome"].groupby(keys)[["n"]].sum().reset_index().rename(columns={"n": "trials"})
    return dict(thirds_traces=tr, thirds_counts=n)


def p6c_tables(res: list, s, counts: list) -> Dict[str, pd.DataFrame]:
    lg = _grid(s.rachel_lags)
    rows = [r for a, _ in res for r in a]
    rpe = pd.DataFrame([r for _, b in res for r in b])
    tr = _trace_rows(rows, ["measure", "rpe_bin"], lg).drop(columns="sites")
    bins = rpe.groupby(["mouse", "rpe_bin"]).agg(mean_rpe=("rpe", "mean"), trials=("trials", "sum"),
                                                 sessions=("session", "nunique"),
                                                 rewarded_share=("rewarded_share", "mean")).reset_index()
    for x in (tr, bins):
        x["bin_label"] = [GROUP_LABELS[b] for b in x["rpe_bin"]]
        x["outcome"] = ["rewarded" if b >= 3 else "unrewarded" for b in x["rpe_bin"]]
    tr = tr.merge(bins[["mouse", "rpe_bin", "mean_rpe"]], on=["mouse", "rpe_bin"])
    a, b = s.panel_window
    w = _window_mean(tr, a, b, ["measure", "rpe_bin", "outcome"])
    tests = []
    for (meas, oc_), g in w.groupby(["measure", "outcome"]):
        hi, lo = (5, 3) if oc_ == "rewarded" else (2, 0)
        tests += _paired(g.assign(measure_=meas, outcome_=oc_), "rpe_bin", hi, lo, ["measure_", "outcome_"],
                         label=f"{a:g}-{b:g} s mean after choice")
    tests = pd.DataFrame(tests).rename(columns={"measure_": "trace_measure", "outcome_": "outcome"})
    per_bin = bins.groupby(["rpe_bin", "bin_label", "outcome"]).agg(
        mice=("mouse", "nunique"), trials=("trials", "sum"), sessions=("sessions", "sum")).reset_index()
    pc = pd.concat([pd.DataFrame(counts), per_bin.assign(step="per bin, trials counted once per session x trial")],
                   ignore_index=True)
    return dict(p6c_traces=tr, p6c_bins=bins, p6c_summary=w.rename(columns={"value": "mean_0_2s"}), p6c_tests=tests,
                p6c_counts=pc)


def p6d_tables(res: list, s, counts: list) -> Dict[str, pd.DataFrame]:
    lg = _grid(s.rachel_lags)
    rows = [r for a, _ in res for r in a]
    b = pd.DataFrame([r for _, x in res for r in x])
    tr = _trace_rows(rows, ["outcome", "bin", "rpe_bin", "trace_kind"], lg).rename(columns={"trace_kind": "trace"})
    bins = _to_mouse(b.rename(columns={"rpe": "mean_rpe"}), ["outcome", "bin", "rpe_bin"],
                     ["mean_rpe", "rewarded_share"])
    a0, b0 = s.panel_window
    w = _window_mean(tr, a0, b0, ["outcome", "bin", "trace"])
    tests = []
    for (oc_, kind), g in w.groupby(["outcome", "trace"]):
        tests += _paired(g.assign(outcome_=oc_, trace_=kind), "bin", "high", "low", ["outcome_", "trace_"],
                         label=f"{a0:g}-{b0:g} s mean after choice")
    tests = pd.DataFrame(tests).rename(columns={"outcome_": "outcome", "trace_": "trace"})
    per = bins.groupby(["outcome", "bin", "rpe_bin"]).agg(mice=("mouse", "nunique"), trials=("trials", "sum"),
                                                          sessions=("sessions", "sum"), sites=("sites", "sum")).reset_index()
    pc = pd.concat([pd.DataFrame(counts), per.assign(step="per bin (site x trial rows)")], ignore_index=True)
    return dict(p6d_traces=tr, p6d_bins=bins, p6d_summary=w.rename(columns={"value": "mean_0_2s"}), p6d_tests=tests,
                p6d_counts=pc)


P7C_VALUES = ["mean_rpe", "rewarded_share", "precue", "tail", "precue_session_mean_removed", "tail_session_mean_removed"]


def p7c_tables(g: pd.DataFrame, s, counts: list) -> Dict[str, pd.DataFrame]:
    """Pre-cue level and the held-out tail at the cue by RPE group, as computed and with the site x session mean
    removed (the tail has no intercept)."""
    s5 = pd.read_parquet(os.path.join(s.s6_dir, "s5_rows.parquet"),
                         columns=["ses_idx", "trial", "site", "tail_cue", "pre", "s5_ok"])
    d = g.merge(s5.rename(columns={"pre": "pre_s6"}), on=["ses_idx", "trial", "site"], how="left", validate="1:1")
    if not np.allclose(d["pre"], d["pre_s6"], equal_nan=True):
        raise ValueError("stage 6's s5_rows are not stage 4's rows")
    lost = d[~np.isfinite(d["tail_cue"])]
    d = d[np.isfinite(d["tail_cue"])].copy()
    _rcount(counts, "rpe_panels 7c", "with a held-out tail at the cue (stage 6 tail_cue)", d,
            excluded=f"{len(lost)} site-trial rows without tail_cue")
    for c, src in (("precue_session_mean_removed", "pre"), ("tail_session_mean_removed", "tail_cue")):
        d[c] = d[src] - d.groupby(["site", "ses_idx"])[src].transform("mean")
    d["signal_name"] = d["region"].map(REG_SIGNAL)
    ses = (d.groupby(["signal_name", "bin", "subject", "site", "ses_idx"])
           .agg(mean_rpe=(s.expectation, "mean"), rewarded_share=("rewarded", "mean"), precue=("pre", "mean"),
                tail=("tail_cue", "mean"), precue_session_mean_removed=("precue_session_mean_removed", "mean"),
                tail_session_mean_removed=("tail_session_mean_removed", "mean"), trials=("trial", "size"))
           .reset_index().rename(columns={"signal_name": "signal", "bin": "rpe_bin", "subject": "mouse",
                                          "ses_idx": "session"}))
    m = _to_mouse(ses, ["signal", "rpe_bin"], P7C_VALUES)
    m["bin_label"] = [GROUP_LABELS[b] for b in m["rpe_bin"]]
    m["outcome"] = np.where(m["rpe_bin"] >= 3, "rewarded", "unrewarded")
    tests = []
    for (sig, oc_), gg in m.groupby(["signal", "outcome"]):
        hi, lo = (5, 3) if oc_ == "rewarded" else (2, 0)
        for v in ("precue", "tail", "precue_session_mean_removed", "tail_session_mean_removed"):
            tests += _paired(gg.assign(signal_=sig, outcome_=oc_), "rpe_bin", hi, lo, ["signal_", "outcome_"], value=v)
    tests = pd.DataFrame(tests).rename(columns={"signal_": "signal", "outcome_": "outcome"})
    per = m.groupby(["signal", "rpe_bin", "bin_label"]).agg(
        mice=("mouse", "nunique"), trials=("trials", "sum"), sessions=("sessions", "sum"),
        rewarded_share_mean=("rewarded_share", "mean")).reset_index()
    pc = pd.concat([pd.DataFrame(counts), per.assign(step="per bin (site x trial rows)")], ignore_index=True)
    return dict(p7c_summary=m, p7c_tests=tests, p7c_counts=pc)


def _bin_within(x: pd.Series, k: int) -> pd.Series:
    return pd.qcut(x.rank(method="first"), k, labels=False)


def floor_summary(F: pd.DataFrame, s, keys: Sequence[str]) -> pd.DataFrame:
    """Per (signal, outcome, start, ``keys``) bin: session -> site -> mouse means of the starting levels, the
    measures and Q_chosen, and the within-session SD of each measure (cells with >= ``s.floor_min_sd_trials``)."""
    vals = ["before", "tail", "precue", "Q_chosen"] + FLOOR_MEASURES
    gk = ["signal_name", "outcome_name", "start"] + list(keys) + ["subject", "site", "ses_idx"]
    g = F.groupby(gk)
    ses = g[vals].mean()
    sd = g[FLOOR_MEASURES + ["before"]].std(ddof=1)
    n = g.size().rename("trials")
    sd.loc[n < s.floor_min_sd_trials] = np.nan
    ses = ses.join(sd.add_prefix("sd_")).join(n).reset_index().rename(
        columns={"signal_name": "signal", "outcome_name": "outcome", "subject": "mouse", "ses_idx": "session"})
    vcols = vals + ["sd_" + c for c in FLOOR_MEASURES + ["before"]]
    return _to_mouse(ses, ["signal", "outcome", "start"] + list(keys), vcols)


def floor_slopes(q: pd.DataFrame) -> pd.DataFrame:
    """Per mouse, OLS slope over the bins of each measure (and its SD) on the bin's mean starting level."""
    out = []
    ys = ["before", "tail", "precue"] + FLOOR_MEASURES + ["sd_" + c for c in FLOOR_MEASURES + ["before"]]
    for (sig, oc_, start, mouse), g in q.groupby(["signal", "outcome", "start", "mouse"]):
        x = g[start].to_numpy(float)
        for y in ys:
            v = g[y].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(v)
            b = np.polyfit(x[ok], v[ok], 1)[0] if ok.sum() >= 3 and np.unique(x[ok]).size > 1 else np.nan
            out.append(dict(signal=sig, outcome=oc_, start=start, mouse=mouse, measure=y, slope=b, bins=int(ok.sum())))
    return pd.DataFrame(out)


def floor_tests(sl: pd.DataFrame) -> pd.DataFrame:
    """Slope of each measure on the starting level: against 0 (common floor) and 1 (fixed response added to the
    baseline); and against the slope of the level before the outcome on the same starting level (the additive
    prediction when the start is the tail or the pre-cue level)."""
    rows = []
    for (sig, oc_, start, meas), g in sl.groupby(["signal", "outcome", "start", "measure"]):
        v = g.set_index("mouse")["slope"]
        ref = sl[(sl["signal"] == sig) & (sl["outcome"] == oc_) & (sl["start"] == start)
                 & (sl["measure"] == "before")].set_index("mouse")["slope"]
        m0, p0, n = wilcoxon_animals(v.to_numpy())
        _, p1, _ = wilcoxon_animals(v.to_numpy() - 1.0)
        dd = (v - ref.reindex(v.index)).to_numpy(float)
        md, pd_, _ = wilcoxon_animals(dd)
        f = v.dropna()
        rows.append(dict(signal=sig, outcome=oc_, start=start, measure=meas, slope_mean=m0,
                         slope_median=float(f.median()) if len(f) else np.nan, mice=n,
                         mice_above_0=int((f > 0).sum()), mice_above_1=int((f > 1).sum()), p_vs_0=p0, p_vs_1=p1,
                         before_slope_mean=float(ref.mean()) if len(ref) else np.nan,
                         minus_before_slope_mean=md, mice_above_before_slope=int((dd > 0).sum()),
                         p_vs_before_slope=pd_, per_mouse=json.dumps({k: round(float(x), 4) for k, x in f.items()})))
    return pd.DataFrame(rows)


def floor_q_tests(q3: pd.DataFrame) -> pd.DataFrame:
    """High minus low Q_chosen tercile within tail tercile (averaged over tail terciles), per measure and SD."""
    vals = ["Q_chosen", "tail", "before", "precue"] + FLOOR_MEASURES + ["sd_" + c for c in FLOOR_MEASURES + ["before"]]
    avg = q3.groupby(["signal", "outcome", "mouse", "q_bin"])[vals].mean().reset_index()
    out = []
    for v in vals:
        out += _paired(avg, "q_bin", 2, 0, ["signal", "outcome"], value=v)
    return pd.DataFrame(out)


# ---- omission floor: checks after the independent check (2026-12-16) ----------------
def _ols_coef(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _site_fits(x: pd.DataFrame, fit, min_trials: int) -> pd.DataFrame:
    """``fit(g) -> dict`` per subject x site x session with >= ``min_trials`` rows; then session -> site -> mouse."""
    rows = []
    for (m, site, ses), g in x.groupby(["subject", "site", "ses_idx"]):
        if len(g) < min_trials:
            continue
        r = fit(g)
        if r is not None:
            rows.append(dict(subject=m, site=site, ses_idx=ses, **r))
    S = pd.DataFrame(rows)
    if S.empty:
        return S, S
    vc = [c for c in S.columns if c not in ("subject", "site", "ses_idx")]
    return S, S.groupby(["subject", "site"])[vc].mean().groupby("subject").mean()


def _test_row(v: pd.Series, ref: float = 0.0) -> dict:
    v = v.dropna()
    m, p, n = wilcoxon_animals(v.to_numpy() - ref)
    return dict(mean=float(v.mean()) if n else np.nan, mice=n, mice_above=int((v > ref).sum()), against=ref, p=p)


def _bin_slopes(x: pd.DataFrame, start: str, ys: Sequence[str], k: int) -> Dict[str, pd.Series]:
    """Per mouse slope over quantile bins of ``start`` (within mouse): trial-pooled bin means and
    session -> site -> bin means."""
    x = x.assign(_bin=x.groupby("subject")[start].transform(lambda v: _bin_within(v, k)))
    pooled, ssm = {}, {}
    for m, g in x.groupby("subject"):
        a = g.groupby("_bin")[[start] + list(ys)].mean()
        b = g.groupby(["_bin", "site", "ses_idx"])[[start] + list(ys)].mean().groupby(["_bin", "site"]).mean() \
            .groupby("_bin").mean()
        for y in ys:
            pooled[(m, y)] = np.polyfit(a[start], a[y], 1)[0]
            ssm[(m, y)] = np.polyfit(b[start], b[y], 1)[0]
    return dict(bins_trial_pooled=pd.Series(pooled), bins_session_site_mouse=pd.Series(ssm))


FLOOR_METHOD_YS = ["before", "minimum", "dip_mean", "mean_0_2", "maximum"]


def floor_methods(F: pd.DataFrame, s) -> Dict[str, pd.DataFrame]:
    """Slope of each measure on the held-out tail three ways (DA and NE, each outcome): quintile bin means pooled over
    a mouse's trials; bin means session -> site -> mouse (the section's own); and a trial-level regression within
    site x session (measure ~ 1 + tail + trial_frac, >= ``s.floor_min_fit_trials`` trials; session -> site ->
    mouse). Tests against 0 and 1 over mice."""
    per, tests = [], []
    for (sig, oc_), x in F[F["signal_name"].isin(["DA", "NE"])].groupby(["signal_name", "outcome_name"]):
        res = _bin_slopes(x, "tail", FLOOR_METHOD_YS, s.floor_bins)

        def fit(g):
            X = np.column_stack([np.ones(len(g)), g["tail"].to_numpy(float), g["trial_frac"].to_numpy(float)])
            return {y: _ols_coef(g[y].to_numpy(float), X)[1] for y in FLOOR_METHOD_YS}

        S, M = _site_fits(x, fit, s.floor_min_fit_trials)
        res["trial_level"] = M.stack()
        for method, ser in res.items():
            for y in FLOOR_METHOD_YS:
                v = ser.xs(y, level=1)
                per += [dict(signal=sig, outcome=oc_, method=method, measure=y, mouse=m, slope=b) for m, b in v.items()]
                for ref in (0.0, 1.0):
                    tests.append(dict(signal=sig, outcome=oc_, method=method, measure=y,
                                      fits=len(S) if method == "trial_level" else np.nan, **_test_row(v, ref)))
    return dict(floor_method_slopes=pd.DataFrame(per), floor_method_tests=pd.DataFrame(tests))


def _measures(Z: np.ndarray, dip: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    fin = np.isfinite(Z)
    anyf = fin.any(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mn = np.where(anyf, np.min(np.where(fin, Z, np.inf), 1), np.nan)
        dm = np.nanmean(np.where(dip[None, :], Z, np.nan), 1)
    return mn, dm, anyf


def _within_sd(v: np.ndarray, rows: pd.DataFrame, min_trials: int) -> float:
    g = rows.assign(v=v).groupby(["subject", "site", "ses_idx"])["v"]
    sd = g.std(ddof=1)[g.count() >= min_trials]
    return float(sd.groupby(["subject", "site"]).mean().groupby("subject").mean().mean())


def floor_simulation(F: pd.DataFrame, Z: np.ndarray, s) -> Dict[str, pd.DataFrame]:
    """The method's positive control on DA. SIM A: rewarded trials plus each mouse's mean (unrewarded - rewarded)
    trace, a fixed additive dip; SIM B: the real omission traces translated by ``floor_translation_k`` x tail
    (centred within mouse); SIM C: SIM A clipped at the mean real omission minimum (a hard floor). Each through the
    same slopes on the tail (bins session -> site -> mouse; trial level within site x session). Also the additive
    reference (tail slope of SIM A at each lag, trial level) and the within-session SDs of the minimum, the
    dip-window mean, the trace at fixed lags and the level before."""
    win = _grid((s.floor_window[0], s.floor_window[1] - 0.05))
    dip = (win >= s.dip_window[0] - 1e-9) & (win < s.dip_window[1] - 1e-9)
    da = (F["signal_name"] == "DA").to_numpy()
    x = F[da].reset_index(drop=True)
    Zd = Z[da].astype(float)
    rew = x["rewarded"].to_numpy(bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        delta = {m: np.nanmean(Zd[i][~rew[i]], 0) - np.nanmean(Zd[i][rew[i]], 0)
                 for m, i in x.groupby("subject").indices.items()}

    def run(Zs, rows, label):
        mn, dm, anyf = _measures(Zs, dip)
        r = rows.assign(minimum=mn, dip_mean=dm)[anyf].reset_index(drop=True)
        b = _bin_slopes(r, "tail", ["before", "minimum", "dip_mean"], s.floor_bins)["bins_session_site_mouse"]

        def fit(g):
            X = np.column_stack([np.ones(len(g)), g["tail"].to_numpy(float), g["trial_frac"].to_numpy(float)])
            return {y: _ols_coef(g[y].to_numpy(float), X)[1] for y in ("before", "minimum", "dip_mean")}

        _, M = _site_fits(r, fit, s.floor_min_fit_trials)
        out = []
        for y in ("before", "minimum", "dip_mean"):
            vb, vt = b.xs(y, level=1), M[y]
            tb, tt = _test_row(vb), _test_row(vt)
            out.append(dict(trace=label, measure=y, bins_mean=tb["mean"], bins_mice_above_0=tb["mice_above"],
                            bins_p_vs_0=tb["p"], trial_mean=tt["mean"], trial_mice_above_0=tt["mice_above"],
                            trial_p_vs_0=tt["p"], mice=tb["mice"]))
        return out

    u = ~rew
    ru, rr = x[u].reset_index(drop=True), x[rew].reset_index(drop=True)
    Zr = Zd[rew] + np.vstack([delta[m][None, :] for m in rr["subject"]])
    tc = (x["tail"] - x.groupby("subject")["tail"].transform("mean")).to_numpy()
    k = s.floor_translation_k
    real_min = float(np.nanmean(_measures(Zd[u], dip)[0]))
    rows = run(Zd[u], ru, "real unrewarded")
    rows += run(Zr, rr, "SIM A: rewarded + the mouse's mean (unrewarded - rewarded) trace")
    rows += run(Zd[rew], rr, "real rewarded (no dip)")
    rows += run(Zd[u] + k * tc[u][:, None], ru.assign(before=ru["before"] + k * tc[u]),
                f"SIM B: real unrewarded + {k:g} x tail")
    rows += run(np.maximum(Zr, real_min), rr, f"SIM C: SIM A clipped at {real_min:.2f}")
    lag = []
    for j, t in enumerate(win):
        v = Zr[:, j]

        def fit(g, v=v):
            y = v[g.index.to_numpy()]
            ok = np.isfinite(y)
            if ok.sum() < 15:
                return None
            X = np.column_stack([np.ones(ok.sum()), g["tail"].to_numpy(float)[ok], g["trial_frac"].to_numpy(float)[ok]])
            return dict(slope=_ols_coef(y[ok], X)[1])

        _, M = _site_fits(rr, fit, s.floor_min_fit_trials)
        lag.append(dict(lag_s=t, in_dip_window=bool(dip[j]), sim_a_tail_slope=float(M["slope"].mean())))
    sdr = [dict(trace="real unrewarded", quantity="minimum",
                sd=_within_sd(_measures(Zd[u], dip)[0], ru, s.floor_min_sd_trials)),
           dict(trace="real unrewarded", quantity="dip-window mean",
                sd=_within_sd(_measures(Zd[u], dip)[1], ru, s.floor_min_sd_trials)),
           dict(trace="real unrewarded", quantity="level before",
                sd=_within_sd(ru["before"].to_numpy(float), ru, s.floor_min_sd_trials))]
    for t in s.floor_sd_lags:
        j = int(round((t - win[0]) / 0.05))
        v = Zd[u][:, j]
        ok = np.isfinite(v)
        sdr.append(dict(trace="real unrewarded", quantity=f"trace at {t:.2f} s",
                        sd=_within_sd(v[ok], ru[ok].reset_index(drop=True), s.floor_min_sd_trials)))
    sdr.append(dict(trace="SIM A", quantity="minimum", sd=_within_sd(_measures(Zr, dip)[0], rr, s.floor_min_sd_trials)))
    return dict(floor_sim=pd.DataFrame(rows), floor_sim_lag=pd.DataFrame(lag), floor_trace_sd=pd.DataFrame(sdr))


def floor_percentile(F: pd.DataFrame, s) -> Dict[str, pd.DataFrame]:
    """Where the DA omission minimum sits in its session's own distribution of the signal (all samples; the same in
    z and dF/F): percentile by tail quintile (session -> site -> mouse), and over all trials."""
    x = F[(F["signal_name"] == "DA")]
    un = x[~x["rewarded"]].copy()
    un["bin"] = un.groupby("subject")["tail"].transform(lambda v: _bin_within(v, s.floor_bins))
    m = un.groupby(["subject", "site", "ses_idx", "bin"])[["pct_min", "minimum", "ses_p1", "ses_p5", "tail"]].mean() \
        .groupby(["subject", "site", "bin"]).mean().groupby(["subject", "bin"]).mean().reset_index()
    rw = x[x["rewarded"]]
    summ = [dict(quantity="median percentile, unrewarded trials", value=float(un["pct_min"].median()), n=len(un)),
            dict(quantity="share below the session's 1st percentile",
                 value=float((un["minimum"] < un["ses_p1"]).mean()), n=len(un)),
            dict(quantity="share below the session's 5th percentile",
                 value=float((un["minimum"] < un["ses_p5"]).mean()), n=len(un)),
            dict(quantity="share below the session's 10th percentile", value=float((un["pct_min"] < 10).mean()),
                 n=len(un)),
            dict(quantity="median percentile, rewarded trials (minimum)", value=float(rw["pct_min"].median()),
                 n=len(rw))]
    per_mouse = m.groupby("subject")["pct_min"].agg(["min", "max"])
    summ.append(dict(quantity="range of the per-mouse bin means", value=np.nan, n=len(per_mouse),
                     low=float(per_mouse["min"].min()), high=float(per_mouse["max"].max())))
    return dict(floor_pct_bins=m.rename(columns={"subject": "mouse"}), floor_pct_summary=pd.DataFrame(summ))


def floor_dff(F: pd.DataFrame, stats_: pd.DataFrame, s) -> Dict[str, pd.DataFrame]:
    """The DA omission check in dF/F (no z-scoring): per site x session, slopes of the minimum and of the level before
    on the tail in dF/F (z x session SD); their ratio; and the session mean minimum against the session's brightness
    (mean dF/F) and SD, across sessions and within mouse (Spearman)."""
    x = F[(F["signal_name"] == "DA") & ~F["rewarded"]].merge(stats_, on=["ses_idx", "signal"], how="left",
                                                               validate="m:1")
    x["min_d"] = x["minimum"] * x["dff_sd"] + x["dff_mean"]
    x["before_d"] = x["before"] * x["dff_sd"] + x["dff_mean"]

    def fit(g):
        X = np.column_stack([np.ones(len(g)), g["tail"].to_numpy(float), g["trial_frac"].to_numpy(float)])
        return {c: _ols_coef(g[c].to_numpy(float), X)[1] for c in ("before_d", "min_d", "before", "minimum")}

    S, M = _site_fits(x, fit, s.floor_min_fit_trials)
    summ = [dict(quantity="dF/F slope of the minimum on the tail", **_test_row(M["min_d"])),
            dict(quantity="dF/F slope of the level before on the tail", **_test_row(M["before_d"])),
            dict(quantity="ratio of the mean slopes (minimum / level before), dF/F", mean=M["min_d"].mean() /
                 M["before_d"].mean(), mice=len(M)),
            dict(quantity="per-session ratio, median", mean=float((S["min_d"] / S["before_d"]).median()), mice=len(S)),
            dict(quantity="ratio of the mean slopes, z", mean=M["minimum"].mean() / M["before"].mean(), mice=len(M))]
    ss = x.groupby(["subject", "site", "ses_idx"])[["minimum", "min_d", "dff_mean", "dff_sd", "pct_min"]].mean() \
        .reset_index()
    rho = []
    for a, b in (("minimum", "dff_mean"), ("minimum", "dff_sd"), ("min_d", "dff_mean"), ("min_d", "dff_sd")):
        r_all = sps.spearmanr(ss[a], ss[b])
        dm = ss[[a, b]] - ss.groupby("subject")[[a, b]].transform("mean")
        r_in = sps.spearmanr(dm[a], dm[b])
        rho.append(dict(x=a, y=b, sessions=len(ss), rho_all=r_all.statistic, p_all=r_all.pvalue,
                        rho_within_mouse=r_in.statistic, p_within_mouse=r_in.pvalue))
    return dict(floor_dff_sessions=S, floor_dff_summary=pd.DataFrame(summ), floor_dff_rho=pd.DataFrame(rho))


def floor_gain(F: pd.DataFrame, s) -> Dict[str, pd.DataFrame]:
    """RPE slope of the 0-2 s post-outcome mean with the starting level subtracted at fixed gains k
    (post - k x start ~ 1 + RPE + trial_frac) and with the start as a covariate (fitted gain), per site x session
    (>= ``floor_min_fit_trials``), session -> site -> mouse; starts: the held-out tail and the measured pre-cue level;
    DA, NE, ME, each outcome. k = 0 is the raw slope, k = 1 stage 6's subtraction. Also the k at which each mouse's
    tail-subtracted slope crosses 0 (the slope is linear in k)."""
    per, tests, k0 = [], [], []
    for (sig, oc_), x in F.groupby(["signal_name", "outcome_name"]):
        def fit(g):
            y = g["mean_0_2"].to_numpy(float)
            base = np.column_stack([np.ones(len(g)), g[s.expectation].to_numpy(float), g["trial_frac"].to_numpy(float)])
            out = {}
            for start in ("tail", "precue"):
                v = g[start].to_numpy(float)
                for k in s.floor_gain_ks:
                    out[f"{start}|k={k:g}"] = _ols_coef(y - k * v, base)[1]
                b = _ols_coef(y, np.column_stack([base, v]))
                out[f"{start}|covariate"], out[f"{start}|fitted gain"] = b[1], b[3]
            return out

        S, M = _site_fits(x, fit, s.floor_min_fit_trials)
        for c in M.columns:
            start, term = c.split("|")
            ref = 1.0 if term == "fitted gain" else 0.0
            per += [dict(signal=sig, outcome=oc_, start=start, term=term, mouse=m, value=v) for m, v in M[c].items()]
            tests.append(dict(signal=sig, outcome=oc_, start=start, term=term, fits=len(S), **_test_row(M[c], ref)))
        a, b = M["tail|k=0"], M["tail|k=1"]
        kk = -a / (b - a)
        k0.append(dict(signal=sig, outcome=oc_, k_zero_median=float(kk.median()), k_zero_min=float(kk.min()),
                       k_zero_max=float(kk.max()), mice_below_1=int((kk < 1).sum()), mice=len(kk)))
    return dict(floor_gain_mouse=pd.DataFrame(per), floor_gain=pd.DataFrame(tests), floor_gain_k0=pd.DataFrame(k0))


FLOOR_RPE_MEASURES = ["minimum", "dip_mean", "t_min", "dur_below0", "width_half", "drop", "maximum"]


def floor_rpe(F: pd.DataFrame, s) -> pd.DataFrame:
    """Does the dip depend on RPE (= -Q_chosen after an omission) with no baseline subtracted? Per site x session
    measure ~ 1 + RPE + trial_frac (raw), + tail, + pre-cue level; session -> site -> mouse; DA and NE."""
    out = []
    for (sig, oc_), x in F[F["signal_name"].isin(["DA", "NE"])].groupby(["signal_name", "outcome_name"]):
        for form, extra in (("raw", []), ("+ tail", ["tail"]), ("+ pre-cue level", ["precue"])):
            def fit(g, extra=extra):
                if g[s.expectation].std() < 1e-6:
                    return None
                X = np.column_stack([np.ones(len(g)), g[s.expectation], g["trial_frac"]] + [g[c] for c in extra])
                return {y: _ols_coef(g[y].to_numpy(float), X.astype(float))[1] for y in FLOOR_RPE_MEASURES}

            S, M = _site_fits(x, fit, s.floor_min_fit_trials)
            q = x.groupby("subject")["Q_chosen"].quantile([0.05, 0.95]).unstack()
            for y in FLOOR_RPE_MEASURES:
                out.append(dict(signal=sig, outcome=oc_, form=form, measure=y, fits=len(S),
                                q_chosen_p5=float(q[0.05].mean()), q_chosen_p95=float(q[0.95].mean()),
                                **{("slope_on_rpe" if k_ == "mean" else k_): v_ for k_, v_ in _test_row(M[y]).items()}))
    return pd.DataFrame(out)


def gap_cells(F: pd.DataFrame, s) -> pd.DataFrame:
    """Sensitivity of the time-since-reward table to the cell rule: per-trial dip-window mean and level before,
    site x session x group cells with >= n trials (each of ``s.gap_cell_min_trials``) -> site -> mouse."""
    x = F[F["signal_name"].isin(["DA", "NE"])].dropna(subset=["gap"])
    cell = x.groupby(["signal_name", "cur", "subject", "site", "ses_idx", "gap"]).agg(
        n=("dip_mean", "size"), dip_mean=("dip_mean", "mean"), before=("before", "mean"), tail=("tail", "mean")) \
        .reset_index()
    out = []
    for nmin in s.gap_cell_min_trials:
        c = cell[cell["n"] >= nmin]
        m = c.groupby(["signal_name", "cur", "subject", "site", "gap"])[["dip_mean", "before", "tail"]].mean() \
            .groupby(["signal_name", "cur", "subject", "gap"]).mean().reset_index()
        out.append(m.assign(cell_min_trials=nmin))
    return pd.concat(out, ignore_index=True).rename(columns={"signal_name": "signal"})


def pfloor_tables(F: pd.DataFrame, counts: list, s) -> Dict[str, pd.DataFrame]:
    """The tables ``fig/paper_2026_12/panel_floor.py`` reads (its former computation, unchanged): unrewarded DA
    (response = the minimum, drop = minimum - before) and ME (response = 0-2 s mean, change = mean - before);
    quintiles and terciles of each signal's own tail within mouse; slopes over the five bins on the tail and on the
    level before; tests. Prefix ``pfloor_``."""
    names = {"latNAcc": ("DA", "minimum", "drop"), "ME": ("ME", "mean_0_2s", "change")}
    d = F[F["region"].isin(list(names)) & ~F["rewarded"]].copy()
    d["mean_0_2s"] = d["mean_0_2"]
    d["drop"] = d["minimum"] - d["preout"]

    def summarise(dd, keys):
        out = []
        for reg, (sig, resp, dlt) in names.items():
            g = dd[dd["region"] == reg]
            ses = (g.groupby(keys + ["subject", "site", "ses_idx"])
                   .agg(tail=("tail_win", "mean"), before=("preout", "mean"), response=(resp, "mean"),
                        response_minus_before=(dlt, "mean"), Q_chosen=("Q_chosen", "mean"), trials=("trial", "size"))
                   .reset_index().rename(columns={"subject": "mouse", "ses_idx": "session"}))
            m = _to_mouse(ses, keys, ["tail", "before", "response", "response_minus_before", "Q_chosen"])
            m.insert(0, "signal", sig)
            m["response_measure"] = resp
            m["response_minus_before_measure"] = dlt
            out.append(m)
        return pd.concat(out, ignore_index=True)

    d["tail_bin"] = d.groupby(["region", "subject"])["tail_win"].transform(lambda v: _bin_within(v, s.floor_bins))
    q5 = summarise(d, ["tail_bin"])
    d["tail_bin"] = d.groupby(["region", "subject"])["tail_win"].transform(lambda v: _bin_within(v, s.floor_terciles))
    d["q_bin"] = d.groupby(["region", "subject", "tail_bin"])["Q_chosen"].transform(
        lambda v: _bin_within(v, s.floor_terciles))
    q3 = summarise(d, ["tail_bin", "q_bin"])
    sl = []
    for (sig, mouse), g in q5.groupby(["signal", "mouse"]):
        for xv in ("tail", "before"):
            for y in ("before", "response", "response_minus_before"):
                if xv == y:
                    continue
                b = np.polyfit(g[xv], g[y], 1)[0] if g[xv].nunique() > 1 else np.nan
                sl.append(dict(signal=sig, mouse=mouse, x=xv, y=y, slope=b, bins=len(g)))
    sl = pd.DataFrame(sl)
    t = []
    for sig, g in q5.groupby("signal"):
        for v in ("tail", "before", "response", "response_minus_before"):
            t += [dict(table="tail quintiles", **r) for r in
                  _paired(g.assign(signal_=sig), "tail_bin", s.floor_bins - 1, 0, ["signal_"], value=v)]
    for (sig, xv, y), g in sl.groupby(["signal", "x", "y"]):
        m, p, n = wilcoxon_animals(g["slope"].to_numpy())
        t.append(dict(table="slope over the five tail bins", signal_=sig, contrast=f"slope of {y} on {xv}",
                      measure=y, mean=m, mice_positive=int((g["slope"] > 0).sum()), mice=n, p_wilcoxon=p))
        if y in ("response", "response_minus_before"):
            m1, p1, _ = wilcoxon_animals(g["slope"].to_numpy() - 1)
            t.append(dict(table="slope over the five tail bins", signal_=sig,
                          contrast=f"slope of {y} on {xv}, minus 1", measure=y, mean=m1,
                          mice_positive=int((g["slope"] > 1).sum()), mice=n, p_wilcoxon=p1))
    for sig, g in q3.groupby("signal"):
        avg = g.groupby(["mouse", "q_bin"])[["tail", "before", "response", "response_minus_before", "Q_chosen"]].mean()
        avg = avg.reset_index()
        for v in ("Q_chosen", "tail", "before", "response", "response_minus_before"):
            t += [dict(table="Q terciles within tail tercile (averaged over tail terciles)", **r) for r in
                  _paired(avg.assign(signal_=sig), "q_bin", s.floor_terciles - 1, 0, ["signal_"], value=v)]
    return dict(pfloor_summary_tail_quintiles=q5, pfloor_summary_tail_by_q=q3, pfloor_slopes=sl,
                pfloor_tests=pd.DataFrame(t).rename(columns={"signal_": "signal"}),
                pfloor_counts=pd.DataFrame(counts))



def gap_tables(res: list, rows: pd.DataFrame, s, pooling: str) -> Dict[str, pd.DataFrame]:
    """Mouse traces per (region, kind, outcome, gap group) and the window table. ``pooling``: ``pooled`` (site-trials
    of a mouse pooled, m12l3) or ``session_site_mouse``."""
    lg = _grid(s.gap_lags)
    A = pd.DataFrame([x for r in res for x in r])
    keys = ["region", "kind", "cur", "gap", "subject"]
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, g in A.groupby(keys):
            if g["trials"].sum() < s.gap_min_trials:
                continue
            if pooling == "pooled":
                n = np.sum(np.stack(g["n"]), 0)
                tr = np.sum(np.stack(g["s"]), 0) / np.where(n > 0, n, np.nan)
            else:
                ses = [a / np.where(b > 0, b, np.nan) for a, b in zip(g["s"], g["n"])]
                site = pd.Series(ses, index=g["site"].to_numpy()).groupby(level=0).apply(
                    lambda v: np.nanmean(np.stack(v.to_numpy()), 0))
                tr = np.nanmean(np.stack(site.to_numpy()), 0)
            out.append(dict(zip(keys, k), trace=tr, trials=int(g["trials"].sum()), sessions=g["ses_idx"].nunique(),
                            sites=g["site"].nunique()))
    M = pd.DataFrame(out)
    long = pd.concat([pd.DataFrame(dict(region=r.region, kind=r.kind, cur=r.cur, gap=r.gap, subject=r.subject,
                                        lag_s=lg, value=r.trace, trials=r.trials)) for r in M.itertuples()],
                     ignore_index=True)
    W = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for r in M.itertuples():
            def w(a, b):
                sel = (lg >= a - 1e-9) & (lg < b - 1e-9)
                return float(np.nanmean(r.trace[sel]))
            W.append(dict(region=r.region, kind=r.kind, cur=r.cur, gap=r.gap, subject=r.subject, trials=r.trials,
                          dip_mean=w(*s.dip_window), pre_outcome=w(-0.2, 0.0),
                          minimum_0_2=float(np.nanmin(r.trace[(lg >= -1e-9) & (lg < 2 - 1e-9)])),
                          late_3_4=w(3.0, 4.0)))
    W = pd.DataFrame(W)
    lv = [c for c in ("pre", "tail_win", "Q_chosen") if c in rows]
    if lv:
        x = rows.dropna(subset=["gap"]).groupby(["region", "cur", "gap", "subject", "site", "ses_idx"])[lv].mean()
        x = x.groupby(level=["region", "cur", "gap", "subject", "site"]).mean().groupby(
            level=["region", "cur", "gap", "subject"]).mean().reset_index()
        x["gap"] = x["gap"].astype(int)
        W = W.merge(x, on=["region", "cur", "gap", "subject"], how="left")
    tests = []
    vals = [c for c in ("dip_mean", "pre_outcome", "minimum_0_2", "late_3_4", "pre", "tail_win", "Q_chosen") if c in W]
    for (reg, kind, cur), g in W.groupby(["region", "kind", "cur"]):
        for v in vals:
            tests += [dict(region=reg, kind=kind, cur=cur, **r) for r in
                      _paired(g, "gap", 3, 0, [], value=v, mouse_col="subject")]
    return dict(gap_traces=long, gap_windows=W, gap_tests=pd.DataFrame(tests))


# ======================================================================================
# Switch against stay (I-9; was ``fig/paper_2026_12/panel_switch.py``, 2026-12-14), supporting (a control):
# does a switch of spouts change the RPE slopes of the outcome response, and does the outcome response predict the
# next switch? Rows: stage 6 section 5's rows (stage 4's trial set with the window responses, ME and licks, and the
# held-out tail), the session records for the switch of every responded trial. The pre-cue part of the same
# analysis is stage 6's ``switch_precue`` (``precue_state_supp``).
# ======================================================================================
#: the switch analysis' covariate sets (``panel_switch.COVSETS``); ``m`` = the movement set
def switch_covsets(s) -> Dict[str, list]:
    m = list(s.switch_move)
    return {"none": [], "switch": ["switch"], "switch by outcome": ["switch", "switch_x_reward"],
            "movement": m, "movement + switch by outcome": m + ["switch", "switch_x_reward"]}


#: control sets (new, I-9): is the switch term the previous outcome or the past rewards? Fitted on the rows with the
#: previous responded trial's reward and the held-out tail (``tail_cue``) finite, each set on the same rows
SWITCH_CONTROL_SETS = {"switch by outcome": ["switch", "switch_x_reward"],
                       "switch by outcome + previous outcome": ["switch", "switch_x_reward", "prev_rewarded"],
                       "switch by outcome + past-reward tail": ["switch", "switch_x_reward", "tail_cue"],
                       "switch by outcome + previous outcome + past-reward tail":
                           ["switch", "switch_x_reward", "prev_rewarded", "tail_cue"],
                       "previous outcome + past-reward tail": ["prev_rewarded", "tail_cue"]}
SWITCH_TERMS = ("reward", "rpe_rew", "rpe_unrew", "switch", "switch_x_reward", "prev_rewarded", "tail_cue")


#: checks of the switch x reward term and of the rewarded RPE slope (I-9 fix round, 2026-12-17, after
#: ``docs/dane_reorg/check_figplan_analyses.md``): the movement set and each of its parts, movement + tail, and the
#: four models of the rewarded slope (no covariates, tail, switch terms, both); all on the control rows
def switch_check_sets(s) -> Dict[str, list]:
    m, sw, tail = list(s.switch_move), ["switch", "switch_x_reward"], ["tail_cue"]
    return {"no covariates": [], "past-reward tail": tail, "switch by outcome": sw,
            "switch by outcome + past-reward tail": sw + tail, "switch (no x reward) + past-reward tail":
                ["switch"] + tail,
            "switch by outcome + window ME": sw + ["me_post"], "switch by outcome + pre-cue ME": sw + ["me_pre"],
            "switch by outcome + window licks": sw + ["licks"], "switch by outcome + movement": sw + m,
            "switch by outcome + movement + past-reward tail": sw + m + tail}


SWITCH_CHECK_TERMS = SWITCH_TERMS + ("me_post", "me_pre", "licks")
#: value checks: trials since the switch (reference: 4th trial on a side or later), switches back to a recent side
SWITCH_HISTORY_SETS = {
    "trials since the switch": ["run1", "run2", "run3", "run1_x_reward", "run2_x_reward", "run3_x_reward"],
    "switch type": ["back1", "back2", "switch_other", "back1_x_reward", "back2_x_reward", "switch_other_x_reward"],
    "back or not": ["back", "not_back", "back_x_reward", "not_back_x_reward"]}
SWITCH_HISTORY_TERMS = ("rpe_rew", "rpe_unrew") + tuple(sorted({c for v in SWITCH_HISTORY_SETS.values() for c in v}))


def load_record_list(path: str) -> list:
    """M-9's session records as stored (a list; ``common.records``), after the cache key check (review F-3)."""
    return s4t.read_m9_records(path)


def switch_inputs(s) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list]:
    """Rows with the switch columns (``shared.switch.switch_rows``), the part-1 rows (site x session cells with
    enough switches), the counts and the records."""
    recs = load_record_list(s.records_cache)
    s5 = pd.read_parquet(os.path.join(s.s6_dir, "s5_rows.parquet"))
    d, counts = swr.switch_rows(s5, recs, s.switch_regions)
    cells = swr.switch_cells(d, s.switch_min, s.switch_min_outcome)
    d_sw = d[[k in cells for k in zip(d["site"], d["ses_idx"])]].copy()
    counts = pd.concat([counts, swr.count_rows(f"site x session cells with >= {s.switch_min} switches "
                                               f"(>= {s.switch_min_outcome} per outcome), part 1", d_sw)],
                       ignore_index=True)
    return d, d_sw, counts, recs


def _switch_window(d: pd.DataFrame, w: str) -> pd.DataFrame:
    return d.assign(me_post=d[f"me_{w}"], me_pre=d["me_pre"], licks=d[f"licks_{w}"])


def switch_outcome_fits(d: pd.DataFrame, s, sets: Optional[Dict[str, list]] = None,
                        extra_need: Sequence[str] = (), windows: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Stage 4's trial model (reward + RPE within each outcome + ``trial_frac``) per site x session with each
    covariate set, windows ``switch_windows``, conventions ``switch_conventions`` (``panel_switch.outcome_fits``).
    Every set of a window is fitted on the same rows (``extra_need``: further columns that must be finite)."""
    sets = switch_covsets(s) if sets is None else sets
    model = trm.Model(expectation=s.expectation)
    out = []
    for w in (s.switch_windows if windows is None else windows):
        dw = _switch_window(d, w).dropna(subset=[w, "pre", s.expectation, "trial_frac"] + list(s.switch_move)
                                         + list(extra_need))
        for name, covs in sets.items():
            f = trm.fit_sessions(dw, [w], model, ["trial_frac"], covs, pre="pre", conventions=s.switch_conventions,
                                 min_trials=s.switch_min_trials, min_per_outcome=1)
            out.append(f.assign(window=w, covset=name))
    return pd.concat(out, ignore_index=True)


def switch_outcome_summary(f: pd.DataFrame, terms: Sequence[str] = SWITCH_TERMS) -> pd.DataFrame:
    cols = [c for c in terms if c in f]
    r = trm.summarise(f, ["region", "window", "convention", "covset"], cols)
    x = r["summary"]
    return x[x["n_mice"] > 0]


def switch_traces(d: pd.DataFrame, recs: Dict[str, dict], s) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Outcome-aligned DA and NE (cut at the next go cue) after a stay and after a switch, by outcome; site x session
    cells need both choice types in an outcome (``panel_switch.traces``). Also per mouse the window means, expected
    reward and RPE of the same trials, session -> site -> mouse (``raw``), and those rows (for the counts)."""
    lg = _grid(s.switch_trace_lags)
    cells = []
    for (reg, ses, sig), g in d.groupby(["region", "ses_idx", "signal"]):
        rec = recs[ses]
        M = s4.peri(np.asarray(rec["z"][sig], float), rec["t0"], rec["fs"], np.asarray(g["outcome"], float),
                    np.asarray(g["next_cue"], float), lg)
        sw, rew = g["switch"].to_numpy(float), g["rewarded"].to_numpy(bool)
        for kind, flag_sw in (("stay", 0.0), ("switch", 1.0)):
            for name, flag in (("rewarded", True), ("unrewarded", False)):
                ix = np.flatnonzero((sw == flag_sw) & (rew == flag))
                if len(ix) >= s.switch_min_trace_trials:
                    cells.append(dict(region=reg, outcome=name, choice=kind, mouse=g["subject"].iloc[0],
                                      site=g["site"].iloc[0], session=ses, trials=len(ix),
                                      trace=_nanmean0(M[ix]), n_at=np.isfinite(M[ix]).sum(0)))
    x = pd.DataFrame(cells)
    x = x[x.groupby(["site", "session", "outcome"])["choice"].transform("nunique") == 2]
    tr = _trace_rows(x.to_dict("records"), ["region", "outcome", "choice"], lg)
    keep = set(zip(x["site"], x["session"]))
    y = d[[k in keep for k in zip(d["site"], d["ses_idx"])]].assign(
        outcome=lambda v: np.where(v["rewarded"], "rewarded", "unrewarded"),
        choice=lambda v: np.where(v["switch"] > 0, "switch", "stay"))
    cols = ["pre", "full_0_2", "Q_chosen", "RPE_earned"]
    site = y.groupby(["region", "outcome", "choice", "subject", "site", "ses_idx"])[cols].mean()
    raw = site.groupby(level=["region", "outcome", "choice", "subject", "site"]).mean() \
              .groupby(level=["region", "outcome", "choice", "subject"]).mean().reset_index()
    return tr, raw, y


def switch_raw(d: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Raw description of switching (new, I-9), per region's trials (each session x trial once) and mouse: trials,
    switch rate, after a reward / no reward, expected reward of the chosen side on stay and switch trials (all
    trials and rewarded), the correlation of switch with RPE within rewarded trials (trials pooled within mouse),
    and the DA / NE response 0-2 s after a reward on stay and switch trials, site-trials pooled within mouse. Returns
    ``(per mouse, summary over mice)``."""
    rows = []
    for (reg, subj), g in d.groupby(["region", "subject"]):
        t = g.drop_duplicates(["ses_idx", "trial"])
        rw = t[t["rewarded"]]
        sw = t["switch"] > 0
        r = dict(region=reg, signal=swr.SIGNAL_NAME.get(reg, reg), mouse=subj, trials=len(t),
                 sessions=t["ses_idx"].nunique(), switches=int(sw.sum()), switch_rate=float(sw.mean()),
                 rate_after_reward=float(t.loc[t["prev_rewarded"] == 1, "switch"].mean()),
                 rate_after_no_reward=float(t.loc[t["prev_rewarded"] == 0, "switch"].mean()),
                 q_stay=float(t.loc[~sw, "Q_chosen"].mean()), q_switch=float(t.loc[sw, "Q_chosen"].mean()),
                 q_stay_rewarded=float(rw.loc[rw["switch"] == 0, "Q_chosen"].mean()),
                 q_switch_rewarded=float(rw.loc[rw["switch"] > 0, "Q_chosen"].mean()),
                 r_switch_rpe_rewarded=float(np.corrcoef(rw["switch"], rw["RPE_earned"])[0, 1]))
        gr = g[g["rewarded"]]
        r["response_stay_rewarded"] = float(gr.loc[gr["switch"] == 0, "full_0_2"].mean())
        r["response_switch_rewarded"] = float(gr.loc[gr["switch"] > 0, "full_0_2"].mean())
        rows.append(r)
    m = pd.DataFrame(rows)
    summ = []
    for (reg, sig), g in m.groupby(["region", "signal"]):
        for c in [c for c in m.columns if c not in ("region", "signal", "mouse")]:
            v = g[c].to_numpy(float)
            summ.append(dict(region=reg, signal=sig, measure=c, mean=float(np.nanmean(v)), min=float(np.nanmin(v)),
                             max=float(np.nanmax(v)), mice=int(np.isfinite(v).sum())))
    # pooled over every trial (each session x trial once, both regions' sessions)
    t = d.drop_duplicates(["ses_idx", "trial"])
    sw = t["switch"] > 0
    rw = t[t["rewarded"]]
    for c, v in (("switch_rate", sw.mean()), ("rate_after_reward", t.loc[t["prev_rewarded"] == 1, "switch"].mean()),
                 ("rate_after_no_reward", t.loc[t["prev_rewarded"] == 0, "switch"].mean()),
                 ("q_stay", t.loc[~sw, "Q_chosen"].mean()), ("q_switch", t.loc[sw, "Q_chosen"].mean()),
                 ("r_switch_rpe_rewarded", np.corrcoef(rw["switch"], rw["RPE_earned"])[0, 1])):
        summ.append(dict(region="all", signal="trials pooled", measure=c, mean=float(v), min=np.nan, max=np.nan,
                         mice=t["subject"].nunique()))
    return m, pd.DataFrame(summ)


def _switch_next_table(d: pd.DataFrame, w: str, s) -> pd.DataFrame:
    """One row per mouse and trial: the response in window ``w`` z-scored within site and session and averaged over
    the mouse's sites; the trial's other columns (``panel_switch.next_table``)."""
    mv = list(s.switch_move)
    x = _switch_window(d, w).dropna(subset=["switch_next", w, "Q_chosen", "R1", "R2", "trial_frac"] + mv).copy()
    x["resp"] = x.groupby(["site", "ses_idx"])[w].transform(lambda v: (v - v.mean()) / v.std(ddof=0))
    keep = ["region", "subject", "ses_idx", "trial", "rewarded", "switch_next", "Q_chosen", "R1", "R2",
            "trial_frac"] + mv
    return x.groupby(keep, as_index=False)["resp"].mean()


def _zscore_v(v):
    v = np.asarray(v, float)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else v * 0


def switch_next_fits(d: pd.DataFrame, s) -> pd.DataFrame:
    """Per mouse a logistic regression within rewarded and within unrewarded trials: switch next ~ expected reward +
    rewards 1 and 2 trials back + position + response [+ movement]; the response coefficient (log-odds per SD of
    response). A mouse needs ``switch_min_next`` switches after that outcome (``panel_switch.next_fits``)."""
    import statsmodels.api as sm
    mv = list(s.switch_move)
    out = []
    for w in s.switch_windows:
        t = _switch_next_table(d, w, s)
        for (reg, subj), g in t.groupby(["region", "subject"]):
            for oc, gg in g.groupby("rewarded"):
                y = gg["switch_next"].to_numpy(float)
                if y.sum() < s.switch_min_next:
                    continue
                base = [_zscore_v(gg[c]) for c in ("Q_chosen", "R1", "R2", "trial_frac")]
                for name, extra in (("task", []), ("task + movement", [_zscore_v(gg[c]) for c in mv])):
                    X = sm.add_constant(np.column_stack(base + extra + [gg["resp"].to_numpy(float)]))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            fit = sm.Logit(y, X).fit(disp=0, maxiter=200)
                            b = float(fit.params[-1])
                        except Exception:
                            b = np.nan
                    out.append(dict(region=reg, signal=swr.SIGNAL_NAME[reg], mouse=subj, window=w,
                                    outcome="rewarded" if oc else "unrewarded", model=name, response_coef=b,
                                    trials=len(gg), switches=int(y.sum()), switch_rate=float(y.mean())))
    return pd.DataFrame(out)


def switch_next_summary(m: pd.DataFrame) -> pd.DataFrame:
    out = []
    for k, g in m.groupby(["region", "signal", "window", "outcome", "model"]):
        mean, p, n = wilcoxon_animals(g["response_coef"].to_numpy())
        out.append(dict(zip(["region", "signal", "window", "outcome", "model"], k), mean=mean,
                        mice_positive=int((g["response_coef"] > 0).sum()), mice=n, p_wilcoxon=p,
                        median_switches=float(g["switches"].median())))
    return pd.DataFrame(out)


def switch_history_rows(d: pd.DataFrame, recs: list) -> pd.DataFrame:
    """The rows with the trial history of the switch (``shared.switch.switch_history``) and its terms: ``run1``-
    ``run3`` (first, second, third trial on the side; reference 4th or later), switch type (``back1``, ``back2``,
    ``switch_other``; ``back`` = either back, ``not_back``), each also x reward."""
    h = swr.switch_history(recs)
    x = d.merge(h, on=["ses_idx", "trial"], how="left")
    rw = x["rewarded"].astype(float)
    for k in (1, 2, 3):
        x[f"run{k}"] = (x["run"] == k).astype(float).where(x["run"].notna())
    x["back"] = ((x["back1"] + x["back2"]) > 0).astype(float).where(x["back1"].notna() & x["back2"].notna())
    x["not_back"] = x["switch_other"]
    for c in ("run1", "run2", "run3", "back1", "back2", "switch_other", "back", "not_back"):
        x[f"{c}_x_reward"] = x[c] * rw
    return x


def switch_matched(d: pd.DataFrame, s) -> pd.DataFrame:
    """Rewarded trials of the part-1 cells: switch minus stay response (0-2 s; ``post`` and ``change``) matched within
    site x session on Q_chosen bins (``switch_q_edges``), and on Q_chosen bins x the previous outcome; each stratum
    with both switch and stay trials, weighted by its switch trials (the effect on the switch trials). One row per
    site x session and matching rule; cells with >= ``switch_min_matched`` matched switch trials."""
    w = s.switch_windows[0]
    x = d[d["rewarded"]].dropna(subset=[w, "pre", "Q_chosen"]).copy()
    x["q_bin"] = np.digitize(x["Q_chosen"].to_numpy(float), np.asarray(s.switch_q_edges, float))
    out = []
    for (reg, subj, site, ses), g in x.groupby(["region", "subject", "site", "ses_idx"]):
        for rule, keys in (("Q_chosen bins", ["q_bin"]), ("Q_chosen bins x previous outcome",
                                                          ["q_bin", "prev_rewarded"])):
            num = {"post": 0.0, "change": 0.0}
            n_m = 0
            for _, c in g.dropna(subset=keys).groupby(keys):
                a, b = c[c["switch"] == 1], c[c["switch"] == 0]
                if len(a) and len(b):
                    num["post"] += (a[w].mean() - b[w].mean()) * len(a)
                    num["change"] += ((a[w] - a["pre"]).mean() - (b[w] - b["pre"]).mean()) * len(a)
                    n_m += len(a)
            for conv, v in num.items():
                out.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, window=w, convention=conv,
                                covset=f"matched on {rule}", switch_x_reward=v / n_m if n_m >= s.switch_min_matched
                                else np.nan, switch_trials=int(g["switch"].sum()), matched_switch_trials=n_m))
    return pd.DataFrame(out)


def switch_licks_collinearity(d: pd.DataFrame, s) -> pd.DataFrame:
    """Rewarded trials of the check rows: window licks and ME, pre-cue ME, expected reward, RPE and tail on switch
    and stay trials (site-trials pooled, and mean over mice of the mouse means); correlations within rewarded trials
    of switch, RPE, the held-out tail and licks (site-trials pooled, and mean over mice of the per-mouse r)."""
    w = s.switch_windows[0]
    x = _switch_window(d, w).dropna(subset=[w, "pre", s.expectation, "trial_frac", "tail_cue"]
                                    + list(s.switch_move))
    x = x[x["rewarded"]]
    out = []
    for reg, g in x.groupby("region"):
        sig = swr.SIGNAL_NAME.get(reg, reg)
        for c in ("licks", "me_post", "me_pre", "Q_chosen", "RPE_earned", "tail_cue"):
            for k, flag in (("switch", 1), ("stay", 0)):
                gg = g[g["switch"] == flag]
                out.append(dict(region=reg, signal=sig, part="rewarded trials, switch against stay", measure=c,
                                group=k, pooled=float(gg[c].mean()),
                                mouse_mean=float(gg.groupby("subject")[c].mean().mean()),
                                mice=gg["subject"].nunique(), site_trials=len(gg)))
        for a, b in (("switch", "RPE_earned"), ("tail_cue", "RPE_earned"), ("switch", "tail_cue"),
                     ("switch", "licks"), ("licks", "RPE_earned")):
            per = pd.Series({k: np.corrcoef(v[a], v[b])[0, 1] for k, v in g.groupby("subject")})
            out.append(dict(region=reg, signal=sig, part="rewarded trials, correlation", measure=f"r({a}, {b})",
                            group="all", pooled=float(np.corrcoef(g[a], g[b])[0, 1]), mouse_mean=float(per.mean()),
                            mice=int(per.notna().sum()), site_trials=len(g)))
    return pd.DataFrame(out)


def switch_history_raw(x: pd.DataFrame, s) -> pd.DataFrame:
    """Rewarded rows by trials since the switch (1, 2, 3, >= 4) and by switch type: site-trials, mean Q_chosen, RPE
    and response (site-trials pooled), all rewarded rows and those with Q_chosen < ``switch_low_q``."""
    w = s.switch_windows[0]
    r = x[x["rewarded"] & x["run"].notna()]
    out = []
    for reg, g in r.groupby("region"):
        for lab, gg in (("all rewarded", g),
                        (f"rewarded, Q_chosen < {s.switch_low_q}", g[g["Q_chosen"] < s.switch_low_q])):
            run = gg["run"].clip(upper=4)
            for k, v in gg.groupby(run):
                out.append(dict(region=reg, rows=lab,
                                group=f"trial {int(k)} on the side" + (" or later" if k == 4 else ""),
                                site_trials=len(v), q_chosen=v["Q_chosen"].mean(), rpe=v["RPE_earned"].mean(),
                                response=v[w].mean()))
        for c in ("back1", "back2", "switch_other"):
            v = g[g[c] == 1]
            out.append(dict(region=reg, rows="all rewarded", group=c, site_trials=len(v),
                            q_chosen=v["Q_chosen"].mean(), rpe=v["RPE_earned"].mean(), response=v[w].mean()))
    return pd.DataFrame(out)


def switch_next_pooled(d: pd.DataFrame, s) -> pd.DataFrame:
    """Next switch on all responded trials of a mouse (not split by outcome): per mouse a logistic regression of the
    next switch on the task terms + response (``pooled``), + this trial's outcome (``pooled + outcome``), and each
    + movement; same rows, z-scoring and gate (``switch_min_next`` next switches) as ``switch_next_fits``."""
    import statsmodels.api as sm
    mv = list(s.switch_move)
    w = s.switch_windows[0]
    t = _switch_next_table(d, w, s)
    out = []
    for (reg, subj), g in t.groupby(["region", "subject"]):
        y = g["switch_next"].to_numpy(float)
        if y.sum() < s.switch_min_next:
            continue
        base = [_zscore_v(g[c]) for c in ("Q_chosen", "R1", "R2", "trial_frac")]
        oc = [g["rewarded"].to_numpy(float)]
        mov = [_zscore_v(g[c]) for c in mv]
        for name, extra in (("pooled", []), ("pooled + outcome", oc), ("pooled + movement", mov),
                            ("pooled + outcome + movement", oc + mov)):
            X = sm.add_constant(np.column_stack(base + extra + [g["resp"].to_numpy(float)]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    b = float(sm.Logit(y, X).fit(disp=0, maxiter=200).params[-1])
                except Exception:
                    b = np.nan
            out.append(dict(region=reg, signal=swr.SIGNAL_NAME[reg], mouse=subj, window=w, outcome="both",
                            model=name, response_coef=b, trials=len(g), switches=int(y.sum()),
                            switch_rate=float(y.mean())))
    return pd.DataFrame(out)


def run_switch_checks(d: pd.DataFrame, d_sw: pd.DataFrame, recs: list, s, say) -> Dict[str, pd.DataFrame]:
    """The checks after the independent check (I-9 fix round, 2026-12-17;
    ``docs/dane_reorg/check_figplan_analyses.md``), new tables only: ``switch_check_counts``, ``switch_check_fits`` /
    ``switch_check_summary`` (movement, tail and the four rewarded-slope models; window 0-2 s), ``switch_matched`` /
    ``switch_matched_summary`` (Q-matched contrast), ``switch_history_fits`` / ``switch_history_summary`` (trials
    since the switch, switch type), ``switch_history_raw``, ``switch_licks`` (licks and collinearity),
    ``switch_next_pooled_mouse`` / ``switch_next_pooled_summary``."""
    w0 = [s.switch_windows[0]]
    d_ctl = d_sw.dropna(subset=["prev_rewarded", "tail_cue"])
    rows_fit = _switch_window(d_ctl, w0[0]).dropna(subset=[w0[0], "pre", s.expectation, "trial_frac"]
                                                   + list(s.switch_move))
    T = {}
    counts = [swr.count_rows("part 1 cells, rows with the previous outcome and the held-out tail", d_ctl),
              swr.count_rows(f"  of which with the window response, pre-cue level, ME and licks ({w0[0]}); "
                             "every check set is fitted on these rows", rows_fit),
              swr.count_rows("  of which rewarded", rows_fit[rows_fit["rewarded"]])]
    T["switch_check_fits"] = switch_outcome_fits(d_ctl, s, switch_check_sets(s), windows=w0)
    T["switch_check_summary"] = switch_outcome_summary(T["switch_check_fits"], SWITCH_CHECK_TERMS)
    say("switch checks: movement and tail sets")
    T["switch_licks"] = switch_licks_collinearity(d_ctl, s)
    m = switch_matched(rows_fit, s)
    T["switch_matched"] = m
    T["switch_matched_summary"] = trm.summarise(m, ["region", "window", "convention", "covset"],
                                                ["switch_x_reward"])["summary"]
    mm = m[m["convention"] == "post"]
    for rule, g in mm.groupby("covset"):
        counts.append(pd.DataFrame([dict(step=f"rewarded switch trials, {rule}: matched (trials) of all "
                                              f"(site_trials)", region=reg, signal=swr.SIGNAL_NAME.get(reg, reg),
                                         mice=gg.loc[gg["switch_x_reward"].notna(), "subject"].nunique(),
                                         sites=gg.loc[gg["switch_x_reward"].notna(), "site"].nunique(),
                                         sessions=gg.loc[gg["switch_x_reward"].notna(), "ses_idx"].nunique(),
                                         trials=int(gg["matched_switch_trials"].sum()),
                                         site_trials=int(gg["switch_trials"].sum()),
                                         excluded="trials = matched rewarded switch site-trials; site_trials = all "
                                                  "rewarded switch site-trials")
                                    for reg, gg in g.groupby("region")]))
    say("switch checks: matched")
    # review SW-1: rows whose switch history is unknown (NaN) are left out; counted in the next row
    x = switch_history_rows(rows_fit, recs).dropna(subset=["run", "back1", "back2", "switch_other"])
    low = x[(x["Q_chosen"] < s.switch_low_q) | ~x["rewarded"]]
    counts += [swr.count_rows("rows with the switch history (trials since the switch, switch type)", x),
               swr.count_rows(f"  rewarded rows with Q_chosen < {s.switch_low_q} (unrewarded rows all)", low)]
    hf = [switch_outcome_fits(x, s, SWITCH_HISTORY_SETS, windows=w0),
          switch_outcome_fits(low, s, {f"trials since the switch, rewarded Q_chosen < {s.switch_low_q}":
                                       SWITCH_HISTORY_SETS["trials since the switch"]}, windows=w0)]
    T["switch_history_fits"] = pd.concat(hf, ignore_index=True)
    T["switch_history_summary"] = switch_outcome_summary(T["switch_history_fits"], SWITCH_HISTORY_TERMS)
    T["switch_history_raw"] = switch_history_raw(x, s)
    say("switch checks: history")
    T["switch_next_pooled_mouse"] = switch_next_pooled(d, s)
    T["switch_next_pooled_summary"] = switch_next_summary(T["switch_next_pooled_mouse"])
    T["switch_check_counts"] = pd.concat(counts, ignore_index=True)
    say("switch checks: next switch pooled")
    return T


def run_switch(s, say) -> Dict[str, pd.DataFrame]:
    """Tables of the ``switch`` section: ``switch_counts``, ``switch_raw_mouse`` / ``switch_raw``,
    ``switch_outcome_fits`` / ``switch_outcome_summary`` (part 1), ``switch_control_fits`` /
    ``switch_control_summary`` (part 1 with the previous outcome and the past-reward tail), ``switch_traces`` /
    ``switch_trace_raw`` (traces after a stay and a switch), ``switch_next_mouse`` / ``switch_next_summary``
    (part 2)."""
    d, d_sw, counts, recs = switch_inputs(s)
    say(f"switch rows: {len(d)} site-trials, part 1 {len(d_sw)}")
    T = dict(switch_counts=counts)
    T["switch_raw_mouse"], T["switch_raw"] = switch_raw(d)
    T["switch_outcome_fits"] = switch_outcome_fits(d_sw, s)
    T["switch_outcome_summary"] = switch_outcome_summary(T["switch_outcome_fits"])
    ctl_need = ["prev_rewarded", "tail_cue"]
    d_ctl = d_sw.dropna(subset=ctl_need)
    c2 = swr.count_rows("part 1 rows with the previous responded trial's reward and the held-out tail (control "
                        "sets)", d_ctl)
    T["switch_counts"] = pd.concat([counts, c2], ignore_index=True)
    T["switch_control_fits"] = switch_outcome_fits(d_ctl, s, SWITCH_CONTROL_SETS)
    T["switch_control_summary"] = switch_outcome_summary(T["switch_control_fits"])
    say("switch part 1")
    T["switch_traces"], T["switch_trace_raw"], y = switch_traces(d, {r["ses_idx"]: r for r in recs}, s)
    say("switch traces")
    T["switch_next_mouse"] = switch_next_fits(d, s)
    T["switch_next_summary"] = switch_next_summary(T["switch_next_mouse"])
    w0 = s.switch_windows[0]
    t = _switch_next_table(d, w0, s)
    nm = T["switch_next_mouse"]
    nm = nm[(nm["window"] == w0) & (nm["model"] == "task")]
    extra = [swr.count_rows(f"traces: site x session cells with both choice types in an outcome "
                            f"(>= {s.switch_min_trace_trials} trials each)", y),
             swr.count_rows(f"next switch: rows with the next responded trial's switch, R1, R2 and movement "
                            f"({w0}; one row per mouse x trial)", t)]
    for oc, flag in (("rewarded", True), ("unrewarded", False)):
        keep = set(nm.loc[nm["outcome"] == oc, "mouse"])
        tt = t[(t["rewarded"] == flag) & t["subject"].isin(keep)]
        extra.append(swr.count_rows(f"next switch: after {'a reward' if flag else 'no reward'}, mice with >= "
                                    f"{s.switch_min_next} switches next", tt))
    T["switch_counts"] = pd.concat([T["switch_counts"]] + extra, ignore_index=True)
    say("switch part 2")
    if s.switch_checks:
        T.update(run_switch_checks(d, d_sw, recs, s, say))
    return T


# ---- the RPE sections ---------------------------------------------------------------
def run_rpe(s, data_dir: str, me_root: str, table_dir: str, sections: Sequence[str], n_jobs: int,
            cache_dir: str, say) -> Dict[str, pd.DataFrame]:
    """Tables of ``rachel_psth``, ``rpe_thirds``, ``rpe_panels``, ``omission_floor`` on stage 4's rows."""
    T: Dict[str, pd.DataFrame] = {}
    counts: list = []
    inp = s4t.load_inputs(s, data_dir, me_root, table_dir)
    d = inp["d"]
    say(f"stage 4 rows: {len(inp['t'])} trials, {len(d)} site-trial rows")
    recs = s4t.load_records(s, inp["keep"], inp["table"], data_dir, me_root,
                            os.path.join(cache_dir, "records.pkl"), n_jobs)
    say(f"records: {len(recs)} sessions")
    parts: Dict[str, dict] = {}

    def add(name, frame):
        for ses, g in frame.groupby("ses_idx"):
            parts.setdefault(ses, {})[name] = g

    G, c6, c6d = None, [], []
    if {"rachel_psth", "rpe_panels"} & set(sections):
        G = group_rows(d, s, counts, regions=s.rachel_regions)
        if "rachel_psth" in sections:
            add("rachel", G)
        if "rpe_panels" in sections:
            gp = G[G["region"] == s.panel_region]
            c6 = [{k: v for k, v in r.items() if k != "section"} for r in counts
                  if r["section"] == "groups" and r["region"] == s.panel_region]
            add("p6c", gp.drop_duplicates(["ses_idx", "trial"]))
            g6d = gp[gp["bin"].isin(list(P6D_PICK))]
            c6d = list(c6)
            _rcount(c6d, "rpe_panels 6d", "groups 0, 2, 3, 5 (lowest and highest of each outcome)", g6d)
            c6d = [{k: v for k, v in r.items() if k != "section"} for r in c6d]
            add("p6d", g6d)
    if "rpe_thirds" in sections:
        add("thirds", d)
    F = None
    if "omission_floor" in sections:
        F = floor_rows(d[d["region"].isin(["latNAcc", "PL", "ME"])], s, counts)
        F = F.merge(reward_gaps(inp["trials"]), on=["ses_idx", "trial"], how="left", validate="m:1")
        F["cur"] = np.where(F["rewarded"], "R", "U")
        F["gap"] = pd.cut(F["s_lastR"], list(s.gap_edges), labels=False, include_lowest=True)
        fip = F[F["region"] != "ME"]
        add("floor", fip)
        gp_rows = fip.dropna(subset=["gap"]).copy()
        _rcount(counts, "omission_floor", "time-since-reward view: an earlier reward (water delivered), gap <= "
                f"{s.gap_edges[-1]:g} s", gp_rows, before=fip,
                excluded="no earlier reward in the session, or a longer gap")
        add("gap", gp_rows)
    sd = dict(rachel_lags=s.rachel_lags, rachel_pre=s.rachel_pre, thirds_lags=s.thirds_lags, lick_smooth=s.lick_smooth,
              expectation=s.expectation, floor_window=s.floor_window, dip_window=s.dip_window, gap_lags=s.gap_lags,
              gap_tail_col=s.gap_tail_col, floor_level_window=s.floor_level_window,
              floor_half_depth=s.floor_half_depth)
    res = _map_sessions(recs, parts, sd, n_jobs)
    del recs
    say("sessions")
    if "rachel_psth" in sections:
        T.update(rachel_tables([r for x in res["rachel"] for r in x], s))
        T["rachel_offset"] = rachel_offset(T, s)
    if "rpe_thirds" in sections:
        T.update(thirds_tables([r for x in res["thirds"] for r in x], s))
    if "rpe_panels" in sections:
        T.update(p6c_tables(res["p6c"], s, c6))
        T.update(p6d_tables(res["p6d"], s, c6d))
        c7 = [{k: v for k, v in r.items() if k != "section"} for r in counts
              if r["section"] == "groups" and r["region"] in ("latNAcc", "PL")]
        T.update(p7c_tables(G[G["region"].isin(["latNAcc", "PL"])], s, c7))
    if "omission_floor" in sections:
        M = pd.concat([r[0] for r in res["floor"]], ignore_index=True)
        Zall = np.vstack([r[1] for r in res["floor"]])
        M["_zrow"] = np.arange(len(M))
        F = F.merge(M, on=["ses_idx", "trial", "site"], how="left", validate="1:1")
        F["mean_0_2"] = F["full_0_2"]
        F["drop"] = F["minimum"] - F["preout"]
        F["change"] = F["mean_0_2"] - F["preout"]
        F["before"] = F["level_before"].where(F["region"] != "ME", F["preout"])
        F["tail"], F["precue"] = F["tail_win"], F["pre"]
        pc = []
        _rcount(pc, "pfloor", "stage 6 section 5 rows (stage 4's rows), DA latNAcc and ME",
                d[d["region"].isin(["latNAcc", "ME"])])
        _rcount(pc, "pfloor", "with every section 5 covariate (s5_ok)", F[F["region"].isin(["latNAcc", "ME"])])
        _rcount(pc, "pfloor", "unrewarded", F[F["region"].isin(["latNAcc", "ME"]) & ~F["rewarded"]])
        F0 = F
        okf = (F["region"] == "ME") | (F["n_samples"] > 0)
        F = F[okf & F[["preout", "tail_win", "pre", "mean_0_2"]].notna().all(1)].copy()
        _rcount(counts, "omission_floor", "with the post-outcome trace (FIP), the level before, the tail and the "
                "pre-cue level", F, before=F0)
        fu = F0[F0["region"].isin(["latNAcc", "ME"]) & ~F0["rewarded"]]
        _rcount(pc, "pfloor", "with the response measure, the level before the outcome and the tail",
                F[F["region"].isin(["latNAcc", "ME"]) & ~F["rewarded"]], before=fu)
        for r in pc:
            r.pop("section")
            if r["excluded"].endswith(" site-trial rows"):
                r["excluded"] = r["excluded"].replace(" site-trial rows", " rows")
        Z = np.full((len(F), Zall.shape[1]), np.nan, np.float32)
        zr = F["_zrow"].to_numpy(float)
        okz = np.isfinite(zr)
        Z[okz] = Zall[zr[okz].astype(int)]
        del Zall
        for oc_ in ("unrewarded", "rewarded"):
            _rcount(counts, "omission_floor", f"  {oc_}", F[F["outcome_name"] == oc_])
        qs, q3s = [], []
        for start in s.floor_starts:
            col = FLOOR_START_COL[start]
            x = F.assign(start=start)
            x["bin"] = x.groupby(["region", "subject", "rewarded"])[col].transform(
                lambda v: _bin_within(v, s.floor_bins))
            qs.append(floor_summary(x, s, ["bin"]))
            if start == "tail":
                x["tail_bin"] = x.groupby(["region", "subject", "rewarded"])[col].transform(
                    lambda v: _bin_within(v, s.floor_terciles))
                x["q_bin"] = x.groupby(["region", "subject", "rewarded", "tail_bin"])["Q_chosen"].transform(
                    lambda v: _bin_within(v, s.floor_terciles))
                q3s.append(floor_summary(x, s, ["tail_bin", "q_bin"]))
        q = pd.concat(qs, ignore_index=True)
        sl = floor_slopes(q)
        T["floor_bins"], T["floor_slopes"] = q, sl
        T["floor_tests"] = floor_tests(sl)
        if q3s:
            T["floor_tail_by_q"] = pd.concat(q3s, ignore_index=True)
            T["floor_q_tests"] = floor_q_tests(T["floor_tail_by_q"])
        T["floor_trials"] = F[["ses_idx", "trial", "site", "region", "subject", "rewarded", "Q_chosen", s.expectation,
                               "before", "tail", "precue", "s_lastR", "gap"] + FLOOR_MEASURES
                              + ["pct_min"]].reset_index(drop=True)
        T.update(gap_tables(res["gap"], F[F["region"] != "ME"], s, s.gap_pooling))
        F = F.reset_index(drop=True)
        T.update(floor_methods(F, s))
        T.update(floor_simulation(F, Z, s))
        say("floor simulation")
        T.update(floor_percentile(F, s))
        T.update(floor_gain(F, s))
        T["floor_rpe"] = floor_rpe(F, s)
        T["gap_cells"] = gap_cells(F, s)
        T.update(pfloor_tables(F, pc, s))
        if s.floor_dff:
            tab = inp["table"]
            ses = sorted(F.loc[F["signal_name"] == "DA", "ses_idx"].unique())
            jobs = [(tab[tab["ses_idx"] == x][["ses_idx", "subject_id", "channel"]], data_dir) for x in ses]
            with ProcessPoolExecutor(n_jobs) as ex:
                st_ = pd.DataFrame([r for rr in ex.map(_dff_session, jobs, chunksize=2) for r in rr])
            T["floor_dff_stats"] = st_
            T.update(floor_dff(F, st_, s))
            say("floor dF/F")
    T["rpe_counts"] = pd.DataFrame(counts)
    T["stage4_counts"] = pd.DataFrame(inp["counts"])
    return T


def run(settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
        table_dir: str = TABLE_DIR, sections: Optional[Sequence[str]] = None, n_jobs: int = 4,
        subjects: Optional[Sequence[str]] = None, verbose: bool = True,
        cache_dir: str = os.path.join(OUT_DIR, "outcome_coding", "cache")) -> Dict[str, pd.DataFrame]:
    """Tidy tables of the sections (no plotting). Decoding sections: ``counts``, ``trials`` (the analysed rows),
    ``bins``, ``rho``, ``rho_summary``, ``scores``, ``mouse``, ``summary``, ``tests``, ``headline``. RPE sections
    (:func:`run_rpe`): ``rachel_*``, ``thirds_*``, ``p6c_*``, ``p6d_*``, ``p7c_*``, ``floor_*``, ``gap_*``,
    ``rpe_counts``, ``stage4_counts``. ``subjects`` applies to the decoding sections only."""
    s = settings
    sections = list(SECTIONS) if sections is None else list(sections)
    t0 = time.time()

    def say(msg):
        if verbose:
            print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)

    T = {}
    if set(RPE_SECTIONS) & set(sections):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            T.update(run_rpe(s, data_dir, me_root, table_dir, [x for x in sections if x in RPE_SECTIONS], n_jobs,
                             cache_dir, say))
    if "switch" in sections:
        T.update(run_switch(s, say))
    if not set(DECODING_SECTIONS) & set(sections):
        return T
    trials, signals = s4.load(table_dir)
    wide, roles, counts = select(trials, signals, s, data_dir, me_root, subjects)
    counts.insert(0, "set", s.trial_set)
    say(f"selection: {len(wide)} trials, {wide['ses_idx'].nunique()} sessions, {wide['subject'].nunique()} mice")
    T["trials"] = wide
    if "raw" in sections:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            T["bins"], T["rho"] = raw_tables(wide, s)
        T["rho_summary"] = rho_summary(T["rho"])
        say("raw")
    jobs, extra = [], []
    if "decoding" in sections:
        jobs += [(c, "ME", s.me_trace, None) for c in s.conventions]
    if "secondary_me" in sections:
        for t_ in s.me_secondary:
            for c in s.conventions:
                ses = set(_secondary_sessions(wide, t_, c))
                jobs += [(c, t_, t_, ses), (c, "ME", f"{s.me_trace} (on {t_} sessions)", ses)]
                in_ses = wide[wide["ses_idx"].isin(ses)]
                _count_df(extra, f"  {t_} decoding ({c}): sessions with the trace on every analysed trial", in_ses)
    if extra:
        counts = pd.concat([counts, pd.DataFrame(extra).assign(set=s.trial_set)], ignore_index=True)
    if jobs:
        T["scores"] = decode_all(wide, s, jobs, n_jobs)
        T.update(summarise_all(T["scores"]))
        if "decoding" in sections:
            T["headline"] = headline(T, s)
        say("decoding")
    T["counts"] = counts
    return T


# ======================================================================================
# plots: plot_<what>(tables, ax=None) -> figure; tables need "_settings" (added by write())
# ======================================================================================
def _axes(ax, nr, nc, w=2.8, h=2.3, **kw):
    if ax is not None:
        axs = np.asarray(ax, dtype=object).reshape(nr, nc)
        return axs.flat[0].figure, axs
    fig, axs = plt.subplots(nr, nc, figsize=(w * nc, h * nr), squeeze=False, **kw)
    return fig, axs


def _style(ax, zero=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if zero:
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
    ax.tick_params(labelsize=7)


def _stars(p):
    return "" if not np.isfinite(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


def _s(T) -> Settings:
    return T.get("_settings", Settings())


def plot_rpe_distributions(T, ax=None):
    """RPE within outcome per mouse (analysed trials)."""
    s = _s(T)
    wide = T["trials"]
    mice = sorted(wide["subject"].unique())
    nc = 5
    nr = int(np.ceil(len(mice) / nc))
    fig, axs = _axes(ax, nr, nc, 2.4, 1.9, sharex=True)
    edges = np.linspace(-1, 1, 41)
    for a, m in zip(axs.flat, mice):
        g = wide[wide["subject"] == m]
        for rew in (True, False):
            a.hist(g.loc[g["rewarded"] == rew, s.expectation], edges, color=OUTCOME_COLOR[rew], alpha=0.75,
                   label="rewarded" if rew else "unrewarded")
        a.set_title(f"{m}: {g['ses_idx'].nunique()} sessions, {len(g)} trials", fontsize=7)
        _style(a, zero=False)
    for a in axs.flat[len(mice):]:
        a.axis("off")
    axs.flat[0].legend(fontsize=6, frameon=False)
    for a in axs[-1]:
        a.set_xlabel(f"{s.expectation}", fontsize=7)
    fig.suptitle("RPE within outcome per mouse (analysed trials). Within an outcome RPE = outcome − Q_chosen",
                 fontsize=8)
    fig.tight_layout()
    return fig


def plot_raw_binned(T, ax=None, convention=None, traces=("DA", "NE", "ME")):
    """Window value by RPE quintile within outcome: per session, then mouse (grey) and mean ± SEM over mice."""
    s = _s(T)
    conv = convention or s.primary_convention
    bins = T["bins"][T["bins"]["convention"] == conv]
    keys = list(CONV_COLUMNS[conv])
    cols = [(k, rew) for k in keys for rew in (True, False)]
    fig, axs = _axes(ax, len(traces), len(cols), 2.4, 1.9)
    rs = T.get("rho_summary")
    for i, tr_ in enumerate(traces):
        for j, (k, rew) in enumerate(cols):
            a = axs[i, j]
            g = bins[(bins.trace == tr_) & (bins.window == k) & (bins.rewarded == rew)]
            if g.empty:
                a.axis("off")
                continue
            m = g.groupby(["subject", "bin"])[["rpe", "value"]].mean().reset_index()
            for _, h in m.groupby("subject"):
                a.plot(h["rpe"], h["value"], color="0.8", lw=0.6)
            gm = m.groupby("bin")[["rpe", "value"]].agg(["mean", "sem"])
            a.errorbar(gm[("rpe", "mean")], gm[("value", "mean")], gm[("value", "sem")],
                       color=COLOR.get(tr_, "0.35"), lw=1.4, marker="o", ms=2.5)
            if rs is not None:
                r = rs[(rs.convention == conv) & (rs.trace == tr_) & (rs.window == k)
                       & (rs.outcome == ("rewarded" if rew else "unrewarded"))]
                if len(r):
                    r = r.iloc[0]
                    a.text(0.03, 0.97, f"ρ {r['mean_rho']:+.2f}, {int(r['mice_pos'])}/{int(r['mice'])} {_stars(r['p'])}",
                           transform=a.transAxes, fontsize=6, va="top")
            _style(a, zero=False)
            if i == 0:
                a.set_title(f"{k}, {'rewarded' if rew else 'unrewarded'}", fontsize=7)
            if j == 0:
                lab = {"DA": "DA (latNAcc)", "NE": "NE (PL)", "ME": "ME (bottom)"}.get(tr_, tr_)
                a.set_ylabel(f"{lab}\n{conv}", fontsize=7)
            if i == len(traces) - 1:
                a.set_xlabel("RPE (quintile mean)", fontsize=7)
    fig.suptitle(f"Raw: {CONV_LABEL[conv]} by RPE quintile within outcome (grey = mice; colour = mean ± SEM over "
                 "mice; ρ = within-session Spearman, mouse mean, mice > 0, Wilcoxon)", fontsize=8)
    fig.tight_layout()
    return fig


def plot_decoding(T, ax=None, score=None, convention=None, me_trace=None):
    """Held-out score per feature set and target: dots = mice, bar = mean over mice."""
    s = _s(T)
    score = score or s.score
    conv = convention or s.primary_convention
    me_trace = me_trace or s.me_trace
    an = T["mouse"]
    an = an[(an.score_type == score) & (an.convention == conv) & (an.me_trace == me_trace)]
    summ = T["summary"]
    summ = summ[(summ.score_type == score) & (summ.convention == conv) & (summ.me_trace == me_trace)]
    fs_order = list(FEATURE_SETS)
    fig, axs = _axes(ax, 1, len(TARGETS), 2.9, 2.7)
    rng = np.random.default_rng(0)
    for j, t in enumerate(TARGETS):
        a = axs[0, j]
        g = an[an.target == t]
        if g.empty:
            a.axis("off")
            continue
        piv = g.pivot_table(index="subject", columns="feature_set", values="score")[fs_order]
        for _, r in piv.iterrows():
            a.plot(range(len(fs_order)), r.to_numpy(), color="0.88", lw=0.5, zorder=0)
        for x, fs in enumerate(fs_order):
            v = g.loc[g.feature_set == fs, "score"].to_numpy()
            a.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=7, color=COLOR[fs], alpha=0.6, lw=0)
            a.hlines(np.nanmean(v), x - 0.3, x + 0.3, color=COLOR[fs], lw=2)
        a.set_xticks(range(len(fs_order)))
        a.set_xticklabels(fs_order, rotation=45, ha="right", fontsize=6.5)
        n = summ[(summ.target == t) & (summ.feature_set == FULL)]
        a.set_title(f"{TARGET_LABEL[t]}\n{int(n['sessions'].iat[0])} sessions, {int(n['mice'].iat[0])} mice",
                    fontsize=7)
        _style(a)
        if j == 0:
            a.set_ylabel(SCORE_LABEL[score], fontsize=7)
    fig.suptitle(f"Held-out decoding per feature set ({CONV_LABEL[conv]}, {me_trace}); "
                 "dots = mice, bar = mean over mice", fontsize=8)
    fig.tight_layout()
    return fig


def plot_unique(T, ax=None, score=None, conventions=None, me_trace=None):
    """Unique part of each signal (full model minus the set without it): mice and mean, mice > 0, Wilcoxon."""
    s = _s(T)
    score = score or s.score
    conventions = list(conventions or s.conventions)
    me_trace = me_trace or s.me_trace
    te = T["tests"]
    an = T["mouse"]
    fig, axs = _axes(ax, len(conventions), len(TARGETS), 2.6, 2.2)
    rng = np.random.default_rng(1)
    for i, conv in enumerate(conventions):
        piv = an[(an.score_type == score) & (an.convention == conv) & (an.me_trace == me_trace)].pivot_table(
            index=["target", "subject"], columns="feature_set", values="score")
        for j, t in enumerate(TARGETS):
            a = axs[i, j]
            if t not in piv.index.get_level_values(0):
                a.axis("off")
                continue
            g = piv.loc[t]
            for x, sig in enumerate(SIGNALS):
                fa, fb = CONTRASTS[UNIQUE[sig]]
                v = (g[fa] - g[fb]).dropna().to_numpy()
                a.bar(x, v.mean(), 0.6, color=COLOR[sig], alpha=0.35)
                a.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=7, color=COLOR[sig], lw=0)
                r = te[(te.score_type == score) & (te.convention == conv) & (te.me_trace == me_trace)
                       & (te.target == t) & (te.contrast == UNIQUE[sig])].iloc[0]
                a.text(x, max(v.max(), 0), f"{r['mean_diff']:+.3f}\n{int(r['mice_pos'])}/{int(r['mice'])} {_stars(r['p'])}",
                       ha="center", va="bottom", fontsize=5.5, linespacing=0.9)
            a.set_xticks(range(len(SIGNALS)))
            a.set_xticklabels([f"{x} unique" for x in SIGNALS], fontsize=6.5)
            a.margins(y=0.25)
            _style(a)
            if i == 0:
                a.set_title(TARGET_LABEL[t], fontsize=7)
            if j == 0:
                a.set_ylabel(f"{CONV_LABEL[conv]}\nfull − set without it", fontsize=6.5)
    fig.suptitle(f"Unique part of each signal ({SCORE_LABEL[score]}; {me_trace}); dots = mice, "
                 "text = mean, mice > 0 / n, Wilcoxon over mice", fontsize=8)
    fig.tight_layout()
    return fig


def plot_me_traces(T, ax=None, score=None, convention=None):
    """ME alone: bottom camera vs the side-camera traces on the sessions that have them (mouse means)."""
    s = _s(T)
    score = score or s.score
    conv = convention or s.primary_convention
    an = T["mouse"]
    an = an[(an.score_type == score) & (an.convention == conv) & (an.feature_set == "ME")]
    labels = [s.me_trace]
    for t_ in s.me_secondary:
        labels += [f"{s.me_trace} (on {t_} sessions)", t_]
    labels = [x for x in labels if x in set(an["me_trace"])]
    fig, axs = _axes(ax, 1, len(TARGETS), 2.6, 2.5)
    for j, t in enumerate(TARGETS):
        a = axs[0, j]
        for x, lab in enumerate(labels):
            g = an[(an.target == t) & (an.me_trace == lab)]
            c = COLOR.get(lab, COLOR["ME"])
            a.scatter(np.full(len(g), x), g["score"], s=7, color=c, lw=0)
            a.hlines(g["score"].mean(), x - 0.3, x + 0.3, color=c, lw=2)
        a.set_xticks(range(len(labels)))
        a.set_xticklabels([x.replace(" (on ", "\n(on ") for x in labels], rotation=45, ha="right", fontsize=5.5)
        a.set_title(TARGET_LABEL[t], fontsize=7)
        _style(a)
        if j == 0:
            a.set_ylabel(f"ME alone, held-out\n{SCORE_LABEL[score]}", fontsize=6.5)
    fig.suptitle(f"ME trace: bottom camera vs side camera and whisker pad ({CONV_LABEL[conv]}); mouse means", fontsize=8)
    fig.tight_layout()
    return fig


def _mean_sem_rows(w: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, int]:
    v = w.to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(v, 0)
        n = np.isfinite(v).sum(0)
        se = np.nanstd(v, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
    return m, se, int(v.shape[0])


def plot_rachel_psth(T, ax=None, unit="mouse"):
    """Rachel's recipe: choice-aligned DA, NE, ME by the six RPE groups, as recorded and minus the 1 s before the go
    cue, and the pre-cue level by group; mean +- SEM over mice (``unit="mouse"``) or over sites (her unit)."""
    s = _s(T)
    tr = T[f"rachel_traces_{unit}"]
    pre = T[f"rachel_precue_{unit}"]
    idx = "site" if unit == "site" else "subject"
    regs = [r for r in ("latNAcc", "PL", "ME") if r in set(tr["region"])]
    fig, axs = _axes(ax, len(regs), 3, 3.6, 2.7, gridspec_kw=dict(width_ratios=[1, 1, 0.55]))
    for i, reg in enumerate(regs):
        for j, kind in enumerate(("raw", "baselined")):
            a = axs[i, j]
            for k in range(6):
                w = tr[(tr["region"] == reg) & (tr["kind"] == kind) & (tr["bin"] == k)].pivot(
                    index=idx, columns="lag_s", values="value")
                if w.empty:
                    continue
                m, se, _ = _mean_sem_rows(w)
                x = w.columns.to_numpy(float)
                a.plot(x, m, color=GROUP_COLORS[k], lw=1.3, label=GROUP_LABELS[k])
                a.fill_between(x, m - se, m + se, color=GROUP_COLORS[k], alpha=0.2, lw=0)
            a.axvline(0, color="k", lw=0.6)
            _style(a)
            n = tr[tr["region"] == reg][idx].nunique()
            a.set_title(f"{REG_SIGNAL[reg]} ({n} {'sites' if unit == 'site' else 'mice'}): "
                        f"{'as recorded' if kind == 'raw' else 'minus 1 s before the go cue'}", fontsize=7, loc="left")
            if i == len(regs) - 1:
                a.set_xlabel("time from choice (s)", fontsize=7)
        lo = min(axs[i, 0].get_ylim()[0], axs[i, 1].get_ylim()[0])
        hi = max(axs[i, 0].get_ylim()[1], axs[i, 1].get_ylim()[1])
        for a in axs[i, :2]:
            a.set_ylim(lo, hi)
        axs[i, 0].set_ylabel("ME (SD above floor)" if reg == "ME" else "z", fontsize=7)
        a = axs[i, 2]
        p = pre[pre["region"] == reg]
        for k in range(6):
            v = p[p["bin"] == k]["pre"].to_numpy(float)
            if len(v):
                a.bar(k, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, color=GROUP_COLORS[k],
                      capsize=2)
        a.set_xticks(range(6))
        a.set_xticklabels(["−1", "", "", "", "", "+1"], fontsize=6)
        a.set_title("pre-cue level by group", fontsize=7, loc="left")
        _style(a)
    axs[0, 0].legend(frameon=False, fontsize=5.5, title="RPE group", title_fontsize=6)
    fig.suptitle(f"Rachel's PSTH recipe on stage 4's trials ({s.rpe_grouping} groups; >= {s.group_min_trials} trials per "
                 f"site x session x group); mean ± SEM over {'sites' if unit == 'site' else 'mice (session → site → mouse)'}",
                 fontsize=8)
    fig.tight_layout()
    return fig


def plot_rpe_thirds(T, ax=None, align="outcome", kind="raw"):
    """Stage 4's within-outcome RPE thirds: DA, NE, ME outcome- or go-cue-aligned, raw or minus the pre-cue level;
    ``align="cue_resid"`` draws the go-cue traces minus the between-trial movement kernel's prediction."""
    tr = T["thirds_traces"]
    tr = tr[(tr["align"] == align) & (tr["kind"] == kind)]
    regs = [r for r in ("latNAcc", "PL", "ME") if r in set(tr["region"])]
    fig, axs = _axes(ax, len(regs), 2, 3.4, 2.4)
    for i, reg in enumerate(regs):
        for j, rew in enumerate((True, False)):
            a = axs[i, j]
            for b in range(3):
                g = tr[(tr["region"] == reg) & (tr["rewarded"] == rew) & (tr["rpe_bin"] == b)]
                w = g.pivot(index="subject", columns="lag_s", values="value")
                if w.empty:
                    continue
                m, se, n = _mean_sem_rows(w)
                x = w.columns.to_numpy(float)
                a.plot(x, m, color=THIRD_COLOR[rew][b], lw=1.3, label=f"{['low', 'mid', 'high'][b]} RPE")
                a.fill_between(x, m - se, m + se, color=THIRD_COLOR[rew][b], alpha=0.25, lw=0)
            a.axvline(0, color="k", lw=0.6)
            a.set_xlim(-1, 3)
            _style(a)
            a.set_title(f"{REG_SIGNAL[reg]}, {'rewarded' if rew else 'unrewarded'} ({n} mice)", fontsize=7, loc="left")
            a.legend(frameon=False, fontsize=5.5)
        if i == len(regs) - 1:
            for a in axs[i]:
                a.set_xlabel(f"time from {'outcome' if align == 'outcome' else 'go cue'} (s)", fontsize=7)
    what = {"outcome": "outcome-aligned", "cue": "go-cue-aligned",
            "cue_resid": "go-cue-aligned, minus the between-trial movement kernel's prediction",
            "cue_pred": "go-cue-aligned, the kernel's prediction"}[align]
    fig.suptitle(f"By within-outcome RPE third (stage 4's rpe_bin): {what}; "
                 f"{'as recorded' if kind == 'raw' else 'minus the pre-cue level'}; mean ± SEM over mice", fontsize=8)
    fig.tight_layout()
    return fig


FLOOR_SHOW = [("DA", "unrewarded", "minimum"), ("DA", "unrewarded", "dip_mean"), ("DA", "rewarded", "maximum"),
              ("NE", "unrewarded", "maximum"), ("NE", "rewarded", "maximum")]


def plot_floor_bins(T, ax=None):
    """The omission floor: per starting level (rows) and signal x outcome x measure (columns), the post-outcome
    measure against the starting level, five bins within mouse (mean ± SEM over mice), with the level before the
    outcome on the same bins; dotted: slope 1 through the lowest bin."""
    s = _s(T)
    q = T["floor_bins"]
    starts = [x for x in s.floor_starts if x in set(q["start"])]
    fig, axs = _axes(ax, len(starts), len(FLOOR_SHOW), 2.6, 2.4)
    for i, start in enumerate(starts):
        for j, (sig, oc_, meas) in enumerate(FLOOR_SHOW):
            a = axs[i, j]
            g = q[(q["signal"] == sig) & (q["outcome"] == oc_) & (q["start"] == start)]
            if g.empty:
                a.axis("off")
                continue
            x = g.groupby("bin")[start].mean().to_numpy()
            for v, c, lab in ((meas, "k", FLOOR_LABEL[meas]), ("before", "0.6", "level just before")):
                w = g.pivot(index="mouse", columns="bin", values=v)
                m, se, n = _mean_sem_rows(w)
                a.errorbar(x, m, se, color=c, marker="o", ms=3, lw=1, label=lab)
                if v == meas:
                    a.plot(x, m[0] + (x - x[0]), color="k", ls=":", lw=0.8, label="slope 1")
            r = T["floor_tests"]
            r = r[(r["signal"] == sig) & (r["outcome"] == oc_) & (r["start"] == start) & (r["measure"] == meas)]
            if len(r):
                r = r.iloc[0]
                a.set_title(f"{sig} {oc_}: {FLOOR_LABEL[meas]}\nslope {r['slope_mean']:+.2f} "
                            f"(vs 0 p {r['p_vs_0']:.2g}, vs 1 p {r['p_vs_1']:.2g}; {int(r['mice'])} mice)",
                            fontsize=6, loc="left")
            _style(a, zero=False)
            if j == 0:
                a.set_ylabel(f"z; bins of the\n{FLOOR_START_LABEL[start]}", fontsize=6)
            if i == len(starts) - 1:
                a.set_xlabel("starting level (bin mean, z)", fontsize=6)
    axs[0, 0].legend(frameon=False, fontsize=5)
    fig.suptitle("Omission floor: post-outcome level against the starting level (quintiles within mouse x outcome; "
                 "session → site → mouse)", fontsize=8)
    fig.tight_layout()
    return fig


def plot_floor_slopes(T, ax=None):
    """Per-mouse slope of each post-outcome measure on each starting level: 0 = common floor, 1 = fixed response
    added to the baseline; grey bar = the slope of the level before the outcome on the same start (the additive
    prediction for the tail and the pre-cue level)."""
    s = _s(T)
    te, sl = T["floor_tests"], T["floor_slopes"]
    items = [(sig, oc_, m) for (sig, oc_), ms in FLOOR_TESTS.items() for m in ms if sig != "ME"]
    starts = [x for x in s.floor_starts if x in set(sl["start"])]
    fig, axs = _axes(ax, len(starts), 1, 11, 2.4)
    rng = np.random.default_rng(0)
    for i, start in enumerate(starts):
        a = axs[i, 0]
        for x, (sig, oc_, meas) in enumerate(items):
            g = sl[(sl["signal"] == sig) & (sl["outcome"] == oc_) & (sl["start"] == start) & (sl["measure"] == meas)]
            ref = sl[(sl["signal"] == sig) & (sl["outcome"] == oc_) & (sl["start"] == start) & (sl["measure"] == "before")]
            c = COLOR[sig]
            a.scatter(x + rng.uniform(-0.15, 0.15, len(g)), g["slope"], s=6, color=c, lw=0)
            a.hlines(g["slope"].mean(), x - 0.3, x + 0.3, color=c, lw=2)
            if start != "before":
                a.hlines(ref["slope"].mean(), x - 0.3, x + 0.3, color="0.6", lw=1.2, ls="--")
            r = te[(te["signal"] == sig) & (te["outcome"] == oc_) & (te["start"] == start) & (te["measure"] == meas)]
            if len(r):
                r = r.iloc[0]
                a.text(x, 1.0, f"{r['slope_mean']:+.2f}\n0: {_stars(r['p_vs_0'])}\n1: {_stars(r['p_vs_1'])}",
                       transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=5)
        a.axhline(1, color="0.3", lw=0.6, ls=":")
        a.set_xticks(range(len(items)))
        a.set_xticklabels([f"{sig} {oc_[:5]}.\n{FLOOR_LABEL[m]}" for sig, oc_, m in items], fontsize=5.5)
        a.set_ylabel(f"slope on the\n{start} level", fontsize=6.5)
        _style(a)
    fig.suptitle("Slope of the post-outcome level on the starting level, per mouse (dots); 0 = common floor, "
                 "1 (dotted) = fixed response added; dashed = slope of the level before the outcome (additive "
                 "prediction)", fontsize=7.5)
    fig.tight_layout()
    return fig


CHECK_MEASURES = ["minimum", "sd_minimum", "t_min", "dur_below0", "width_half", "sd_before"]


def plot_floor_checks(T, ax=None):
    """Floor vs no effect: DA after an omission by Q_chosen tercile within tail tercile (expectation at a fixed
    starting level) and by tail quintile: the minimum, its within-session SD, the time of the minimum, time below
    0 z and below half depth; the SD of the level before as a reference."""
    q3, q = T["floor_tail_by_q"], T["floor_bins"]
    fig, axs = _axes(ax, 2, len(CHECK_MEASURES), 2.2, 2.2)
    g3 = q3[(q3["signal"] == "DA") & (q3["outcome"] == "unrewarded")]
    g5 = q[(q["signal"] == "DA") & (q["outcome"] == "unrewarded") & (q["start"] == "tail")]
    for j, v in enumerate(CHECK_MEASURES):
        a = axs[0, j]
        for tb, ls in zip(range(3), (":", "--", "-")):
            w = g3[g3["tail_bin"] == tb].pivot(index="mouse", columns="q_bin", values=v)
            m, se, n = _mean_sem_rows(w)
            a.errorbar(w.columns + 0.05 * tb, m, se, color="k", ls=ls, marker="o", ms=3, lw=1,
                       label=f"tail tercile {tb}")
        a.set_xticks([0, 1, 2])
        a.set_xticklabels(["low Q", "", "high Q"], fontsize=6)
        r = T["floor_q_tests"]
        r = r[(r["signal"] == "DA") & (r["outcome"] == "unrewarded") & (r["measure"] == v)]
        t = f"\nhigh − low Q {r.iloc[0]['mean']:+.3f}, p {r.iloc[0]['p_wilcoxon']:.2g}" if len(r) else ""
        a.set_title(f"{FLOOR_LABEL.get(v.replace('sd_', ''), 'level just before')}{' SD' if v.startswith('sd_') else ''}{t}",
                    fontsize=6, loc="left")
        _style(a, zero=False)
        a = axs[1, j]
        w = g5.pivot(index="mouse", columns="bin", values=v)
        m, se, n = _mean_sem_rows(w)
        a.errorbar(w.columns, m, se, color=COLOR["DA"], marker="o", ms=3, lw=1)
        a.set_xlabel("tail quintile", fontsize=6)
        _style(a, zero=False)
    axs[0, 0].legend(frameon=False, fontsize=5)
    fig.suptitle("DA after an omission: does expectation show in the SD or the timing of the dip instead of its "
                 "depth? (Q_chosen terciles within tail tercile; tail quintiles; mean ± SEM over mice)", fontsize=7.5)
    fig.tight_layout()
    return fig


def plot_gap_traces(T, ax=None, kind="raw"):
    """Outcome-aligned DA and NE by time since the last reward (water delivered, review H-1; four groups), raw or minus the held-out
    tail; mean ± SEM over mice."""
    tr = T["gap_traces"]
    tr = tr[tr["kind"] == kind]
    fig, axs = _axes(ax, 2, 2, 3.6, 2.5)
    for i, reg in enumerate(("latNAcc", "PL")):
        for j, cur in enumerate(("R", "U")):
            a = axs[i, j]
            for gp in range(4):
                w = tr[(tr["region"] == reg) & (tr["cur"] == cur) & (tr["gap"] == gp)].pivot(
                    index="subject", columns="lag_s", values="value")
                if w.empty:
                    continue
                m, se, n = _mean_sem_rows(w)
                x = w.columns.to_numpy(float)
                sel = (x >= -1) & (x <= 3)
                a.plot(x[sel], m[sel], color=GAP_COLORS[gp], lw=1.2, label=f"{GAP_LABELS[gp]} ({n} mice)")
                a.fill_between(x[sel], (m - se)[sel], (m + se)[sel], color=GAP_COLORS[gp], alpha=0.2, lw=0)
            a.axvline(0, color="0.6", lw=0.5)
            _style(a)
            a.set_title(f"{REG_SIGNAL[reg]}, {'rewarded' if cur == 'R' else 'unrewarded'}", fontsize=7, loc="left")
            a.legend(frameon=False, fontsize=5, title="since the last reward", title_fontsize=5)
    for a in axs[1]:
        a.set_xlabel("time from the outcome (s)", fontsize=7)
    fig.suptitle(f"By time since the last reward: {'as recorded' if kind == 'raw' else 'minus the held-out tail'}"
                 " (mean ± SEM over mice)", fontsize=8)
    fig.tight_layout()
    return fig


#: figure name -> (table needed, function, kwargs)
def plot_switch_outcome(T, ax=None, window="full_0_2"):
    """Switch against stay, part 1: rewarded and unrewarded RPE slopes and the switch terms of the 0-2 s response, as
    recorded (``post``) and minus the level before the go cue (``change``), for each covariate set; mean +- SEM over
    mice, mice positive."""
    x = T["switch_outcome_summary"]
    x = x[x["window"] == window]
    sets = list(switch_covsets(_s(T)))
    terms = ["rpe_rew", "rpe_unrew", "switch", "switch_x_reward"]
    regs = [r for r in ("latNAcc", "PL") if r in set(x["region"])]
    convs = [c for c in ("post", "change") if c in set(x["convention"])]
    fig, axs = _axes(ax, len(regs) * len(convs), len(terms), 2.6, 2.1)
    cols = ["#000000", "#666666", "#AAAAAA", "#44AA99", "#117733"]
    for i, (reg, conv) in enumerate([(r, c) for r in regs for c in convs]):
        for j, term in enumerate(terms):
            a = axs[i, j]
            g = x[(x["region"] == reg) & (x["convention"] == conv) & (x["term"] == term)].set_index("covset")
            for k, name in enumerate(sets):
                if name not in g.index:
                    continue
                r = g.loc[name]
                a.bar(k, r["mean"], yerr=r["sem"], color=cols[k], capsize=2)
                a.text(k, 0, f"{int(r['n_pos'])}/{int(r['n_mice'])}", ha="center", va="bottom", fontsize=5,
                       rotation=90)
            a.set_xticks(range(len(sets)))
            a.set_xticklabels(sets if i == len(regs) * len(convs) - 1 else [""] * len(sets), rotation=60,
                              ha="right", fontsize=6)
            a.set_title(f"{REG_SIGNAL[reg]} {conv}: {term}", fontsize=7, loc="left")
            _style(a)
    fig.suptitle(f"Switch against stay: stage 4's trial model with switch terms ({window}); mean ± SEM over mice "
                 "(session → site → mouse); numbers: mice positive", fontsize=8)
    fig.tight_layout()
    return fig


def plot_switch_traces(T, ax=None):
    """Outcome-aligned DA and NE after a stay and after a switch, by outcome; mean +- SEM over mice."""
    tr = T["switch_traces"]
    regs = [r for r in ("latNAcc", "PL") if r in set(tr["region"])]
    fig, axs = _axes(ax, 1, len(regs), 3.6, 2.8)
    for j, reg in enumerate(regs):
        a = axs[0, j]
        for oc in ("rewarded", "unrewarded"):
            for ch, ls in (("stay", "-"), ("switch", "--")):
                w = tr[(tr["region"] == reg) & (tr["outcome"] == oc) & (tr["choice"] == ch)].pivot(
                    index="mouse", columns="time_s", values="value")
                if w.empty:
                    continue
                m, se, n = _mean_sem_rows(w)
                xx = w.columns.to_numpy(float)
                a.plot(xx, m, color=OUTCOME_COLOR[oc == "rewarded"], ls=ls, lw=1.2, label=f"{oc}, {ch}")
                a.fill_between(xx, m - se, m + se, color=OUTCOME_COLOR[oc == "rewarded"], alpha=0.15, lw=0)
        a.axvline(0, color="k", lw=0.6)
        _style(a)
        a.set_title(f"{REG_SIGNAL[reg]} ({tr[tr['region'] == reg]['mouse'].nunique()} mice)", fontsize=7, loc="left")
        a.set_xlabel("time from outcome (s)", fontsize=7)
        a.set_ylabel("z", fontsize=7)
    axs[0, 0].legend(frameon=False, fontsize=6)
    fig.suptitle("After a stay (solid) and after a switch (dashed); cells with both choice types", fontsize=8)
    fig.tight_layout()
    return fig


def plot_switch_next(T, ax=None, window="full_0_2"):
    """Switch on the next trial: per mouse the response coefficient (log-odds of switching next per SD of the
    outcome response), within each outcome, task model and with movement."""
    m = T["switch_next_mouse"]
    m = m[m["window"] == window]
    regs = [r for r in ("latNAcc", "PL") if r in set(m["region"])]
    fig, axs = _axes(ax, 1, len(regs), 3.4, 2.6)
    keys = [(oc, md) for oc in ("rewarded", "unrewarded") for md in ("task", "task + movement")]
    for j, reg in enumerate(regs):
        a = axs[0, j]
        for k, (oc, md) in enumerate(keys):
            v = m[(m["region"] == reg) & (m["outcome"] == oc) & (m["model"] == md)]["response_coef"].to_numpy(float)
            a.scatter(np.full(len(v), k) + np.linspace(-0.15, 0.15, len(v)), v, s=8,
                      color=OUTCOME_COLOR[oc == "rewarded"], zorder=3)
            if len(v):
                a.plot([k - 0.25, k + 0.25], [np.nanmean(v)] * 2, color="k", lw=1.2)
                a.text(k, np.nanmax(v), f"{int((v > 0).sum())}/{len(v)}", ha="center",
                       va="bottom", fontsize=6)
        a.set_xticks(range(len(keys)))
        a.set_xticklabels([f"after {'reward' if oc == 'rewarded' else 'no reward'}\n{md}" for oc, md in keys],
                          fontsize=6, rotation=30, ha="right")
        a.set_ylabel("log-odds of switching next per SD", fontsize=7)
        a.set_title(f"{REG_SIGNAL[reg]}: response {window}", fontsize=7, loc="left")
        _style(a)
    fig.tight_layout()
    return fig


PLOTS = {
    "supp_raw_rpe_distributions": ("trials", plot_rpe_distributions, {}),
    "supp_raw_binned": ("bins", plot_raw_binned, {}),
    "supp_decoding": ("summary", plot_decoding, {}),
    "supp_decoding_pooled_r2": ("summary", plot_decoding, {"score": "pooled_r2"}),
    "supp_unique": ("tests", plot_unique, {}),
    "supp_me_traces": ("mouse", plot_me_traces, {}),
    "supp_rachel_psth_mouse": ("rachel_traces_mouse", plot_rachel_psth, {"unit": "mouse"}),
    "supp_rachel_psth_site": ("rachel_traces_site", plot_rachel_psth, {"unit": "site"}),
    "supp_rpe_thirds_outcome_raw": ("thirds_traces", plot_rpe_thirds, {"align": "outcome", "kind": "raw"}),
    "supp_rpe_thirds_outcome_baselined": ("thirds_traces", plot_rpe_thirds, {"align": "outcome", "kind": "baselined"}),
    "supp_rpe_thirds_cue_raw": ("thirds_traces", plot_rpe_thirds, {"align": "cue", "kind": "raw"}),
    "supp_rpe_thirds_cue_kernel_resid": ("thirds_traces", plot_rpe_thirds, {"align": "cue_resid", "kind": "raw"}),
    "supp_floor_bins": ("floor_bins", plot_floor_bins, {}),
    "supp_floor_slopes": ("floor_tests", plot_floor_slopes, {}),
    "supp_floor_checks": ("floor_tail_by_q", plot_floor_checks, {}),
    "supp_floor_gap_traces_raw": ("gap_traces", plot_gap_traces, {"kind": "raw"}),
    "supp_floor_gap_traces_tail_removed": ("gap_traces", plot_gap_traces, {"kind": "tc"}),
    "supp_switch_outcome": ("switch_outcome_summary", plot_switch_outcome, {}),
    "supp_switch_traces": ("switch_traces", plot_switch_traces, {}),
    "supp_switch_next": ("switch_next_mouse", plot_switch_next, {}),
}
#: tables written as parquet (long traces and trial rows)
PARQUET = {"trials", "rachel_traces_site", "rachel_traces_mouse", "thirds_traces", "p6c_traces", "p6d_traces",
           "gap_traces", "floor_trials", "switch_outcome_fits", "switch_control_fits", "switch_traces",
           "switch_check_fits", "switch_history_fits", "switch_matched"}


# ======================================================================================
# main
# ======================================================================================
def write(T: dict, s: Settings, out: str) -> None:
    """Tables (CSV; the analysed trials as parquet), PNGs and ``settings.json`` under ``out``."""
    os.makedirs(out, exist_ok=True)
    for k, v in T.items():
        if not isinstance(v, pd.DataFrame) or k.startswith("_"):
            continue
        if k in PARQUET:
            v.to_parquet(os.path.join(out, f"{k}.parquet"))
        else:
            v.to_csv(os.path.join(out, f"{k}.csv"), index=False)
    TT = dict(T, _settings=s)
    for name, (need, fn, kw) in PLOTS.items():
        if need not in T:
            continue
        if name == "supp_me_traces" and ("mouse" not in T or not any("(on " in x for x in T["mouse"]["me_trace"].unique())):
            continue
        if name == "supp_raw_binned" and ("bins" not in T or s.primary_convention not in set(T["bins"]["convention"])):
            continue
        fig = fn(TT, **kw)
        fig.savefig(os.path.join(out, f"{name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    with open(os.path.join(out, "settings.json"), "w") as fh:
        json.dump(json.loads(json.dumps(dataclasses.asdict(s), default=str)), fh, indent=1)


def main(out_dir: str = OUT_DIR, settings: Settings = Settings(), sections: Optional[Sequence[str]] = None,
         n_jobs: int = 4, data_dir: str = DATA_DIR, me_root: str = ME_ROOT, table_dir: str = TABLE_DIR,
         subjects: Optional[Sequence[str]] = None, name: str = NAME, verbose: bool = True,
         overwrite: bool = False) -> dict:
    """Run, then write ``<out_dir>/<name>/``: tables, PNG figures, ``settings.json``, ``run_info.json``. An existing
    folder under the stored outputs (``scratch/dane/reorg``) is only replaced with ``overwrite=True``."""
    t0 = time.time()
    out = os.path.join(out_dir, name)
    s4t.guard_stored(out, overwrite)
    T = run(settings, data_dir, me_root, table_dir, sections, n_jobs, subjects, verbose,
            cache_dir=os.path.join(out, "cache"))
    write(T, settings, out)
    with open(os.path.join(out, "run_info.json"), "w") as fh:
        json.dump(dict(run_seconds=round(time.time() - t0), n_jobs=n_jobs,
                       finished=time.strftime("%Y-%m-%d %H:%M:%S")), fh, indent=1)
    if verbose:
        for k in ("counts", "rpe_counts"):
            if k in T:
                print(T[k].to_string(index=False))
        if "headline" in T:
            h = T["headline"]
            print(h[h["score_type"] == settings.score].to_string(index=False))
        print(f"wrote {out} in {time.time() - t0:.0f} s", flush=True)
    return T


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream), as a module.
#
# From the command line:
#
#     python -m analysis.outcome_coding_supp                                  # all, defaults
#     python -m analysis.outcome_coding_supp --subjects 800886 815334         # a subset of mice
#     python -m analysis.outcome_coding_supp --sections raw decoding          # some sections
#     python -m analysis.outcome_coding_supp --legacy                         # M-11's choices
#     python -m analysis.outcome_coding_supp --sections rachel_psth rpe_panels --legacy-rpe-groups
#                                                 # Rachel's groups as before fe60110 (supp_legacy_groups/)
#     python -m analysis.outcome_coding_supp --out-dir OUT --n-jobs 4
#
# From Python or a notebook:
#
#     from analysis import outcome_coding_supp as ocs
#     T = ocs.main()                                               # everything, written to disk
#     T = ocs.run(sections=["decoding"])                           # tables only
#     fig = ocs.plot_unique(dict(T, _settings=ocs.Settings()))
#     T = ocs.main(settings=ocs.LEGACY, name="outcome_coding/supp_legacy")
#     s = dataclasses.replace(ocs.Settings(), conventions=("change",), score="pooled_r2")
#
# ``subjects``: subject ids (default all; the pair rule then runs on those mice only). The DA and NE
# sites are fixed by the pair rule (latNAcc DA + PL NE, same side), so there is no region subset.
# ``sections``: raw, decoding, secondary_me, rachel_psth, rpe_thirds, rpe_panels, omission_floor, switch (all
# supporting; ``switch`` about 3 min: python -m analysis.outcome_coding_supp --sections switch). Settings: ``trial_set`` "stage4" | "m11"; ``conventions`` from post, change, pre (first =
# primary); ``score`` "block_r" | "pooled_r2"; ``rpe_grouping`` "outcome_first" (default) | "legacy_rpe_cut".
# Outputs go to ``<out_dir>/<name>/`` (default /root/capsule/scratch/dane/reorg/outcome_coding/supp/):
# counts.csv, trials.parquet, bins.csv, rho.csv, rho_summary.csv, scores.csv, mouse.csv,
# summary.csv, tests.csv, headline.csv; supp_raw_rpe_distributions.png, supp_raw_binned.png,
# supp_decoding.png, supp_decoding_pooled_r2.png, supp_unique.png, supp_me_traces.png; for the RPE sections
# rachel_* , thirds_*, p6c_* / p6d_* / p7c_* (read by fig/paper_2026_12/panel_6c/6d/7c.py), floor_*, gap_*,
# rpe_counts.csv, stage4_counts.csv and supp_rachel_*, supp_rpe_thirds_*, supp_floor_* figures; settings.json;
# run_info.json (run time). Decoding about 15 min, the RPE sections about 2 min, with 4 workers.
#
# Importing this module defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Stage 4 supporting: RPE decoding from DA, NE and ME (M-11)")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--table-dir", default=TABLE_DIR)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--sections", nargs="+", choices=list(SECTIONS))
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--legacy-rpe-groups", action="store_true")
    p.add_argument("--legacy-lick-smooth", action="store_true", help="6c's lick rate as before 2026-12-17")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--name", default=None)
    p.add_argument("--overwrite", action="store_true", help="replace an existing folder of stored outputs")
    a = p.parse_args()
    st_ = LEGACY if a.legacy else Settings()
    if a.legacy_rpe_groups:
        st_ = dataclasses.replace(st_, rpe_grouping=LEGACY_RPE_GROUPING.rpe_grouping)
    if a.legacy_lick_smooth:
        st_ = dataclasses.replace(st_, lick_smooth=LEGACY_LICK_SMOOTH.lick_smooth)
    main(a.out_dir, st_, a.sections, min(a.n_jobs, 6), a.data_dir, a.me_root, a.table_dir, a.subjects,
         a.name or (NAME + ("_legacy" if a.legacy else "") + ("_legacy_groups" if a.legacy_rpe_groups else "")
                    + ("_legacy_licks" if a.legacy_lick_smooth else "")),
         overwrite=a.overwrite)
