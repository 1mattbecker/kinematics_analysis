"""Stage 4: does reward, value and RPE coding of DA and NE survive movement?

One trial-level model on the S-4 trial table (:mod:`shared.trial_model`),

    response ~ outcome + expectation within outcome + pre-cue terms + movement terms + nuisance,

fit per site x session, in fixed windows and at every time lag, for DA (latNAcc), NE (PL) and ME
itself; session -> site -> mouse, Wilcoxon over mice, mice positive. Science and the agreed
defaults: ``docs/dane_consolidation.md`` (sections 3-5, 7, 10) and ``code/dane/README.md``.
Results: ``docs/dane_results/stage4_outcome_coding.md``. Equivalence with the modules this
replaces (``rpe_coding`` sections 1, 2, 6 and step 3, ``reward_history_movement``,
``lick_matched_outcome(_step2)``, ``rpe_slope_timecourse``, the RPE test of ``iti_kernel_*``,
``docs/dane_ports/c1_ne_precue_check.py``): ``docs/dane_reorg/equiv_outcome_coding.py``.

Sections (``run(..., sections=...)``)
-------------------------------------
1  ``raw``          primary      pre-cue level, post-outcome level and change by RPE tercile
2  ``movement``     primary      ME (post level, pre-cue level, change) and licks / RT as the response
3  ``neural``       primary      DA, NE terms without movement: pre / post / change, pre-cue covariate
4  ``with_movement`` primary     (a) window covariates (ME post + pre-cue, licks) and the identity;
                                 (b) the between-trial movement kernel's residual (default + two
                                 bounds); (c) matching on pre-cue ME, post-outcome ME and licks;
                                 the three on identical rows (``methods``)
5  ``timecourse``   primary      slope over time on the unsubtracted signal, cue- and choice-aligned,
                                 without and with RT; the subtracted version beside it
6  ``history``      primary      reward-history view: lagged rewards instead of RPE, pooled and by
                                 current outcome, with and without intercept; ME's own kernel
7  ``licks``        primary      licking falls with RPE within outcome; lick covariates raise the slopes
8  ``e3``           primary      what NE's rewarded RPE slope is: no-response trials by value; the
                                 late slope given the cue-response peak
9  ``pair_vs_site`` sensitivity  the NE unrewarded ME result on the pair set, the site rule and both
10 ``sensitivity``  sensitivity  windows 0.33-1, 0.33-1.5, data-driven; side camera; lags vs RPE
11 ``supporting``   supporting   lick-only matching (M-10 step 1) and the matching variants of
                                 M-10 step 2; the kernel's shifted null and transfer offset
                                 (run with section 4)

Trial set (default; M-10 step 2's and c1's): site rule counting only sessions with usable
bottom-camera ME (FIP sites and ME as a site), kept trials (responded, no auto water, not after
auto water), ``poor_model_fit`` sessions out, RPE and lick measures present, no flat-RPE session,
session x outcome cells >= 20 trials, ME window values present. ``counts`` has n at every step
of every trial set.

Conventions (:mod:`shared.trial_model`): ``pre`` (pre-cue level, -1-0 s before the go cue),
``post`` (raw window level), ``change`` (post - pre), ``post_adj`` (post with the pre-cue level
as a covariate). Signals: z-scored dF/F (3 Hz zero-phase low-pass upstream, 20 Hz); ME on the
``floor_sd`` scale.

Imports: ``shared.*`` and external libraries only.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from shared import config as cfg  # noqa: E402
from shared import fip_sessions as fsn  # noqa: E402
from shared import matching as mt  # noqa: E402
from shared import movement_kernel as mk  # noqa: E402
from shared import pairs as prs  # noqa: E402
from shared import stats as st  # noqa: E402
from shared import style as sty  # noqa: E402
from shared import trial_model as trm  # noqa: E402
from shared import trial_table as s4  # noqa: E402
from shared.motion_energy import me_sessions  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402
from shared.sites import select_sites_with_me  # noqa: E402

__all__ = ["Settings", "LEGACY_C1", "LEGACY_M7", "LEGACY_M8", "LEGACY_M9", "LEGACY_M10D", "SECTIONS",
           "load_inputs", "window_fits", "identity", "kernel_values", "kernel_fits", "matching",
           "lag_fits", "summarise_lags", "history_fits", "run", "main"]

NAME = "outcome_coding"
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = s4.TABLE_DIR
OUT_DIR = "/root/capsule/scratch/dane/reorg"
#: M-9's session records (S-4's grid; read-only cache); rebuilt under ``<out>/outcome_coding/cache`` if absent
RECORDS_CACHE = "/root/capsule/scratch/dane/m9/cache/records.pkl"

REGIONS = ["PL", "latNAcc", "ME"]
FIP = ["PL", "latNAcc"]
LABEL = {"PL": "NE (PL)", "latNAcc": "DA (latNAcc)", "ME": "ME (bottom)", "licks": "licks"}
#: signal colours from shared.style (DA latNAcc blue, NE PL vermillion); ME dark grey as in stages 1 and 6
COLOR = {"PL": sty.region_color["PL"], "latNAcc": sty.region_color["latNAcc"], "ME": "#444444"}
OUTCOME_NAME = {True: "rewarded", False: "unrewarded"}
TERMS = ["reward", "rpe_rew", "rpe_unrew"]
TERM_OF = {True: "rpe_rew", False: "rpe_unrew"}
CONV_LABEL = {"pre": "pre-cue level", "post": "post-outcome level", "change": "change (post − pre)",
              "post_adj": "post, pre-cue as covariate"}
LICK_MEASURES = ["licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration"]
LICK_RHO = ["licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration", "bout_rate",
            "bout_median_ili", "licks_other_spout", "last_lick_after_choice"]
#: S-4 fixed windows (s from the outcome) and the data-driven one
ALL_WINDOWS = ["early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1", "rachel_0.33_1.5", "data_A"]
KERNEL_WINDOWS = ["early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1", "rachel_0.33_1.5"]
WLABEL = {"early_0_0.5": "early 0–0.5", "late_0.5_2": "late 0.5–2", "full_0_2": "full 0–2",
          "rachel_0.33_1": "0.33–1", "rachel_0.33_1.5": "0.33–1.5", "data_A": "data-driven"}

#: movement covariate sets (columns built per window by :func:`_with_window`)
COVSETS = {
    "none": [],
    "ME post + pre": ["me_post", "me_pre"],
    "licks": ["licks"],
    "ME post + pre + licks": ["me_post", "me_pre", "licks"],
    "ME change (legacy)": ["me_bs"],
    "ME change + licks (legacy)": ["me_bs", "licks"],
    "ME post": ["me_post"],
    "ME pre-cue": ["me_pre"],
}
#: kernel variants: (form, fit samples, with lick rate, keep the choice lick in the lick rate)
KERNELS = {
    "iti_me_lick": ("cos", "iti_span", True, True),        # M-9 step 3 default
    "lickfree_me": ("raw", "iti", False, True),             # M-9 step 1 (bound: lick-free ITI, ME only)
    "nonout_me_lick": ("cos", "nonout", True, False),       # M-9 step 2 (bound: non-outcome samples)
}
KERNEL_LABEL = {"iti_me_lick": "kernel: ITI, ME + licks (default)",
                "lickfree_me": "kernel: lick-free ITI, ME only (bound)",
                "nonout_me_lick": "kernel: non-outcome samples, ME + licks (bound)"}
NULL_SEED = 20261209        # M-9 step 2/3
NULL_MIN_SHIFT_S = 30.0


@dataclass(frozen=True)
class Settings:
    """Every analytic choice of stage 4. Defaults are the ones agreed 2026-12-10 (README)."""
    #: primary window and its early / late split; sensitivity windows
    windows: Tuple[str, ...] = ("full_0_2", "early_0_0.5", "late_0.5_2")
    sens_windows: Tuple[str, ...] = ("rachel_0.33_1", "rachel_0.33_1.5", "data_A")
    #: nuisance sets: the first is primary, the second is shown beside it everywhere
    nuisance: Tuple[Tuple[str, Tuple[str, ...]], ...] = (("trial_frac", ("trial_frac",)),
                                                         ("rt+trial_frac", ("rt", "trial_frac")))
    #: baseline conventions reported (the triple + pre-cue level as a covariate)
    conventions: Tuple[str, ...] = ("pre", "post", "change", "post_adj")
    #: convention of the headline display (post = unsubtracted)
    display_convention: str = "post"
    #: ME as a trial covariate: "two" (post level + pre-cue level) or "change" (legacy)
    me_terms: str = "two"
    me_trace: str = "ME_bottom"
    side_trace: str = "ME_side"
    expectation: str = "RPE_earned"
    min_trials: int = 50            # rows per site x session fit (M-7, M-8, c1)
    min_per_outcome: int = 1
    min_cell: int = 20              # trials per session x outcome (M-10)
    min_rpe_sd: float = 0.05
    #: reward history
    n_lags: int = 6
    min_trials_split: int = 30
    history_nuisance: Tuple[Tuple[str, Tuple[str, ...]], ...] = (("trial_frac", ("trial_frac",)),
                                                                 ("none", ()))
    #: matching: quantile bins of pre-cue ME, post-outcome ME (primary window) and window licks
    match_bins: int = 3
    match_min_per_bin: int = 5
    #: kernels
    kernel_default: str = "iti_me_lick"
    kernel_bounds: Tuple[str, ...] = ("lickfree_me", "nonout_me_lick")
    #: circular shifts of the fixed-kernel null; the smallest two-sided p it can give is 2 / (n_shifts + 1)
    #: (0.0198 with 100)
    n_shifts: int = 100
    #: time course
    cue_lags: Tuple[float, float] = (-2.0, 3.0)
    choice_lags: Tuple[float, float] = (-2.0, 3.0)
    lag_min_per_outcome: int = 10
    lag_min_coverage: float = 0.10
    rt_subsets: Tuple[Tuple[str, float], ...] = (("all", 0.0), ("rt>0.3", 0.3))
    #: apply the RT subsets to the cue-aligned curves too (M-10 (d) applied them to the choice-aligned only)
    rt_subset_cue: bool = True
    cluster_p: float = 0.05
    n_flips: int = 5000
    seed: int = 0
    #: E3: minimum trials per site x session fit of no-response trials
    min_noresp: int = 10
    cue_peak_bins: int = 5
    records_cache: Optional[str] = RECORDS_CACHE

    @property
    def nuis(self) -> Dict[str, Tuple[str, ...]]:
        return dict(self.nuisance)

    @property
    def primary_nuisance(self) -> str:
        return self.nuisance[0][0]

    @property
    def primary_window(self) -> str:
        return self.windows[0]

    @property
    def movement_covset(self) -> str:
        return "ME post + pre + licks" if self.me_terms == "two" else "ME change + licks (legacy)"

    @property
    def me_covset(self) -> str:
        return "ME post + pre" if self.me_terms == "two" else "ME change (legacy)"


#: E1 / E2 check (c1): rt + trial_frac primary, trial_frac beside it; subtracted display
LEGACY_C1 = Settings(nuisance=(("rt+trial_frac", ("rt", "trial_frac")), ("trial_frac", ("trial_frac",))),
                     display_convention="change", history_nuisance=(("none", ()),))
#: M-7 step 2 (window terms; ME as one covariate, window minus pre-cue; rt + trial_frac)
LEGACY_M7 = Settings(windows=("full_0_2", "early_0_0.5", "late_0.5_2", "rachel_0.33_1", "rachel_0.33_1.5",
                              "data_A"),
                     nuisance=(("rt+trial_frac", ("rt", "trial_frac")),), conventions=("post", "change"),
                     display_convention="change", me_terms="change", min_trials=0, min_per_outcome=0)
#: M-8 (kernels without nuisance terms; RPE fits with rt + trial_frac; ME change covariate)
LEGACY_M8 = dataclasses.replace(LEGACY_M7, history_nuisance=(("none", ()),), min_trials=50, min_per_outcome=1)
#: M-9 step 3 (RPE terms of the kernel residual; rt + trial_frac; subtracted)
LEGACY_M9 = dataclasses.replace(LEGACY_M7, windows=("early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1"))
#: M-10 (d) (by-lag slope on the subtracted trace, trial_frac only; cue lags -1..3)
LEGACY_M10D = Settings(cue_lags=(-1.0, 3.0), display_convention="change",
                       nuisance=(("trial_frac", ("trial_frac",)), ("none", ()), ("rt_trial_frac", ("rt", "trial_frac"))),
                       rt_subsets=(("all", 0.0), ("rt>0.3", 0.3), ("rt>0.5", 0.5)), rt_subset_cue=False)

SECTIONS = {
    "raw": ("1", "primary"), "movement": ("2", "primary"), "neural": ("3", "primary"),
    "with_movement": ("4", "primary"), "timecourse": ("5", "primary"), "history": ("6", "primary"),
    "licks": ("7", "primary"), "e3": ("8", "primary"), "pair_vs_site": ("9", "sensitivity"),
    "sensitivity": ("10", "sensitivity"), "supporting": ("11", "supporting"),
}


# ======================================================================================
# inputs
# ======================================================================================
def _count(rows, tset, step, df, extra=None):
    """One row of the ``counts`` table: rows, sessions, sites, mice, trials of ``df``."""
    r = dict(set=tset, step=step, rows=len(df), sessions=df["ses_idx"].nunique() if len(df) else 0,
             sites=df["site"].nunique() if "site" in df else np.nan,
             mice=df["subject"].nunique() if len(df) else 0,
             trials=df[["ses_idx", "trial"]].drop_duplicates().shape[0] if "trial" in df and len(df) else 0)
    if extra:
        r.update(extra)
    rows.append(r)


def poor_fit_sessions(data_dir: str = DATA_DIR) -> set:
    """Sessions flagged ``poor_model_fit`` in any row of the asset's ``df_sess_*.csv``."""
    files = [os.path.join(data_dir, f) for f in sorted(os.listdir(data_dir))
             if f.startswith("df_sess_") and f.endswith(".csv")]
    tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit")) for f in files]
    tabs = [t for t in tabs if "poor_model_fit" in t]
    if not tabs:
        return set()
    d = pd.concat(tabs, ignore_index=True)
    flag = d.groupby("ses_idx")["poor_model_fit"].apply(lambda x: bool(x.fillna(False).astype(bool).any()))
    return set(flag.index[flag])


def site_rule_me(table: pd.DataFrame, me_root: str, me_trace: str = "ME_bottom",
                 camera: str = "BottomCamera", log=None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Site rule counting only sessions with usable ME, FIP sites and ME as a site (M-10 step 2).
    Returns ``(keep, sites)``; ``keep`` = ``(ses_idx, signal)``."""
    me_ok = set(me_sessions(me_root, camera))
    rmap = dict(cfg.REGION_MAP)
    rmap[me_trace] = "ME"
    sites, _, chans = select_sites_with_me(
        table, me_ok, need_me=True, me_channel=me_trace, region_map=rmap,
        channel_order=list(cfg.CHANNEL_ORDER) + [cfg.fip_key(me_trace)],
        regions=list(cfg.REGION_ORDER) + ["ME"], log=log)
    keep = pd.DataFrame([(s, cfg.fip_key(c)) for s, cs in chans.items() for c in cs],
                        columns=["ses_idx", "signal"]).drop_duplicates()
    return keep, sites


def trial_set(trials: pd.DataFrame, signals: pd.DataFrame, keep: pd.DataFrame, poor: set,
              s: Settings, counts: list, tset: str = "main") -> pd.DataFrame:
    """The default trial set (one row per trial) with ME columns of ``s.me_trace`` (``me_pre``,
    ``me_preout``, ``me_<window>``, raw levels) and of ``s.side_trace`` (``mes_*``), RPE terciles
    (``rpe_bin``) and ``licks_after_2s``."""
    me_ses = keep.loc[keep["signal"] == s.me_trace, "ses_idx"].unique()
    t = trials[trials["ses_idx"].isin(set(me_ses))].copy()
    _count(counts, tset, "trials of sessions with a kept ME site", t)
    t = t[t["kept"]]
    _count(counts, tset, "  kept (responded, no auto water, not after auto water)", t)
    t = t[~t["ses_idx"].isin(poor)]
    _count(counts, tset, f"  poor_model_fit sessions out ({len(poor)} flagged in the asset)", t)
    t = t.dropna(subset=[s.expectation] + LICK_MEASURES)
    _count(counts, tset, f"  with {s.expectation} and the lick measures", t)
    sd = t.groupby(["ses_idx", "rewarded"])[s.expectation].std().unstack().min(axis=1)
    flat = set(sd.index[~(sd >= s.min_rpe_sd)])
    t = t[~t["ses_idx"].isin(flat)]
    _count(counts, tset, f"  RPE not flat (within-outcome SD >= {s.min_rpe_sd}; {len(flat)} sessions out)", t)
    t = t[t.groupby(["ses_idx", "rewarded"])["trial"].transform("size") >= s.min_cell]
    _count(counts, tset, f"  session x outcome cells >= {s.min_cell} trials", t)
    for trace, p in ((s.me_trace, "me"), (s.side_trace, "mes")):
        cols = {"baseline_precue": f"{p}_pre", "baseline_preoutcome": f"{p}_preout",
                **{w: f"{p}_{w}" for w in ALL_WINDOWS}}
        me = signals.loc[signals["signal"] == trace, ["ses_idx", "trial"] + list(cols)].rename(columns=cols)
        t = t.merge(me, on=["ses_idx", "trial"], how="left")
    t = t.dropna(subset=[f"me_{w}" for w in ("early_0_0.5", "late_0.5_2", "full_0_2")])
    _count(counts, tset, "  with ME window values", t)
    t = t[t.groupby(["ses_idx", "rewarded"])["trial"].transform("size") >= s.min_cell]
    _count(counts, tset, f"  cells still >= {s.min_cell} trials = trial set", t)
    for rew, g in t.groupby("rewarded"):
        _count(counts, tset, f"    {OUTCOME_NAME[bool(rew)]}", g)
    t = t.assign(licks_after_2s=t["licks_to_next_cue"] - t["licks_0_2s"])
    return mt.add_bins(t.reset_index(drop=True), s.expectation, 3)


def signal_frame(t: pd.DataFrame, signals: pd.DataFrame, keep: pd.DataFrame, s: Settings,
                 counts: list, tset: str = "main", regions: Sequence[str] = REGIONS) -> pd.DataFrame:
    """One row per site x session x trial of ``t`` for the kept signals: ``pre`` (pre-cue level),
    ``preout`` (-0.2-0 s before the outcome) and the raw window levels; ME sites are
    ``<subject>|<trace>``. Rows need ``pre``, ``me_pre``, rt, trial_frac, the expectation and the
    primary windows (response, ME and licks) finite (c1's rule)."""
    sg = signals.merge(keep, on=["ses_idx", "signal"])
    sg = sg[sg["region"].isin(regions)]
    cols = ["ses_idx", "trial", "region", "site", "signal", "baseline_precue", "baseline_preoutcome"] + ALL_WINDOWS
    d = sg[cols].merge(t, on=["ses_idx", "trial"], how="inner")
    me = d["region"] == "ME"
    d.loc[me, "site"] = d.loc[me, "subject"].astype(str) + "|" + d.loc[me, "signal"]
    d = d.rename(columns={"baseline_precue": "pre", "baseline_preoutcome": "preout"})
    base = ["early_0_0.5", "late_0.5_2", "full_0_2"]
    need = ["pre", "me_pre", "rt", "trial_frac", s.expectation] + base + [f"me_{w}" for w in base] + \
        [f"licks_{w}" for w in base]
    _count(counts, tset, "site x session x trial rows", d)
    d = d.dropna(subset=need).reset_index(drop=True)
    _count(counts, tset, "  response, pre-cue level, ME and lick values finite", d)
    for reg in regions:
        _count(counts, tset, f"    {LABEL.get(reg, reg)}", d[d["region"] == reg])
    return d


def _lick_col(d: pd.DataFrame, w: str, me_trace: str = "ME_bottom") -> pd.Series:
    """Licks in window ``w`` (S-4 v2); ``data_A``: licks in each row's own region's window."""
    if w != "data_A":
        return d[f"licks_{w}"]
    reg = d["region"].map(lambda r: me_trace if r == "ME" else r)
    out = pd.Series(np.nan, index=d.index)
    for r in reg.unique():
        if f"licks_data_A_{r}" in d:
            m = reg == r
            out[m] = d.loc[m, f"licks_data_A_{r}"]
    return out


def _with_window(d: pd.DataFrame, w: str, me: str = "me") -> pd.DataFrame:
    """Covariate columns for window ``w``: ``me_post`` (ME level in the window; ``data_A``: ME's
    own data-driven window, as M-7 / M-8), ``me_pre``, ``me_bs`` (window minus pre-cue, legacy) and
    ``licks``; ``me="mes"`` takes the side camera."""
    return d.assign(me_post=d[f"{me}_{w}"], me_pre=d[f"{me}_pre"], me_bs=d[f"{me}_{w}"] - d[f"{me}_pre"],
                    licks=_lick_col(d, w))


def load_inputs(s: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
                table_dir: str = TABLE_DIR) -> dict:
    """Session table, selections, the trial set ``t`` and the long frame ``d``, with counts."""
    counts, log = [], []
    table = session_table_from_asset(data_dir)
    keep, sites = site_rule_me(table, me_root, s.me_trace, log=log)
    poor = poor_fit_sessions(data_dir)
    trials, signals = s4.load(table_dir)
    trials = trm.add_reward_lags(trm.add_trial_frac(trials), s.n_lags)
    _count(counts, "main", "S-4 table, every trial", trials)
    t = trial_set(trials, signals, keep, poor, s, counts)
    d = signal_frame(t, signals, keep, s, counts)
    return dict(table=table, keep=keep, sites=sites, poor=poor, trials=trials, signals=signals, t=t, d=d,
                counts=counts, log=log)


# ======================================================================================
# window fits (sections 2, 3, 4a, 10)
# ======================================================================================
def _model(s: Settings) -> trm.Model:
    return trm.Model(expectation=s.expectation)


def window_fits(d: pd.DataFrame, s: Settings, windows: Sequence[str], covsets: Sequence[str],
                nuisance: Optional[Dict[str, Tuple[str, ...]]] = None, me: str = "me",
                conventions: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """:func:`shared.trial_model.fit_sessions` for every window x nuisance set x covariate set.

    The ``pre`` convention is fit once (covariate set ``none``). Sets with an ME term are fit on
    the FIP rows only. Every set of a window uses the same rows (``d`` is complete in the primary
    windows). Columns: cell, ``window``, ``nuisance``, ``covset``, ``convention``, coefficients
    (covariates by name; ``g_pre`` for the pre-cue level in ``post_adj``)."""
    nuisance = s.nuis if nuisance is None else nuisance
    conventions = s.conventions if conventions is None else conventions
    out = []
    for w in windows:
        dw = _with_window(d, w, me)
        for nname, nuis in nuisance.items():
            for cname in covsets:
                covs = COVSETS[cname]
                sub = dw[dw["region"] != "ME"] if any(c.startswith("me_") for c in covs) else dw
                if any(c.startswith("me_") for c in covs):
                    sub = sub.dropna(subset=covs)
                conv = [c for c in conventions if c != "pre" or cname == "none"]
                f = trm.fit_sessions(sub, [w], _model(s), nuis, covs, pre="pre", conventions=conv,
                                     min_trials=s.min_trials, min_per_outcome=s.min_per_outcome)
                if len(f):
                    out.append(f.assign(window=w, nuisance=nname, covset=cname))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _summ(fits: pd.DataFrame, keys: Sequence[str], cols: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cols = [c for c in cols if c in fits]
    r = trm.summarise(fits, keys, cols)
    return r["summary"], r["mouse"]


def identity(d: pd.DataFrame, s: Settings, windows: Sequence[str],
             covsets=("ME post + pre + licks", "ME post + pre", "ME change (legacy)"),
             conventions=("change", "post", "post_adj")) -> pd.DataFrame:
    """:func:`shared.trial_model.decompose` on the FIP rows: change of each task term =
    - sum_k gain_k x (covariate k's own task slope), exact per fit."""
    out = []
    for w in windows:
        dw = _with_window(d[d["region"] != "ME"], w)
        for nname, nuis in s.nuis.items():
            for cname in covsets:
                x = trm.decompose(dw, [w], _model(s), nuis, COVSETS[cname], pre="pre", conventions=conventions,
                                  min_trials=s.min_trials, min_per_outcome=s.min_per_outcome)
                out.append(x.assign(window=w, nuisance=nname, covset=cname))
    return pd.concat(out, ignore_index=True)


def raw_tercile(d: pd.DataFrame, w: str) -> pd.DataFrame:
    """Mouse means (session -> site -> mouse) of the pre-cue level, the window level and the
    change per region x outcome x RPE tercile (section 1; c1 figure a)."""
    x = d.assign(post=d[w], change=d[w] - d["pre"])
    ses = x.groupby(["region", "subject", "site", "ses_idx", "rewarded", "rpe_bin"])[["pre", "post", "change"]].mean()
    site = ses.groupby(level=["region", "subject", "site", "rewarded", "rpe_bin"]).mean()
    return site.groupby(level=["region", "subject", "rewarded", "rpe_bin"]).mean().reset_index().assign(window=w)


def lick_frame(t: pd.DataFrame) -> pd.DataFrame:
    """Licks and RT as responses: one row per trial, region ``licks``, one site per mouse."""
    L = t.copy()
    L["region"], L["signal"] = "licks", "licks"
    L["site"] = L["subject"].astype(str) + "|licks"
    return L


# ======================================================================================
# session records: grid and kernel (sections 4b, 5, 8)
# ======================================================================================
def _wmean(m, lags, a, b):
    sel = (lags >= a - 1e-9) & (lags < b - 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m[:, sel], 1)


def _lags(ab):
    return np.round(np.arange(ab[0], ab[1] + 1e-9, 1 / s4.FS), 3)


def _conv(x, w, kmin):
    """``sum_k w_k x[t - k]`` for lags k = kmin, kmin + 1, ... (0 off the grid; M-9's ``_conv``)."""
    return np.convolve(np.nan_to_num(x), w)[-kmin:-kmin + len(x)]


def _session_job(args):
    """:func:`_session_values` with one BLAS thread per worker (``n_jobs`` workers in all)."""
    with threadpool_limits(1):
        return _session_values(args)


def _session_values(args):
    """Per session: cue- and choice-aligned matrices of every needed signal (all trials), cue
    windows and the cue-response peak, and per FIP channel the kernel residual / prediction
    window values of every kernel variant, transfer offsets and the fixed-kernel null."""
    rec, sigs, proj, sd = args
    fl = s4.trial_flags(rec["trials"])
    go, out, nxt = (fl[c].to_numpy(float) for c in ("go_cue", "outcome", "next_cue"))
    rt = (fl["choice_time"] - fl["go_cue"]).to_numpy(float)
    lc, lch = _lags(sd["cue_lags"]), _lags(sd["choice_lags"])
    vals, grid, kfit, null = [], {}, [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for sig, reg in sigs.items():
            x = rec["me"] if reg == "ME" else rec["z"].get(sig)
            if x is None:
                continue
            x = np.asarray(x, float)
            cue = s4.peri(x, rec["t0"], rec["fs"], go, nxt, lc)
            ch = s4.peri(x, rec["t0"], rec["fs"], out, nxt, lch)
            ch[(out[:, None] + lch[None, :]) < go[:, None] - 1e-9] = np.nan
            grid[sig] = (cue.astype(np.float32), ch.astype(np.float32))
            win = np.where((lc[None, :] >= -1e-9) & (lc[None, :] <= np.nan_to_num(rt, nan=0.5)[:, None] + 1e-9),
                           cue, np.nan)
            v = pd.DataFrame(dict(ses_idx=rec["ses_idx"], signal=sig, trial=fl["trial"].to_numpy(),
                                  cue_pre=_wmean(cue, lc, -1.0, 0.0), cue_early=_wmean(cue, lc, 0.0, 0.5),
                                  cue_late=_wmean(cue, lc, 0.5, 2.0), cue_peak=np.nanmax(win, 1)))
            vals.append(v)
        chans = [c for c, r in sigs.items() if r != "ME" and c in rec["z"]]
        if chans and sd["kernels"]:
            Y = np.column_stack([np.nan_to_num(rec["z"][c]) for c in chans])
            me = np.asarray(rec["me"], float)
            licks = {kc: mk.lick_rate(rec, keep_choice=kc)[0] for kc in (True, False)}
            kv = {c: {} for c in chans}
            for v in sd["kernels"]:
                form, fit_set, with_lick, keep_choice = KERNELS[v]
                flm, masks = mk.session_masks(rec, span=mk.COS_SPAN if form == "cos" else mk.ME_LAGS_S)
                traces = [me, licks[keep_choice]] if with_lick else [me]
                X = mk.design(traces, form)
                B = mk.fit(X, Y, masks[fit_set])
                P = X @ B
                o = masks["outcome"]
                for j, c in enumerate(chans):
                    y, yh = Y[:, j], P[:, j]
                    for kind, tr in (("resid", y - yh), ("pred", yh)):
                        wv = mk.window_values(tr, rec, flm, KERNEL_WINDOWS)
                        kv[c][f"{v}|{kind}|pre"] = wv["baseline_precue"].to_numpy()
                        for w in KERNEL_WINDOWS:
                            kv[c][f"{v}|{kind}|{w}"] = (wv[w] + wv["baseline_precue"]).to_numpy()
                    kfit.append(dict(ses_idx=rec["ses_idx"], subject=rec["subject"], signal=c, variant=v,
                                     fit_s=masks[fit_set].sum() / rec["fs"],
                                     r2_transfer=mk.r2(y[o], yh[o]),
                                     offset_outcome=float(np.mean(y[o] - yh[o]))))
                    if v == sd["kernel_default"] and sd["n_shifts"] and (rec["ses_idx"], c) in proj:
                        kern = mk.kernel_of(B[:, j], form, len(traces))
                        kmin = int(round(mk.COS_LAGS[0] * mk.FS)) if form == "cos" else \
                            int(round(mk.ME_LAGS_S[0] * mk.FS))
                        rng = np.random.default_rng([NULL_SEED, zlib.crc32(rec["ses_idx"].encode())])
                        lo = int(NULL_MIN_SHIFT_S * mk.FS)
                        shifts = rng.integers(lo, rec["n"] - lo + 1, size=sd["n_shifts"])
                        ops = mk.window_operator(rec, flm, KERNEL_WINDOWS)
                        pos, Pm = proj[(rec["ses_idx"], c)]
                        nul = np.full((len(shifts), Pm.shape[0], len(KERNEL_WINDOWS)), np.nan)
                        for k, sh in enumerate(shifts):
                            pr = sum(_conv(np.roll(tr, sh), kern[i], kmin) for i, tr in enumerate(traces))
                            nul[k] = mk.window_terms(ops, pos, Pm, pr, KERNEL_WINDOWS)
                        null.append(dict(ses_idx=rec["ses_idx"], subject=rec["subject"], signal=c, null=nul))
            for c in chans:
                vals.append(pd.DataFrame(dict(ses_idx=rec["ses_idx"], signal=c, trial=fl["trial"].to_numpy(),
                                              **kv[c])))
    vals = pd.concat(vals, ignore_index=True) if vals else pd.DataFrame()
    if len(vals):
        vals = vals.groupby(["ses_idx", "signal", "trial"], as_index=False).first()
    return dict(ses_idx=rec["ses_idx"], trial=fl["trial"].to_numpy(), grid=grid, vals=vals, kfit=kfit,
                null=null)


def load_records(s: Settings, keep: pd.DataFrame, table: pd.DataFrame, data_dir: str, me_root: str,
                 out: str, n_jobs: int = 4) -> list:
    """Session records (S-4's grid: z-scored FIP on the stored rows, bottom-camera ME, licks,
    df_trials with S-4's columns). Read from ``s.records_cache`` (M-9's) or built and cached."""
    if s.records_cache and os.path.exists(s.records_cache):
        with open(s.records_cache, "rb") as fh:
            recs = pickle.load(fh)
    else:
        cache = os.path.join(out, NAME, "cache", "records.pkl")
        if os.path.exists(cache):
            with open(cache, "rb") as fh:
                return pickle.load(fh)
        jobs = [(table[table["ses_idx"] == ses][["ses_idx", "subject_id", "channel"]], data_dir, me_root)
                for ses in sorted(keep["ses_idx"].unique())]
        with ProcessPoolExecutor(n_jobs) as ex:
            recs = list(ex.map(_read_record, jobs))
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump(recs, fh)
    return [r for r in recs if r.get("me_status") == "ok"]


def _read_record(args):
    sel, data_dir, me_root = args
    rec = fsn.load_sessions(sel, [data_dir], fs=s4.FS, window="stored", me_root=me_root,
                            camera="BottomCamera", me_norm=s4.ME_NORM, onset_fs=None,
                            trial_cols=s4.TRIAL_COLS, verbose=False)[0]
    return dict(ses_idx=rec["ses_idx"], subject=str(rec["subject_id"]), t0=rec["t0"], n=rec["n"],
                fs=rec["fs"], z={c: np.asarray(v, float) for c, v in rec["z"].items()},
                me=None if rec["me"] is None else np.asarray(rec["me"], float),
                me_status=rec["me_status"], licks=rec["licks"], trials=rec["trials"])


def projections(d: pd.DataFrame, recs: list, s: Settings) -> dict:
    """``{(ses_idx, signal): (trial positions, pinv rows of reward, rpe_rew, rpe_unrew)}`` of the
    primary-nuisance design on the FIP rows of ``d`` (for the kernel's fixed-kernel null)."""
    order = {r["ses_idx"]: s4.trial_flags(r["trials"])["trial"].to_numpy() for r in recs}
    nuis = list(s.nuis[s.primary_nuisance])
    proj = {}
    for (ses, sig), g in d[d["region"] != "ME"].groupby(["ses_idx", "signal"]):
        if ses not in order:
            continue
        X, names = trm.design(g, _model(s), nuis)
        proj[(ses, sig)] = (np.searchsorted(order[ses], g["trial"].to_numpy()), np.linalg.pinv(X)[1:4])
    return proj


def session_values(recs: list, d: pd.DataFrame, extra_sigs: Dict[str, Dict[str, str]], s: Settings,
                   kernels: Sequence[str], proj: Optional[dict] = None, n_jobs: int = 4) -> dict:
    """Run :func:`_session_job` on every record. ``extra_sigs``: further ``{ses: {signal: region}}``
    beyond the signals of ``d``. Returns ``grid`` ({ses: (trials, {signal: (cue, choice)})}),
    ``vals``, ``kfit``, ``null``."""
    need = {}
    for (ses, sig, reg), _ in d.groupby(["ses_idx", "signal", "region"]):
        need.setdefault(ses, {})[sig] = reg
    for ses, m in extra_sigs.items():
        need.setdefault(ses, {}).update(m)
    sd = dict(cue_lags=s.cue_lags, choice_lags=s.choice_lags, kernels=list(kernels),
              kernel_default=s.kernel_default, n_shifts=s.n_shifts)
    jobs = [(r, need[r["ses_idx"]], {k: v for k, v in (proj or {}).items() if k[0] == r["ses_idx"]}, sd)
            for r in recs if r["ses_idx"] in need]
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_session_job, jobs, chunksize=2))
    return dict(grid={r["ses_idx"]: (r["trial"], r["grid"]) for r in res},
                vals=pd.concat([r["vals"] for r in res if len(r["vals"])], ignore_index=True),
                kfit=pd.DataFrame([k for r in res for k in r["kfit"]]),
                null=[n for r in res for n in r["null"]])


# ======================================================================================
# section 4b: kernel residual
# ======================================================================================
def kernel_fits(d: pd.DataFrame, vals: pd.DataFrame, s: Settings, variants: Sequence[str],
                windows: Sequence[str], counts: Optional[list] = None,
                nuisance: Optional[Dict[str, Tuple[str, ...]]] = None,
                conventions: Optional[Sequence[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Trial model on the residual and on the prediction of each kernel variant (each with its own
    pre-cue level), on the FIP rows of ``d`` that have every variant's values. Returns ``(fits, rows)``."""
    nuisance = s.nuis if nuisance is None else nuisance
    conventions = s.conventions if conventions is None else conventions
    x = d[d["region"] != "ME"].merge(vals, on=["ses_idx", "signal", "trial"], how="inner")
    need = [f"{v}|{k}|{w}" for v in variants for k in ("resid", "pred") for w in ["pre"] + list(windows)]
    x = x.dropna(subset=need).reset_index(drop=True)
    if counts is not None:
        _count(counts, "kernel", "FIP rows of the trial set with every kernel variant's values", x)
    out = []
    for v in variants:
        for kind in ("resid", "pred"):
            for nname, nuis in nuisance.items():
                f = trm.fit_sessions(x, {w: f"{v}|{kind}|{w}" for w in windows}, _model(s), nuis,
                                     pre=f"{v}|{kind}|pre", conventions=conventions,
                                     min_trials=s.min_trials, min_per_outcome=s.min_per_outcome)
                out.append(f.rename(columns={"response": "window"}).assign(variant=v, kind=kind, nuisance=nname))
    fits = pd.concat(out, ignore_index=True)
    fits.loc[fits["convention"] == "pre", "window"] = "pre"
    return fits.drop_duplicates(["region", "subject", "site", "ses_idx", "variant", "kind", "nuisance",
                                 "convention", "window"]), x


def null_summary(null: list, d: pd.DataFrame, kf: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Fixed-kernel shifted null (M-9 step 2-3) of the change each default kernel causes under the
    ``change`` convention: the prediction's term vs the prediction's terms from shifted ME and
    licks; session -> site -> mouse per shift; pooled 2.5-97.5 % and two-sided p."""
    if not null:
        return pd.DataFrame()
    meta = d[d["region"] != "ME"].drop_duplicates(["ses_idx", "signal"])[["ses_idx", "signal", "site", "region"]]
    nn = pd.DataFrame(null).merge(meta, on=["ses_idx", "signal"])
    obs = kf[(kf["variant"] == s.kernel_default) & (kf["kind"] == "pred") & (kf["convention"] == "change")
             & (kf["nuisance"] == s.primary_nuisance)]
    rows = []
    for reg, g in nn.groupby("region"):
        arr = np.stack(g["null"].to_numpy())
        site_ids, s_inv = np.unique(g["site"], return_inverse=True)
        site_mean = np.stack([np.nanmean(arr[s_inv == i], 0) for i in range(len(site_ids))])
        site_subj = g.groupby("site")["subject"].first().reindex(site_ids).to_numpy()
        subj, m_inv = np.unique(site_subj, return_inverse=True)
        mouse = np.stack([np.nanmean(site_mean[m_inv == i], 0) for i in range(len(subj))])
        pooled = mouse.mean(0)
        o = obs[obs["region"] == reg]
        om = o.groupby(["subject", "site", "window"])[TERMS].mean().groupby(level=["subject", "window"]).mean()
        for ti, term in enumerate(TERMS):
            for wi, w in enumerate(KERNEL_WINDOWS):
                if w not in om.index.get_level_values("window"):
                    continue
                v = om.xs(w, level="window")[term].reindex(subj).to_numpy()
                ob, nd = float(np.nanmean(v)), pooled[:, ti, wi]
                n_ge, n_le = int((nd >= ob).sum()), int((nd <= ob).sum())
                per = mouse[:, :, ti, wi]
                rows.append(dict(region=reg, window=w, term=term, n_mice=len(subj), obs_change=ob,
                                 null_p2_5=float(np.percentile(nd, 2.5)), null_p97_5=float(np.percentile(nd, 97.5)),
                                 p_two_sided=min(1.0, 2 * (1 + min(n_ge, n_le)) / (len(nd) + 1)),
                                 mice_above_null95=int((v > np.nanpercentile(per, 95, axis=1)).sum()),
                                 n_shifts=len(nd)))
    return pd.DataFrame(rows)


# ======================================================================================
# section 4c / 11: matching
# ======================================================================================
#: licks after 2 s bins (0, 1, 2, 3-4, 5-7, 8-12, >= 13; M-10 step 2)
AFTER2_EDGES = [1, 2, 3, 5, 8, 13]
DEFAULT_MATCH = "ME pre + post + licks (default)"


def match_variants(t: pd.DataFrame, s: Settings, variants: Optional[Sequence[str]] = None,
                   w: str = "full_0_2") -> Dict[str, np.ndarray]:
    """Stratum labels (within session x outcome): the default (pre-cue ME x post-outcome ME x
    window licks, ``match_bins`` quantile bins each) and the earlier variants (M-10 steps 1-2, c1)."""
    q = lambda c, k: mt.quantile_bins(t, c, k).astype(np.int64)  # noqa: E731
    lick = lambda sc: mt.lick_strata(t, sc).astype(np.int64)  # noqa: E731
    a2 = lambda: np.digitize(t["licks_after_2s"].to_numpy(), AFTER2_EDGES)  # noqa: E731
    k = s.match_bins
    make = {
        DEFAULT_MATCH: lambda: q("me_pre", k) * 100 + q(f"me_{w}", k) * 10 + q(f"licks_{w}", k),
        "ME post, early q5 x late q5 (M-10 step 2 'me'; c1)": lambda: q("me_early_0_0.5", 5) * 10
        + q("me_late_0.5_2", 5),
        "ME pre-cue q5 (c1)": lambda: q("me_pre", 5),
        "ME pre x early x late q3 (c1)": lambda: q("me_pre", 3) * 100 + q("me_early_0_0.5", 3) * 10
        + q("me_late_0.5_2", 3),
        "licks fine (M-10 step 1; step 2 'lick')": lambda: lick("fine"),
        "licks coarse (M-10 step 1)": lambda: lick("coarse"),
        "licks fine + after 2 s (M-10 step 2 'lick3')": lambda: lick("fine") * 10 + a2(),
        "licks coarse + after 2 s + ME q3 (M-10 step 2 'lick3_me')": lambda: (lick("coarse") * 10 + a2()) * 100
        + q("me_early_0_0.5", 3) * 10 + q("me_late_0.5_2", 3),
    }
    variants = list(make) if variants is None else list(variants)
    return {v: make[v]() for v in variants}


BAL_MEASURES = ["me_pre", "me_preout", "me_early_0_0.5", "me_late_0.5_2", "me_full_0_2", "licks_full_0_2",
                "licks_0_2s", "licks_to_next_cue", "bout_duration", "RPE_earned"]


def matching(t: pd.DataFrame, d: pd.DataFrame, s: Settings, variants: Optional[Sequence[str]] = None,
             windows: Optional[Sequence[str]] = None, response_frames: Optional[Dict[str, pd.DataFrame]] = None
             ) -> dict:
    """CEM within session x outcome on each variant's strata; balance, survival and the
    (weighted) within-outcome RPE slope of the pre-cue level, the window level and the change,
    matched and unmatched, on the usable cells. ``response_frames``: extra long frames (e.g.
    licks) whose window columns are matched with the same weights."""
    windows = list(s.windows if windows is None else windows)
    strata = match_variants(t, s, variants, s.primary_window)
    variants = list(strata)
    slopes, bal, surv, wts = [], [], [], {}
    frames = dict(main=d, **(response_frames or {}))
    for v in variants:
        tv = mt.match(t, strata[v], min_per_bin=s.match_min_per_bin)
        wts[v] = tv[["ses_idx", "trial", "rewarded", "rpe_bin", "matched", "w", "cell_ok"]]
        b = mt.balance(tv, [m for m in BAL_MEASURES if m in tv])
        bal.append(b.assign(variant=v))
        per_bin, cells = mt.survival(tv)
        surv.append(per_bin.merge(cells, on=["rewarded", "subject"]).assign(variant=v))
        ok = tv.loc[tv["cell_ok"], ["ses_idx", "trial", "w"]]
        for fname, fr in frames.items():
            x = fr.merge(ok, on=["ses_idx", "trial"])
            for (reg, subj, site, ses, rew), g in x.groupby(["region", "subject", "site", "ses_idx", "rewarded"]):
                rp, wt = g[s.expectation].to_numpy(float), g["w"].to_numpy(float)
                ys = {("pre", "pre"): g["pre"]} if "pre" in g else {}
                for w in windows:
                    if w not in g:
                        continue
                    ys[("post", w)] = g[w]
                    if "pre" in g:
                        ys[("change", w)] = g[w] - g["pre"]
                for (conv, w), y in ys.items():
                    y = y.to_numpy(float)
                    um, ma = mt.slope(rp, y), mt.slope(rp, y, wt)
                    slopes.append(dict(variant=v, region=reg, subject=subj, site=site, ses_idx=ses,
                                       outcome=OUTCOME_NAME[bool(rew)], convention=conv, window=w,
                                       unmatched=um, matched=ma, diff=ma - um))
    return dict(slopes=pd.DataFrame(slopes), balance=pd.concat(bal, ignore_index=True),
                survival=pd.concat(surv, ignore_index=True), weights=wts)


# ======================================================================================
# section 5: slope over time
# ======================================================================================
def lag_cells(d: pd.DataFrame, grid: dict, s: Settings, cov_cols: Sequence[str] = ()):
    """One dict per site x session of ``d``: trial covariates, the cue- and choice-aligned
    matrices (raw) and the pre-cue level (``d.pre``)."""
    for (reg, site, subj, ses, sig), g in d.groupby(["region", "site", "subject", "ses_idx", "signal"]):
        if ses not in grid or sig not in grid[ses][1]:
            continue
        trials, mats = grid[ses]
        idx = np.searchsorted(trials, g["trial"].to_numpy())
        cov = g[["rewarded", s.expectation, "rt", "trial_frac"] + list(cov_cols)].reset_index(drop=True)
        yield dict(region=reg, site=site, subject=subj, ses_idx=ses, cov=cov,
                   cue=mats[sig][0][idx].astype(float), choice=mats[sig][1][idx].astype(float),
                   pre=g["pre"].to_numpy(float))


def lag_fits(cells, s: Settings, conventions=("post", "change")) -> pd.DataFrame:
    """Within-outcome RPE slopes at every lag (:func:`shared.trial_model.fit_cell`), per site x
    session x alignment x RT subset x nuisance x convention. Array columns ``rpe_rew``,
    ``rpe_unrew``, ``fin_rew``, ``fin_unrew`` (finite trials per lag)."""
    al = {"cue": _lags(s.cue_lags), "choice": _lags(s.choice_lags)}
    rows = []
    for c in cells:
        rew = c["cov"]["rewarded"].to_numpy(bool)
        rt = c["cov"]["rt"].to_numpy(float)
        for align, lags in al.items():
            for sub, thr in s.rt_subsets:
                if align == "cue" and sub != "all" and not s.rt_subset_cue:
                    continue
                m = rt > thr if sub != "all" else np.ones(len(rt), bool)
                Y = c[align][m]
                F = np.isfinite(Y)
                for nname, nuis in s.nuis.items():
                    r = trm.fit_cell(c["cov"][m], Y, list(range(len(lags))), _model(s), list(nuis),
                                     pre=c["pre"][m], conventions=conventions,
                                     min_per_outcome=s.lag_min_per_outcome, min_sd=s.min_rpe_sd,
                                     check_rank=True)
                    for conv, g in r.groupby("convention", sort=False):
                        rows.append(dict(region=c["region"], site=c["site"], subject=c["subject"],
                                         ses_idx=c["ses_idx"], align=align, subset=sub, nuisance=nname,
                                         convention=conv, n_rew=int((m & rew).sum()), n_unrew=int((m & ~rew).sum()),
                                         fin_rew=F[rew[m]].sum(0), fin_unrew=F[~rew[m]].sum(0),
                                         rpe_rew=g["rpe_rew"].to_numpy(), rpe_unrew=g["rpe_unrew"].to_numpy()))
    return pd.DataFrame(rows)


def cluster_signflip(A, p_form=0.05, n_flips=5000, seed=0):
    """Cluster-mass sign-flip test over lags on mice x lags (two-sided; M-10 (d)'s). Returns
    ``(start, stop, mass, p)`` per observed cluster (indices into the lags, stop exclusive)."""
    A = np.asarray(A, float)
    n = np.isfinite(A).sum(0)

    def tstat(M):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(M, -2) / (np.nanstd(M, -2, ddof=1) / np.sqrt(n))

    crit = sps.t.ppf(1 - p_form / 2, np.maximum(n - 1, 1))

    def clusters(tv):
        out, i = [], 0
        sig = np.where(np.isfinite(tv) & (np.abs(tv) > crit), np.sign(tv), 0)
        while i < len(tv):
            if sig[i] == 0:
                i += 1
                continue
            j = i
            while j < len(tv) and sig[j] == sig[i]:
                j += 1
            out.append((i, j, float(np.nansum(tv[i:j]))))
            i = j
        return out

    obs = clusters(tstat(A))
    if not obs:
        return []
    k = A.shape[0]
    S = (((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1) * 2 - 1 if 2 ** k <= n_flips
         else np.random.default_rng(seed).choice([-1, 1], size=(n_flips, k)))
    T = tstat(S[:, :, None] * A[None])
    nul = np.array([max([abs(c[2]) for c in clusters(tv)], default=0.0) for tv in T])
    return [(a, b, m, float((nul >= abs(m)).mean())) for a, b, m in obs]


def summarise_lags(lt: pd.DataFrame, s: Settings) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Mouse curves (session -> site -> mouse), lags covered by < ``lag_min_coverage`` of a curve's
    trials left out; per-lag mean, SEM, Wilcoxon p, mice positive; cluster sign-flip test.
    Returns ``(lagtab, clusters, curves)``."""
    al = {"cue": _lags(s.cue_lags), "choice": _lags(s.choice_lags)}
    keys = ["region", "align", "subset", "nuisance", "convention"]
    lag_rows, cl_rows, curves = [], [], {}
    for o in (False, True):
        term = TERM_OF[o]
        nn, fin = ("n_rew", "fin_rew") if o else ("n_unrew", "fin_unrew")
        for k, g in lt.groupby(keys):
            lags = al[k[1]]
            cover = np.sum(np.stack(g[fin].to_numpy()), 0) / g[nn].sum()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                site = g.groupby(["subject", "site"])[term].apply(lambda x: np.nanmean(np.stack(x), 0))
                mouse = site.groupby(level=0).apply(lambda x: np.nanmean(np.stack(x), 0))
            A = np.where(cover[None, :] >= s.lag_min_coverage, np.stack(mouse.to_numpy()), np.nan)
            curves[k + (OUTCOME_NAME[o],)] = (list(mouse.index), A)
            mean, p, nm, npos = (np.full(len(lags), np.nan), np.full(len(lags), np.nan),
                                 np.zeros(len(lags), int), np.zeros(len(lags), int))
            for j in range(len(lags)):
                mean[j], p[j], nm[j] = st.wilcoxon_animals(A[:, j])
                npos[j] = int((A[:, j] > 0).sum())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sem = np.nanstd(A, 0, ddof=1) / np.sqrt(np.isfinite(A).sum(0))
            lag_rows.append(pd.DataFrame(dict(zip(keys, k), outcome=OUTCOME_NAME[o], lag=lags, coverage=cover,
                                              mean=mean, sem=sem, p=p, n_mice=nm, n_pos=npos)))
            for a, b, m, pc in cluster_signflip(A, s.cluster_p, s.n_flips, s.seed):
                cl_rows.append(dict(zip(keys, k), outcome=OUTCOME_NAME[o], start=lags[a], end=lags[b - 1],
                                    mass=m, p=pc, n_mice=len(mouse)))
    return pd.concat(lag_rows, ignore_index=True), pd.DataFrame(cl_rows), curves


#: windows of the time course read on the raw level (alignment, start, end)
TC_WINDOWS = {"pre-cue −1–0 (cue)": ("cue", -1.0, 0.0), "cue 0–0.2 (cue)": ("cue", 0.0, 0.2),
              "cue 0–0.3 (cue)": ("cue", 0.0, 0.3),       # before the outcome on every RT > 0.3 s trial
              "pre-outcome −0.2–0 (choice)": ("choice", -0.2, 0.0), "early 0–0.5 (choice)": ("choice", 0.0, 0.5),
              "late 0.5–2 (choice)": ("choice", 0.5, 2.0)}


def tc_window_frame(cells, s: Settings) -> pd.DataFrame:
    """Per trial of every cell: the mean raw level in each :data:`TC_WINDOWS` window."""
    al = {"cue": _lags(s.cue_lags), "choice": _lags(s.choice_lags)}
    out = []
    for c in cells:
        f = c["cov"].copy()
        for name, (a, lo, hi) in TC_WINDOWS.items():
            f[name] = _wmean(c[a], al[a], lo, hi)
        f["pre"] = c["pre"]
        out.append(f.assign(region=c["region"], site=c["site"], subject=c["subject"], ses_idx=c["ses_idx"]))
    return pd.concat(out, ignore_index=True)


# ======================================================================================
# section 6: reward history
# ======================================================================================
HISTORY_COVSETS = ["none", "licks", "ME post + pre", "ME post + pre + licks", "ME change (legacy)",
                   "ME change + licks (legacy)"]


def history_fits(d: pd.DataFrame, s: Settings, windows: Sequence[str],
                 covsets: Sequence[str] = tuple(HISTORY_COVSETS)) -> pd.DataFrame:
    """Lagged rewards R0..R<n_lags> instead of the expectation; pooled and by current outcome,
    with intercept (all conventions) and without (``change`` / ``post``, the co-authors'
    parametrization; covariates none)."""
    lags = tuple(f"R{k}" for k in range(s.n_lags + 1))
    out = []
    dd = d.dropna(subset=list(lags))
    for w in windows:
        dw = _with_window(dd, w)
        for nname, nuis in s.history_nuisance:
            for intercept in (True, False):
                mdl = trm.Model(task="history", lags=lags, intercept=intercept)
                for cname in covsets:
                    covs = COVSETS[cname]
                    if not intercept and cname != "none":
                        continue
                    sub = dw[dw["region"] != "ME"] if any(c.startswith("me_") for c in covs) else dw
                    conv = [c for c in s.conventions if (c != "pre" or cname == "none")] if intercept \
                        else ["change", "post"]
                    f = trm.fit_sessions(sub, [w], mdl, nuis, covs, pre="pre", conventions=conv,
                                         by_outcome=True, min_trials=s.min_trials,
                                         min_trials_split=s.min_trials_split)
                    out.append(f.assign(window=w, nuisance=nname, covset=cname,
                                        model="intercept" if intercept else "no intercept"))
    return pd.concat(out, ignore_index=True)


def raw_history(d: pd.DataFrame, w: str, n_back: int = 3, min_trials: int = 3) -> pd.DataFrame:
    """Response (pre, post, change) by current outcome x previous 1..n outcomes (R = earned
    reward, U = none; patterns read t-n ... t-1); session cells >= ``min_trials``; mouse means."""
    rows = []
    x = d.assign(post=d[w], change=d[w] - d["pre"])
    for k in range(1, n_back + 1):
        lag = [f"R{j}" for j in range(k, 0, -1)]
        y = x.dropna(subset=lag)
        pat = y[lag].astype(int).astype(str).agg("".join, axis=1).str.replace("1", "R").str.replace("0", "U")
        y = y.assign(pattern=pat)
        g = y.groupby(["region", "subject", "site", "ses_idx", "rewarded", "pattern"])
        ses = g[["pre", "post", "change"]].mean()[g.size() >= min_trials]
        site = ses.groupby(level=["region", "subject", "site", "rewarded", "pattern"]).mean()
        mouse = site.groupby(level=["region", "subject", "rewarded", "pattern"]).mean().reset_index()
        rows.append(mouse.assign(n_back=k, window=w))
    return pd.concat(rows, ignore_index=True)


# ======================================================================================
# section 8: E3
# ======================================================================================
def noresp_frame(trials: pd.DataFrame, t: pd.DataFrame, keep: pd.DataFrame, poor: set, vals: pd.DataFrame,
                 s: Settings, counts: list) -> pd.DataFrame:
    """No-response trials (a cue with no response and no outcome) of the trial-set sessions, with
    the value held from the next responded trial of the session (Q is not updated without a
    choice; ``Q_sum`` and ``Q_max``), and their cue-aligned windows (one row per signal)."""
    tr = trials.sort_values(["ses_idx", "trial"]).copy()
    q_left = (tr["Q_sum"] - tr["Q_right_minus_left"]) / 2
    q_right = (tr["Q_sum"] + tr["Q_right_minus_left"]) / 2
    tr["Q_max"] = np.maximum(q_left, q_right)
    for c in ("Q_sum", "Q_max"):
        tr[f"{c}_held"] = tr[c].where(tr["responded"]).groupby(tr["ses_idx"]).bfill()
    ses = set(t["ses_idx"])
    nr = tr[tr["ses_idx"].isin(ses)]
    _count(counts, "no-response", "trials of the trial-set sessions", nr)
    nr = nr[~nr["responded"] & ~nr["ses_idx"].isin(poor)]
    _count(counts, "no-response", "  no response (animal_response = 2)", nr)
    nr = nr.dropna(subset=["Q_sum_held"])
    _count(counts, "no-response", "  with a later responded trial (value held)", nr)
    kk = keep.merge(vals[["ses_idx", "signal"]].drop_duplicates(), on=["ses_idx", "signal"])
    x = nr.merge(kk, on="ses_idx").merge(vals[["ses_idx", "signal", "trial", "cue_pre", "cue_early", "cue_late"]],
                                         on=["ses_idx", "signal", "trial"])
    x["region"] = x["signal"].map(lambda c: "ME" if c.startswith("ME_") else cfg.region_of(c))
    x = x[x["region"].isin(REGIONS)]
    x["site"] = np.where(x["region"] == "ME", x["subject"].astype(str) + "|" + x["signal"],
                         [cfg.site_id(a, b) if not b.startswith("ME_") else "" for a, b in zip(x["subject"], x["signal"])])
    x = x.dropna(subset=["cue_pre", "cue_early", "cue_late"]).rename(columns={"cue_pre": "pre"})
    _count(counts, "no-response", "  site x session x trial rows with cue-window values", x)
    for reg in REGIONS:
        _count(counts, "no-response", f"    {LABEL[reg]}", x[x["region"] == reg])
    return x


def e3_noresp(x: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Per site x session: cue-window level ~ 1 + value + trial_frac on no-response trials
    (``pre``, ``post`` and ``change`` conventions), value = ``Q_sum_held`` or ``Q_max_held``."""
    out = []
    for q in ("Q_sum_held", "Q_max_held"):
        mdl = trm.Model(task="history", lags=(q,), intercept=True)    # one regressor, no outcome split
        f = trm.fit_sessions(x, ["cue_early", "cue_late"], mdl, ["trial_frac"], pre="pre",
                             conventions=("pre", "post", "change"), min_trials=s.min_noresp)
        out.append(f.rename(columns={q: "slope"}).assign(value=q))
    return pd.concat(out, ignore_index=True)


def e3_noresp_traces(x: pd.DataFrame, grid: dict, s: Settings) -> pd.DataFrame:
    """Cue-aligned raw traces of no-response trials by tercile of held Q_sum within session;
    session -> site -> mouse."""
    lc = _lags(s.cue_lags)
    rows = []
    for (reg, subj, site, ses, sig), g in x.groupby(["region", "subject", "site", "ses_idx", "signal"]):
        if len(g) < 6 or ses not in grid or sig not in grid[ses][1]:
            continue
        tr, mats = grid[ses]
        M = mats[sig][0][np.searchsorted(tr, g["trial"].to_numpy())].astype(float)
        b = np.minimum((3 * (g["Q_sum_held"].rank(method="first").to_numpy() - 1) / len(g)).astype(int), 2)
        for k in range(3):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rows.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, q_bin=k,
                                 trace=np.nanmean(M[b == k], 0)))
    df = pd.DataFrame(rows)
    out = []
    for (reg, k), g in df.groupby(["region", "q_bin"]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            site = g.groupby(["subject", "site"])["trace"].apply(lambda v: np.nanmean(np.stack(v), 0))
            mouse = site.groupby(level=0).apply(lambda v: np.nanmean(np.stack(v), 0))
        A = np.stack(mouse.to_numpy())
        m, se, n = st.mean_sem(A)
        out.append(pd.DataFrame(dict(region=reg, q_bin=k, lag=lc, mean=m, sem=se, n_mice=n)))
    return pd.concat(out, ignore_index=True)


def e3_cue_peak(d: pd.DataFrame, vals: pd.DataFrame, s: Settings, counts: list) -> dict:
    """NE's (and DA's, ME's) late-window RPE slope given its cue-response peak (max of the raw
    signal from the go cue to the outcome): covariate fits and matching on the peak."""
    x = d.merge(vals[["ses_idx", "signal", "trial", "cue_peak"]], on=["ses_idx", "signal", "trial"])
    x = x.dropna(subset=["cue_peak"]).reset_index(drop=True)
    _count(counts, "e3 cue peak", "trial-set rows with a cue-response peak", x)
    w = "late_0.5_2"
    xw = _with_window(x, w)
    fits = []
    for nname, nuis in s.nuis.items():
        for cname, covs in (("none", []), ("cue peak", ["cue_peak"]),
                            ("cue peak + ME post + pre + licks", ["cue_peak", "me_post", "me_pre", "licks"]),
                            ("ME post + pre + licks", ["me_post", "me_pre", "licks"])):
            sub = xw[xw["region"] != "ME"] if any(c.startswith("me_") for c in covs) else xw
            conv = [c for c in s.conventions if c != "pre" or cname == "none"]
            f = trm.fit_sessions(sub, [w], _model(s), nuis, covs, pre="pre", conventions=conv,
                                 min_trials=s.min_trials, min_per_outcome=s.min_per_outcome)
            fits.append(f.assign(window=w, nuisance=nname, covset=cname))
    fits = pd.concat(fits, ignore_index=True)
    # matching on the cue peak, per site x session x outcome
    sl = []
    for (reg, subj, site, ses), g in x.groupby(["region", "subject", "site", "ses_idx"]):
        g = mt.add_bins(g, s.expectation, 3, by=("rewarded",))
        st_ = mt.quantile_bins(g, "cue_peak", s.cue_peak_bins, by=("rewarded",))
        gm = mt.match(g, st_, by=("rewarded",), min_per_bin=s.match_min_per_bin)
        for rew, h in gm[gm["cell_ok"]].groupby("rewarded"):
            rp, wt = h[s.expectation].to_numpy(float), h["w"].to_numpy(float)
            for conv, y in (("post", h[w]), ("change", h[w] - h["pre"]), ("cue peak", h["cue_peak"])):
                y = y.to_numpy(float)
                sl.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, outcome=OUTCOME_NAME[bool(rew)],
                               convention=conv, window=w, unmatched=mt.slope(rp, y), matched=mt.slope(rp, y, wt),
                               kept=float((h["w"] > 0).mean())))
    return dict(fits=fits, match=pd.DataFrame(sl))


# ======================================================================================
# section 9: pair set vs site rule
# ======================================================================================
def pair_vs_site(d: pd.DataFrame, t: pd.DataFrame, table: pd.DataFrame, signals: pd.DataFrame,
                 me_root: str, s: Settings, counts: list) -> dict:
    """NE's within-outcome terms with ME on the site rule (``d``), the pair set (same-side DA + NE,
    one hemisphere per mouse, >= 3 pair sessions; sessions with usable bottom-camera ME), their
    intersection and the two restricted to common mice."""
    me_ok = set(me_sessions(me_root, "BottomCamera"))
    kept, animals = prs.pair_filter(table)
    pk = pd.DataFrame(dict(ses_idx=kept["ses_idx"], signal=kept["ne"].map(cfg.fip_key)))
    pk = pk[pk["ses_idx"].isin(me_ok)]
    _count(counts, "pair set", "pair sessions (pair rule) with usable bottom-camera ME", pk.assign(
        subject=pk["ses_idx"].str.split("_").str[0], trial=0, site=pk["signal"]))
    dp = signal_frame(t, signals, pk, s, counts, "pair set", regions=["PL"])
    ds = d[d["region"] == "PL"]
    key = ["ses_idx", "trial", "signal"]
    both = ds.merge(dp[key], on=key)
    common = set(ds["subject"]) & set(dp["subject"])
    sets = {"site rule (A)": ds, "pair set (B)": dp, "A and B rows": both,
            "A, mice of B": ds[ds["subject"].isin(set(dp["subject"]))],
            "B, mice of A": dp[dp["subject"].isin(common)],
            "A, pair side only": ds.merge(dp[["ses_idx", "signal"]].drop_duplicates(), on=["ses_idx", "signal"])}
    for k, v in sets.items():
        _count(counts, "pair vs site", k, v)
    fits = []
    for name, x in sets.items():
        f = window_fits(x, s, [s.primary_window],
                        ["none", "ME change (legacy)", "ME post + pre", "ME post + pre + licks"],
                        conventions=("change", "post"))
        fits.append(f.assign(set=name))
    return dict(fits=pd.concat(fits, ignore_index=True), pair_animals=animals.reset_index())


# ======================================================================================
# run
# ======================================================================================
def _sum_change(fits, keys, ref="none"):
    """Per mouse, covariate set minus ``none``; Wilcoxon over mice."""
    mouse = trm.summarise(fits, keys, TERMS)["mouse"]
    out = trm.paired_change(mouse, keys, TERMS, by="covset", ref=ref)
    # mice whose term rose, and the SEM of the per-mouse change
    k = [x for x in keys if x != "covset"]
    m = mouse.reset_index() if "subject" not in mouse else mouse
    m = m.melt(id_vars=list(keys) + ["subject"], value_vars=TERMS, var_name="term")
    r = m[m["covset"] == ref].drop(columns="covset").rename(columns={"value": "ref_v"})
    x = m.merge(r, on=k + ["subject", "term"])
    x["dv"] = x["value"] - x["ref_v"]
    g = x.groupby(list(keys) + ["term"])["dv"].agg(
        n_pos=lambda v: int((v > 0).sum()), sem=lambda v: v.std(ddof=1) / np.sqrt(v.notna().sum()))
    out = out.merge(g.reset_index(), on=list(keys) + ["term"], how="left")
    return out.assign(mean=out["change"], p=out["p_change"])


def run(settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
        table_dir: str = TABLE_DIR, sections: Optional[Sequence[str]] = None, n_jobs: int = 4,
        out_dir: str = OUT_DIR, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Every section's tidy tables (no plotting). ``sections``: keys of :data:`SECTIONS` (default all)."""
    s = settings
    sections = list(SECTIONS) if sections is None else list(sections)
    if "supporting" in sections and "with_movement" not in sections:     # its tables come with section 4
        sections.append("with_movement")
    T = {}
    t0 = time.time()

    def say(msg):
        if verbose:
            print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.filterwarnings("ignore", message="An input array is constant")
        inp = load_inputs(s, data_dir, me_root, table_dir)
        t, d, counts = inp["t"], inp["d"], inp["counts"]
        T["selection_log"] = pd.DataFrame(inp["log"], columns=["step", "N", "mice"])
        T["sites"] = inp["sites"]
        say(f"inputs: {len(t)} trials, {len(d)} rows")
        L = lick_frame(t)
        nk = s.nuis
        prim = list(s.windows)

        # one fit table for sections 2, 3, 4a, 7
        if {"movement", "neural", "with_movement", "licks", "sensitivity"} & set(sections):
            wf = window_fits(d, s, prim, list(COVSETS))
            lk = trm.fit_sessions(L, {**{f"licks_{w}": f"licks_{w}" for w in prim}, "rt": "rt"}, _model(s),
                                  nk[s.primary_nuisance], conventions=("post",), min_trials=s.min_trials,
                                  min_per_outcome=s.min_per_outcome)
            lk2 = trm.fit_sessions(L, {**{f"licks_{w}": f"licks_{w}" for w in prim}, "rt": "rt"}, _model(s),
                                   [c for c in nk[s.nuisance[-1][0]] if c != "rt"], conventions=("post",),
                                   min_trials=s.min_trials, min_per_outcome=s.min_per_outcome)
            lk = pd.concat([lk.assign(nuisance=s.primary_nuisance), lk2.assign(nuisance="without rt (rt response)")])
            lk = lk.rename(columns={"response": "window"}).assign(covset="none")
            T["window_fits"] = wf
            T["window_summary"], T["window_mouse"] = _summ(
                pd.concat([wf, lk], ignore_index=True), ["region", "window", "nuisance", "covset", "convention"],
                TERMS + ["me_post", "me_pre", "licks", "me_bs", "g_pre"])
            T["covariate_change"] = _sum_change(wf[wf["convention"] != "pre"],
                                                ["region", "window", "nuisance", "convention", "covset"])
            say("window fits")
        if "with_movement" in sections:
            idn = identity(d, s, prim)
            T["identity_max_resid"] = pd.DataFrame([dict(n_fits=len(idn), max_abs_resid=float(idn["resid"].abs().max()))])
            T["identity_summary"], _ = _summ(idn, ["region", "window", "nuisance", "covset", "convention", "cov",
                                                   "task_term"], ["gain", "cov_slope", "product", "change"])
            say("identity")
        if "raw" in sections:
            mouse = raw_tercile(d, s.primary_window)
            T["raw_tercile"] = mouse
            hl = mouse.pivot_table(index=["region", "subject", "rewarded"], columns="rpe_bin",
                                   values=["pre", "post", "change"])
            rows = []
            for c in ("pre", "post", "change"):
                diff = (hl[(c, 2)] - hl[(c, 0)]).rename("v").reset_index()
                for (reg, rew), g in diff.groupby(["region", "rewarded"]):
                    m, p, n = st.wilcoxon_animals(g["v"])
                    rows.append(dict(region=reg, outcome=OUTCOME_NAME[bool(rew)], measure=c, high_minus_low=m,
                                     p=p, n_mice=n, n_pos=int((g["v"] > 0).sum())))
            T["raw_contrast"] = pd.DataFrame(rows)
            say("raw")

        need_rec = {"with_movement", "timecourse", "e3"} & set(sections)
        sv = None
        if need_rec:
            recs = load_records(s, inp["keep"], inp["table"], data_dir, me_root, out_dir, n_jobs)
            proj = projections(d, recs, s) if s.n_shifts else None
            extra = {}
            for ses, g in inp["keep"][inp["keep"]["ses_idx"].isin(set(t["ses_idx"]))].groupby("ses_idx"):
                extra[ses] = {sig: ("ME" if sig.startswith("ME_") else cfg.region_of(sig)) for sig in g["signal"]}
                extra[ses] = {k: v for k, v in extra[ses].items() if v in REGIONS}
            kern = [s.kernel_default] + list(s.kernel_bounds) if "with_movement" in sections else []
            sv = session_values(recs, d, extra, s, kern, proj, n_jobs)
            del recs
            _count(counts, "records", "sessions read from the records", pd.DataFrame(dict(
                ses_idx=list(sv["grid"]), subject=[k.split("_")[0] for k in sv["grid"]], trial=0)))
            say("session records: grid and kernels")

        if "with_movement" in sections:
            variants = [s.kernel_default] + list(s.kernel_bounds)
            kf, kx = kernel_fits(d, sv["vals"], s, variants, prim, counts)
            T["kernel_fits"] = kf
            T["kernel_summary"], _ = _summ(kf, ["region", "variant", "kind", "nuisance", "convention", "window"], TERMS)
            T["kernel_transfer"] = sv["kfit"]
            kfm = sv["kfit"].merge(d[["ses_idx", "signal", "site", "region"]].drop_duplicates(), on=["ses_idx", "signal"])
            T["kernel_transfer_summary"], _ = _summ(kfm, ["region", "variant"], ["r2_transfer", "offset_outcome", "fit_s"])
            T["kernel_null"] = null_summary(sv["null"], d, kf, s)
            mres = matching(t, d, s, response_frames=dict(licks=L.assign(pre=np.nan).rename(
                columns={f"licks_{w}": w for w in prim})[["region", "subject", "site", "ses_idx", "trial",
                                                          "rewarded", s.expectation] + prim]))
            T["match_slopes"] = mres["slopes"]
            T["match_summary"], _ = _summ(mres["slopes"], ["variant", "region", "outcome", "convention", "window"],
                                          ["unmatched", "matched", "diff"])
            T["match_balance"] = mres["balance"]
            bm = mres["balance"].groupby(["variant", "rewarded", "measure", "subject"])[["before", "after"]].mean()
            T["match_balance_summary"] = bm.groupby(level=["variant", "rewarded", "measure"]).agg(
                ["mean", "min", "max"]).reset_index()
            T["match_balance_summary"].columns = ["_".join(c).strip("_") for c in T["match_balance_summary"].columns]
            T["match_survival"] = mres["survival"]
            # the three methods on identical rows: FIP rows with kernel values in usable default cells
            dv = s.kernel_default
            ok = mres["weights"][DEFAULT_MATCH]
            same = kx.merge(ok.loc[ok["cell_ok"], ["ses_idx", "trial", "w"]], on=["ses_idx", "trial"])
            _count(counts, "methods", "FIP rows with kernel values in usable matched cells (identical rows)", same)
            mrows = []
            for nname, nuis in nk.items():
                for cname in ("none", s.movement_covset, s.me_covset):
                    sw = _with_window(same, s.primary_window)
                    f = trm.fit_sessions(sw, [s.primary_window], _model(s), nuis, COVSETS[cname], pre="pre",
                                         conventions=("post", "change"), min_trials=s.min_trials,
                                         min_per_outcome=s.min_per_outcome)
                    mrows.append(f.assign(method=f"covariates: {cname}", nuisance=nname))
                for v in variants:
                    f = trm.fit_sessions(same, [f"{v}|resid|{s.primary_window}"], _model(s), nuis,
                                         pre=f"{v}|resid|pre", conventions=("post", "change"),
                                         min_trials=s.min_trials, min_per_outcome=s.min_per_outcome)
                    mrows.append(f.assign(method=KERNEL_LABEL[v], nuisance=nname))
            mf = pd.concat(mrows, ignore_index=True)
            msum, _ = _summ(mf, ["region", "method", "nuisance", "convention"], TERMS)
            sl = []
            for (reg, subj, site, ses, rew), g in same.groupby(["region", "subject", "site", "ses_idx", "rewarded"]):
                rp, wt = g[s.expectation].to_numpy(float), g["w"].to_numpy(float)
                for conv, y in (("post", g[s.primary_window]), ("change", g[s.primary_window] - g["pre"])):
                    sl.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, convention=conv,
                                   term=TERM_OF[bool(rew)], unmatched=mt.slope(rp, y), matched=mt.slope(rp, y, wt)))
            sl = pd.DataFrame(sl)
            ms = []
            for term, g in sl.groupby("term"):
                r, _ = _summ(g, ["region", "convention"], ["unmatched", "matched"])
                ms.append(r.assign(term=r["term"].map({"unmatched": "matching: unmatched slope",
                                                       "matched": "matching: matched slope"}), task_term=term))
            ms = pd.concat(ms, ignore_index=True).rename(columns={"term": "method"}).rename(columns={"task_term": "term"})
            T["methods_summary"] = pd.concat([msum, ms.assign(nuisance="(none: simple slope)")], ignore_index=True)
            say("kernel, matching, methods")

        if "timecourse" in sections:
            cells = list(lag_cells(d, sv["grid"], s, cov_cols=("trial",)))
            lt = lag_fits(cells, s)
            T["lag_summary"], T["lag_clusters"], _ = summarise_lags(lt, s)
            tw = tc_window_frame(cells, s)
            # every RT subset; the subsets use the lag fits' row rule (>= lag_min_per_outcome trials per
            # outcome, no minimum per cell), the full set keeps min_trials
            twf = []
            for sub, thr in s.rt_subsets:
                tws = tw if sub == "all" else tw[tw["rt"] > thr]
                if sub != "all":
                    _count(counts, "rt subset", f"trial set, RT > {thr} s", t[t["rt"] > thr])
                    _count(counts, "rt subset", f"  site x session x trial rows of the time course, RT > {thr} s", tws)
                rule = (dict(min_trials=s.min_trials, min_per_outcome=s.min_per_outcome) if sub == "all" else
                        dict(min_trials=0, min_per_outcome=s.lag_min_per_outcome))
                for nname in dict.fromkeys([s.primary_nuisance, s.nuisance[-1][0]]):
                    f = trm.fit_sessions(tws, list(TC_WINDOWS), _model(s), list(nk[nname]), pre="pre",
                                         conventions=("post", "change"), **rule)
                    twf.append(f.assign(nuisance=nname, subset=sub))
            twf = pd.concat(twf, ignore_index=True)
            T["tc_window_summary"], tcm = _summ(twf, ["region", "subset", "nuisance", "convention", "response"], TERMS)
            # paired: each window's raw slope minus the pre-cue window's, per mouse
            rows = []
            post = tcm[tcm["convention"] == "post"]
            for (reg, sub, nname), g in post.groupby(["region", "subset", "nuisance"]):
                wide = g.pivot_table(index="subject", columns="response", values=["rpe_rew", "rpe_unrew"])
                for term in ("rpe_rew", "rpe_unrew"):
                    for wname in TC_WINDOWS:
                        if wname.startswith("pre-cue"):
                            continue
                        dv = (wide[(term, wname)] - wide[(term, "pre-cue −1–0 (cue)")]).to_numpy(float)
                        m, p, n = st.wilcoxon_animals(dv)
                        rows.append(dict(region=reg, subset=sub, nuisance=nname, term=term,
                                         contrast=f"{wname} − pre-cue", mean=m, p=p, n_mice=n,
                                         n_pos=int((dv[np.isfinite(dv)] > 0).sum())))
            T["tc_window_contrasts"] = pd.DataFrame(rows)
            say(f"time course: {len(cells)} cells")

        if "history" in sections:
            hf = history_fits(d, s, prim)
            T["history_summary"], hm = _summ(hf, ["region", "window", "nuisance", "model", "covset", "convention",
                                                  "split"], [f"R{k}" for k in range(s.n_lags + 1)] + ["hist_sum"])
            T["history_mouse"] = hm
            T["history_raw"] = raw_history(d, s.primary_window)
            # lagged rewards vs RPE, per outcome (no movement, primary window)
            wf0 = T.get("window_mouse")
            if wf0 is not None:
                a = hm[(hm["window"] == s.primary_window) & (hm["covset"] == "none") & (hm["model"] == "intercept")
                       & (hm["split"] != "pooled") & (hm["nuisance"] == s.history_nuisance[0][0])]
                b = wf0[(wf0["window"] == s.primary_window) & (wf0["covset"] == "none")
                        & (wf0["nuisance"] == s.primary_nuisance)]
                rows = []
                for (reg, conv, split), g in a.groupby(["region", "convention", "split"]):
                    term = "rpe_rew" if split == "rewarded" else "rpe_unrew"
                    h = g.merge(b[(b["region"] == reg) & (b["convention"] == conv)][["subject", term]], on="subject")
                    r = sps.spearmanr(h["hist_sum"], h[term]).statistic if len(h) > 3 else np.nan
                    rows.append(dict(region=reg, convention=conv, outcome=split, n_mice=len(h),
                                     hist_sum=h["hist_sum"].mean(), rpe_slope=h[term].mean(), rho_over_mice=r))
                T["history_vs_rpe"] = pd.DataFrame(rows)
            say("history")

        if "licks" in sections:
            rows = []
            for (subj, ses, rew), g in t.groupby(["subject", "ses_idx", "rewarded"]):
                for m in LICK_RHO:
                    v = g[[s.expectation, m]].dropna()
                    rho = sps.spearmanr(v[s.expectation], v[m]).statistic if len(v) > 5 and v[m].nunique() > 1 else np.nan
                    rows.append(dict(region="licks", site=f"{subj}|licks", subject=subj, ses_idx=ses,
                                     outcome=OUTCOME_NAME[bool(rew)], measure=m, rho=rho))
            rho = pd.DataFrame(rows)
            T["lick_rho_summary"], _ = _summ(rho, ["outcome", "measure"], ["rho"])
            say("licks")

        if "e3" in sections:
            x = noresp_frame(inp["trials"], t, inp["keep"], inp["poor"], sv["vals"], s, counts)
            ef = e3_noresp(x, s)
            T["e3_noresp_summary"], _ = _summ(ef, ["region", "value", "convention", "response"], ["slope"])
            T["e3_noresp_traces"] = e3_noresp_traces(x, sv["grid"], s)
            # the same cue windows on responded trials of the trial set, by Q_sum (reference)
            rr = d.merge(sv["vals"][["ses_idx", "signal", "trial", "cue_early", "cue_late"]],
                         on=["ses_idx", "signal", "trial"])
            mdl = trm.Model(task="history", lags=("Q_sum",), intercept=True)
            fr = trm.fit_sessions(rr, ["cue_early", "cue_late"], mdl, ["trial_frac"], pre="pre",
                                  conventions=("pre", "post", "change"), min_trials=s.min_trials)
            T["e3_responded_q_summary"], _ = _summ(fr.rename(columns={"Q_sum": "slope"}),
                                                   ["region", "convention", "response"], ["slope"])
            cp = e3_cue_peak(d, sv["vals"], s, counts)
            T["e3_peak_summary"], _ = _summ(cp["fits"], ["region", "window", "nuisance", "covset", "convention"],
                                            TERMS + ["cue_peak"])
            T["e3_peak_match_summary"], _ = _summ(cp["match"], ["region", "outcome", "convention", "window"],
                                                  ["unmatched", "matched", "kept"])
            say("E3")

        if "pair_vs_site" in sections:
            pv = pair_vs_site(d, t, inp["table"], inp["signals"], me_root, s, counts)
            T["pair_vs_site_summary"], T["pair_vs_site_mouse"] = _summ(
                pv["fits"], ["set", "window", "nuisance", "covset", "convention"], TERMS + ["me_bs", "me_post", "me_pre"])
            T["pair_vs_site_change"] = _sum_change(pv["fits"], ["set", "window", "nuisance", "convention", "covset"])
            T["pair_animals"] = pv["pair_animals"]
            say("pair vs site")

        if "sensitivity" in sections:
            sw = window_fits(d, s, list(s.sens_windows), ["none", s.me_covset, s.movement_covset,
                                                          "ME change (legacy)"])
            T["sens_window_summary"], _ = _summ(sw, ["region", "window", "nuisance", "covset", "convention"], TERMS)
            side = d[d["region"] != "ME"].dropna(subset=["mes_pre"] + [f"mes_{w}" for w in prim])
            _count(counts, "side camera", "FIP rows with bottom and side ME values (identical rows)", side)
            rows = []
            for cam, me in (("bottom", "me"), ("side", "mes")):
                f = window_fits(side, s, prim, ["none", "ME post + pre", "ME post + pre + licks", "ME change (legacy)"],
                                me=me)
                rows.append(f.assign(camera=cam))
            T["sens_side_summary"], _ = _summ(pd.concat(rows, ignore_index=True),
                                              ["camera", "region", "window", "nuisance", "covset", "convention"], TERMS)
            say("sensitivity")

        T["counts"] = pd.DataFrame(counts)
        T["headline"] = headline(T, s)
    return T


def headline(T: dict, s: Settings) -> pd.DataFrame:
    """Each headline number under the old default (ME change as one covariate, rt + trial_frac,
    subtracted response) and the new default (ME post + pre-cue + licks, trial_frac only, the
    pre / post / change triple), full 0-2 s window."""
    if "window_summary" not in T:
        return pd.DataFrame()
    ws = T["window_summary"]
    w = s.primary_window
    old_n = "rt+trial_frac"
    rows = []

    def get(reg, nuis, cov, conv, term):
        r = ws[(ws["region"] == reg) & (ws["window"] == w) & (ws["nuisance"] == nuis) & (ws["covset"] == cov)
               & (ws["convention"] == conv) & (ws["term"] == term)]
        return r.iloc[0] if len(r) else None

    for reg in REGIONS:
        for term in TERMS:
            for label, cov_old, cov_new in (("no movement term", "none", "none"),
                                            ("with ME", "ME change (legacy)", "ME post + pre"),
                                            ("with ME + licks", "ME change + licks (legacy)", "ME post + pre + licks")):
                if reg == "ME" and label != "no movement term":
                    continue
                o = get(reg, old_n, cov_old, "change", term)
                rec = dict(region=reg, term=term, model=label)
                if o is not None:
                    rec.update(old_mean=o["mean"], old_p=o["p"], old_pos=f"{int(o['n_pos'])}/{int(o['n_mice'])}")
                for conv in ("pre", "post", "change", "post_adj"):
                    n = get(reg, s.primary_nuisance, "none" if conv == "pre" else cov_new, conv, term)
                    if n is not None:
                        rec.update({f"new_{conv}_mean": n["mean"], f"new_{conv}_p": n["p"],
                                    f"new_{conv}_pos": f"{int(n['n_pos'])}/{int(n['n_mice'])}"})
                rows.append(rec)
    return pd.DataFrame(rows)


# ======================================================================================
# plots: plot_<what>(tables, ax=None) -> figure; tables need "_settings" (added by write())
# ======================================================================================
def _axes(ax, nr, nc, w=3.2, h=2.6):
    if ax is not None:
        axs = np.asarray(ax, dtype=object).reshape(nr, nc)
        return axs.flat[0].figure, axs
    fig, axs = plt.subplots(nr, nc, figsize=(w * nc, h * nr), squeeze=False)
    return fig, axs


def _style(ax, zero=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if zero:
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
    ax.tick_params(labelsize=7)


def _pick(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k].isin(v) if isinstance(v, (list, tuple, set)) else df[k] == v).to_numpy()
    return df[m]


def _stars(p):
    return "" if not np.isfinite(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


#: one colour per covariate set, the same in every figure (figs 3, 4, 6, 8, 9, 10); none of them is a signal colour
#: (DA blue, NE vermillion, ME dark grey) or an outcome colour (rewarded orange, unrewarded grey)
COVSET_COLOR = {
    "none": "#BBBBBB",
    "licks": "#CC6677",
    "ME post + pre": "#44AA99",
    "ME post + pre + licks": "#117733",
    "ME change (legacy)": "#AA4499",
    "ME change + licks (legacy)": "#882255",
    "ME post": "#88CCEE",
    "ME pre-cue": "#999933",
    "cue peak": "#DDCC77",
    "cue peak + ME post + pre + licks": "#332288",
}
#: kernel residuals (browns) and matching (light / dark grey-violet), fig 4 and fig 11
KERNEL_COLOR = {"iti_me_lick": "#8C510A", "lickfree_me": "#BF812D", "nonout_me_lick": "#DFC27D"}
MATCH_COLOR = {"unmatched": "#DDDDDD", "matched": "#6A5D7B"}


def _method_color(m: str) -> str:
    """Colour of a fig-4 method label (covariates: <set>, a kernel label, matching: ...)."""
    if m.startswith("covariates: "):
        return COVSET_COLOR[m[len("covariates: "):]]
    for v, lab in KERNEL_LABEL.items():
        if m == lab:
            return KERNEL_COLOR[v]
    return MATCH_COLOR["matched" if "matched slope" in m and "unmatched" not in m else "unmatched"]


def _cov_colors(series):
    return [COVSET_COLOR[c] for c in series]


def _bars(ax, summ, groups, series, colors, gkey, skey, title="", ylabel="", label_pos=True, labels=None,
          label_rot=0):
    """Grouped bars of a summary (``mean``, ``sem``, ``p``, ``n_pos``, ``n_mice``); text = stars
    (Wilcoxon over mice) and mice > 0."""
    nb = len(series)
    wbar = 0.8 / max(nb, 1)
    for j, sv in enumerate(series):
        for i, gv in enumerate(groups):
            r = summ[(summ[gkey] == gv) & (summ[skey] == sv)]
            x = i - 0.4 + wbar * (j + 0.5)
            lab = (labels or {}).get(sv, str(sv)) if i == 0 else None
            if not len(r):
                if lab:
                    ax.bar(x, 0, wbar * 0.9, color=colors[j % len(colors)], label=lab)
                continue
            r = r.iloc[0]
            ax.bar(x, r["mean"], wbar * 0.9, yerr=r["sem"], color=colors[j % len(colors)], ecolor="0.3",
                   error_kw=dict(lw=0.7), label=lab)
            if label_pos and np.isfinite(r["mean"]):
                e = r["sem"] if np.isfinite(r["sem"]) else 0
                txt = (f"{_stars(r['p'])}\n{int(r['n_pos'])}/{int(r['n_mice'])}" if not label_rot else
                       f"{int(r['n_pos'])}/{int(r['n_mice'])} {_stars(r['p'])}".strip())
                ax.text(x, r["mean"] + (e if r["mean"] >= 0 else -e), txt, ha="center",
                        va="bottom" if r["mean"] >= 0 else "top", fontsize=4.5, linespacing=0.9,
                        rotation=label_rot)
    if label_rot:
        ax.margins(y=0.3)       # room for the rotated labels below the title
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([str(g) for g in groups], fontsize=6.5)
    ax.set_title(title, fontsize=7.5)
    ax.set_ylabel(ylabel, fontsize=7)
    _style(ax)


def plot_raw(T, ax=None):
    """Section 1: pre-cue level, post-outcome level and change by RPE tercile within outcome."""
    r = T["raw_tercile"]
    fig, axs = _axes(ax, 3, 3, 2.7, 2.2)
    for i, reg in enumerate(REGIONS):
        for j, c in enumerate(("pre", "post", "change")):
            a = axs[i, j]
            for rew, col in ((True, "#E69F00"), (False, "0.45")):
                g = r[(r["region"] == reg) & (r["rewarded"] == rew)]
                piv = g.pivot_table(index="subject", columns="rpe_bin", values=c)
                m, se, n = st.mean_sem(piv.to_numpy(float))
                a.errorbar(np.arange(3), m, se, color=col, marker="o", ms=3, lw=1.2,
                           label=f"{OUTCOME_NAME[rew]} ({int(np.max(n))} mice)")
            a.set_xticks(range(3))
            a.set_xticklabels(["low", "mid", "high"], fontsize=7)
            _style(a, zero=False)
            if i == 0:
                a.set_title({"pre": "pre-cue level (−1–0 s from cue)", "post": "post-outcome level (0–2 s)",
                             "change": "change (post − pre)"}[c], fontsize=8)
            if j == 0:
                a.set_ylabel(f"{LABEL[reg]}\n(z; ME floor-SD)", fontsize=7)
            if i == 2:
                a.set_xlabel("RPE tercile within outcome", fontsize=7)
            if j == 0:
                a.legend(fontsize=5.5, frameon=False)
    fig.suptitle("1 (primary, raw): response by RPE tercile within outcome; mouse mean ± SEM", fontsize=9)
    fig.tight_layout()
    return fig


def plot_movement(T, ax=None, nuisance=None):
    """Section 2: ME's and licking's own outcome and RPE terms."""
    ws, s = T["window_summary"], T["_settings"]
    nuisance = nuisance or s.primary_nuisance
    fig, axs = _axes(ax, 1, 3, 3.6, 2.8)
    for k, term in enumerate(TERMS):
        rows = []
        for c in ("pre", "post", "change"):
            rows.append(_pick(ws, region="ME", window=s.primary_window, nuisance=nuisance, covset="none",
                              convention=c, term=term).assign(g=f"ME {c}"))
        rows.append(_pick(ws, region="licks", window=f"licks_{s.primary_window}", nuisance=nuisance,
                          convention="post", term=term).assign(g="licks 0–2 s"))
        rows.append(_pick(ws, region="licks", window="rt", nuisance="without rt (rt response)",
                          convention="post", term=term).assign(g="RT (s)"))
        x = pd.concat(rows).assign(sv="")
        _bars(axs[0, k], x, ["ME pre", "ME post", "ME change", "licks 0–2 s", "RT (s)"], [""], ["#444444"],
              "g", "sv", title=term)
        axs[0, k].tick_params(axis="x", rotation=30)
    axs[0, 0].set_ylabel("coefficient", fontsize=7)
    fig.suptitle(f"2 (primary): movement's own task dependence, {WLABEL[s.primary_window]} s, nuisance "
                 f"{nuisance}; stars Wilcoxon over mice, numbers mice > 0", fontsize=8)
    fig.tight_layout()
    return fig


def plot_neural(T, ax=None, nuisance=None, window=None):
    """Sections 3-4a: DA and NE terms by convention, without and with the movement covariates."""
    ws, s = T["window_summary"], T["_settings"]
    nuisance = nuisance or s.primary_nuisance
    window = window or s.primary_window
    covs = ["none", "ME post + pre", "licks", "ME post + pre + licks", "ME change (legacy)"]
    fig, axs = _axes(ax, 2, 3, 4.0, 2.9)
    for i, reg in enumerate(FIP):
        for k, term in enumerate(TERMS):
            x = _pick(ws, region=reg, window=window, nuisance=nuisance, term=term, covset=covs)
            x = x[~((x["convention"] == "pre") & (x["covset"] != "none"))]
            _bars(axs[i, k], x, ["pre", "post", "change", "post_adj"], covs, _cov_colors(covs), "convention",
                  "covset", title=f"{LABEL[reg]}: {term}")
        axs[i, 0].set_ylabel("coefficient (z per unit RPE;\nreward: z)", fontsize=7)
    axs[0, 0].legend(fontsize=5.5, frameon=False, loc="best")
    fig.suptitle(f"3-4a (primary): terms by baseline convention and movement covariates, {WLABEL[window]} s, "
                 f"nuisance {nuisance}", fontsize=8)
    fig.tight_layout()
    return fig


def plot_methods(T, ax=None):
    """Section 4: covariates, kernel residual (default and two bounds) and matching on identical rows."""
    ms, s = T["methods_summary"], T["_settings"]
    ms = ms[ms["nuisance"].isin([s.primary_nuisance, "(none: simple slope)"])]
    methods = list(dict.fromkeys(ms["method"]))
    first = [f"covariates: {c}" for c in ("none", s.me_covset, s.movement_covset)]
    methods = [m for m in first if m in methods] + [m for m in methods if m not in first]
    fig, axs = _axes(ax, 2, 4, 3.0, 2.8)
    for i, reg in enumerate(FIP):
        for k, (conv, term) in enumerate([(c, t) for c in ("post", "change") for t in ("rpe_rew", "rpe_unrew")]):
            x = _pick(ms, region=reg, convention=conv, term=term).assign(g="")
            _bars(axs[i, k], x, [""], methods, [_method_color(m) for m in methods], "g", "method",
                  title=f"{LABEL[reg]}: {term}, {conv}")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("4 (primary): three movement controls on identical rows (full 0–2 s; nuisance "
                 f"{s.primary_nuisance}; matching = weighted simple slope)", fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


def plot_timecourse(T, ax=None, convention="post", subset="all"):
    """Section 5: within-outcome RPE slope at every lag, cue- and choice-aligned, without and with RT.
    ``subset``: RT subset of both alignments (the cue-aligned curves fall back to all trials if the table
    has no cue-aligned subset, e.g. under ``LEGACY_M10D``)."""
    lt, s = T["lag_summary"], T["_settings"]
    cols = [(al, n) for n, _ in s.nuisance for al in ("cue", "choice")]
    cue_sub = subset if len(_pick(lt, align="cue", subset=subset)) else "all"
    fig, axs = _axes(ax, 2, len(cols), 3.0, 2.5)
    for i, out in enumerate(("rewarded", "unrewarded")):
        for j, (al, n) in enumerate(cols):
            a = axs[i, j]
            sub = subset if al == "choice" else cue_sub
            for reg in REGIONS:
                x = _pick(lt, region=reg, align=al, nuisance=n, convention=convention, subset=sub, outcome=out)
                nm = int(x["n_mice"].max()) if len(x) else 0
                a.plot(x["lag"], x["mean"], color=COLOR[reg], lw=1.2, label=f"{LABEL[reg]}, {nm} mice")
                a.fill_between(x["lag"], x["mean"] - x["sem"], x["mean"] + x["sem"], color=COLOR[reg], alpha=0.2,
                               lw=0)
            a.axvline(0, color="k", lw=0.6)
            _style(a)
            a.set_title(f"{out}: {al}-aligned, nuisance {n}", fontsize=7)
            if i == 1:
                a.set_xlabel("s from go cue" if al == "cue" else "s from outcome (first lick)", fontsize=7)
            if j == 0:
                a.set_ylabel(f"RPE slope at each lag\n({'raw level, not baselined' if convention == 'post' else CONV_LABEL[convention]};"
                             "\nz or ME floor-SD per unit RPE)", fontsize=6.5)
            if i == 0:
                a.legend(fontsize=5, frameon=False, loc="lower left")
    for i, out in enumerate(("rewarded", "unrewarded")):
        for j, (al, n) in enumerate(cols):
            a = axs[i, j]
            lo, hi = a.get_ylim()
            for r, reg in enumerate(REGIONS):
                x = _pick(lt, region=reg, align=al, nuisance=n, convention=convention,
                          subset=subset if al == "choice" else cue_sub, outcome=out)
                sig = x[x["p"] < 0.05]
                a.plot(sig["lag"], np.full(len(sig), hi - (r + 0.5) * 0.04 * (hi - lo)), "|", color=COLOR[reg],
                       ms=3)
    if subset == "all":
        what = "all trials"
    else:
        c = T.get("counts")
        thr = dict(s.rt_subsets).get(subset)
        kept = c[(c["set"] == "rt subset") & (c["step"] == f"trial set, RT > {thr} s")] if c is not None else []
        tot = c[(c["set"] == "main") & c["step"].str.contains("= trial set")] if c is not None else []
        what = f"RT > {thr} s trials only"
        if len(kept) and len(tot):
            k, n = int(kept["trials"].iloc[0]), int(tot["trials"].iloc[0])
            what += f" ({k:,} of {n:,} trials, {100 * k / n:.0f}%)"
        what += ", both alignments" if cue_sub == subset else ", choice-aligned only"
    fig.suptitle(f"5 (primary): RPE slope over time, {CONV_LABEL[convention]}, {what}\nmouse mean ± SEM; "
                 "ticks: per-lag Wilcoxon p < .05 (uncorrected); signals low-passed at 3 Hz zero-phase", fontsize=7.5)
    fig.tight_layout()
    return fig


def plot_history(T, ax=None, convention="post"):
    """Section 6: reward-history kernels by current outcome, without and with movement covariates."""
    hs, s = T["history_summary"], T["_settings"]
    lags = [f"R{k}" for k in range(1, s.n_lags + 1)]
    fig, axs = _axes(ax, 3, 3, 3.0, 2.3)
    hn = s.history_nuisance[0][0]
    for i, reg in enumerate(REGIONS):
        for j, split in enumerate(("pooled", "rewarded", "unrewarded")):
            a = axs[i, j]
            for c, cov in enumerate(["none", "licks", "ME post + pre + licks", "ME change (legacy)"]):
                x = _pick(hs, region=reg, window=s.primary_window, nuisance=hn, model="intercept", covset=cov,
                          convention=convention, split=split).set_index("term").reindex(lags)
                if x["mean"].notna().any():
                    a.errorbar(np.arange(1, len(lags) + 1) + 0.08 * c, x["mean"], x["sem"],
                               color=COVSET_COLOR[cov], marker="o", ms=2.5, lw=1, label=cov)
            x = _pick(hs, region=reg, window=s.primary_window, nuisance=hn, model="no intercept", covset="none",
                      convention=convention, split=split).set_index("term").reindex(lags)
            if x["mean"].notna().any():
                a.plot(np.arange(1, len(lags) + 1), x["mean"], ls="--", color="k", lw=0.8, label="no intercept")
            _style(a)
            a.set_title(f"{LABEL[reg]}, {split}", fontsize=7.5)
            if j == 0:
                a.set_ylabel("weight of a reward n trials back\n(z; ME floor-SD; mean ± SEM, mice)", fontsize=6.5)
            if i == 2:
                a.set_xlabel("trials back", fontsize=7)
    axs[0, 0].legend(fontsize=5.5, frameon=False)
    fig.suptitle(f"6 (primary): reward-history weights, {CONV_LABEL[convention]}, {WLABEL[s.primary_window]} s, "
                 f"nuisance {hn}", fontsize=8)
    fig.tight_layout()
    return fig


def plot_licks(T, ax=None):
    """Section 7: within-outcome Spearman rho of lick measures with RPE; slope change with licks."""
    r, cc, s = T["lick_rho_summary"], T["covariate_change"], T["_settings"]
    fig, axs = _axes(ax, 1, 2, 5.0, 3.0)
    x = r.rename(columns={"term": "t"})
    _bars(axs[0, 0], x, LICK_RHO, ["rewarded", "unrewarded"], ["#E69F00", "0.45"], "measure", "outcome",
          title="Spearman ρ(lick measure, RPE) within session × outcome")
    axs[0, 0].tick_params(axis="x", rotation=60)
    axs[0, 0].legend(fontsize=6, frameon=False)
    x = _pick(cc, window=s.primary_window, nuisance=s.primary_nuisance, covset="licks",
              term=["rpe_rew", "rpe_unrew"], region=FIP)
    x = x.assign(g=x["region"].map(LABEL) + " " + x["convention"])
    _bars(axs[0, 1], x, list(dict.fromkeys(x["g"])), ["rpe_rew", "rpe_unrew"], ["#E69F00", "0.45"], "g", "term",
          title="change in RPE slope with licks as a covariate")
    axs[0, 1].tick_params(axis="x", rotation=60)
    axs[0, 1].legend(fontsize=6, frameon=False)
    fig.suptitle("7 (primary): licking falls with RPE within outcome, so lick covariates raise the slopes",
                 fontsize=8)
    fig.tight_layout()
    return fig


def plot_e3(T, ax=None):
    """Section 8: no-response trials by held value; the late slope given the cue-response peak."""
    tr, s = T["e3_noresp_traces"], T["_settings"]
    fig, axs = _axes(ax, 2, 3, 4.4, 2.9)
    cols = ["#BBBBBB", "#888888", "#222222"]
    for j, reg in enumerate(REGIONS):
        a = axs[0, j]
        for k in range(3):
            x = _pick(tr, region=reg, q_bin=k)
            a.plot(x["lag"], x["mean"], color=cols[k], lw=1.1, label=["low", "mid", "high"][k] + " Q_sum")
            a.fill_between(x["lag"], x["mean"] - x["sem"], x["mean"] + x["sem"], color=cols[k], alpha=0.2, lw=0)
        a.axvline(0, color="k", lw=0.6)
        _style(a, zero=False)
        n = int(_pick(tr, region=reg)["n_mice"].max()) if len(_pick(tr, region=reg)) else 0
        a.set_title(f"{LABEL[reg]}: no-response trials ({n} mice)", fontsize=7.5)
        a.set_xlabel("s from go cue", fontsize=7)
    axs[0, 0].legend(fontsize=6, frameon=False)
    ps = T["e3_peak_summary"]
    covs = ["none", "cue peak", "ME post + pre + licks", "cue peak + ME post + pre + licks"]
    for j, reg in enumerate(REGIONS):
        x = _pick(ps, region=reg, nuisance=s.primary_nuisance, term=["rpe_rew", "rpe_unrew"],
                  convention=["post", "change"])
        x = x.assign(g=x["term"].str.replace("rpe_", "") + "\n" + x["convention"])
        _bars(axs[1, j], x, list(dict.fromkeys(x["g"])), covs, _cov_colors(covs), "g", "covset",
              title=f"{LABEL[reg]}: late 0.5–2 s RPE slope", label_rot=90)
    h, lab = axs[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, frameon=False, loc="lower center", ncol=4)
    fig.suptitle("8 (primary, E3): value on no-response trials (top); late slope given the cue-response peak "
                 "(bottom)", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def plot_pair_vs_site(T, ax=None):
    """Section 9: NE's within-outcome terms with ME on the pair set, the site rule and both."""
    ps, s = T["pair_vs_site_summary"], T["_settings"]
    sets = list(dict.fromkeys(ps["set"]))
    fig, axs = _axes(ax, 2, 2, 5.2, 2.8)
    for i, nuis in enumerate(("rt+trial_frac", s.primary_nuisance)):
        for j, term in enumerate(("rpe_unrew", "rpe_rew")):
            x = _pick(ps, window=s.primary_window, nuisance=nuis, convention="change", term=term)
            c9 = ["none", "ME change (legacy)", "ME post + pre", "ME post + pre + licks"]
            _bars(axs[i, j], x, sets, c9, _cov_colors(c9), "set", "covset", title=f"NE {term}, change, nuisance {nuis}")
            axs[i, j].set_xticklabels(sets, rotation=25, fontsize=5.5)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.suptitle("9 (sensitivity): pair set vs site rule (NE)", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6, frameon=False)
    return fig


def plot_sensitivity(T, ax=None):
    """Section 10: other windows; bottom vs side camera on identical rows."""
    sw, sd, s = T["sens_window_summary"], T["sens_side_summary"], T["_settings"]
    fig, axs = _axes(ax, 2, 4, 3.1, 2.8)
    covs = list(dict.fromkeys(["none", s.me_covset, s.movement_covset, "ME change (legacy)"]))
    for i, reg in enumerate(FIP):
        for k, term in enumerate(("rpe_rew", "rpe_unrew")):
            x = _pick(sw, region=reg, nuisance=s.primary_nuisance, convention="change", term=term)
            _bars(axs[i, k], x, list(s.sens_windows), covs, _cov_colors(covs), "window", "covset",
                  title=f"{LABEL[reg]} {term}, change", label_pos=False)
            x = _pick(sd, region=reg, window=s.primary_window, nuisance=s.primary_nuisance, convention="change",
                      term=term)
            c10 = ["none", "ME post + pre", "ME post + pre + licks"]
            _bars(axs[i, k + 2], x, ["bottom", "side"], c10, _cov_colors(c10), "camera", "covset",
                  title=f"{LABEL[reg]} {term}, change, by camera")
        axs[i, 0].set_ylabel("RPE slope (z per unit RPE)", fontsize=7)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, frameon=False, loc="lower center", ncol=len(lab))
    fig.suptitle(f"10 (sensitivity): windows (left) and camera (right, identical rows); nuisance {s.primary_nuisance}",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def plot_matching(T, ax=None):
    """Sections 4c / 11: matched vs unmatched slope for every matching variant."""
    ms, s = T["match_summary"], T["_settings"]
    ms = ms[ms["region"].isin(FIP)]
    variants = list(dict.fromkeys(ms["variant"]))
    short = {v: f"v{j + 1}" for j, v in enumerate(variants)}
    fig, axs = _axes(ax, 2, 4, 3.4, 2.8)
    for i, reg in enumerate(FIP):
        for k, (conv, out) in enumerate([(c, o) for c in ("post", "change") for o in ("rewarded", "unrewarded")]):
            x = _pick(ms, region=reg, convention=conv, outcome=out, window=s.primary_window,
                      term=["unmatched", "matched"])
            x = x.assign(g=x["variant"].map(short))
            _bars(axs[i, k], x, list(short.values()), ["unmatched", "matched"],
                  [MATCH_COLOR["unmatched"], MATCH_COLOR["matched"]], "g", "term",
                  title=f"{LABEL[reg]} {out}, {conv}", label_pos=False)
    axs[0, 0].legend(fontsize=6, frameon=False)
    fig.text(0.01, 0.01, "\n".join(f"{short[v]}: {v}" for v in variants), fontsize=6.5, va="bottom")
    fig.suptitle("4c / 11: matching variants (full 0–2 s; within-outcome RPE slope, unweighted vs matched)",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    return fig


PLOTS = {"fig1_raw": ("raw_tercile", plot_raw), "fig2_movement": ("window_summary", plot_movement),
         "fig3_neural": ("window_summary", plot_neural), "fig4_methods": ("methods_summary", plot_methods),
         "fig5_timecourse_raw": ("lag_summary", plot_timecourse),
         "fig5b_timecourse_subtracted": ("lag_summary", lambda T: plot_timecourse(T, convention="change")),
         "fig5c_timecourse_rt03": ("lag_summary", lambda T: plot_timecourse(T, subset="rt>0.3")),
         "fig6_history": ("history_summary", plot_history), "fig7_licks": ("lick_rho_summary", plot_licks),
         "fig8_e3": ("e3_noresp_traces", plot_e3), "fig9_pair_vs_site": ("pair_vs_site_summary", plot_pair_vs_site),
         "fig10_sensitivity": ("sens_window_summary", plot_sensitivity),
         "fig11_matching": ("match_summary", plot_matching)}


# ======================================================================================
# main
# ======================================================================================
def write(T: dict, s: Settings, out: str) -> None:
    """Tables (CSV; array columns dropped), PNGs and ``settings.json`` under ``out``."""
    os.makedirs(out, exist_ok=True)
    for k, v in T.items():
        if isinstance(v, pd.DataFrame) and not k.startswith("_"):
            keep = [c for c in v.columns if not (len(v) and isinstance(v[c].iloc[0], np.ndarray))]
            v[keep].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    TT = dict(T, _settings=s)
    for name, (need, fn) in PLOTS.items():
        if need in T:
            fig = fn(TT)
            fig.savefig(os.path.join(out, f"{name}.png"), dpi=150)
            plt.close(fig)
    with open(os.path.join(out, "settings.json"), "w") as fh:
        json.dump(json.loads(json.dumps(dataclasses.asdict(s), default=str)), fh, indent=1)


def main(out_dir: str = OUT_DIR, settings: Settings = Settings(), sections: Optional[Sequence[str]] = None,
         n_jobs: int = 4, data_dir: str = DATA_DIR, me_root: str = ME_ROOT, table_dir: str = TABLE_DIR) -> dict:
    """Run the sections and write ``<out_dir>/outcome_coding/`` (tables, PNGs, settings.json)."""
    t0 = time.time()
    out = os.path.join(out_dir, NAME)
    T = run(settings, data_dir, me_root, table_dir, sections, n_jobs, out_dir)
    write(T, settings, out)
    print(f"wrote {out} in {time.time() - t0:.0f} s", flush=True)
    return T


# --------------------------------------------------------------------------------------
# Usage
#
#   CLI (from code/dane):
#       python -m analysis.outcome_coding                                   # every section, defaults
#       python -m analysis.outcome_coding --out /root/capsule/scratch/dane/reorg --n-jobs 4
#       python -m analysis.outcome_coding --sections raw movement neural    # a subset
#       python -m analysis.outcome_coding --legacy M7                       # an old module's settings
#
#   Notebook:
#       oc = importlib.import_module("analysis.outcome_coding")          # from code/dane
#       T = oc.run(oc.Settings(), sections=["raw", "neural"])              # tables only, no files
#       fig = oc.plot_neural(dict(T, _settings=oc.Settings()))
#       T = oc.main(out_dir="/root/capsule/scratch/dane/reorg")            # tables + PNGs + settings.json
#       s = dataclasses.replace(oc.Settings(), windows=("rachel_0.33_1", "early_0_0.5", "late_0.5_2"))
#
#   Valid values:
#       sections    raw movement neural with_movement timecourse history licks e3 pair_vs_site
#                   sensitivity supporting (SECTIONS; the supporting tables - matching variants,
#                   the kernel's shifted null and transfer offsets - are produced with with_movement)
#       --legacy    C1 M7 M8 M9 M10D (LEGACY_*; checked in docs/dane_reorg/equiv_outcome_coding.py)
#       windows     early_0_0.5 late_0.5_2 full_0_2 rachel_0.33_1 rachel_0.33_1.5 data_A (first = primary)
#       conventions pre post change post_adj;  me_terms "two" | "change"
#   Outputs: <out>/outcome_coding/<table>.csv, fig*.png, settings.json. Session records are read
#   from M-9's records cache RECORDS_CACHE = /root/capsule/scratch/dane/m9/cache/records.pkl
#   (read-only; outside the repo and the output folder) or, where it is absent, built into
#   <out>/outcome_coding/cache/records.pkl (slower; same S-4 records). Inputs: DATA_DIR, ME_ROOT,
#   TABLE_DIR above. Every section with 4 workers takes ~11-26 min (~11 with the records cache warm).
#   The kernel's fixed-kernel null uses n_shifts = 100 circular shifts, so its p cannot go below
#   2 / 101 = 0.0198; raise n_shifts for smaller p.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 4: outcome, value and RPE coding of DA and NE with movement")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--sections", nargs="*", default=None, choices=list(SECTIONS))
    ap.add_argument("--legacy", default=None, choices=["C1", "M7", "M8", "M9", "M10D"])
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    main(a.out, globals()[f"LEGACY_{a.legacy}"] if a.legacy else Settings(), a.sections, min(a.n_jobs, 4))
