"""Stage 4, supporting section: how much within-outcome RPE information ME carries next to DA and NE.

Companion of :mod:`analysis.outcome_coding` (stage 4 of ``docs/dane_consolidation.md``; results in
``docs/dane_results/stage4_outcome_coding.md``, section "Supporting: RPE decoding (M-11)"). Kept in a
second file by the README's file-size rule; same import rule (``shared/*`` and external libraries only).
It replaces ``analysis/rpe_decoding.py`` (M-11, ``docs/dane_ports/m11_rpe_decoding_raw.md``);
equivalence: ``docs/dane_reorg/equiv_outcome_coding_supp.py``.

The one statement stage 4 takes from it: ME carries within-outcome RPE information beyond DA and NE
together (M-11: +0.047 in within-block r, 10/10 mice, rewarded trials).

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

from shared import config as cfg  # noqa: E402
from shared import style as sty  # noqa: E402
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
OUT_DIR = "/root/capsule/scratch/dane/reorg"
SECTIONS = {"raw": "supporting", "decoding": "supporting", "secondary_me": "supporting"}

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

    @property
    def primary_convention(self) -> str:
        return self.conventions[0]


#: M-11 (``analysis/rpe_decoding.py``): its own selection, change features, pooled R^2 first
LEGACY = Settings(trial_set="m11", conventions=("change",), score="pooled_r2")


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


def run(settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
        table_dir: str = TABLE_DIR, sections: Optional[Sequence[str]] = None, n_jobs: int = 4,
        subjects: Optional[Sequence[str]] = None, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Tidy tables of the sections (no plotting): ``counts``, ``trials`` (the analysed rows),
    ``bins``, ``rho``, ``rho_summary``, ``scores``, ``mouse``, ``summary``, ``tests``, ``headline``."""
    s = settings
    sections = list(SECTIONS) if sections is None else list(sections)
    t0 = time.time()

    def say(msg):
        if verbose:
            print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)

    T = {}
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


#: figure name -> (table needed, function, kwargs)
PLOTS = {
    "supp_raw_rpe_distributions": ("trials", plot_rpe_distributions, {}),
    "supp_raw_binned": ("bins", plot_raw_binned, {}),
    "supp_decoding": ("summary", plot_decoding, {}),
    "supp_decoding_pooled_r2": ("summary", plot_decoding, {"score": "pooled_r2"}),
    "supp_unique": ("tests", plot_unique, {}),
    "supp_me_traces": ("mouse", plot_me_traces, {}),
}


# ======================================================================================
# main
# ======================================================================================
def write(T: dict, s: Settings, out: str) -> None:
    """Tables (CSV; the analysed trials as parquet), PNGs and ``settings.json`` under ``out``."""
    os.makedirs(out, exist_ok=True)
    for k, v in T.items():
        if not isinstance(v, pd.DataFrame) or k.startswith("_"):
            continue
        if k == "trials":
            v.to_parquet(os.path.join(out, "trials.parquet"))
        else:
            v.to_csv(os.path.join(out, f"{k}.csv"), index=False)
    TT = dict(T, _settings=s)
    for name, (need, fn, kw) in PLOTS.items():
        if need not in T:
            continue
        if name == "supp_me_traces" and not any("(on " in x for x in T["mouse"]["me_trace"].unique()):
            continue
        if name == "supp_raw_binned" and s.primary_convention not in set(T["bins"]["convention"]):
            continue
        fig = fn(TT, **kw)
        fig.savefig(os.path.join(out, f"{name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    with open(os.path.join(out, "settings.json"), "w") as fh:
        json.dump(json.loads(json.dumps(dataclasses.asdict(s), default=str)), fh, indent=1)


def main(out_dir: str = OUT_DIR, settings: Settings = Settings(), sections: Optional[Sequence[str]] = None,
         n_jobs: int = 4, data_dir: str = DATA_DIR, me_root: str = ME_ROOT, table_dir: str = TABLE_DIR,
         subjects: Optional[Sequence[str]] = None, name: str = NAME, verbose: bool = True) -> dict:
    """Run, then write ``<out_dir>/<name>/``: tables, PNG figures, ``settings.json``, ``run_info.json``."""
    t0 = time.time()
    out = os.path.join(out_dir, name)
    T = run(settings, data_dir, me_root, table_dir, sections, n_jobs, subjects, verbose)
    write(T, settings, out)
    with open(os.path.join(out, "run_info.json"), "w") as fh:
        json.dump(dict(run_seconds=round(time.time() - t0), n_jobs=n_jobs,
                       finished=time.strftime("%Y-%m-%d %H:%M:%S")), fh, indent=1)
    if verbose:
        print(T["counts"].to_string(index=False))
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
# ``sections``: raw, decoding, secondary_me (all supporting). Settings: ``trial_set`` "stage4" | "m11";
# ``conventions`` from post, change, pre (first = primary); ``score`` "block_r" | "pooled_r2".
# Outputs go to ``<out_dir>/<name>/`` (default /root/capsule/scratch/dane/reorg/outcome_coding/supp/):
# counts.csv, trials.parquet, bins.csv, rho.csv, rho_summary.csv, scores.csv, mouse.csv,
# summary.csv, tests.csv, headline.csv; supp_raw_rpe_distributions.png, supp_raw_binned.png,
# supp_decoding.png, supp_decoding_pooled_r2.png, supp_unique.png, supp_me_traces.png; settings.json;
# run_info.json (run time). About 2-4 min with 4 workers.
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
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    main(a.out_dir, LEGACY if a.legacy else Settings(), a.sections, min(a.n_jobs, 4), a.data_dir, a.me_root,
         a.table_dir, a.subjects, a.name or (NAME + ("_legacy" if a.legacy else "")))
