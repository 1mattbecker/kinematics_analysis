"""Stage 6: what sets the level of DA, NE and movement before the go cue?

The pre-cue level (mean z over -1..0 s before the go cue) of DA (latNAcc), NE (PL) and ME (bottom
camera, ``floor_sd``) is described raw, then modelled as the sum of decaying responses ("tails") to
the outcomes of earlier trials, then related to behaviour (RT, Q), and finally checked as the source
of the pre-cue terms of stage 4 (``outcome_coding``). Science: ``docs/dane_consolidation.md``
(stage 6, sections 1-3). Results: ``docs/dane_results/stage6_precue_state.md``. Equivalence with the
code this replaces (``precue_state_m12`` and the M-12 scripts in ``docs/dane_ports/``):
``docs/dane_reorg/equiv_precue_state.py``.

Sections (``run(..., sections=...)``)
-------------------------------------
1  ``raw``          primary      pre-cue level after rewarded vs unrewarded trials by time since
                                 the outcome (s); streak curves (Rachel's ``num_reward_past``)
2  ``tail``         primary      impulse response of the pre-cue level per outcome type (free shape,
                                 1 and 2 exponentials, last outcome only, split by history), per
                                 signal; single-exponential tail of the last outcome (tau, R2)
3  ``tail_model``   primary      the summed tails reproduce the streak curve (held out); seconds vs
                                 trials; kick scaling (response size, RPE); tail parts
4  ``behaviour``    primary      pre-cue level vs RT before / after removing the tail; how much RT
                                 the tail could move; tail vs Q for RT; which tail part goes with RT
5  ``carryover``    primary      stage 4's pre-cue RPE slopes: Q terciles within previous outcome
                                 and time since it; the pre-cue RPE slope with the tail (or lagged
                                 rewards and elapsed time) as covariates, with the identity; slopes
                                 of pre, post and change with the tail removed
6  ``sensitivity``  sensitivity  tail time constant (fixed tau tails in section 5); pre-cue window
                                 (-0.5..0, -2..0 s); streak definition (ends at no response); RT
                                 in the nuisance (section 5, beside)
7  ``supporting``   supporting   outcome response by the previous outcome; licks and ME as extra
                                 events; elapsed time vs disengagement; cue response by RT
                                 (traces). The fip_19 port (readiness, coupling, mediation, controls)
                                 and the trial-table comparison are in ``precue_state_supp.py``, which
                                 reads this module's written tables.

Inputs: the FIP asset (session records on the stored 20 Hz grid with bottom-camera ME), the ME table,
the S-4 trial table (version 2). Selection: the site rule per signal (``need_me=False``), regions
latNAcc, medNAcc, PL (+ ME as a signal, ``Settings.me_signal``). Trial inclusion of the fip_19 port
(responded, usable outcome and previous outcome, engaged part, RT >= 30 ms, >= 50 trials per session x
site) for the RT analyses; the impulse model uses every trial with a pre-cue level. Section 5 uses
stage 4's trial set (copied rules of ``outcome_coding.trial_set``: 111,805 trials, 251 sessions).

Averaging: session -> site -> mouse; Wilcoxon signed-rank over mice; mice positive. Model fits are
per mouse (rows of all its sites and sessions, demeaned within site x session, linear trial trend),
held out by session (5 folds, ``default_rng(0)`` permutation of the sorted sessions).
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

# one BLAS thread per process, so n_jobs worker processes use n_jobs cores (set before numpy loads)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

from shared import paths as _paths
from shared import behavior as bh
from shared import config as cfg  # noqa: E402
from shared import fip_sessions as fsn  # noqa: E402
from shared.impulse_basis import demean, folds, lsq, tent  # noqa: E402,F401  (moved to shared 2026-12-16)
from shared import signal as su  # noqa: E402
from shared import style as sty  # noqa: E402
from shared import task_model as tm  # noqa: E402
from shared import trial_model as trm  # noqa: E402
from shared import trial_table as s4  # noqa: E402
from shared.motion_energy import me_sessions  # noqa: E402
from shared.pairs import pair_filter  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402
from shared.sites import select_sites_with_me  # noqa: E402

__all__ = ["Settings", "LEGACY_M12", "LEGACY_LEFTOVERS", "SECTIONS", "load_records", "build_tables",
           "session_inputs", "impulse_fit", "run", "write", "main"]

NAME = "precue_state"
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = s4.TABLE_DIR
OUT_DIR = _paths.REORG
#: session records (precue_state_m12's cache, copied here; rebuilt if the key differs)
RECORDS_CACHE = os.path.join(_paths.REORG, "precue_state", "cache")

SIG_OF = {"latNAcc": "da", "medNAcc": "da", "PL": "ne", "ME": "me"}
LABEL = {"latNAcc": "DA (latNAcc)", "medNAcc": "DA (medNAcc)", "PL": "NE (PL)", "ME": "ME (bottom)"}
COLOR = {"latNAcc": sty.region_color["latNAcc"], "medNAcc": "#6f8fc9", "PL": sty.region_color["PL"],
         "ME": "#444444"}
REW, UNR, NOR = "#E69F00", "#999999", "#56B4E9"
TYPES = ["R", "U", "N"]
TCOL = {"R": REW, "U": UNR, "N": NOR}
TNAME = {"R": "rewarded", "U": "unrewarded", "N": "no response"}
ME_TRACE = "ME_bottom"

KNOTS = (5, 6, 7, 8.5, 10, 12.5, 15, 20, 27, 36, 50, 70, 100, 140, 200, 300)
KNOTS_N = (1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40)
KNOTS_L = (0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8.5, 10, 12.5, 15, 20, 27, 36, 50)
TAUS_RH = (0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32)


@dataclass(frozen=True)
class Settings:
    """Every analytic choice of stage 6. Defaults agreed 2026-12-10 (README, consolidation plan)."""
    # ---- selection, loading and the per-trial table (fip_19 port, precue_state_m12) ----
    selection: str = "sites"                 # "sites" (site rule per signal) or "pairs" (fip_19)
    regions: Tuple[str, ...] = ("latNAcc", "medNAcc", "PL")
    me_signal: bool = True                   # ME (bottom) as a signal: its pre-cue level per trial
    window: object = "stored"                # z-score window / grid of shared.fip_sessions
    fs: float = 20.0
    camera: str = "BottomCamera"
    me_norm: str = "floor_sd"
    onset_fs: float = 100.0
    min_sessions_per_animal: int = 3         # pair rule
    rt_floor_s: float = 0.030
    engage_window: int = 20
    engage_min_rate: float = 0.5
    me_lat_max_s: float = 1.0
    min_trials: int = 50                     # included trials per session (x site)
    baseline_win: Tuple[float, float] = (-1.0, 0.0)
    latency_win: Tuple[float, float] = (0.0, 1.5)
    cue_win: Tuple[float, float] = (0.0, 0.3)
    slow_rt_s: float = 0.3
    drop_poor_model_fit: bool = True
    poor_fit_scope: str = "model"            # "model": none of the fip_19 sections uses latents
    record_chunks: int = 5                   # chunks of the record cache (the old module's n_jobs)
    records_cache: Optional[str] = RECORDS_CACHE
    # ---- outcome events ----
    #: time of an unresponded trial's reward (auto water without a response): "reward_time"
    #: (m12_impulse) or "go_cue" (the leftovers cache)
    event_rule: str = "reward_time"
    me_float32: bool = False                 # the leftovers cache stored ME as float32
    # ---- impulse model ----
    knots: Tuple[float, ...] = KNOTS
    lmax: float = 300.0
    horizon_s: float = 600.0                 # events stored up to this lag (s)
    maxev: int = 80
    tau1: Tuple[float, float, int] = (1.0, 20.0, 16)
    tau2: Tuple[float, float, int] = (20.0, 600.0, 12)
    tau_exp1: Tuple[float, float, int] = (1.0, 600.0, 40)
    nfold: int = 5
    impulse_regions: Tuple[str, ...] = ("latNAcc", "PL", "medNAcc", "ME")
    # ---- streaks ----
    maxk: int = 6
    min_n: int = 5
    # ---- single-exponential tail of the last outcome (m12_reward_tail) ----
    tail_regions: Tuple[str, ...] = ("latNAcc", "PL", "ME")
    tail_bins: Tuple[float, ...] = (5, 6, 7, 8, 10, 13, 20, 60)
    min_bin: int = 20
    tail_taus: Tuple[float, float, int] = (0.5, 120.0, 60)
    tail_taus2: Tuple[float, float, int] = (0.5, 120.0, 24)
    resp_col: str = "early_0_0.5"
    resp_base: str = "baseline_preoutcome"
    detrend_win: int = 50
    # ---- seconds vs trials ----
    knots_n: Tuple[float, ...] = KNOTS_N
    nmax: float = 40.0
    tau_s: Tuple[float, float, int] = (1.0, 300.0, 24)
    tau_n: Tuple[float, float, int] = (0.3, 40.0, 24)
    s_bins: Tuple[float, ...] = (4.5, 7, 9, 12, 16, 22, 30, 45, 70)
    n_max_raw: int = 6
    min_cell: int = 10
    # ---- licks and ME as events ----
    knots_l: Tuple[float, ...] = KNOTS_L
    lmax_l: float = 60.0
    # ---- elapsed time ----
    none_s: float = 600.0
    knot_q: Tuple[float, ...] = (0, 0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.85, 0.93, 0.98)
    # ---- kick scaling ----
    kick_seed: int = 1
    nq: int = 5
    # ---- outcome response by the previous outcome ----
    prev_windows: Tuple[str, ...] = ("early_0_0.5", "rachel_0.33_1", "data_A", "late_0.5_2", "full_0_2")
    min_cell_prev: int = 5
    # ---- section 5 (stage 4's trial set and model) ----
    expectation: str = "RPE_earned"
    n_lags: int = 6
    s5_window: str = "full_0_2"
    s5_nuisance: Tuple[Tuple[str, Tuple[str, ...]], ...] = (("trial_frac", ("trial_frac",)),
                                                            ("rt+trial_frac", ("rt", "trial_frac")))
    s5_min_trials: int = 50
    s5_min_per_outcome: int = 1
    s5_min_cell: int = 20
    s5_min_rpe_sd: float = 0.05
    s5_q_bins: int = 3
    s5_dt_bins: Tuple[float, ...] = (4.5, 7, 10, 15, 30, 600)
    # ---- sensitivity ----
    fixed_taus: Tuple[float, ...] = (3.0, 6.6, 12.0, 20.0)
    pre_windows: Tuple[Tuple[float, float], ...] = ((-0.5, 0.0), (-2.0, 0.0))
    seed: int = 0

    def grid(self, name: str) -> np.ndarray:
        a, b, n = getattr(self, name)
        return np.geomspace(a, b, int(n))

    @property
    def nuis(self) -> Dict[str, Tuple[str, ...]]:
        return dict(self.s5_nuisance)


#: precue_state_m12 and m12_impulse / m12_streaks / m12_reward_tail / m12_tail_vs_q /
#: m12_tail_rt_power (they read the old module's site_trials.parquet; no ME signal)
LEGACY_M12 = Settings(me_signal=False, impulse_regions=("latNAcc", "PL", "medNAcc"),
                      tail_regions=("latNAcc", "PL"))
#: the leftovers scripts (m12_seconds_vs_trials, m12_impulse_events, m12_response_by_prev,
#: m12l2_*): events from the leftovers cache (go-cue rule, ME stored as float32)
LEGACY_LEFTOVERS = dataclasses.replace(LEGACY_M12, event_rule="go_cue", me_float32=True)

SECTIONS = {"raw": ("1", "primary"), "tail": ("2", "primary"), "tail_model": ("3", "primary"),
            "behaviour": ("4", "primary"), "carryover": ("5", "primary"), "sensitivity": ("6", "sensitivity"),
            "supporting": ("7", "supporting")}


def _wil(x):
    """Wilcoxon p of the finite values (NaN with < 2 or all zero)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return wilcoxon(x).pvalue if len(x) >= 2 and np.any(x != 0) else np.nan


def _pos(v):
    v = np.asarray(v, float)
    return f"{int((v > 0).sum())}/{int(np.isfinite(v).sum())}"


def _neg(v):
    v = np.asarray(v, float)
    return f"{int((v < 0).sum())}/{int(np.isfinite(v).sum())}"


# ======================================================================================
# trial types (readiness_vigor's functions via precue_state_m12, unchanged)
# ======================================================================================
# ``_flag`` and ``trial_outcomes`` moved unchanged to ``shared/switch.py`` (2026-12-17, I-9: stage 4 uses them too)
from shared.switch import _flag, trial_outcomes  # noqa: E402,F401


def engaged_through(responded, window=20, min_rate=0.5):
    """Position of the last trial of a session's engaged part (end of the last full ``window``-trial
    window with response rate >= ``min_rate``); -1 when there is none."""
    r = pd.Series(np.asarray(responded, float)).rolling(window, min_periods=window).mean()
    ok = np.flatnonzero(r.to_numpy() >= min_rate)
    return int(ok[-1]) if len(ok) else -1


# ======================================================================================
# selection and loading (precue_state_m12)
# ======================================================================================
def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def poor_model_fit_sessions(data_dir):
    """Sessions flagged ``poor_model_fit`` in the asset's ``df_sess_<subject>.csv`` (precue_state_m12:
    the string ``"true"``, every df_sess file)."""
    import glob
    flagged = set()
    for root in _roots(data_dir):
        for f in sorted(glob.glob(os.path.join(root, "df_sess_*.csv"))):
            d = pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit"))
            if "poor_model_fit" in d:
                flagged |= set(d.loc[d["poor_model_fit"].astype(str).str.lower() == "true", "ses_idx"])
    return sorted(flagged)


def poor_fit_sessions_s4(data_dir: str) -> set:
    """Sessions flagged ``poor_model_fit`` in any row of ``df_sess_*.csv`` (stage 4's rule; the
    same files as M-11's ``rpe_decoding.poor_fit_sessions`` but ``df_sess_agg.csv`` included,
    which carries no flag column)."""
    files = [os.path.join(data_dir, f) for f in sorted(os.listdir(data_dir))
             if f.startswith("df_sess_") and f.endswith(".csv")]
    tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit")) for f in files]
    tabs = [t for t in tabs if "poor_model_fit" in t]
    if not tabs:
        return set()
    d = pd.concat(tabs, ignore_index=True)
    flag = d.groupby("ses_idx")["poor_model_fit"].apply(lambda x: bool(x.fillna(False).astype(bool).any()))
    return set(flag.index[flag])


def select(table, me_ok, s: Settings, log):
    """The site rule per signal (``need_me=False``) or fip_19's pair rule. Returns ``(sites,
    load_rows, chans)``."""
    if s.selection == "sites":
        return select_sites_with_me(table, me_ok, None, None, need_me=False, regions=list(s.regions), log=log)
    kept, animals = pair_filter(table, s.min_sessions_per_animal)
    log.append(("same-side DA+NE pairs (session x side)", int(animals[["L", "R"]].sum().sum()), len(animals)))
    rows = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")],
                     ignore_index=True)
    sites = (rows.assign(region=rows["channel"].map(cfg.region_of),
                         site=[cfg.site_id(a, c) for a, c in zip(rows["subject_id"], rows["channel"])])
             .groupby(["site", "subject_id", "channel", "region"])["ses_idx"].nunique()
             .reset_index(name="n_sessions"))
    chans = {x: [d, n] for x, d, n in zip(kept["ses_idx"], kept["da"], kept["ne"])}
    return sites, rows[["ses_idx", "subject_id", "channel"]], chans


def _load_chunk(args):
    rows, roots, s, me_root, cache = args
    return fsn.load_sessions(rows, roots, fs=s.fs, window=s.window, me_root=me_root, camera=s.camera,
                             me_norm=s.me_norm, onset_fs=s.onset_fs, cache_path=cache, verbose=False)


def load_records(s: Settings, data_dir=DATA_DIR, me_root=ME_ROOT, n_jobs: int = 4):
    """Session table, selection and records (sorted by subject, session), with the log of N at each
    step. Records are read in ``s.record_chunks`` chunks (the cache files), ``n_jobs`` at a time."""
    log = []
    table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
    me_ok = me_sessions(me_root, s.camera) if me_root else []
    sites, load_rows, chans = select(table, me_ok, s, log)
    roots = _roots(data_dir)
    nc = s.record_chunks
    ses = sorted(load_rows["ses_idx"].unique())
    chunks = [load_rows[load_rows["ses_idx"].isin(ses[i::nc])] for i in range(nc)]
    jobs = [(c, roots, s, me_root,
             os.path.join(s.records_cache, f"precue_state_{nc}_{i}.pkl") if s.records_cache else None)
            for i, c in enumerate(chunks) if len(c)]
    with ProcessPoolExecutor(max(1, min(n_jobs, len(jobs)))) as ex:
        recs = [r for part in ex.map(_load_chunk, jobs) for r in part]
    recs.sort(key=lambda r: (str(r["subject_id"]), r["ses_idx"]))
    log.append(("sessions read", len(recs), len({r["subject_id"] for r in recs})))
    me = [r for r in recs if r["me_status"] == "ok"]
    log.append(("  with usable bottom-camera ME", len(me), len({r["subject_id"] for r in me})))
    flagged = set(poor_model_fit_sessions(data_dir)) if s.drop_poor_model_fit else set()
    hit = [r for r in recs if r["ses_idx"] in flagged]
    log.append((f"poor_model_fit sessions among those read: {', '.join(r['ses_idx'] for r in hit) or 'none'}",
                len(hit), len({r["subject_id"] for r in hit})))
    if s.poor_fit_scope == "all":
        recs = [r for r in recs if r["ses_idx"] not in flagged]
        log.append(("after dropping poor_model_fit sessions (all sections)", len(recs),
                    len({r["subject_id"] for r in recs})))
    else:
        log.append(("poor_model_fit: the fip_19 sections use no model latents, nothing dropped here", len(recs),
                    len({r["subject_id"] for r in recs})))
    return dict(table=table, sites=sites, load_rows=load_rows, chans=chans, recs=recs,
                log=pd.DataFrame(log, columns=["step", "N", "animals"]))


# ======================================================================================
# per-trial tables (precue_state_m12 section 2, plus ME as a signal)
# ======================================================================================
def session_trials(rec, channels, s: Settings):
    """One session: ``(trials, signals)`` (precue_state_m12). ``signals``: one row per trial x
    channel with ``pre``, ``peak``, ``lat``, ``cue``; with ``s.me_signal`` also the ME row
    (``region`` ME, ``pre`` = pre-cue ME) on sessions with usable ME."""
    raw = pd.read_parquet(os.path.join(rec["path"], "df_trials.parquet"))
    raw["reward_before_choice"] = ((raw["reward_time_in_session"] < raw["choice_time_in_session"])
                                   & ~raw["extra_reward"].astype(bool))
    assert raw["trial"].is_monotonic_increasing and \
        (raw["trial"].to_numpy() == rec["trials"]["trial"].to_numpy()).all()
    out = trial_outcomes(raw).reset_index()
    cue = out["go_cue_time"].to_numpy()
    t0 = rec["t0"]
    sig_rows = []
    for ch in channels:
        pair = tm.as_pair(rec, {"da": ch, "ne": ch})
        meas = tm.trial_measures(pair, {}, s.baseline_win, s.latency_win)
        z = su.zscore(pair["da"])
        pre = meas["da_pre"].to_numpy()
        sig_rows.append(pd.DataFrame(dict(
            trial=out["trial"].to_numpy(), channel=ch, region=cfg.region_of(ch),
            site=cfg.site_id(rec["subject_id"], ch), pre=pre,
            peak=meas["da_peak"].to_numpy(), lat=meas["da_lat"].to_numpy(),
            cue=su.window_mean_grid(z, t0, s.fs, cue, *s.cue_win) - pre)))
    out["rt"] = np.where(out["responded"], raw["response_time"].to_numpy(float), np.nan)
    out["log_rt"] = np.log(out["rt"].where(out["rt"] > 0))
    has_me = rec["me_status"] == "ok"
    if has_me:
        on = np.sort(np.asarray(rec["me_onsets"]))
        i = np.searchsorted(on, cue, side="right")
        nxt = np.where(i < len(on), on[np.minimum(i, len(on) - 1)] - cue, np.nan)
        out["me_lat"] = np.where(nxt <= s.me_lat_max_s, nxt, np.nan)
        out["me_before"] = (np.searchsorted(on, cue, side="left")
                            - np.searchsorted(on, cue + s.baseline_win[0], side="left")) > 0
    else:
        out["me_lat"], out["me_before"] = np.nan, False
    out["log_me_lat"] = np.log(out["me_lat"])
    lk = rec["licks"]
    out["lick_before"] = (np.searchsorted(lk, cue, side="left")
                          - np.searchsorted(lk, cue + s.baseline_win[0], side="left")) > 0
    last = engaged_through(out["responded"].to_numpy(), s.engage_window, s.engage_min_rate)
    out["engaged"] = np.arange(len(out)) <= last
    out["subject"], out["session"] = str(rec["subject_id"]), rec["ses_idx"]
    out["has_me"] = has_me
    out["me_pre"] = (su.window_mean_grid(np.asarray(rec["me"], float), t0, s.fs, cue, *s.baseline_win)
                     if has_me else np.nan)
    outcome_t = np.where(out["responded"], raw["reward_outcome_time_in_session"].to_numpy(float), np.nan)
    last_outcome = pd.Series(outcome_t).ffill().shift(1).to_numpy()
    out["since_outcome"] = cue - last_outcome
    out["log_since_outcome"] = np.log(np.where(out["since_outcome"] > 0, out["since_outcome"], np.nan))
    out["prev_responded"] = np.r_[False, out["responded"].to_numpy()[:-1]]
    if s.me_signal and has_me:
        sig_rows.append(pd.DataFrame(dict(
            trial=out["trial"].to_numpy(), channel=ME_TRACE, region="ME",
            site=f"{rec['subject_id']}|{ME_TRACE}", pre=out["me_pre"].to_numpy(float),
            peak=np.nan, lat=np.nan, cue=np.nan)))
    sig = pd.concat(sig_rows, ignore_index=True)
    sig.insert(0, "session", rec["ses_idx"])
    sig.insert(0, "subject", str(rec["subject_id"]))
    return out, sig


def build_tables(recs, chans, s: Settings, joint=False):
    """All sessions' trial tables with fip_19's inclusion (precue_state_m12.build_tables). Returns
    ``(trials, site_trials, counts)``; ``site_trials['include']`` is the per-site inclusion
    (>= ``min_trials`` per session x site)."""
    parts = [session_trials(r, chans[r["ses_idx"]], s) for r in recs]
    table = pd.concat([p[0] for p in parts], ignore_index=True)
    sig = pd.concat([p[1] for p in parts], ignore_index=True)
    joint_ok = None
    if joint:
        pre_wide = sig.pivot_table(index=["session", "trial"], columns="channel", values="pre",
                                   aggfunc="first", dropna=False)
        all_pre = pre_wide.reindex(pd.MultiIndex.from_arrays([table["session"], table["trial"]])).notna()
        joint_ok = np.array([all_pre.iloc[i][chans[x]].all() for i, x in enumerate(table["session"])])
    steps = [("all trials", np.ones(len(table), bool)),
             ("responded", table["responded"].to_numpy()),
             ("outcome usable", ~table["outcome_unusable"].to_numpy()),
             ("previous outcome usable", ~table["after_unusable"].to_numpy()),
             ("engaged", table["engaged"].to_numpy()),
             (f"RT ≥ {s.rt_floor_s * 1e3:.0f} ms", (table["rt"] >= s.rt_floor_s).to_numpy())]
    if joint:
        steps.append(("pre-cue DA and NE", joint_ok))
    keep = np.ones(len(table), bool)
    rows = []
    for name, m in steps:
        keep &= m
        rows.append({"step": name, "trials": int(keep.sum()), "sessions": table.loc[keep, "session"].nunique(),
                     "animals": table.loc[keep, "subject"].nunique()})
    beh = keep.copy()
    table["include"] = keep
    n_ok = table[table["include"]].groupby("session").size()
    table.loc[~table["session"].isin(n_ok.index[n_ok >= s.min_trials]), "include"] = False
    rows.append({"step": f"session ≥ {s.min_trials} trials", "trials": int(table["include"].sum()),
                 "sessions": table.loc[table["include"], "session"].nunique(),
                 "animals": table.loc[table["include"], "subject"].nunique()})
    cols = ["session", "trial", "go_cue_time", "responded", "rewarded", "rt", "log_rt", "me_lat",
            "log_me_lat", "me_before", "has_me", "me_pre", "since_outcome", "log_since_outcome",
            "prev_responded"]
    site = sig.merge(table[cols].assign(_beh=beh), on=["session", "trial"], how="left", validate="many_to_one")
    site["include"] = site["_beh"].to_numpy() & site["pre"].notna().to_numpy()
    n_site = site[site["include"]].groupby(["session", "site"]).size()
    good = set(n_site.index[n_site >= s.min_trials])
    site["include"] = site["include"].to_numpy() & np.array(
        [(a, b) in good for a, b in zip(site["session"], site["site"])], bool)
    site = site.drop(columns="_beh")
    for region in list(s.regions) + (["ME"] if s.me_signal else []):
        g = site[site["region"] == region]
        if g.empty:
            continue
        gi = g[g["include"]]
        rows.append({"step": f"{region}: pre-cue level, session x site ≥ {s.min_trials} trials",
                     "trials": len(gi), "sessions": gi["session"].nunique(), "animals": gi["subject"].nunique(),
                     "sites": gi["site"].nunique()})
    return table, site, pd.DataFrame(rows, columns=["step", "trials", "sessions", "animals", "sites"])


def s4_signals(signals: pd.DataFrame) -> pd.DataFrame:
    """S-4 signal rows of the FIP channels and the bottom-camera ME; ME's site is
    ``<subject>|ME_bottom`` (as stage 4)."""
    sg = signals[(signals["region"] != "ME") | (signals["signal"] == ME_TRACE)].copy()
    me = sg["region"] == "ME"
    sg.loc[me, "site"] = sg.loc[me, "subject"].astype(str) + "|" + ME_TRACE
    return sg


# ======================================================================================
# per-session inputs: outcome events, licks, ME, streaks, Q (m12_impulse.session_events,
# m12_leftovers_cache.one, m12_streaks.streaks, m12_tail_vs_q.load)
# ======================================================================================
def rachel_streaks(raw: pd.DataFrame) -> pd.DataFrame:
    """Rachel's streak (``num_reward_past`` of the previous trial, ``enrich_df_trials``) and the
    streak that ends at a no-response trial (``streak_resp``), per trial (m12_streaks.streaks)."""
    from rachel_analysis_utils.analysis_utils import enrich_df_trials
    t = enrich_df_trials(raw.sort_values("trial").reset_index(drop=True))
    out = pd.DataFrame(dict(trial=t.trial.to_numpy()))
    out["streak"] = t.num_reward_past.shift(1).to_numpy()
    resp = (t.animal_response < 2).to_numpy()
    rew = bh.reward_delivered(t)            # water delivered (review H-1)
    k = np.full(len(t), np.nan)
    run = 0
    for i in range(len(t)):
        if not resp[i]:
            run = 0
            k[i] = np.nan
            continue
        if run != 0 and np.sign(run) == (1 if rew[i] else -1):
            run += np.sign(run)
        else:
            run = 1 if rew[i] else -1
        k[i] = run
    out["streak_resp"] = np.r_[np.nan, k[:-1]]
    return out


def session_inputs(rec, s: Settings) -> dict:
    """One session's outcome events (``ev_t``, ``ev_c``: 0 R = earned or extra reward, at the outcome
    time; 1 U = responded unrewarded, at the outcome time; 2 N = no response, at the go cue, or at
    the reward time when rewarded and ``s.event_rule == "reward_time"``), S-4 v2 licks (40 ms
    refractory, choice licks kept), bottom-camera ME on the record's grid, and per-trial streaks
    and Q (``table``)."""
    raw = pd.read_parquet(os.path.join(rec["path"], "df_trials.parquet")).sort_values("trial").reset_index(drop=True)
    t = s4.trial_flags(raw)
    cue = t.go_cue.to_numpy(float)
    resp = (raw.animal_response < 2).to_numpy()
    rew = bh.reward_delivered(raw)            # water delivered (review H-1)
    out_t = raw.reward_outcome_time_in_session.to_numpy(float)
    if s.event_rule == "reward_time":
        rt = raw.reward_time_in_session.to_numpy(float) if "reward_time_in_session" in raw else np.full(len(raw), np.nan)
        ev_t = np.where(resp, out_t, np.where(rew & np.isfinite(rt), rt, cue))
    elif s.event_rule == "go_cue":
        ev_t = np.where(resp, out_t, cue)
    else:
        raise ValueError(f"event_rule {s.event_rule!r}")
    ev_c = np.where(rew, 0, np.where(resp, 1, 2))
    le = rec["lick_events"].sort_values("timestamps", kind="stable")
    lt = le["timestamps"].to_numpy(float)
    out = dict(session=rec["ses_idx"], subject=str(rec["subject_id"]), trial=t.trial.to_numpy(), go_cue=cue,
               ev_t=ev_t, ev_c=ev_c, outcome=t.outcome.to_numpy(float),
               licks=s4.kept_licks(lt, raw), n_licks_raw=len(lt))       # the one lick rule (review L-1)
    if rec["me_status"] == "ok":
        me = np.asarray(rec["me"])
        out.update(me=(me.astype(np.float32) if s.me_float32 else me).astype(float), t0=float(rec["t0"]),
                   fs=float(rec["fs"]))
    tab = rachel_streaks(raw)
    for c in ("Q_left", "Q_right", "Q_sum", "Q_chosen", "Q_Delta"):
        tab[c] = raw[c].to_numpy(float) if c in raw else np.nan
    tab.insert(0, "session", rec["ses_idx"])
    out["table"] = tab
    return out


def _inputs_job(args):
    rec, s = args
    return session_inputs(rec, s)


def all_inputs(recs, s: Settings, n_jobs: int = 4) -> Dict[str, dict]:
    """:func:`session_inputs` for every record ({session: inputs})."""
    slim = [{k: r[k] for k in ("ses_idx", "subject_id", "path", "trials", "lick_events", "me_status", "me", "t0", "fs")}
            for r in recs]
    res = _pool(_inputs_job, [(r, s) for r in slim], n_jobs)
    return {r["session"]: r for r in res}


# ======================================================================================
# the impulse model's primitives (m12_leftovers_common; m12_impulse's are the same operations)
# ======================================================================================
def events(inp: dict, s: Settings, ref_times=None):
    """Past-event matrices of every trial of a session (trials x ``maxev``, most recent first).

    Reference T_i = go cue - 0.5 s (the pre-cue window's centre) or ``ref_times``; events of earlier
    trials before go cue - 1 s and up to ``horizon_s`` back. Returns ``trial, Ls (lag s), Ln (trials
    back), C (type), P (type of the event before)``; missing entries NaN / -1."""
    cue, ev_t, ev_c = inp["go_cue"], inp["ev_t"], inp["ev_c"]
    n, E = len(cue), s.maxev
    prev = np.r_[-1, ev_c[:-1]]
    T = cue - 0.5 if ref_times is None else np.asarray(ref_times, float)
    Ls = np.full((n, E), np.nan)
    Ln = np.full((n, E), np.nan)
    C = np.full((n, E), -1, int)
    P = np.full((n, E), -1, int)
    for i in range(n):
        if not np.isfinite(T[i]):
            continue
        j = np.arange(i)[::-1][:E]
        lag = T[i] - ev_t[j]
        ok = (ev_t[j] < cue[i] - 1.0) & (lag <= s.horizon_s) & np.isfinite(lag)
        k = ok.sum()
        Ls[i, :k], Ln[i, :k], C[i, :k], P[i, :k] = lag[ok], (i - j)[ok], ev_c[j][ok], prev[j][ok]
    return inp["trial"], Ls, Ln, C, P


def fir_block(lag, C, knots, lmax):
    """Types x knots columns: sum over past events of a tent basis in ``lag`` (events with lag <= lmax)."""
    W = tent(np.where(lag <= lmax, lag, np.nan), knots)
    return np.concatenate([(W * (C == c)[..., None]).sum(1) for c in range(3)], 1)


def exp_block(lag, C, tau, lmax=np.inf):
    e = np.nan_to_num(np.exp(-np.where(lag <= lmax, lag, np.nan) / tau))
    return np.column_stack([(e * (C == c)).sum(1) for c in range(3)])


def cv_r2(X, y, fold, trend=None, nfold=5):
    """Held-out R2 of a demeaned design (trend appended if given). Returns (r2, held-out prediction)."""
    A = X if trend is None else np.column_stack([X, trend])
    p = np.full(len(y), np.nan)
    for f in range(nfold):
        tr, te = fold != f, fold == f
        if te.sum() == 0:
            continue
        p[te] = A[te] @ lsq(A[tr], y[tr])
    return 1 - ((y - p) ** 2).sum() / (y ** 2).sum(), p


def all_events(inputs: Dict[str, dict], s: Settings, sessions=None, ref_fn=None):
    """{session: events(...)}; ``ref_fn(inp)`` gives reference times (default: go cue - 0.5 s)."""
    sessions = sorted(inputs) if sessions is None else sessions
    return {x: events(inputs[x], s, None if ref_fn is None else ref_fn(inputs[x])) for x in sessions}


def stack_rows(d, mats, key="session"):
    """Event matrices aligned to the rows of ``d`` (columns ``session, trial``)."""
    parts = {k: [] for k in ("Ls", "Ln", "C", "P")}
    idx = np.empty(len(d), int)
    offs, off = {}, 0
    for x in pd.unique(d[key]):
        tr = mats[x][0]
        offs[x] = (off, dict(zip(tr, range(len(tr)))))
        for k, m in zip(("Ls", "Ln", "C", "P"), mats[x][1:]):
            parts[k].append(m)
        off += len(tr)
    full = {k: np.concatenate(v) for k, v in parts.items()}
    for i, (x, t) in enumerate(zip(d[key].to_numpy(), d.trial.to_numpy())):
        o, m = offs[x]
        idx[i] = o + m[t]
    return {k: v[idx] for k, v in full.items()}


def _pool(fn, jobs, n_jobs):
    if n_jobs <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(n_jobs) as ex:
        return list(ex.map(fn, jobs))


# ======================================================================================
# section 2: the impulse model (m12_impulse)
# ======================================================================================
def build_design(L, C, P, s: Settings):
    """Regressor blocks: fir (types x knots), last_only, fir_hist, and exp sums per tau (m12_impulse)."""
    knots = np.asarray(s.knots, float)
    W = tent(L, knots)
    X = {"fir": np.concatenate([(W * (C == c)[..., None]).sum(1) for c in range(3)], 1)}
    first = np.zeros_like(C, bool)
    first[:, 0] = C[:, 0] >= 0
    X["last_only"] = np.concatenate([(W * ((C == c) & first)[..., None]).sum(1) for c in range(3)], 1)
    hist = []
    for c in (0, 1):
        for after_r in (True, False):
            m = (C == c) & ((P == 0) if after_r else (P != 0))
            hist.append((W * m[..., None]).sum(1))
    hist.append((W * (C == 2)[..., None]).sum(1))
    X["fir_hist"] = np.concatenate(hist, 1)
    taus = np.unique(np.r_[s.grid("tau1"), s.grid("tau2"), s.grid("tau_exp1")])
    E = {}
    for tau in taus:
        e = np.nan_to_num(np.exp(-L / tau))
        E[tau] = np.column_stack([(e * (C == c)).sum(1) for c in range(3)])
    return X, E


def impulse_mouse(args):
    """All impulse models for one mouse x region (m12_impulse.fit_mouse). Returns kernels, held-out
    R2, time constants, per-trial held-out predictions, and the fir kernel of every training fold
    (without the trend) with the fold of each session."""
    reg, subj, d, M, s = args
    rng = np.random.default_rng(0)
    knots = np.asarray(s.knots, float)
    nk = len(knots)
    L = np.where(M["Ls"] <= s.lmax, M["Ls"], np.nan)
    X, E = build_design(L, M["C"], M["P"], s)
    codes, uniq = pd.factorize(d.ss)
    ng = len(uniq)
    trial_dm = demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    y = demean(d.pre.to_numpy(), codes, ng)[:, 0]
    Xd = {k: np.column_stack([demean(v, codes, ng), trial_dm]) for k, v in X.items()}
    Ed = {k: demean(v, codes, ng) for k, v in E.items()}
    sessions = d.session.unique()
    fold_of = dict(zip(sessions, rng.permutation(len(sessions)) % s.nfold))
    fold = d.session.map(fold_of).to_numpy()
    T1, T2, TE = s.grid("tau1"), s.grid("tau2"), s.grid("tau_exp1")

    def exp1_fit(tr):
        best = None
        for tau in TE:
            A = np.column_stack([Ed[tau][tr], trial_dm[tr]])
            b = lsq(A, y[tr])
            ss_ = ((y[tr] - A @ b) ** 2).sum()
            if best is None or ss_ < best[0]:
                best = (ss_, tau, b)
        return best

    def exp2_fit(tr):
        best = None
        for t1 in T1:
            for t2 in T2:
                A = np.column_stack([Ed[t1][tr], Ed[t2][tr], trial_dm[tr]])
                b = lsq(A, y[tr])
                ss_ = ((y[tr] - A @ b) ** 2).sum()
                if best is None or ss_ < best[0]:
                    best = (ss_, t1, t2, b)
        return best

    pred = {m: np.full(len(y), np.nan) for m in ["fir", "last_only", "fir_hist", "exp1", "exp2"]}
    fold_ker = {}
    for f in range(s.nfold):
        tr, te = fold != f, fold == f
        if te.sum() == 0:
            continue
        for m in ["fir", "last_only", "fir_hist"]:
            b = lsq(Xd[m][tr], y[tr])
            # m12_impulse's comment says "trend left out of the prediction", but the next line adds it
            # back: the held-out prediction includes the trend part (kept for equivalence)
            pred[m][te] = Xd[m][te][:, :-1] @ b[:-1]
            pred[m][te] += trial_dm[te] * b[-1]
            if m == "fir":
                fold_ker[f] = b[:-1]
        _, tau, b = exp1_fit(tr)
        pred["exp1"][te] = np.column_stack([Ed[tau][te], trial_dm[te]]) @ b
        _, t1, t2, b = exp2_fit(tr)
        pred["exp2"][te] = np.column_stack([Ed[t1][te], Ed[t2][te], trial_dm[te]]) @ b
    ss = (y ** 2).sum()
    cv = [dict(region=reg, subject=subj, model=m, cv_r2=1 - ((y - p) ** 2).sum() / ss) for m, p in pred.items()]
    pt = np.full(len(y), np.nan)
    for f in range(s.nfold):
        tr, te = fold != f, fold == f
        b = lsq(trial_dm[tr, None], y[tr])
        pt[te] = trial_dm[te] * b[0]
    cv.append(dict(region=reg, subject=subj, model="trend only", cv_r2=1 - ((y - pt) ** 2).sum() / ss))
    b = lsq(Xd["fir"], y)
    kern = [dict(region=reg, subject=subj, model="fir", type=TYPES[c], lag=knots[k], h=b[c * nk + k])
            for c in range(3) for k in range(nk)]
    bh = lsq(Xd["fir_hist"], y)
    names = ["R after R", "R after not-R", "U after R", "U after not-R", "N"]
    kern += [dict(region=reg, subject=subj, model="fir_hist", type=names[c], lag=knots[k], h=bh[c * nk + k])
             for c in range(5) for k in range(nk)]
    s1, tau, b1 = exp1_fit(np.ones(len(y), bool))
    s2, t1, t2, b2 = exp2_fit(np.ones(len(y), bool))
    taus = dict(region=reg, subject=subj, n=len(y), site_sessions=ng, sessions=len(sessions),
                exp1_tau=tau, exp2_tau1=t1, exp2_tau2=t2,
                **{f"exp1_a_{TYPES[c]}": b1[c] for c in range(3)},
                **{f"exp2_a1_{TYPES[c]}": b2[c] for c in range(3)},
                **{f"exp2_a2_{TYPES[c]}": b2[3 + c] for c in range(3)},
                trend_per_100_trials=b2[-1] * 100)
    for c, ty in enumerate(TYPES):
        h = b[c * nk:(c + 1) * nk]
        try:
            p1, _ = curve_fit(lambda t, a, ta: a * np.exp(-t / ta), knots, h, p0=[h[0] * 2, 8],
                              bounds=([-20, 0.5], [20, 1000]))
            taus[f"kernel_{ty}_exp1_a"], taus[f"kernel_{ty}_exp1_tau"] = p1
        except Exception:
            pass
        try:
            p2, _ = curve_fit(lambda t, a1, ta1, a2, ta2: a1 * np.exp(-t / ta1) + a2 * np.exp(-t / ta2), knots, h,
                              p0=[h[0] * 2, 5, h[0] / 2, 60], bounds=([-20, 0.5, -20, 15], [20, 15, 20, 2000]))
            taus.update({f"kernel_{ty}_exp2_a1": p2[0], f"kernel_{ty}_exp2_tau1": p2[1],
                         f"kernel_{ty}_exp2_a2": p2[2], f"kernel_{ty}_exp2_tau2": p2[3]})
        except Exception:
            pass
    preds = d[["subject", "session", "site", "trial", "streak", "streak_resp"]].copy()
    preds["region"] = reg
    preds["obs"] = y
    for m, p in pred.items():
        preds[f"pred_{m}"] = p
    return kern, cv, taus, preds, dict(region=reg, subject=subj, fold_ker=fold_ker, fold_of=fold_of, full=b[:-1])


def impulse_rows(site_trials: pd.DataFrame, inputs: Dict[str, dict], s: Settings, regions=None,
                 pre_col: str = "pre") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Rows of the impulse model: every site-trial of ``regions`` with a pre-cue level, with the
    streaks. Returns ``(rows, counts)``."""
    regions = list(s.impulse_regions if regions is None else regions)
    d = site_trials[["subject", "session", "trial", "region", "site", pre_col]].rename(columns={pre_col: "pre"})
    n0 = len(d)
    d = d[d.region.isin(regions) & np.isfinite(d.pre)].copy()
    n1 = len(d)
    st_ = pd.concat([inputs[x]["table"][["session", "trial", "streak", "streak_resp"]]
                     for x in sorted(d.session.unique())])
    d = d.merge(st_, on=["session", "trial"], how="inner")
    d["ss"] = d.site + "|" + d.session
    rows = [dict(step="site-trials in site_trials", n=n0), dict(step="impulse regions, with a pre-cue level", n=n1),
            dict(step="matched to the asset's trials", n=len(d))]
    for reg in regions:
        x = d[d.region == reg]
        rows.append(dict(step=f"  {LABEL[reg]}: site-trials / site-sessions / mice",
                         n=f"{len(x)} / {x.ss.nunique()} / {x.subject.nunique()}"))
    return d, pd.DataFrame(rows)


def impulse_fit(d: pd.DataFrame, mats: dict, s: Settings, n_jobs: int = 4) -> dict:
    """:func:`impulse_mouse` for every region x mouse of ``d`` (rows of :func:`impulse_rows`)."""
    jobs = []
    for (reg, subj), g in d.groupby(["region", "subject"]):
        g = g.sort_values(["session", "site", "trial"]).reset_index(drop=True)
        jobs.append((reg, subj, g, stack_rows(g, mats), s))
    out = _pool(impulse_mouse, jobs, n_jobs)
    return dict(kernels=pd.DataFrame([r for o in out for r in o[0]]), cv=pd.DataFrame([r for o in out for r in o[1]]),
                taus=pd.DataFrame([o[2] for o in out]), preds=pd.concat([o[3] for o in out], ignore_index=True),
                folds={(o[4]["region"], o[4]["subject"]): o[4] for o in out})


def impulse_summary(K, CV, T, PR, s: Settings) -> dict:
    """m12_impulse.summarize: held-out R2 per model (median, and mean beside), time constants (median
    and mean over mice), the streak curve observed vs held-out predicted, and the slope of the observed
    on the predicted streak curve per mouse."""
    cw = CV.pivot_table(index=["region", "subject"], columns="model", values="cv_r2").reset_index()
    rows = []
    for reg, g in cw.groupby("region"):
        for m in ["trend only", "last_only", "exp1", "exp2", "fir", "fir_hist"]:
            r = dict(region=reg, model=m, cv_r2_median=g[m].median(), cv_r2_mean=g[m].mean(), mice=len(g))
            if m != "fir":
                dlt = g["fir"] - g[m]
                r.update(fir_better_mice=int((dlt > 0).sum()), p_vs_fir=wilcoxon(dlt).pvalue if len(g) > 1 else np.nan)
            rows.append(r)
    cvs = pd.DataFrame(rows)
    cols = [c for c in T.columns if c not in ("region", "subject")]
    ts = T.groupby("region")[cols].median().T
    ts_mean = T.groupby("region")[cols].mean().T
    x = PR[PR.streak.abs().le(s.maxk)]
    rows = []
    for m in ["obs", "pred_fir", "pred_last_only", "pred_exp1", "pred_exp2", "pred_fir_hist"]:
        g = x.groupby(["region", "subject", "streak"])[m].agg(["mean", "size"]).reset_index()
        g = g[g["size"] >= s.min_n]
        g["series"] = m
        rows.append(g)
    S = pd.concat(rows)
    w = S.pivot_table(index=["region", "subject", "streak"], columns="series", values="mean").reset_index()
    res = []
    for (reg, k), g in w.groupby(["region", "streak"]):
        r = dict(region=reg, streak=k, mice=len(g), obs=g.obs.mean())
        for m in ["pred_fir", "pred_last_only", "pred_exp1", "pred_exp2", "pred_fir_hist"]:
            dd = g.obs - g[m]
            r[m] = g[m].mean()
            r[f"resid_{m}"] = dd.mean()
            r[f"p_{m}"] = wilcoxon(dd).pvalue if len(g) > 1 and np.any(dd != 0) else np.nan
        res.append(r)
    res = pd.DataFrame(res)
    sl = []
    for (reg, subj), g in w.groupby(["region", "subject"]):
        for m in ["pred_fir", "pred_last_only", "pred_exp2"]:
            ok = g[[m, "obs"]].dropna()
            if len(ok) >= 5:
                sl.append(dict(region=reg, subject=subj, model=m, slope=np.polyfit(ok[m], ok.obs, 1)[0],
                               r=np.corrcoef(ok[m], ok.obs)[0, 1]))
    sl = pd.DataFrame(sl)
    sls = sl.groupby(["region", "model"])[["slope", "r"]].agg(["median", "mean"])
    sls.columns = [f"{a}_{b}" for a, b in sls.columns]
    return dict(impulse_cv_summary=cvs, impulse_taus_summary=ts.reset_index(names="quantity"),
                impulse_taus_mean=ts_mean.reset_index(names="quantity"), streak_obs_vs_pred_per_mouse=S,
                streak_obs_vs_pred_summary=res, streak_slope_per_mouse=sl,
                streak_slope_summary=sls.reset_index())


def fold_tails(fit: dict, d: pd.DataFrame, mats_ref: dict, s: Settings, col: str = "tail") -> pd.Series:
    """Held-out tail of each row of ``d`` (``region, subject, session, trial``): the fir block at the
    reference times of ``mats_ref`` (events, raw, not demeaned) times the kernel fitted without that
    row's session (m12_response_by_prev). NaN where the mouse x region has no fit."""
    out = pd.Series(np.nan, index=d.index, name=col)
    knots = np.asarray(s.knots, float)
    for (reg, subj), x in d.groupby(["region", "subject"]):
        f = fit["folds"].get((reg, subj))
        if f is None:
            continue
        for ses, ix in x.groupby("session").indices.items():
            if ses not in mats_ref or ses not in f["fold_of"]:
                continue
            trial_s, Ls, Ln, C, P = mats_ref[ses]
            pos = pd.Series(np.arange(len(trial_s)), index=trial_s).reindex(x.trial.to_numpy()[ix]).to_numpy()
            ok = np.isfinite(pos)
            v = np.full(len(ix), np.nan)
            p = pos[ok].astype(int)
            v[ok] = fir_block(Ls[p], C[p], knots, s.lmax) @ f["fold_ker"][f["fold_of"][ses]]
            out.loc[x.index[ix]] = v
    return out


# ======================================================================================
# section 1: raw — streak curves (m12_streaks)
# ======================================================================================
def streak_means(site_trials: pd.DataFrame, inputs: Dict[str, dict], s: Settings, regions=None) -> dict:
    """Pre-cue level by Rachel's streak (and by the streak that ends at no response), all trials with a
    pre-cue level and the included trials: mouse means per streak value (>= ``min_n`` trials), and
    the site-session Spearman rho of streak and pre-cue level (m12_streaks.main)."""
    regions = list(s.impulse_regions if regions is None else regions)
    d = site_trials[["subject", "session", "trial", "region", "site", "pre", "include"]]
    d = d[d.region.isin(regions)]
    st_ = pd.concat([inputs[x]["table"][["session", "trial", "streak", "streak_resp"]] for x in sorted(d.session.unique())])
    d = d.merge(st_, on=["session", "trial"], how="left")
    counts = []
    for reg in regions:
        x = d[d.region == reg]
        for sub, m in [("all", np.isfinite(x.pre)), ("include", x.include & np.isfinite(x.pre))]:
            y = x[m]
            counts.append(dict(region=reg, trials=sub, site_trials=len(y), with_streak=int(y.streak.notna().sum()),
                               in_range=int(y.streak.abs().le(s.maxk).sum()),
                               site_sessions=(y.site + y.session).nunique(), mice=y.subject.nunique()))
    rows, rho = [], []
    for sub in ("all", "include"):
        for col in ("streak", "streak_resp"):
            x = d[np.isfinite(d.pre) & d[col].abs().le(s.maxk) & (d.include if sub == "include" else True)]
            m = x.groupby(["region", "subject", col]).pre.agg(["mean", "size"]).reset_index()
            m = m[m["size"] >= s.min_n].rename(columns={col: "k"})
            m["trials"], m["streak_def"] = sub, col
            rows.append(m)
            for (reg, site, ses), g in x.groupby(["region", "site", "session"]):
                if g[col].nunique() >= 4 and len(g) >= 50:
                    r, p = spearmanr(g[col], g.pre)
                    rho.append(dict(region=reg, site=site, session=ses, trials=sub, streak_def=col, rho=r, p=p,
                                    n=len(g), subject=g.subject.iloc[0]))
    M = pd.concat(rows)
    R = pd.DataFrame(rho)
    rs = (R.groupby(["region", "trials", "streak_def"])
          .agg(site_sessions=("rho", "size"), median_rho=("rho", "median"),
               sig_pos=("p", lambda p: int(((p < 0.05) & (R.loc[p.index, "rho"] > 0)).sum())),
               sig_neg=("p", lambda p: int(((p < 0.05) & (R.loc[p.index, "rho"] < 0)).sum()))).reset_index())
    mouse_rho = R.groupby(["region", "trials", "streak_def", "subject"]).rho.mean().reset_index()
    rs = rs.merge(mouse_rho.groupby(["region", "trials", "streak_def"]).rho
                  .agg(mouse_mean_rho="mean", mice="size", mice_pos=lambda v: int((v > 0).sum()),
                       p_mice=lambda v: wilcoxon(v).pvalue if len(v) > 1 else np.nan).reset_index())
    return dict(streak_counts=pd.DataFrame(counts), streak_means_per_mouse=M, streak_site_session_rho=R,
                streak_rho_summary=rs)


# ======================================================================================
# sections 1, 2, 4: the last outcome's tail in seconds (m12_reward_tail)
# ======================================================================================
def tail_rows(site_trials: pd.DataFrame, trials4: pd.DataFrame, signals4: pd.DataFrame, s: Settings,
              regions=None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """m12_reward_tail.load: included site-trials of ``regions`` whose previous trial was responded,
    with dt1 / dt2 (go cue - the outcome one / two trials back), the previous outcome (R, U), the
    two-back reward (R2) and the previous outcome's response size (S-4 ``resp_col - resp_base`` at
    the same site), centred within site x previous outcome."""
    regions = list(s.tail_regions if regions is None else regions)
    d = site_trials
    n0 = len(d)
    d = d[d.include & d.region.isin(regions)].copy()
    n1 = len(d)
    t = trials4[["ses_idx", "trial", "go_cue", "outcome", "responded", "rewarded"]].sort_values(["ses_idx", "trial"])
    g = t.groupby("ses_idx")
    for k in (1, 2):
        t[f"out{k}"] = g.outcome.shift(k)
        t[f"resp{k}"] = g.responded.shift(k).astype(float)
        t[f"rew{k}"] = g.rewarded.shift(k).astype(float)
    d = d.merge(t[["ses_idx", "trial", "go_cue", "out1", "out2", "resp1", "resp2", "rew1", "rew2"]],
                left_on=["session", "trial"], right_on=["ses_idx", "trial"])
    d["dt1"] = d.go_cue - d.out1
    d["dt2"] = d.go_cue - d.out2
    sg = s4_signals(signals4)[["ses_idx", "trial", "site", s.resp_col, s.resp_base]].copy()
    sg["resp_size"] = sg[s.resp_col] - sg[s.resp_base]
    sg["trial"] = sg.trial + 1
    d = d.merge(sg[["ses_idx", "trial", "site", "resp_size"]].rename(columns={"resp_size": "resp1_size"}),
                on=["ses_idx", "trial", "site"], how="left")
    d = d[(d.resp1 == 1) & np.isfinite(d.dt1) & np.isfinite(d.pre)].copy()
    n2 = len(d)
    # review IMP-4 (Matt 2026-12-18): a trial whose previous-outcome response is missing is dropped (until
    # 2026-12-19 its centred response was set to 0, the outcome mean)
    n_resp_missing = int(d.resp1_size.isna().sum())
    d = d[d.resp1_size.notna()].copy()
    d["R"] = (d.rew1 == 1).astype(float)
    d["U"] = 1 - d.R
    d["R2"] = ((d.rew2 == 1) & (d.resp2 == 1)).astype(float)
    d["dt2"] = d.dt2.where(d.resp2 == 1, np.inf)
    d["ss"] = d.site + "|" + d.session
    d["resp_c"] = d.resp1_size - d.groupby(["site", "R"]).resp1_size.transform("mean")
    counts = [dict(step="site-trials in site_trials", n=n0),
              dict(step=f"included (fip_19 rule), {', '.join(regions)}", n=n1),
              dict(step="previous trial responded, finite pre and dt1", n=n2),
              dict(step="previous outcome response missing (dropped)", n=n_resp_missing),
              dict(step="previous outcome response present", n=len(d))]
    for reg in regions:
        x = d[d.region == reg]
        counts.append(dict(step=f"  {LABEL[reg]}: site-trials / site-sessions / mice",
                           n=f"{len(x)} / {x.ss.nunique()} / {x.subject.nunique()}"))
    return d, pd.DataFrame(counts)


def _dm_groups(a, groups):
    """Subtract the within-group mean (m12_reward_tail.demean)."""
    a = np.asarray(a, float)
    A = a.reshape(len(a), -1)
    codes, uniq = pd.factorize(np.asarray(groups))
    cnt = np.bincount(codes, minlength=len(uniq)).astype(float)
    out = np.empty_like(A)
    for k in range(A.shape[1]):
        out[:, k] = A[:, k] - (np.bincount(codes, A[:, k], minlength=len(uniq)) / cnt)[codes]
    return out.reshape(a.shape)


TAIL_MODELS = ["exp", "exp_sepTau", "exp+resp", "exp+resp+2back", "exp+resp+2back+drift"]


def _tail_design(d, tau, model, tau_u=None):
    e = np.exp(-d.dt1.to_numpy() / tau)
    eu = e if tau_u is None else np.exp(-d.dt1.to_numpy() / tau_u)
    R, U = d.R.to_numpy(), d.U.to_numpy()
    cols = [R * e, U * eu]
    if model in ("exp+resp", "exp+resp+2back", "exp+resp+2back+drift"):
        cols.append(d.resp_c.to_numpy() * e)
    if model in ("exp+resp+2back", "exp+resp+2back+drift"):
        cols.append(d.R2.to_numpy() * np.exp(-d.dt2.to_numpy() / tau))
    if model == "exp+resp+2back+drift":
        cols.append(d.trial.to_numpy(float))
    return np.column_stack(cols)


def _linear_design(d):
    R, lg = d.R.to_numpy(), np.log(d.dt1.to_numpy())
    return np.column_stack([R, lg, R * lg])


def tail_fit(d, model, s: Settings, groups=None):
    """Within site-session least squares; tau(s) on a grid (m12_reward_tail.fit)."""
    groups = d.ss.to_numpy() if groups is None else groups
    y = _dm_groups(d.pre.to_numpy(), groups)
    best = None
    if model == "linear":
        X = _dm_groups(_linear_design(d), groups)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        return dict(coef=b, tau=np.nan, tau_u=np.nan, sse=float(((y - X @ b) ** 2).sum()))
    T, T2 = s.grid("tail_taus"), s.grid("tail_taus2")
    grid = [(t, None) for t in T] if model != "exp_sepTau" else [(a, b) for a in T2 for b in T2]
    base = "exp" if model == "exp_sepTau" else model
    for tau, tau_u in grid:
        X = _dm_groups(_tail_design(d, tau, base, tau_u), groups)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        sse = float(((y - X @ b) ** 2).sum())
        if best is None or sse < best["sse"]:
            best = dict(coef=b, tau=tau, tau_u=tau if tau_u is None else tau_u, sse=sse)
    return best


def tail_predict(d, model, f, groups=None):
    groups = d.ss.to_numpy() if groups is None else groups
    if model == "linear":
        X = _linear_design(d)
    else:
        base = "exp" if model == "exp_sepTau" else model
        X = _tail_design(d, f["tau"], base, f["tau_u"] if model == "exp_sepTau" else None)
    return _dm_groups(X, groups) @ f["coef"]


def _tail_cv(dm, model, s):
    """Leave-one-session-out R2 of the within-site-session pre-cue level."""
    num = den = 0.0
    for x in dm.session.unique():
        tr, te = dm[dm.session != x], dm[dm.session == x]
        y = _dm_groups(te.pre.to_numpy(), te.ss.to_numpy())
        den += (y ** 2).sum()
        if model == "intercepts":
            num += (y ** 2).sum()
            continue
        f = tail_fit(tr, model, s)
        num += ((y - tail_predict(te, model, f)) ** 2).sum()
    return 1 - num / den


def _detrend_tail(x, win):
    return x - pd.Series(x).rolling(win, center=True, min_periods=10).median().to_numpy()


def rt_coupling_tail(dm, series, s: Settings):
    """Per site-session detrended Spearman of a series with log RT (>= 30 trials); mean over them."""
    out = []
    for ss, g in dm.groupby("ss"):
        g = g.sort_values("trial")
        a, b = _detrend_tail(g[series].to_numpy(float), s.detrend_win), _detrend_tail(g.log_rt.to_numpy(float), s.detrend_win)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 30:
            out.append(spearmanr(a[ok], b[ok])[0])
    return np.mean(out) if out else np.nan, len(out)


def _tail_mouse(args):
    reg, subj, dm, s = args
    dm = dm.copy()
    fits, cvs = [], []
    for model in ["linear"] + TAIL_MODELS:
        f = tail_fit(dm, model, s)
        row = dict(region=reg, subject=subj, model=model, tau=f["tau"], tau_u=f["tau_u"], n=len(dm),
                   sessions=dm.session.nunique())
        names = ["R", "logdt", "R_x_logdt"] if model == "linear" else ["a_R", "a_U", "g_resp", "a_2back", "drift"]
        for k, v in zip(names, f["coef"]):
            row[k] = v
        y = _dm_groups(dm.pre.to_numpy(), dm.ss.to_numpy())
        row["r2_in"] = 1 - f["sse"] / (y ** 2).sum()
        if "a_2back" in row:
            med2 = np.median(dm.dt2[np.isfinite(dm.dt2)])
            row["c_2back"] = row["a_2back"] * np.exp(-med2 / f["tau"])
            row["dt2_median"] = med2
            e1 = np.exp(-np.median(dm.dt1) / f["tau"])
            row["c_R"] = row["a_R"] * e1
            row["c_U"] = row["a_U"] * e1
            row["c_resp"] = row["g_resp"] * e1 * dm.resp_c.std()
        fits.append(row)
        dm[f"fit_{model}"] = tail_predict(dm, model, f)
    for model in ["intercepts", "linear", "exp", "exp+resp", "exp+resp+2back"]:
        cvs.append(dict(region=reg, subject=subj, model=model, cv_r2=_tail_cv(dm, model, s)))
    return fits, cvs, dm


def reward_tail(d: pd.DataFrame, s: Settings, n_jobs: int = 4) -> dict:
    """m12_reward_tail.main without the figures: 1 raw bins, 2-3 fits and validity, 4 RT coupling."""
    T = {}
    bins = list(s.tail_bins)
    d = d.copy()
    d["tbin"] = pd.cut(d.dt1, bins)
    mm = (d.groupby(["region", "R", "tbin", "subject"], observed=True)
          .agg(pre=("pre", "mean"), log_rt=("log_rt", "mean"), n=("pre", "size")).reset_index())
    mm = mm[mm.n >= s.min_bin]
    T["tail_raw_bins"] = (mm.groupby(["region", "R", "tbin"], observed=True)
                          .agg(mean=("pre", "mean"), sem=("pre", "sem"), mice=("subject", "nunique"),
                               trials=("n", "sum"), log_rt=("log_rt", "mean")).reset_index())
    piv = mm.pivot_table(index=["region", "tbin", "subject"], columns="R", values="pre", observed=True).dropna()
    piv["diff"] = piv[1.0] - piv[0.0]
    T["tail_raw_rew_minus_unrew_mouse"] = piv.reset_index()
    T["tail_raw_rew_minus_unrew"] = (piv.groupby(["region", "tbin"], observed=True)["diff"]
                                     .agg(mean="mean", sem="sem", mice="size",
                                          mice_positive=lambda v: int((v > 0).sum()), p_wilcoxon=_wil).reset_index())
    jobs = [(reg, subj, dm, s) for reg in s.tail_regions for subj, dm in d[d.region == reg].groupby("subject")]
    out = _pool(_tail_mouse, jobs, n_jobs)
    fits = pd.DataFrame([r for o in out for r in o[0]])
    cvs = pd.DataFrame([r for o in out for r in o[1]])
    P = pd.concat([o[2] for o in out])
    T["tail_fits_per_mouse"], T["tail_cv_per_mouse"] = fits, cvs

    def summ(df, cols, by=("region", "model")):
        rows = []
        for key, g in df.groupby(list(by)):
            r = dict(zip(by, key))
            r["mice"] = len(g)
            for c in cols:
                v = g[c].to_numpy(float)
                if np.all(np.isnan(v)):
                    continue
                r[f"{c}_median"] = np.nanmedian(v)
                r[f"{c}_mean"] = np.nanmean(v)
                r[f"{c}_mice_pos"] = int((v > 0).sum())
                if c not in ("tau", "tau_u", "r2_in"):
                    r[f"{c}_p"] = _wil(v)
            rows.append(r)
        return pd.DataFrame(rows)

    T["tail_fits_summary"] = summ(fits, ["tau", "tau_u", "a_R", "a_U", "g_resp", "a_2back", "c_R", "c_U", "c_resp",
                                         "c_2back", "dt2_median", "drift", "r2_in"])
    cw = cvs.pivot_table(index=["region", "subject"], columns="model", values="cv_r2").reset_index()
    cvsum = []
    for reg, g in cw.groupby("region"):
        for m in ["linear", "exp", "exp+resp", "exp+resp+2back"]:
            cvsum.append(dict(region=reg, model=m, cv_r2_median=g[m].median(), cv_r2_mean=g[m].mean(),
                              vs_intercepts_mice_better=int((g[m] > g["intercepts"]).sum()),
                              vs_linear_mice_better=int((g[m] > g["linear"]).sum()) if m != "linear" else np.nan,
                              p_vs_linear=_wil(g[m] - g["linear"]) if m != "linear" else np.nan, mice=len(g)))
    T["tail_cv_summary"] = pd.DataFrame(cvsum)
    P["resid"] = _dm_groups(P.pre.to_numpy(), P.ss.to_numpy()) - P["fit_exp+resp"]
    P["pre_dm"] = _dm_groups(P.pre.to_numpy(), P.ss.to_numpy())
    rb = (P.groupby(["region", "R", "tbin", "subject"], observed=True)
          .agg(resid=("resid", "mean"), pre_dm=("pre_dm", "mean"), fit=("fit_exp+resp", "mean"),
               fit_lin=("fit_linear", "mean"), n=("pre", "size")).reset_index())
    rb = rb[rb.n >= s.min_bin]
    T["tail_residuals_by_bin"] = (rb.groupby(["region", "R", "tbin"], observed=True)
                                  .agg(pre_dm=("pre_dm", "mean"), fit=("fit", "mean"), fit_linear=("fit_lin", "mean"),
                                       resid=("resid", "mean"), resid_sem=("resid", "sem"),
                                       mice=("subject", "nunique"), resid_p=("resid", _wil)).reset_index())
    rt = []
    for (reg, subj), g in P.groupby(["region", "subject"]):
        for name, series in [("pre-cue level", "pre_dm"), ("minus linear step model", "res_linear"),
                             ("minus exp tail", "res_exp"), ("minus exp tail + response size", "res_exp+resp"),
                             ("minus exp + response + 2-back", "res_exp+resp+2back"),
                             ("fitted tail (exp + response)", "fit_exp+resp")]:
            if series.startswith("res_"):
                g = g.assign(**{series: g.pre_dm - g[f"fit_{series[4:]}"]})
            r, n = rt_coupling_tail(g, series, s)
            rt.append(dict(region=reg, subject=subj, series=name, r=r, site_sessions=n))
    rt = pd.DataFrame(rt)
    T["tail_rt_coupling_per_mouse"] = rt
    T["tail_rt_coupling_summary"] = (rt.groupby(["region", "series"], sort=False)
                                     .agg(mean_r=("r", "mean"), median_r=("r", "median"), mice=("r", "size"),
                                          mice_negative=("r", lambda v: int((v < 0).sum())), p=("r", _wil),
                                          site_sessions=("site_sessions", "sum")).reset_index())
    T["_tail_pred"] = P
    return T


def tail_rt_power(site_trials: pd.DataFrame, s: Settings) -> dict:
    """m12_tail_rt_power: if pre-cue DA itself set RT, how much should RT slow as the reward tail decays?
    Per mouse (DA latNAcc, included trials after a responded trial): the within site-session slope of
    log RT on pre-cue DA, the DA drop from < 6 s to > 20 s after a reward, the RT change it predicts
    and the observed one; per dt bin the RT gap after no reward vs after a reward and the share the
    slope accounts for."""
    d = site_trials[site_trials.include & (site_trials.region == "latNAcc") & (site_trials.prev_responded == True)  # noqa: E712
                    & np.isfinite(site_trials.pre) & np.isfinite(site_trials.log_rt)
                    & np.isfinite(site_trials.since_outcome)].copy()
    d["ss"] = d.site + "|" + d.session

    def dm(x, g):
        return x - x.groupby(g).transform("mean")
    rows = []
    for subj, g in d.groupby("subject"):
        y, p = dm(g.log_rt, g.ss).to_numpy(), dm(g.pre, g.ss).to_numpy()
        b_all = np.polyfit(p, y, 1)[0]
        r = g[g.prev_rewarded == 1]
        X = np.column_stack([dm(r.pre, r.ss), dm(np.log(r.since_outcome), r.ss)])
        b_pre, b_dt = np.linalg.lstsq(X, dm(r.log_rt, r.ss).to_numpy(), rcond=None)[0]
        early, late = r[r.since_outcome < 6], r[r.since_outcome > 20]
        dDA = late.pre.mean() - early.pre.mean()
        rows.append(dict(subject=subj, b_all=b_all, dDA=dDA, pred_dRT=b_all * dDA,
                         obs_dRT=late.log_rt.mean() - early.log_rt.mean(), b_pre_rew=b_pre, b_logdt_rew=b_dt,
                         n_early=len(early), n_late=len(late)))
    x = pd.DataFrame(rows)
    summ = []
    for c in ["b_all", "dDA", "pred_dRT", "obs_dRT", "b_pre_rew", "b_logdt_rew"]:
        summ.append(dict(quantity=c, median=x[c].median(), mean=x[c].mean(), mice_pos=int((x[c] > 0).sum()),
                         mice=len(x), p=wilcoxon(x[c]).pvalue))
    v = x.obs_dRT - x.pred_dRT
    summ.append(dict(quantity="obs_dRT - pred_dRT", median=v.median(), mean=v.mean(), mice_pos=int((v > 0).sum()),
                     mice=len(x), p=wilcoxon(v).pvalue))
    d["tbin"] = pd.cut(d.since_outcome, list(s.tail_bins))
    m = (d.groupby(["tbin", "prev_rewarded", "subject"], observed=True)
         .agg(rt=("log_rt", "mean"), pre=("pre", "mean"), n=("log_rt", "size")).reset_index())
    m = m[m.n >= s.min_bin]
    p = m.pivot_table(index=["tbin", "subject"], columns="prev_rewarded", values=["rt", "pre"], observed=True).dropna()
    gap = pd.DataFrame({"rt_gap": p[("rt", 0.0)] - p[("rt", 1.0)], "da_gap": p[("pre", 1.0)] - p[("pre", 0.0)]})
    gap["pred_rt_gap"] = -x.b_all.median() * gap.da_gap
    g2 = gap.groupby("tbin", observed=True).agg(
        mice=("rt_gap", "size"), rt_gap=("rt_gap", "mean"), mice_faster=("rt_gap", lambda v: int((v > 0).sum())),
        p=("rt_gap", lambda v: wilcoxon(v).pvalue), da_gap=("da_gap", "mean"), pred_rt_gap=("pred_rt_gap", "mean"))
    g2["share_via_slope"] = g2.pred_rt_gap / g2.rt_gap
    return dict(tail_rt_power_per_mouse=x, tail_rt_power_summary=pd.DataFrame(summ),
                tail_rt_gap_by_bin=g2.reset_index())


# ======================================================================================
# licks and ME as events (m12_impulse_events.session_extra), shared by sections 3 and 7
# ======================================================================================
def session_extra(inp: dict, s: Settings) -> dict:
    """Per trial: lick tent sums before go cue - 1 s (lags to T_i = go cue - 0.5 s, <= ``lmax_l``), the
    same for licks after a rewarded outcome up to the next go cue ("reward licks"), licks inside the
    pre-cue window, and ME means in lag bins (edges ``knots_l``) before T_i plus inside the window."""
    knots_l = np.asarray(s.knots_l, float)
    cue, licks = inp["go_cue"], np.sort(inp["licks"])
    n = len(cue)
    T = cue - 0.5
    ev_t, ev_c = inp["ev_t"], inp["ev_c"]
    nxt = np.r_[cue[1:], np.inf]
    k = np.searchsorted(cue, licks, "right") - 1
    kk = np.clip(k, 0, n - 1)
    rew_lick = (k >= 0) & (ev_c[kk] == 0) & (licks >= ev_t[kk]) & (licks < nxt[kk])
    Lk = np.zeros((n, len(knots_l)))
    Lr = np.zeros((n, len(knots_l)))
    lw = np.zeros(n)
    for i in range(n):
        a, b = np.searchsorted(licks, [T[i] - s.lmax_l, cue[i] - 1.0])
        if b > a:
            W = tent(T[i] - licks[a:b], knots_l)
            Lk[i] = W.sum(0)
            Lr[i] = W[rew_lick[a:b]].sum(0)
        lw[i] = np.searchsorted(licks, cue[i]) - b
    out = dict(trial=inp["trial"], lick=np.column_stack([Lk, lw]), lick_split=np.column_stack([Lr, Lk - Lr, lw]),
               n_rew_licks=int(rew_lick.sum()), n_licks=len(licks))
    if "me" in inp:
        me, t0, fs = inp["me"].astype(float), float(inp["t0"]), float(inp["fs"])
        # mean over the samples present (review IMP-2 / M-1); missing unless cfg.MIN_WINDOW_COVERAGE of the bin's
        # samples (on the grid or not) are present (review of group 1, 2026-12-19; before: unless none)
        fin = np.isfinite(me)
        cs = np.r_[0, np.cumsum(np.where(fin, me, 0.0))]
        cn = np.r_[0, np.cumsum(fin)]

        def mean_between(t_lo, t_hi):
            j0 = np.ceil((t_lo - t0) * fs - 1e-9).astype(int)
            j1 = np.ceil((t_hi - t0) * fs - 1e-9).astype(int)
            i0 = np.clip(j0, 0, len(me))
            i1 = np.clip(j1, 0, len(me))
            k = cn[i1] - cn[i0]
            full = k >= cfg.MIN_WINDOW_COVERAGE * np.maximum(j1 - j0, 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where((i1 > i0) & (k > 0) & full, (cs[i1] - cs[i0]) / np.maximum(k, 1), np.nan)
        cols = [mean_between(T - knots_l[j + 1], T - knots_l[j]) for j in range(len(knots_l) - 1)]
        cols.append(mean_between(cue - 1.0, cue))
        out["me"] = np.column_stack(cols)
    return out


def _rows_of(g, extra, key):
    """``extra[session][key]`` rows aligned to the rows of ``g`` (sessions in their order in ``g``)."""
    parts = []
    for ses, ix in g.groupby("session", sort=False).indices.items():
        v = extra[ses]
        pos = pd.Series(np.arange(len(v["trial"])), index=v["trial"]).reindex(g.trial.to_numpy()[ix])
        parts.append(v[key][pos.to_numpy()])
    return np.concatenate(parts)


def _da_rows(site_trials, cols=("subject", "session", "trial", "region", "site", "pre")):
    """DA latNAcc site-trials with a pre-cue level (the leftovers scripts' rows), ``group`` = site|session."""
    x = site_trials[list(cols)]
    x = x[(x.region == "latNAcc") & np.isfinite(x.pre)].copy()
    x["group"] = x.site + "|" + x.session
    return x


# ======================================================================================
# section 3: seconds vs trials (m12_seconds_vs_trials)
# ======================================================================================
def last_reward(M):
    """Seconds and trials since the most recent reward among the past events (NaN if none)."""
    isr = M["C"] == 0
    has = isr.any(1)
    k = np.argmax(isr, 1)
    r = np.arange(len(k))
    return np.where(has, M["Ls"][r, k], np.nan), np.where(has, M["Ln"][r, k], np.nan)


def _svt_mouse(args):
    target, subj, d, M, s = args
    KS, KN = np.asarray(s.knots, float), np.asarray(s.knots_n, float)
    TAU_S, TAU_N = s.grid("tau_s"), s.grid("tau_n")
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = demean(d.y.to_numpy(float), codes, ng)[:, 0]
    trend = demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    fold = folds(d.session.to_numpy(), s.nfold)
    Xs = demean(fir_block(M["Ls"], M["C"], KS, s.lmax), codes, ng)
    Xn = demean(fir_block(M["Ln"], M["C"], KN, s.nmax), codes, ng)
    Es = {tau: demean(exp_block(M["Ls"], M["C"], tau, s.lmax), codes, ng) for tau in TAU_S}
    En = {tau: demean(exp_block(M["Ln"] - 1, M["C"], tau, s.nmax - 1), codes, ng) for tau in TAU_N}
    pred, cv = {}, {}
    cv["trend only"], pred["trend only"] = cv_r2(np.zeros((len(y), 0)), y, fold, trend, s.nfold)
    cv["sec_fir"], pred["sec_fir"] = cv_r2(Xs, y, fold, trend, s.nfold)
    cv["trial_fir"], pred["trial_fir"] = cv_r2(Xn, y, fold, trend, s.nfold)
    cv["both_fir"], pred["both_fir"] = cv_r2(np.column_stack([Xs, Xn]), y, fold, trend, s.nfold)

    def grid_fit(tr, kind):
        best = None
        pairs = ([(a, None) for a in TAU_S] if kind == "sec" else [(None, b) for b in TAU_N] if kind == "trial"
                 else [(a, b) for a in TAU_S for b in TAU_N])
        for a, b in pairs:
            blocks = ([Es[a]] if a is not None else []) + ([En[b]] if b is not None else [])
            A = np.column_stack(blocks + [trend])
            G = A[tr].T @ A[tr]
            rhs = A[tr].T @ y[tr]
            dg = np.diag(G).copy()
            dg[dg <= 0] = 1e-12
            coef = np.linalg.solve(G + 1e-4 * np.diag(dg) + 1e-12 * np.eye(len(dg)), rhs)
            sse = y[tr] @ y[tr] - 2 * coef @ rhs + coef @ G @ coef
            if best is None or sse < best[0]:
                best = (sse, a, b, coef, A)
        return best

    params = []
    for kind in ("sec", "trial", "both"):
        p = np.full(len(y), np.nan)
        for f in range(s.nfold):
            tr, te = fold != f, fold == f
            if te.sum() == 0:
                continue
            _, a, b, coef, A = grid_fit(tr, kind)
            p[te] = A[te] @ coef
        cv[f"{kind}_exp"], pred[f"{kind}_exp"] = 1 - ((y - p) ** 2).sum() / (y ** 2).sum(), p
        _, a, b, coef, A = grid_fit(np.ones(len(y), bool), kind)
        row = dict(target=target, subject=subj, kind=kind, tau_s=a, tau_n=b)
        k = 0
        if a is not None:
            row.update({f"a_s_{ty}": coef[k + c] for c, ty in enumerate(TYPES)})
            k += 3
        if b is not None:
            row.update({f"a_n_{ty}": coef[k + c] for c, ty in enumerate(TYPES)})
        if a is not None and b is not None:
            ps, pn = Es[a] @ coef[:3], En[b] @ coef[3:6]
            row.update(var_sec=ps.var(), var_trial=pn.var(), cov=np.cov(ps, pn)[0, 1])
        params.append(row)
    kern = []
    nks, nkn = len(KS), len(KN)
    for name, X, knots, nk in (("sec_fir", Xs, KS, nks), ("trial_fir", Xn, KN, nkn)):
        b = lsq(np.column_stack([X, trend]), y)
        kern += [dict(target=target, subject=subj, model=name, type=TYPES[c], lag=knots[k], h=b[c * nk + k])
                 for c in range(3) for k in range(nk)]
    b = lsq(np.column_stack([Xs, Xn, trend]), y)
    kern += [dict(target=target, subject=subj, model="both_fir:sec", type=TYPES[c], lag=KS[k], h=b[c * nks + k])
             for c in range(3) for k in range(nks)]
    kern += [dict(target=target, subject=subj, model="both_fir:trial", type=TYPES[c], lag=KN[k],
                  h=b[3 * nks + c * nkn + k]) for c in range(3) for k in range(nkn)]
    cvr = [dict(target=target, subject=subj, model=m, cv_r2=v, n=len(y)) for m, v in cv.items()]
    pr = d[["subject", "session", "trial", "s_lastR", "n_lastR"]].copy()
    pr["target"], pr["obs"] = target, y
    for m, p in pred.items():
        pr[f"pred_{m}"] = p
    return cvr, kern, params, pr


SVT_MODELS = ["trend only", "sec_exp", "trial_exp", "both_exp", "sec_fir", "trial_fir", "both_fir"]


def _svt_raw_slopes(P, s):
    x = P[np.isfinite(P.s_lastR) & P.n_lastR.between(1, s.n_max_raw) & (P.s_lastR < 70)].copy()
    x["s_bin"] = pd.cut(x.s_lastR, list(s.s_bins), right=False).cat.codes
    rows = []
    for (tg, subj), g in x.groupby(["target", "subject"]):
        y = g.obs.to_numpy()
        D = pd.get_dummies(g.s_bin).to_numpy(float)
        b1 = np.linalg.lstsq(np.column_stack([D, g.n_lastR]), y, rcond=None)[0][-1]
        Dn = pd.get_dummies(g.n_lastR.astype(int)).to_numpy(float)
        b2 = np.linalg.lstsq(np.column_stack([Dn, np.log(g.s_lastR)]), y, rcond=None)[0][-1]
        rows.append(dict(target=tg, subject=subj, per_trial_back_at_fixed_s=b1, per_log_s_at_fixed_n=b2, n=len(g)))
    return pd.DataFrame(rows)


def seconds_vs_trials(site_trials, trials, mats, s: Settings, n_jobs=4) -> dict:
    """Is the reward kernel set in seconds or in trials? Pre-cue DA (latNAcc site-trials) and log RT
    (included trials) against summed past outcomes with the kernel in seconds, in trials back, or both
    (free shape and one exponential); held-out R2; raw cells by seconds and trials since the last reward."""
    counts = []
    s_ = _da_rows(site_trials)
    counts.append(("DA", "lateral NAc, with a pre-cue level", len(s_), s_.session.nunique(), s_.subject.nunique(),
                   s_.group.nunique()))
    t = trials[["subject", "session", "trial", "include", "log_rt"]]
    counts.append(("RT", "trials", len(t), t.session.nunique(), t.subject.nunique(), np.nan))
    t = t[t.include.astype(bool) & np.isfinite(t.log_rt)].copy()
    t["group"] = t.session
    counts.append(("RT", "included, with a lick RT", len(t), t.session.nunique(), t.subject.nunique(), np.nan))
    jobs = []
    for target, d in (("DA", s_.rename(columns={"pre": "y"})), ("RT", t.rename(columns={"log_rt": "y"}))):
        d = d.sort_values(["session", "group", "trial"]).reset_index(drop=True)
        M = stack_rows(d, mats)
        d["s_lastR"], d["n_lastR"] = last_reward(M)
        for subj, g in d.groupby("subject"):
            ix = g.index.to_numpy()
            jobs.append((target, subj, g.reset_index(drop=True), {k: v[ix] for k, v in M.items()}, s))
    out = _pool(_svt_mouse, jobs, n_jobs)
    CV = pd.DataFrame([r for o in out for r in o[0]])
    K = pd.DataFrame([r for o in out for r in o[1]])
    PAR = pd.DataFrame([r for o in out for r in o[2]])
    P = pd.concat([o[3] for o in out], ignore_index=True)
    counts = pd.DataFrame(counts, columns=["target", "step", "rows", "sessions", "mice", "site_sessions"])
    for tg, nn in P.groupby("target").s_lastR.apply(lambda v: int(v.isna().sum())).items():
        counts.loc[len(counts)] = (tg, "of these, no reward in the last 600 s / 80 events (raw only)", nn,
                                   np.nan, np.nan, np.nan)
    w = CV.pivot_table(index=["target", "subject"], columns="model", values="cv_r2").reset_index()
    cvs = pd.DataFrame([dict(target=tg, model=m, mean=g[m].mean(), median=g[m].median(), mice=len(g))
                        for tg, g in w.groupby("target") for m in SVT_MODELS])
    inc = []
    for tg, g in w.groupby("target"):
        for a, b in [("sec_fir", "trial_fir"), ("sec_exp", "trial_exp"), ("both_fir", "sec_fir"),
                     ("both_fir", "trial_fir"), ("both_exp", "sec_exp"), ("both_exp", "trial_exp")]:
            v = g[a] - g[b]
            inc.append(dict(target=tg, comparison=f"{a} - {b}", mean=v.mean(), median=v.median(),
                            mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue))
    ps = PAR.groupby(["target", "kind"]).median(numeric_only=True).reset_index()
    pcols = ["obs"] + [f"pred_{m}" for m in ("sec_fir", "trial_fir", "both_fir")]
    x = P[np.isfinite(P.s_lastR) & (P.n_lastR >= 1)].copy()
    x["s_bin"] = pd.cut(x.s_lastR, list(s.s_bins), right=False)
    x["n_bin"] = np.minimum(x.n_lastR, s.n_max_raw).astype(int)
    x = x[x.s_bin.notna()]
    g = x.groupby(["target", "subject", "s_bin", "n_bin"], observed=True)
    cells = g[pcols].mean()
    cells["size"] = g.size()
    cells = cells[cells["size"] >= s.min_cell].reset_index()
    cs = cells.groupby(["target", "s_bin", "n_bin"], observed=True).agg(
        obs=("obs", "mean"), sec=("pred_sec_fir", "mean"), trial=("pred_trial_fir", "mean"),
        mice=("subject", "nunique")).reset_index()
    sl = _svt_raw_slopes(P, s)
    slp = {}
    for m in ("sec_fir", "trial_fir"):
        Q = P.copy()
        Q["obs"] = Q[f"pred_{m}"]
        slp[m] = _svt_raw_slopes(Q, s)
    rows = []
    for tg, g in sl.groupby("target"):
        for c in ("per_trial_back_at_fixed_s", "per_log_s_at_fixed_n"):
            r = dict(target=tg, slope=c, obs=g[c].mean(), mice_neg=f"{(g[c] < 0).sum()}/{len(g)}",
                     p=wilcoxon(g[c]).pvalue)
            for m, q in slp.items():
                r[f"pred_{m}"] = q[q.target == tg][c].mean()
            rows.append(r)
    return dict(svt_counts=counts, svt_cv_per_mouse=CV, svt_kernels_per_mouse=K, svt_exp_params_per_mouse=PAR,
                svt_cv_summary=cvs, svt_cv_comparisons=pd.DataFrame(inc), svt_exp_params_summary=ps,
                svt_raw_cells_per_mouse=cells, svt_raw_cells_summary=cs, svt_raw_slopes_per_mouse=sl,
                svt_raw_slopes_summary=pd.DataFrame(rows))


# ======================================================================================
# section 3: kick scaling (m12l2_kick_scaling)
# ======================================================================================
KICK_WEIGHTS = {"resp_bs": "rachel_0.33_1_bs", "resp_raw": "rachel_0.33_1", "early_bs": "early_0_0.5_bs",
                "rpe": "RPE_earned", "pre_ev": "baseline_precue"}


def _fir_block_w(Tt, C, W, types=(0, 1)):
    """Tent-basis kernels for the given types, each event weighted by ``W`` (rows x events). An event with a missing
    weight adds nothing here; the rows it reaches are removed by the caller (:func:`_rows_missing_weight`, review of
    group 1, the IMP-6 rule: never fill a missing weight)."""
    Wz = np.nan_to_num(W)
    return np.concatenate([(Tt * ((C == c) * Wz)[..., None]).sum(1) for c in types], 1)


def _rows_missing_weight(Tt, C, W, types=(0, 1)) -> np.ndarray:
    """Rows reached (non-zero tent weight, lag <= lmax) by an event of ``types`` whose weight is missing."""
    reach = Tt.sum(-1) > 0
    return (np.isin(C, list(types)) & reach & ~np.isfinite(W)).any(1)


#: why an event's kick weight is missing (review CHK2-8); 0 = present
KICK_CAUSES = {1: "auto water", 2: "trial after auto water", 3: "poor-fit session (rpe)", 4: "NaN RPE",
               5: "first kept trial of the session", 6: "other (no value in the S-4 signal rows)"}


def _rows_by_cause(Tt, C, W, cause, types=(0, 1)) -> dict:
    """Rows reached by a missing-weight event of each cause (a row reached by events of two causes counts under
    both; ``any`` = the rows the fit drops)."""
    hit = np.isin(C, list(types)) & (Tt.sum(-1) > 0) & ~np.isfinite(W)
    out = {"any": int(hit.any(1).sum())}
    for k, lab in KICK_CAUSES.items():
        out[lab] = int((hit & (cause == k)).any(1).sum())
    return out


def _kick_mouse(args):
    """One mouse's kick-scaling fits. Since 2026-12-19 a weighted model is fitted only on the rows that no event with
    a missing weight reaches (before: the weight was set to the mean of the type, or to 0 for ``pre_ev`` and the raw
    ``resp_raw``), and every comparison of a weighted model with the fixed one uses the fixed model refitted on the same
    rows (model ``fixed (same rows)``)."""
    subset, subj, d, M, Wd, s, causes = args
    KS = np.asarray(s.knots, float)
    nk = len(KS)
    pre = d.pre.to_numpy(float)
    trl = d.trial.to_numpy(float)
    grp = d.group.to_numpy()
    fold_all = folds(d.session.to_numpy(), s.nfold)
    Fo = fir_block(M["Ls"], M["C"], KS, s.lmax)
    Tt = tent(np.where(M["Ls"] <= s.lmax, M["Ls"], np.nan), KS)

    def fit(blocks, ok, want_b=False):
        """Held-out R^2 (and coefficients) on rows ``ok``, every block demeaned within site-session on those rows."""
        codes, uniq = pd.factorize(grp[ok])
        ng = len(uniq)
        X = np.column_stack([demean(B[ok], codes, ng) for B in blocks])
        y = demean(pre[ok], codes, ng)[:, 0]
        trend = demean(trl[ok], codes, ng)[:, 0]
        r2, _ = cv_r2(X, y, fold_all[ok], trend, s.nfold)
        return r2, (lsq(np.column_stack([X, trend]), y) if want_b else None), int(ok.sum())

    allrows = np.ones(len(d), bool)
    cv, kern = [], []
    r2, b, n = fit([Fo], allrows, True)
    cv.append(dict(subset=subset, subject=subj, weight="none", model="fixed", cv_r2=r2, n=n, rows_dropped=0))
    kern += [dict(subset=subset, subject=subj, weight="none", model="fixed", type=TYPES[c], lag=KS[k],
                  h=b[c * nk + k]) for c in range(3) for k in range(nk)]
    FN = Fo[:, 2 * nk:]
    Wd = dict(Wd)
    Wpre = Wd.pop("pre_ev")[1]
    Fp = _fir_block_w(Tt, M["C"], Wpre)
    Wraw = Wd["resp_raw"][1]
    Fr = _fir_block_w(Tt, M["C"], Wraw)
    # both pre_ev models and their fixed baseline on the same rows (no event with a missing pre_ev or resp_raw weight)
    ok_pr = ~_rows_missing_weight(Tt, M["C"], Wpre) & ~_rows_missing_weight(Tt, M["C"], Wraw)
    drop = [dict(subset=subset, subject=subj, weight=w, rows=len(d), **_rows_by_cause(Tt, M["C"], Wx, causes[w]))
            for w, Wx in (("pre_ev", Wpre), ("resp_raw", Wraw))]
    drop.append(dict(subset=subset, subject=subj, weight="pre_ev + resp_raw (pre_ev models)", rows=len(d),
                     **{"any": int((~ok_pr).sum())}))
    r2, _, n = fit([Fo], ok_pr)
    cv.append(dict(subset=subset, subject=subj, weight="pre_ev", model="fixed (same rows)", cv_r2=r2, n=n,
                   rows_dropped=int((~ok_pr).sum())))
    for mname, blocks, ok in (("fixed + pre_ev", [Fo, Fp], ok_pr), ("fixed + resp_raw + pre_ev", [Fo, Fr, Fp], ok_pr)):
        r2, b, n = fit(blocks, ok, mname == "fixed + resp_raw + pre_ev")
        cv.append(dict(subset=subset, subject=subj, weight="pre_ev", model=mname, cv_r2=r2, n=n,
                       rows_dropped=int((~ok).sum())))
        if mname == "fixed + resp_raw + pre_ev":
            for j, lab in ((3, "per unit of resp_raw"), (5, "per unit of pre_ev")):
                kern += [dict(subset=subset, subject=subj, weight="pre_ev", model=f"{mname}: {lab}",
                              type=TYPES[c], lag=KS[k], h=b[j * nk + c * nk + k]) for c in range(2) for k in range(nk)]
    for wname, (W, Wc, Ws) in Wd.items():
        ok = ~_rows_missing_weight(Tt, M["C"], W)     # Ws has W's missing pattern (shuffled among finite weights)
        if wname != "resp_raw":
            drop.append(dict(subset=subset, subject=subj, weight=wname, rows=len(d),
                             **_rows_by_cause(Tt, M["C"], W, causes[wname])))
        Fw = _fir_block_w(Tt, M["C"], W)
        Fc = _fir_block_w(Tt, M["C"], Wc)
        Fs = _fir_block_w(Tt, M["C"], Ws)
        r2, _, n = fit([Fo], ok)
        cv.append(dict(subset=subset, subject=subj, weight=wname, model="fixed (same rows)", cv_r2=r2, n=n,
                       rows_dropped=int((~ok).sum())))
        for mname, blocks in (("w only", [Fw, FN]), ("fixed + w", [Fo, Fc]), ("fixed + w shuffled", [Fo, Fs])):
            r2, b, n = fit(blocks, ok, mname in ("w only", "fixed + w"))
            cv.append(dict(subset=subset, subject=subj, weight=wname, model=mname, cv_r2=r2, n=n,
                           rows_dropped=int((~ok).sum())))
            if mname == "w only":
                kern += [dict(subset=subset, subject=subj, weight=wname, model=mname, type=TYPES[c], lag=KS[k],
                              h=b[c * nk + k]) for c in range(2) for k in range(nk)]
            if mname == "fixed + w":
                kern += [dict(subset=subset, subject=subj, weight=wname, model="fixed + w: fixed part",
                              type=TYPES[c], lag=KS[k], h=b[c * nk + k]) for c in range(2) for k in range(nk)]
                kern += [dict(subset=subset, subject=subj, weight=wname, model="fixed + w: per unit of w",
                              type=TYPES[c], lag=KS[k], h=b[3 * nk + c * nk + k]) for c in range(2) for k in range(nk)]
    return cv, kern, drop


def _kick_lookup(S, T, poor, inputs):
    """{(site, session): {weight: array per trial position}} (m12l2_kick_scaling.weight_lookup)."""
    S = S.merge(T[["ses_idx", "trial", "RPE_earned"]], on=["ses_idx", "trial"], how="left")
    S.loc[S.ses_idx.isin(poor), "RPE_earned"] = np.nan
    flags = {ses: g.set_index("trial") for ses, g in T.groupby("ses_idx")}
    look = {}
    for (site, ses), g in S.groupby(["site", "ses_idx"]):
        z = inputs[ses]
        pos = pd.Series(np.arange(len(z["trial"])), index=z["trial"])
        # review CHK2-8: why a trial's weight would be missing (checked in this order)
        f = flags[ses].reindex(z["trial"])
        auto = (f["auto_water"].fillna(False) | f["auto_water_no_response"].fillna(False)).to_numpy(bool)
        after = f["after_auto_water"].fillna(False).to_numpy(bool)
        kept = f["kept"].fillna(False).to_numpy(bool)
        first = np.zeros(len(kept), bool)
        if kept.any():
            first[np.argmax(kept)] = True
        rpe_nan = ~np.isfinite(f["RPE_earned"].to_numpy(float))
        arr = {}
        for w, col in KICK_WEIGHTS.items():
            a = np.full(len(z["trial"]), np.nan)
            p = pos.reindex(g.trial.to_numpy()).to_numpy()
            ok = np.isfinite(p)
            a[p[ok].astype(int)] = g[col].to_numpy(float)[ok]
            arr[w] = a
            cz = np.where(auto, 1, np.where(after, 2, np.where(first, 5, 6)))
            if w == "rpe":
                cz = np.where(auto, 1, np.where(after, 2, np.where(ses in poor, 3, np.where(rpe_nan, 4,
                                                                                          np.where(first, 5, 6)))))
            arr[f"cause_{w}"] = np.where(np.isfinite(a), 0, cz)
        arr["ev_c"] = z["ev_c"]
        look[(site, ses)] = arr
    return look


def _kick_row_weights(d, M, look, rng, inputs):
    """Per weight: raw, centred and shuffled event-weight matrices; counts of events with a missing weight
    (m12l2_kick_scaling.row_weights). Missing weights stay missing (review of group 1, IMP-6; until 2026-12-19 they
    were set to the type's mean): the fits drop the rows such an event reaches. The shuffle permutes the finite
    weights among the events with a finite weight (within session and type), so it has the same missing pattern."""
    n, E = M["C"].shape
    out, cnt, causes = {}, [], {}
    pos_rows = np.empty(n, int)
    for (site, ses), ix in d.groupby(["site", "session"], sort=False).indices.items():
        z_trial = inputs[ses]["trial"]
        pos_rows[ix] = pd.Series(np.arange(len(z_trial)), index=z_trial).reindex(d.trial.to_numpy()[ix]).to_numpy()
    ev_pos = pos_rows[:, None] - np.nan_to_num(M["Ln"], nan=0).astype(int)
    valid = M["C"] >= 0
    for w in KICK_WEIGHTS:
        W = np.full((n, E), np.nan)
        for (site, ses), ix in d.groupby(["site", "session"], sort=False).indices.items():
            a = look.get((site, ses), {}).get(w)
            if a is None:
                continue
            p = np.clip(ev_pos[ix], 0, len(a) - 1)
            W[ix] = np.where(valid[ix], a[p], np.nan)
        cause = np.full((n, E), 6, int)                       # review CHK2-8 (6: no value; no lookup)
        for (site, ses), ix in d.groupby(["site", "session"], sort=False).indices.items():
            cz = look.get((site, ses), {}).get(f"cause_{w}")
            if cz is not None:
                cause[ix] = np.where(valid[ix], cz[np.clip(ev_pos[ix], 0, len(cz) - 1)], 0)
        causes[w] = np.where(np.isfinite(W), 0, cause)
        Wc = np.full_like(W, np.nan)
        Wi = W.copy()
        Ws = np.full_like(W, np.nan)
        for c in (0, 1):
            m = valid & (M["C"] == c)
            fin = m & np.isfinite(W)
            mu = W[fin].mean() if fin.any() else 0.0
            cnt.append(dict(weight=w, type=TYPES[c], events=int(m.sum()), missing=int((m & ~np.isfinite(W)).sum()),
                            mean=mu, sd=W[fin].std() if fin.any() else np.nan))
            Wc[m] = W[m] - mu                                   # missing stays missing
        for (site, ses), ix in d.groupby(["site", "session"], sort=False).indices.items():
            a = look.get((site, ses), {}).get(w)
            if a is None:
                continue
            ev_c = look[(site, ses)]["ev_c"]
            b = a.copy()
            for c in (0, 1):
                k = np.where((ev_c == c) & np.isfinite(a))[0]
                b[k] = a[rng.permutation(k)]
            p = np.clip(ev_pos[ix], 0, len(b) - 1)
            Ws[ix] = np.where(valid[ix], b[p], np.nan)
        for c in (0, 1):
            m = valid & (M["C"] == c)
            fin = m & np.isfinite(Ws)
            mu = Ws[fin].mean() if fin.any() else 0.0
            Ws[m] = Ws[m] - mu                                  # missing stays missing
        out[w] = (Wi, Wc, Ws)
    return out, cnt, causes


def _kick_raw_view(S, T, st_, s):
    """Pre-cue level of trial i by the previous trial's raw response (m12l2_kick_scaling.raw_view)."""
    T = T.sort_values(["ses_idx", "trial"])
    g = T.groupby("ses_idx")
    T["prev_kept"] = g.kept.shift(1, fill_value=False).astype(bool)
    T["prev_rewarded"] = g.rewarded.shift(1, fill_value=False).astype(bool)
    T["prev_licks"] = g.licks_to_next_cue.shift(1)
    T["prev_outcome"] = g.outcome.shift(1)
    T["prev_trial"] = g.trial.shift(1)
    x = st_[["subject", "session", "site", "trial", "pre"]].rename(columns={"session": "ses_idx"})
    x = x.merge(T[["ses_idx", "trial", "go_cue", "prev_kept", "prev_rewarded", "prev_licks", "prev_outcome",
                   "prev_trial"]], on=["ses_idx", "trial"])
    x = x[x.prev_kept & (x.prev_trial == x.trial - 1)]
    prev = S[["site", "ses_idx", "trial", "rachel_0.33_1", "rachel_0.33_1_bs", "baseline_precue", "early_0_0.5",
              "baseline_preoutcome"]].rename(columns={"trial": "prev_trial", "baseline_precue": "pre_prev",
                                                      "rachel_0.33_1": "resp", "rachel_0.33_1_bs": "resp_bs",
                                                      "early_0_0.5": "resp_early", "baseline_preoutcome": "preout_prev"})
    x = x.merge(prev, on=["site", "ses_idx", "prev_trial"])
    x["gap"] = x.go_cue - x.prev_outcome
    x = x[np.isfinite(x[["pre", "pre_prev", "resp", "gap", "prev_licks", "preout_prev"]]).all(1)].copy()
    x["group"] = x.site + "|" + x.ses_idx
    x["prev"] = np.where(x.prev_rewarded, "R", "U")
    rows, cells = [], []
    for (subj, pv), g in x.groupby(["subject", "prev"]):
        codes, uniq = pd.factorize(g.group)
        ng = len(uniq)
        g = g.assign(lgap=np.log(np.clip(g.gap.to_numpy(), 1, None)))
        D = demean(g[["pre", "pre_prev", "resp", "resp_bs", "resp_early", "lgap", "prev_licks", "trial",
                      "preout_prev"]], codes, ng)
        y, pp, r, rbs, re, gap, lk, tr, po = D.T
        b0 = np.linalg.lstsq(np.c_[r, tr], y, rcond=None)[0]
        b1 = np.linalg.lstsq(np.c_[r, pp, tr], y, rcond=None)[0]
        b1bs = np.linalg.lstsq(np.c_[rbs, pp, tr], y, rcond=None)[0]
        b2 = np.linalg.lstsq(np.c_[r, pp, gap, lk, tr], y, rcond=None)[0]
        b3 = np.linalg.lstsq(np.c_[re, pp, tr], y, rcond=None)[0]
        b4 = np.linalg.lstsq(np.c_[r, pp, po, tr], y, rcond=None)[0]
        rows.append(dict(subject=subj, prev=pv, n=len(g), sd_resp=r.std(), b_resp_alone=b0[0],
                         b_resp_given_pre=b1[0], b_pre_prev=b1[1], b_resp_bs_given_pre=b1bs[0],
                         b_resp_given_pre_gap_licks=b2[0], b_licks=b2[3], b_early_given_pre=b3[0],
                         b_resp_given_pre_preout=b4[0], b_preout=b4[2]))
        bb = np.linalg.lstsq(np.c_[pp, tr], y, rcond=None)[0]
        res = y - np.c_[pp, tr] @ bb
        q = g.groupby("group").resp.transform(lambda v: pd.qcut(v.rank(method="first"), s.nq, labels=False))
        c = pd.DataFrame(dict(q=q.to_numpy(), res=res, resp=r, licks=lk, gap=gap)).groupby("q").mean()
        c["subject"], c["prev"] = subj, pv
        cells.append(c.reset_index())
    return x, pd.DataFrame(rows), pd.concat(cells)


def kick_scaling(site_trials, trials4, signals4, inputs, mats, poor, s: Settings, n_jobs=4) -> dict:
    """Do the outcome kicks to pre-cue DA scale with the outcome response or with RPE? Impulse model of
    latNAcc pre-cue DA with the R and U events fixed or weighted per event by that trial's response
    (``resp_bs``, ``resp_raw``, ``early_bs``) or RPE; weights shuffled within session and type as the
    null; the raw view (next pre-cue level on the previous response, given the previous pre-cue level)."""
    rng = np.random.default_rng(s.kick_seed)
    counts = []
    st_ = _da_rows(site_trials)
    counts.append(("DA lateral NAc site-trials with a pre-cue level (all sessions)", len(st_), st_.session.nunique(),
                   st_.subject.nunique(), st_.group.nunique()))
    sg = st_[~st_.session.isin(poor)]
    counts.append((f"  sessions not flagged poor_model_fit ({len(poor)} flagged)", len(sg), sg.session.nunique(),
                   sg.subject.nunique(), sg.group.nunique()))
    S = signals4[(signals4.region == "latNAcc") & signals4.site.isin(set(st_.site))]
    counts.append(("S-4 signal rows, lateral NAc, the sites here", len(S), S.ses_idx.nunique(), S.subject.nunique(),
                   S.groupby(["site", "ses_idx"]).ngroups))
    x, sl, cells = _kick_raw_view(S, trials4, st_, s)
    for pv in ("R", "U"):
        y = x[x.prev == pv]
        counts.append((f"raw: previous trial kept and {'rewarded' if pv == 'R' else 'unrewarded'}, all values finite",
                       len(y), y.ses_idx.nunique(), y.subject.nunique(), y.group.nunique()))
    look = _kick_lookup(S, trials4, poor, inputs)
    jobs, imp = [], []
    for subset, d0 in (("all sessions", st_), ("good-fit sessions", sg)):
        for subj, g in d0.groupby("subject"):
            g = g.sort_values(["session", "site", "trial"]).reset_index(drop=True)
            M = stack_rows(g, mats)
            Wd, cnt, causes = _kick_row_weights(g, M, look, rng, inputs)
            if subset == "all sessions":
                Wd.pop("rpe")
            for r in cnt:
                imp.append(dict(subset=subset, subject=subj, **r))
            jobs.append((subset, subj, g, M, Wd, s, causes))
    imp = pd.DataFrame(imp)
    imp = imp[~((imp.subset == "all sessions") & (imp.weight == "rpe"))]
    out = _pool(_kick_mouse, jobs, n_jobs)
    CV = pd.DataFrame([r for o in out for r in o[0]])
    K = pd.DataFrame([r for o in out for r in o[1]])
    # review CHK2-8: rows the weighted fits drop, by cause of the missing weight, per weight group
    drop = pd.DataFrame([r for o in out for r in o[2]])
    for (subset, wname), g in drop.groupby(["subset", "weight"], sort=False):
        counts.append((f"kick rows dropped, {subset}, weight {wname}: any missing weight (of {int(g.rows.sum())} rows)",
                       int(g["any"].sum()), np.nan, int((g["any"] > 0).sum()), np.nan))
        for lab in KICK_CAUSES.values():
            if lab in g and g[lab].sum() > 0:
                counts.append((f"  of which reached by an event with: {lab}", int(g[lab].sum()), np.nan,
                               int((g[lab] > 0).sum()), np.nan))
    rows = []
    for pv, g in sl.groupby("prev"):
        for c in [c for c in sl.columns if c.startswith("b_") or c == "sd_resp"]:
            v = g[c]
            rows.append(dict(prev=pv, term=c, mean=v.mean(), mice_pos=f"{(v > 0).sum()}/{len(v)}",
                             p=wilcoxon(v).pvalue if c != "sd_resp" else np.nan))
    sls = pd.DataFrame(rows)
    rows = []
    for (subset, wname), g in CV[CV.weight != "none"].groupby(["subset", "weight"]):
        same = g[g.model == "fixed (same rows)"]
        base = (same if len(same) else CV[(CV.subset == subset) & (CV.model == "fixed")]).set_index("subject").cv_r2
        g = g[g.model != "fixed (same rows)"]
        for m, gg in g.groupby("model"):
            v = gg.set_index("subject").cv_r2
            dlt = (v - base.reindex(v.index))
            rows.append(dict(subset=subset, weight=wname, model=m, cv_r2=v.mean(), fixed=base.mean(),
                             gain_vs_fixed=dlt.mean(), median_gain=dlt.median(),
                             mice_pos=f"{(dlt > 0).sum()}/{len(dlt)}", p=wilcoxon(dlt).pvalue))
    cvs = pd.DataFrame(rows)
    rows = []
    for (subset, wname), g in CV[CV.weight != "none"].groupby(["subset", "weight"]):
        w = g.pivot(index="subject", columns="model", values="cv_r2")
        if wname == "pre_ev":
            v = w["fixed + resp_raw + pre_ev"] - w["fixed + pre_ev"]
            rows.append(dict(subset=subset, weight=wname, comparison="fixed + resp_raw + pre_ev - fixed + pre_ev",
                             mean=v.mean(), mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue))
            continue
        v = w["fixed + w"] - w["fixed + w shuffled"]
        rows.append(dict(subset=subset, weight=wname, comparison="fixed + w - fixed + w shuffled", mean=v.mean(),
                         mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue))
    vs_shuf = pd.DataFrame(rows)
    kk = K[K.model.isin(["fixed + w: per unit of w", "w only", "fixed",
                         "fixed + resp_raw + pre_ev: per unit of resp_raw",
                         "fixed + resp_raw + pre_ev: per unit of pre_ev"])].copy()
    kk["band"] = np.where(kk.lag <= 10, "5-10 s", np.where((kk.lag >= 15) & (kk.lag <= 50), "15-50 s", "other"))
    kk = kk[kk.band != "other"]
    ks = kk.groupby(["subset", "weight", "model", "type", "band", "subject"]).h.mean().reset_index()
    kss = ks.groupby(["subset", "weight", "model", "type", "band"]).h.agg(
        mean="mean", mice_pos=lambda v: f"{(v > 0).sum()}/{len(v)}",
        p=lambda v: wilcoxon(v).pvalue if len(v) > 5 else np.nan).reset_index()
    return dict(kick_counts=pd.DataFrame(counts, columns=["step", "rows", "sessions", "mice", "site_sessions"]),
                kick_event_weights=imp, kick_raw_slopes_per_mouse=sl, kick_raw_slopes_summary=sls,
                kick_raw_quintiles_per_mouse=cells, kick_cv_per_mouse=CV, kick_kernels_per_mouse=K,
                kick_cv_summary=cvs, kick_cv_vs_shuffle=vs_shuf, kick_kernel_bands_summary=kss,
                kick_rows_dropped=drop)


# ======================================================================================
# section 3 / 4: tail parts (m12l2_tail_parts) and tail vs Q (m12_tail_vs_q)
# ======================================================================================
PARTS = ["R_fast", "R_slow", "U", "N", "tail", "L_lick", "L_win", "L_R", "L_R_fast", "L_R_slow", "L_U", "L_N",
         "L_tail"]
PART_MODELS = {
    "tail": ["tail"], "R_fast": ["R_fast"], "R_slow": ["R_slow"], "R_fast + R_slow": ["R_fast", "R_slow"],
    "base parts": ["R_fast", "R_slow", "U", "N"], "L_lick": ["L_lick"], "L_R": ["L_R"], "L_R_fast": ["L_R_fast"],
    "L_R_slow": ["L_R_slow"], "L_lick + L_R": ["L_lick", "L_R"],
    "L_lick + L_R_fast + L_R_slow": ["L_lick", "L_R_fast", "L_R_slow"], "L_tail": ["L_tail"],
    "lick parts": ["L_lick", "L_R_fast", "L_R_slow", "L_U", "L_N", "L_win"],
}
Q_MODELS = {
    "tail": ["tail"], "Q_sum": ["Q_sum"], "Q_max": ["Q_max"], "Q_chosen": ["Q_chosen"], "pre": ["pre"],
    "tail + Q_sum": ["tail", "Q_sum"], "tail + Q_max": ["tail", "Q_max"], "tail + Q_chosen": ["tail", "Q_chosen"],
    "tail + Q_sum + resid": ["tail", "Q_sum", "resid"], "pre + Q_sum": ["pre", "Q_sum"],
}


def _parts_mouse(args):
    """Held-out parts of the base and lick models for one mouse's site-trials."""
    subj, d, M, lick, s = args
    KS = np.asarray(s.knots, float)
    fast = KS <= 10.0
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = demean(d.pre.to_numpy(float), codes, ng)[:, 0]
    trend = demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    fold = folds(d.session.to_numpy(), s.nfold)
    Xo = demean(fir_block(M["Ls"], M["C"], KS, s.lmax), codes, ng)
    Xl = demean(lick, codes, ng)
    nk, nl = len(KS), len(s.knots_l)
    parts = {k: np.full(len(y), np.nan) for k in PARTS}
    r2 = {}
    for name, X in (("base", Xo), ("lick", np.column_stack([Xo, Xl]))):
        A = np.column_stack([X, trend])
        p = np.full(len(y), np.nan)
        for f in range(s.nfold):
            tr, te = fold != f, fold == f
            if te.sum() == 0:
                continue
            b = lsq(A[tr], y[tr])
            p[te] = A[te] @ b
            pre = "" if name == "base" else "L_"
            bR, bU, bN = b[:nk], b[nk:2 * nk], b[2 * nk:3 * nk]
            XR, XU, XN = Xo[te, :nk], Xo[te, nk:2 * nk], Xo[te, 2 * nk:3 * nk]
            parts[pre + "R_fast" if name == "base" else "L_R_fast"][te] = XR[:, fast] @ bR[fast]
            parts[pre + "R_slow" if name == "base" else "L_R_slow"][te] = XR[:, ~fast] @ bR[~fast]
            parts[pre + "U"][te] = XU @ bU
            parts[pre + "N"][te] = XN @ bN
            if name == "lick":
                parts["L_R"][te] = XR @ bR
                bl = b[3 * nk:3 * nk + nl + 1]
                parts["L_lick"][te] = Xl[te, :nl] @ bl[:nl]
                parts["L_win"][te] = Xl[te, nl] * bl[nl]
        r2[name] = 1 - ((y - p) ** 2).sum() / (y ** 2).sum()
    parts["tail"] = parts["R_fast"] + parts["R_slow"] + parts["U"] + parts["N"]
    parts["L_tail"] = parts["L_lick"] + parts["L_R"] + parts["L_U"] + parts["L_N"]
    out = d[["subject", "session", "trial", "site"]].copy()
    for k, v in parts.items():
        out[k] = v
    return out, dict(subject=subj, r2_base=r2["base"], r2_lick=r2["lick"])


def detrend_session(d, cols):
    """Remove the session mean and a linear trial trend from each column, within session."""
    out = d.copy()
    for ses, g in d.groupby("session"):
        x = g.trial.to_numpy(float)
        X = np.c_[np.ones(len(x)), x - x.mean()]
        P = X @ np.linalg.pinv(X)
        for c in cols:
            out.loc[g.index, c] = g[c].to_numpy(float) - P @ g[c].to_numpy(float)
    return out


def fit_rt_models(g, models, nfold=5, zero_sd=False):
    """Standardized OLS of log RT per model, 5-fold held-out R2 by session (sorted sessions, i % 5)
    (m12_tail_vs_q.fit_mouse; ``zero_sd`` guards a constant part as m12l2_tail_parts.fit_rt)."""
    rows = []
    ses = np.array(sorted(g.session.unique()))
    fold = {x: i % nfold for i, x in enumerate(ses)}
    f = g.session.map(fold).to_numpy()
    y = g.log_rt.to_numpy(float)
    for name, cols in models.items():
        X = g[cols].to_numpy(float)
        sd0 = X.std(0)
        if zero_sd:
            sd0[sd0 == 0] = 1
        Xs = (X - X.mean(0)) / sd0
        b = np.linalg.lstsq(np.c_[np.ones(len(y)), Xs], y, rcond=None)[0]
        sse = sst = 0.0
        for k in range(nfold):
            tr, te = f != k, f == k
            if te.sum() == 0 or tr.sum() < 50:
                continue
            m, sd = X[tr].mean(0), X[tr].std(0)
            if zero_sd:
                sd[sd == 0] = 1
            bb = np.linalg.lstsq(np.c_[np.ones(tr.sum()), (X[tr] - m) / sd], y[tr], rcond=None)[0]
            p = np.c_[np.ones(te.sum()), (X[te] - m) / sd] @ bb
            sse += ((y[te] - p) ** 2).sum()
            sst += ((y[te] - y[tr].mean()) ** 2).sum()
        rows.append(dict(model=name, cv_r2=1 - sse / sst, **{f"b_{c}": b[i + 1] for i, c in enumerate(cols)}))
    return rows


def _increments(w, comps):
    out = []
    for a, b in comps:
        v = w[a] - w[b]
        out.append(dict(comparison=f"{a} - {b}", mean=v.mean(), median=v.median(),
                        mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue))
    return pd.DataFrame(out)


def tail_parts(site_trials, mats, extra, s: Settings, n_jobs=4) -> dict:
    """Which part of the pre-cue DA tail relates to RT? Held-out parts of the base model (reward kernel
    5-10 s and 12.5-300 s, U, N) and of the model with a lick kernel; then log RT on each part
    (included trials, sites averaged, session mean and trend removed)."""
    counts = []
    x = _da_rows(site_trials, ("subject", "session", "trial", "region", "site", "pre", "include", "log_rt"))
    counts.append(("DA lateral NAc site-trials with a pre-cue level (impulse rows)", len(x), x.session.nunique(),
                   x.subject.nunique()))
    jobs = []
    for subj, g in x.groupby("subject"):
        g = g.sort_values(["session", "site", "trial"]).reset_index(drop=True)
        jobs.append((subj, g, stack_rows(g, mats), _rows_of(g, extra, "lick"), s))
    out = _pool(_parts_mouse, jobs, n_jobs)
    P = pd.concat([o[0] for o in out], ignore_index=True)
    R2 = pd.DataFrame([o[1] for o in out])
    x = x.merge(P, on=["subject", "session", "trial", "site"], how="left")
    x = x[x.include.astype(bool) & np.isfinite(x.log_rt)]
    counts.append(("  included, with a lick RT", len(x), x.session.nunique(), x.subject.nunique()))
    d = x.groupby(["subject", "session", "trial"], as_index=False).agg(
        log_rt=("log_rt", "first"), pre=("pre", "mean"), **{k: (k, "mean") for k in PARTS})
    counts.append(("  one row per trial (sites averaged)", len(d), d.session.nunique(), d.subject.nunique()))
    dd = detrend_session(d, ["log_rt", "pre"] + PARTS)
    sdm = dd.groupby(["subject", "session"])[PARTS].std().groupby("subject").mean()
    cr = []
    for (subj, ses), g in dd.groupby(["subject", "session"]):
        if len(g) < 30:
            continue
        for c in [c for c in PARTS if c != "L_win"] + ["pre"]:
            cr.append(dict(subject=subj, session=ses, part=c, rho=spearmanr(g[c], g.log_rt)[0]))
        for a, b in (("L_lick", "L_R_slow"), ("L_lick", "L_R"), ("R_fast", "R_slow"), ("L_lick", "R_fast")):
            cr.append(dict(subject=subj, session=ses, part=f"{a} x {b}", rho=spearmanr(g[a], g[b])[0]))
    cr = pd.DataFrame(cr)
    cmn = cr.groupby(["part", "subject"]).rho.mean().reset_index()
    rs = cmn.groupby("part").rho.agg(rho="mean", mice_neg=lambda v: f"{(v < 0).sum()}/{len(v)}",
                                     p=lambda v: wilcoxon(v).pvalue)
    rs["sd_within_session"] = sdm.mean().reindex(rs.index)
    res = pd.DataFrame([dict(subject=subj, n=len(g), **r) for subj, g in dd.groupby("subject")
                        for r in fit_rt_models(g, PART_MODELS, s.nfold, zero_sd=True)])
    summ = []
    for name, g in res.groupby("model", sort=False):
        row = dict(model=name, cv_r2_mean=g.cv_r2.mean(), cv_r2_median=g.cv_r2.median())
        for c in [c for c in g.columns if c.startswith("b_") and g[c].notna().any()]:
            v = g[c].dropna()
            row[c] = v.mean()
            row[c + "_neg"] = f"{(v < 0).sum()}/{len(v)}"
            row[c + "_p"] = wilcoxon(v).pvalue
        summ.append(row)
    w = res.pivot(index="subject", columns="model", values="cv_r2")
    inc = _increments(w, [("R_fast + R_slow", "R_fast"), ("R_fast + R_slow", "R_slow"), ("R_slow", "R_fast"),
                          ("L_lick + L_R", "L_lick"), ("L_lick + L_R", "L_R"), ("L_R", "L_lick"),
                          ("L_lick + L_R_fast + L_R_slow", "L_lick + L_R"),
                          ("L_lick + L_R_fast + L_R_slow", "R_fast + R_slow"),
                          ("lick parts", "base parts"), ("lick parts", "L_lick + L_R_fast + L_R_slow"),
                          ("L_tail", "tail"), ("tail", "L_lick + L_R")])
    return dict(parts_counts=pd.DataFrame(counts, columns=["step", "rows", "sessions", "mice"]),
                parts_da_r2_per_mouse=R2, parts_raw_correlations=rs.reset_index(), parts_fits_per_mouse=res,
                parts_fits_summary=pd.DataFrame(summ), parts_cv_increments=inc)


def tail_vs_q(site_trials, preds, inputs, s: Settings, region="latNAcc") -> dict:
    """Does the pre-cue DA tail predict RT beyond the behaviour model's value? Held-out tail (``pred_fir``)
    vs Q_sum / Q_max / Q_chosen for log RT (included trials, sites averaged, session mean and trend
    removed); standardized OLS per mouse, 5-fold held-out R2."""
    counts = []
    x = site_trials[site_trials.region == region]
    counts.append((f"{region} site-trials", len(x), x.session.nunique(), x.subject.nunique()))
    h = preds[preds.region == region][["site", "session", "trial", "pred_fir", "pred_exp2", "pred_last_only"]]
    x = x.merge(h, on=["site", "session", "trial"], how="left")
    x = x[x.include.astype(bool) & np.isfinite(x.log_rt)]
    counts.append(("included, with a lick RT", len(x), x.session.nunique(), x.subject.nunique()))
    x = x[np.isfinite(x.pred_fir)]
    counts.append(("with a held-out tail prediction", len(x), x.session.nunique(), x.subject.nunique()))
    d = (x.groupby(["subject", "session", "trial"], as_index=False)
         .agg(pre=("pre", "mean"), tail=("pred_fir", "mean"), tail_exp2=("pred_exp2", "mean"),
              tail_last=("pred_last_only", "mean"), log_rt=("log_rt", "first"), n_sites=("site", "nunique")))
    counts.append(("trials (sites averaged)", len(d), d.session.nunique(), d.subject.nunique()))
    q = pd.concat([inputs[x_]["table"][["session", "trial", "Q_left", "Q_right", "Q_sum", "Q_chosen", "Q_Delta"]]
                   for x_ in d.session.unique()])
    q["Q_max"] = q[["Q_left", "Q_right"]].max(axis=1)
    q["Q_absdiff"] = (q.Q_left - q.Q_right).abs()
    d = d.merge(q[["session", "trial", "Q_sum", "Q_max", "Q_chosen", "Q_absdiff"]], on=["session", "trial"], how="left")
    d = d[np.isfinite(d[["Q_sum", "Q_max", "Q_chosen"]]).all(axis=1)]
    counts.append(("with Q (finite)", len(d), d.session.nunique(), d.subject.nunique()))
    d["resid"] = d["pre"] - d["tail"]
    cols = ["pre", "tail", "tail_exp2", "tail_last", "resid", "log_rt", "Q_sum", "Q_max", "Q_chosen", "Q_absdiff"]
    dd = detrend_session(d, cols)
    pairs = [("tail", "Q_sum"), ("tail", "Q_max"), ("tail", "Q_chosen"), ("pre", "Q_sum"), ("resid", "Q_sum"),
             ("tail", "log_rt"), ("Q_sum", "log_rt"), ("Q_max", "log_rt"), ("pre", "log_rt"), ("resid", "log_rt")]
    cr = []
    for (subj, ses), g in dd.groupby(["subject", "session"]):
        if len(g) < 30:
            continue
        for a, b in pairs:
            cr.append(dict(subject=subj, session=ses, pair=f"{a} x {b}", rho=spearmanr(g[a], g[b])[0]))
    cr = pd.DataFrame(cr)
    cm_ = cr.groupby(["pair", "subject"]).rho.mean().reset_index()
    csum = cm_.groupby("pair").rho.agg(["mean", "count", lambda v: (v > 0).sum(), lambda v: wilcoxon(v).pvalue])
    csum.columns = ["rho_mouse_mean", "mice", "mice_pos", "p"]
    res = pd.DataFrame([dict(subject=subj, n=len(g), **r) for subj, g in dd.groupby("subject")
                        for r in fit_rt_models(g, Q_MODELS, s.nfold)])
    summ = []
    for name, g in res.groupby("model", sort=False):
        row = dict(model=name, cv_r2_mean=g.cv_r2.mean(), cv_r2_median=g.cv_r2.median())
        for c in [c for c in g.columns if c.startswith("b_") and g[c].notna().any()]:
            v = g[c].dropna()
            row[c] = v.mean()
            row[c + "_neg"] = f"{(v < 0).sum()}/{len(v)}"
            row[c + "_p"] = wilcoxon(v).pvalue
        summ.append(row)
    w = res.pivot(index="subject", columns="model", values="cv_r2")
    inc = _increments(w, [("tail + Q_sum", "Q_sum"), ("tail + Q_sum", "tail"), ("tail + Q_max", "Q_max"),
                          ("tail + Q_max", "tail"), ("tail + Q_chosen", "Q_chosen"), ("tail + Q_chosen", "tail"),
                          ("tail + Q_sum + resid", "tail + Q_sum"), ("pre + Q_sum", "Q_sum"), ("pre + Q_sum", "pre"),
                          ("Q_sum", "tail"), ("pre", "tail")])
    g = dd.copy()
    g["tail_t"] = g.groupby("session")["tail"].transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
    g["q_t"] = g.groupby("session").Q_sum.transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
    terc = g.groupby(["subject", "q_t", "tail_t"]).log_rt.mean().reset_index()
    return dict(tvq_counts=pd.DataFrame(counts, columns=["step", "trials", "sessions", "mice"]),
                tvq_correlations=csum.reset_index(), tvq_correlations_per_mouse=cm_, tvq_fits_per_mouse=res,
                tvq_fits_summary=pd.DataFrame(summ), tvq_cv_increments=inc, tvq_terciles_per_mouse=terc)


# ======================================================================================
# section 7: licks and ME as extra events (m12_impulse_events)
# ======================================================================================
EV_MODELS = ["base", "+lick", "+lick split", "+me", "+lick+me"]


def _events_mouse(args):
    subset, subj, d, M, E, s = args
    KS, KL = np.asarray(s.knots, float), np.asarray(s.knots_l, float)
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = demean(d.pre.to_numpy(float), codes, ng)[:, 0]
    trend = demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    fold = folds(d.session.to_numpy(), s.nfold)
    Xo = demean(fir_block(M["Ls"], M["C"], KS, s.lmax), codes, ng)
    blocks = {"base": [Xo], "+lick": [Xo, demean(E["lick"], codes, ng)]}
    if "lick_split" in E:
        blocks["+lick split"] = [Xo, demean(E["lick_split"], codes, ng)]
    if "me" in E:
        Xm = demean(np.asarray(E["me"], float), codes, ng)        # rows without ME removed by the caller
        blocks["+me"] = [Xo, Xm]
        blocks["+lick+me"] = [Xo, demean(E["lick"], codes, ng), Xm]
    cv, kern, other = [], [], []
    nk = len(KS)
    for m, bl in blocks.items():
        X = np.column_stack(bl)
        r2, _ = cv_r2(X, y, fold, trend, s.nfold)
        cv.append(dict(subset=subset, subject=subj, model=m, cv_r2=r2, n=len(y)))
        b = lsq(np.column_stack([X, trend]), y)
        kern += [dict(subset=subset, subject=subj, model=m, type=TYPES[c], lag=KS[k], h=b[c * nk + k])
                 for c in range(3) for k in range(nk)]
        off = 3 * nk
        if m == "+lick split":
            nl = len(KL)
            for j, name in enumerate(("reward licks", "other licks")):
                other += [dict(subset=subset, subject=subj, model=m, block=name, lag=KL[k], h=b[off + j * nl + k])
                          for k in range(nl)]
            other.append(dict(subset=subset, subject=subj, model=m, block="lick", lag=0.0, h=b[off + 2 * nl]))
            off += 2 * nl + 1
        elif "+lick" in m:
            other += [dict(subset=subset, subject=subj, model=m, block="lick", lag=KL[k], h=b[off + k])
                      for k in range(len(KL))]
            other.append(dict(subset=subset, subject=subj, model=m, block="lick", lag=0.0, h=b[off + len(KL)]))
            off += len(KL) + 1
        if "me" in m:
            mids = np.sqrt(KL[:-1] * KL[1:])
            other += [dict(subset=subset, subject=subj, model=m, block="me", lag=mids[k], h=b[off + k])
                      for k in range(len(mids))]
            other.append(dict(subset=subset, subject=subj, model=m, block="me", lag=0.0, h=b[off + len(mids)]))
    return cv, kern, other


def _kernel_stats(K):
    rows = []
    for (subset, subj, m), g in K[K.type == "R"].groupby(["subset", "subject", "model"]):
        g = g.sort_values("lag")
        h, lag = g.h.to_numpy(), g.lag.to_numpy()
        r = dict(subset=subset, subject=subj, model=m, h5=h[lag == 5][0],
                 early_5_10=h[(lag >= 5) & (lag <= 10)].mean(), slow_15_50=h[(lag >= 15) & (lag <= 50)].mean())
        try:
            p, _ = curve_fit(lambda t, a, ta: a * np.exp(-t / ta), lag, h, p0=[h[0] * 2, 8],
                             bounds=([-20, 0.5], [20, 1000]))
            r["tau_exp1"] = p[1]
        except Exception:
            r["tau_exp1"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def impulse_events(site_trials, mats, extra, s: Settings, n_jobs=4) -> dict:
    """Licks (kernel + licks in the window; split into reward licks and others) and ME (distributed lag)
    as extra events in the impulse model of latNAcc pre-cue DA; held-out R2 and the reward kernel."""
    x = _da_rows(site_trials)
    me_ses = {k for k, v in extra.items() if "me" in v}
    counts = [("DA lateral NAc site-trials with a pre-cue level", len(x), x.session.nunique(), x.subject.nunique(),
               x.group.nunique())]
    sm = x[x.session.isin(me_ses)]
    counts.append(("  in sessions with usable bottom-camera ME", len(sm), sm.session.nunique(), sm.subject.nunique(),
                   sm.group.nunique()))
    sessions = sorted(x.session.unique())
    lk = pd.concat([pd.DataFrame(dict(session=k, trial=extra[k]["trial"], lw=extra[k]["lick"][:, -1])) for k in sessions])
    xx = x.merge(lk, on=["session", "trial"])
    counts.append(("  site-trials with >= 1 lick inside the pre-cue window", int((xx.lw > 0).sum()), np.nan, np.nan,
                   np.nan))
    counts.append(("licks (S-4 v2, 40 ms refractory) in these sessions / of them after a reward, before the next cue",
                   sum(extra[k]["n_licks"] for k in sessions), sum(extra[k]["n_rew_licks"] for k in sessions),
                   np.nan, np.nan))
    jobs = []
    me_missing = [0, 0]
    for subset, d0 in (("all sessions", x), ("ME sessions", sm)):
        for subj, g in d0.groupby("subject"):
            g = g.sort_values(["session", "site", "trial"]).reset_index(drop=True)
            E = {}
            for key in ("lick", "lick_split", "me"):
                if (key == "me" and subset == "all sessions") or (key == "lick_split" and subset != "all sessions"):
                    continue
                E[key] = _rows_of(g, extra, key)
            if "me" in E:
                # review IMP-2 / M-1: site-trials with an ME lag bin without video (or before the grid) are removed
                # from every model of the ME subset (until 2026-12-19 those bins were 0)
                okm = np.isfinite(E["me"]).all(1)
                me_missing[0] += int((~okm).sum())
                me_missing[1] += int(len(okm))
                if not okm.all():
                    g = g[okm].reset_index(drop=True)
                    E = {k: v[okm] for k, v in E.items()}
            jobs.append((subset, subj, g, stack_rows(g, mats), E, s))
    counts.append(("  ME sessions: site-trials with an ME lag bin without video (removed) / site-trials",
                   me_missing[0], me_missing[1], np.nan, np.nan))
    out = _pool(_events_mouse, jobs, n_jobs)
    CV = pd.DataFrame([r for o in out for r in o[0]])
    K = pd.DataFrame([r for o in out for r in o[1]])
    O = pd.DataFrame([r for o in out for r in o[2]])
    rows = []
    for subset, g in CV.groupby("subset"):
        w = g.pivot(index="subject", columns="model", values="cv_r2")
        for m in [m for m in EV_MODELS if m in w]:
            r = dict(subset=subset, model=m, cv_r2_mean=w[m].mean(), cv_r2_median=w[m].median(), mice=len(w))
            if m != "base":
                v = w[m] - w["base"]
                r.update(gain_vs_base=v.mean(), mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue)
            rows.append(r)
    ks = _kernel_stats(K)
    rows2 = []
    for subset, g in ks.groupby("subset"):
        for stat in ("h5", "early_5_10", "slow_15_50", "tau_exp1"):
            w = g.pivot(index="subject", columns="model", values=stat)
            for m in [m for m in EV_MODELS if m in w]:
                r = dict(subset=subset, stat=stat, model=m, mean=w[m].mean(), median=w[m].median())
                if m != "base":
                    v = (w[m] - w["base"]).dropna()
                    r.update(change=v.mean(), change_median=v.median(), mice_lower=f"{(v < 0).sum()}/{len(v)}",
                             p=wilcoxon(v).pvalue)
                rows2.append(r)
    km = K.groupby(["subset", "model", "type", "lag"]).h.mean().reset_index()
    om = O.groupby(["subset", "model", "block", "lag"]).h.agg(["mean", "sem"]).reset_index()
    return dict(ev_counts=pd.DataFrame(counts, columns=["step", "rows", "sessions", "mice", "site_sessions"]),
                ev_cv_per_mouse=CV, ev_kernels_per_mouse=K, ev_lick_me_kernels_per_mouse=O,
                ev_cv_summary=pd.DataFrame(rows), ev_reward_kernel_stats_per_mouse=ks,
                ev_reward_kernel_stats_summary=pd.DataFrame(rows2), ev_kernels_mean=km, ev_lick_me_kernels_mean=om)


# ======================================================================================
# section 7: elapsed time vs disengagement (m12l2_elapsed_time)
# ======================================================================================
ELAPSED = ["s_prev", "s_resp", "s_lick"]
EL_MODELS = ["trend", "Eprev", "Elick", "E", "Rlast", "Eprev+Rlast", "Elick+Rlast", "E+Rlast", "impulseR", "impulse",
             "Eprev+impulse", "Elick+impulse", "E+impulseR", "E+impulse"]
EL_BINS = (4.5, 7, 9, 12, 16, 22, 30, 45, 70)
EL_LABELS = [f"{a:g}-{b:g}" for a, b in zip(EL_BINS[:-1], EL_BINS[1:])]
EL_GRID = np.geomspace(2, 300, 40)


def session_elapsed(inp: dict, s: Settings) -> pd.DataFrame:
    """Per trial, at T_i = go cue - 0.5 s: seconds since the last reward (``s_lastR``), the previous go
    cue (``s_prev``), the last responded outcome (``s_resp``) and the last lick (``s_lick``); events
    and licks before go cue - 1 s; none within ``none_s``: set to it."""
    cue, ev_t, ev_c = inp["go_cue"], inp["ev_t"], inp["ev_c"]
    licks = np.sort(inp["licks"])
    n = len(cue)
    T = cue - 0.5
    out = {k: np.full(n, np.nan) for k in ("s_lastR", "s_prev", "s_resp", "s_lick")}
    for i in range(n):
        if i > 0:
            out["s_prev"][i] = T[i] - cue[i - 1]
        j = np.arange(i)
        ok = (ev_t[j] < cue[i] - 1.0) & np.isfinite(ev_t[j])
        for key, m in (("s_lastR", ev_c[j] == 0), ("s_resp", ev_c[j] <= 1)):
            sel = j[ok & m]
            out[key][i] = T[i] - ev_t[sel].max() if len(sel) else s.none_s
        b = np.searchsorted(licks, cue[i] - 1.0)
        out["s_lick"][i] = T[i] - licks[b - 1] if b > 0 else s.none_s
    for k in ("s_lastR", "s_resp", "s_lick"):
        out[k] = np.minimum(out[k], s.none_s)
    return pd.DataFrame(dict(session=inp["session"], trial=inp["trial"], **out))


def _logtent(x, lk):
    return tent(np.clip(np.log(x), lk[0], lk[-1]), lk)


def _elapsed_mouse(args):
    target, subj, d, M, s = args
    KS = np.asarray(s.knots, float)
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = demean(d.y.to_numpy(float), codes, ng)[:, 0]
    trend = demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    fold = folds(d.session.to_numpy(), s.nfold)

    def dm(A):
        return demean(A, codes, ng)
    KN = {c: np.unique(np.round(np.log(np.quantile(d[c].to_numpy(float), np.asarray(s.knot_q))), 3))
          for c in ELAPSED + ["s_lastR"]}
    EB = {c: dm(_logtent(d[c].to_numpy(float), KN[c]))[:, 1:] for c in ELAPSED}
    E = np.column_stack([EB[c] for c in ELAPSED])
    Rl = dm(_logtent(d.s_lastR.to_numpy(float), KN["s_lastR"]))[:, 1:]
    Xo = dm(fir_block(M["Ls"], M["C"], KS, s.lmax))
    nk = len(KS)
    XR = Xo[:, :nk]
    blocks = {"trend": np.zeros((len(y), 0)), "E": E, "Rlast": Rl, "E+Rlast": np.column_stack([E, Rl]),
              "impulseR": XR, "impulse": Xo, "E+impulseR": np.column_stack([E, XR]),
              "E+impulse": np.column_stack([E, Xo]), "Eprev": EB["s_prev"], "Elick": EB["s_lick"],
              "Eprev+Rlast": np.column_stack([EB["s_prev"], Rl]), "Elick+Rlast": np.column_stack([EB["s_lick"], Rl]),
              "Eprev+impulse": np.column_stack([EB["s_prev"], Xo]),
              "Elick+impulse": np.column_stack([EB["s_lick"], Xo])}
    cv, pred = [], {}
    for m, X in blocks.items():
        r2, p = cv_r2(X, y, fold, trend, s.nfold)
        cv.append(dict(target=target, subject=subj, model=m, cv_r2=r2, n=len(y)))
        pred[m] = p
    curves = []
    for m in ("E", "E+Rlast", "E+impulse", "Rlast"):
        b = lsq(np.column_stack([blocks[m], trend]), y)
        names = (ELAPSED if m.startswith("E") else []) + (["s_lastR"] if "Rlast" in m else [])
        off = 0
        for name in names:
            lk = KN[name]
            coef = np.r_[0.0, b[off:off + len(lk) - 1]]
            off += len(lk) - 1
            inside = (np.log(EL_GRID) >= lk[0]) & (np.log(EL_GRID) <= lk[-1])
            h = np.interp(np.log(EL_GRID), lk, coef)
            h = h - h[inside].mean()
            curves += [dict(target=target, subject=subj, model=m, term=name, knot=EL_GRID[k], h=h[k])
                       for k in range(len(EL_GRID)) if inside[k]]
    pr = d[["subject", "session", "trial", "s_lastR", "s_prev", "s_resp", "s_lick"]].copy()
    pr["target"], pr["obs"] = target, y
    for m in ("E", "E+Rlast", "impulse", "E+impulse"):
        pr[f"pred_{m}"] = pred[m]
    return cv, curves, pr


def _el_raw_slopes(P, ycol="obs"):
    rows = []
    for fixed in ("s_prev", "s_lick"):
        x = P[P.s_lastR.between(EL_BINS[0], EL_BINS[-1]) & P[fixed].between(EL_BINS[0], EL_BINS[-1])].copy()
        x["fb"] = pd.cut(x[fixed], list(EL_BINS), right=False).cat.codes
        x["rb"] = pd.cut(x.s_lastR, list(EL_BINS), right=False).cat.codes
        for (tg, subj), g in x.groupby(["target", "subject"]):
            yy = g[ycol].to_numpy()
            ok = np.isfinite(yy)
            g, yy = g[ok], yy[ok]
            D = pd.get_dummies(g.fb).to_numpy(float)
            b1 = np.linalg.lstsq(np.column_stack([D, np.log(g.s_lastR)]), yy, rcond=None)[0][-1]
            D2 = pd.get_dummies(g.rb).to_numpy(float)
            b2 = np.linalg.lstsq(np.column_stack([D2, np.log(g[fixed])]), yy, rcond=None)[0][-1]
            rows.append(dict(target=tg, subject=subj, fixed=fixed, per_log_s_reward_at_fixed=b1,
                             per_log_s_fixed_at_fixed_reward=b2, n=len(g)))
    return pd.DataFrame(rows)


def elapsed_time(site_trials, trials, inputs, mats, s: Settings, n_jobs=4) -> dict:
    """Is the reward-time effect on pre-cue DA and RT time since the last reward, or time since the animal
    last did anything (previous go cue, last responded outcome, last lick)? Held-out R2 of elapsed-time
    terms, the last-reward term and the impulse kernels; raw cells and slopes at fixed elapsed time."""
    counts = []
    x = _da_rows(site_trials)
    counts.append(("DA", "lateral NAc site-trials with a pre-cue level", len(x), x.session.nunique(), x.subject.nunique()))
    t = trials[["subject", "session", "trial", "include", "log_rt"]]
    t = t[t.include.astype(bool) & np.isfinite(t.log_rt)].copy()
    t["group"] = t.session
    counts.append(("RT", "included trials with a lick RT", len(t), t.session.nunique(), t.subject.nunique()))
    sessions = sorted(set(x.session) | set(t.session))
    el = pd.concat([session_elapsed(inputs[k], s) for k in sessions], ignore_index=True)
    jobs = []
    for target, d in (("DA", x.rename(columns={"pre": "y"})), ("RT", t.rename(columns={"log_rt": "y"}))):
        d = d.merge(el, on=["session", "trial"], how="left")
        d = d[np.isfinite(d.s_prev)]
        counts.append((target, "  with a previous trial (trial 0 of each session dropped)", len(d),
                       d.session.nunique(), d.subject.nunique()))
        for c in ("s_lastR", "s_resp", "s_lick"):
            counts.append((target, f"    of these, {c} none within {s.none_s:g} s (set to it)",
                           int((d[c] >= s.none_s).sum()), np.nan, np.nan))
        d = d.sort_values(["session", "group", "trial"]).reset_index(drop=True)
        M = stack_rows(d, mats)
        for subj, g in d.groupby("subject"):
            ix = g.index.to_numpy()
            jobs.append((target, subj, g.reset_index(drop=True), {k: v[ix] for k, v in M.items()}, s))
    out = _pool(_elapsed_mouse, jobs, n_jobs)
    CV = pd.DataFrame([r for o in out for r in o[0]])
    CU = pd.DataFrame([r for o in out for r in o[1]])
    P = pd.concat([o[2] for o in out], ignore_index=True)
    xr = P[P.target == "RT"]
    vs = ["s_lastR", "s_prev", "s_resp", "s_lick"]
    corr = sum(g[vs].corr(method="spearman") for _, g in xr.groupby("subject")) / xr.subject.nunique()
    w = CV.pivot_table(index=["target", "subject"], columns="model", values="cv_r2").reset_index()
    cvs = pd.DataFrame([dict(target=tg, model=m, mean=g[m].mean(), median=g[m].median(), mice=len(g))
                        for tg, g in w.groupby("target") for m in EL_MODELS])
    comps = [("Eprev+Rlast", "Eprev"), ("Eprev+impulse", "Eprev"), ("Elick+Rlast", "Elick"),
             ("Elick+impulse", "Elick"), ("Eprev+impulse", "impulse"), ("Elick+impulse", "impulse"),
             ("E+Rlast", "E"), ("E+impulseR", "E"), ("E+impulse", "E"), ("E+impulse", "impulse"),
             ("E+Rlast", "Rlast"), ("E+impulseR", "impulseR"), ("impulse", "E"), ("Rlast", "E")]
    inc = pd.concat([_increments(g, comps).assign(target=tg) for tg, g in w.groupby("target")], ignore_index=True)
    cells = []
    for fixed in ("s_prev", "s_lick"):
        q = P[P.s_lastR.between(EL_BINS[0], EL_BINS[-1]) & P[fixed].between(EL_BINS[0], EL_BINS[-1])].copy()
        q["fb"] = np.array(EL_LABELS)[pd.cut(q[fixed], list(EL_BINS), right=False).cat.codes]
        q["rb"] = np.array(EL_LABELS)[pd.cut(q.s_lastR, list(EL_BINS), right=False).cat.codes]
        g = q.groupby(["target", "subject", "fb", "rb"])
        m = g[["obs", "pred_E", "pred_E+Rlast", "pred_E+impulse"]].mean()
        m["size"] = g.size()
        m = m[m["size"] >= s.min_cell].reset_index()
        m["fixed"] = fixed
        cells.append(m)
    cells = pd.concat(cells)
    cs = cells.groupby(["fixed", "target", "fb", "rb"]).agg(obs=("obs", "mean"), mice=("subject", "nunique")).reset_index()
    sl = _el_raw_slopes(P)
    slp = {m: _el_raw_slopes(P, f"pred_{m}") for m in ("E", "E+Rlast", "E+impulse")}
    rows = []
    for (tg, fixed), g in sl.groupby(["target", "fixed"]):
        for c in ("per_log_s_reward_at_fixed", "per_log_s_fixed_at_fixed_reward"):
            r = dict(target=tg, fixed=fixed, slope=c, obs=g[c].mean(), mice_neg=f"{(g[c] < 0).sum()}/{len(g)}",
                     p=wilcoxon(g[c]).pvalue)
            for m, q in slp.items():
                r[f"pred_{m}"] = q[(q.target == tg) & (q.fixed == fixed)][c].mean()
            rows.append(r)
    return dict(el_counts=pd.DataFrame(counts, columns=["target", "step", "rows", "sessions", "mice"]),
                el_corr_rt_rows=corr.reset_index(names="variable"), el_cv_per_mouse=CV, el_term_curves_per_mouse=CU,
                el_cv_summary=cvs, el_cv_comparisons=inc, el_raw_cells_per_mouse=cells, el_raw_cells_summary=cs,
                el_raw_slopes_per_mouse=sl, el_raw_slopes_summary=pd.DataFrame(rows))


# ======================================================================================
# section 7: outcome response by the previous outcome (m12_response_by_prev)
# ======================================================================================
def window_centres(windows: pd.DataFrame, regions) -> Dict[str, Dict[str, float]]:
    """Centre (s from the outcome) of each S-4 window; ``data_A`` per region (ME: ``ME_bottom``)."""
    w = windows
    fixed = {r.window: (r.start_s + r.end_s) / 2 for r in w[w.group == "all"].itertuples()}
    out = {}
    for reg in regions:
        grp = ME_TRACE if reg == "ME" else reg
        m = (w.group == grp) & (w.window == "data_A")
        out[reg] = {**fixed, **({"data_A": float((w[m].start_s + w[m].end_s).iloc[0] / 2)} if m.any() else {})}
    return out


def _prev_mouse_diff(S, col, s):
    m = S.groupby(["region", "subject", "site", "session", "cur", "prev"])[col].agg(["mean", "size"]).reset_index()
    m = m[m["size"] >= s.min_cell_prev]
    w = m.pivot_table(index=["region", "subject", "site", "session", "cur"], columns="prev", values="mean").dropna()
    w["d"] = w["R"] - w["U"]
    w = w.reset_index()
    return (w.groupby(["region", "subject", "site", "cur"]).d.mean().reset_index()
            .groupby(["region", "subject", "cur"]).d.mean().reset_index())


def _prev_mouse_cells(S, col, s):
    m = S.groupby(["region", "subject", "site", "session", "cur", "prev"])[col].agg(["mean", "size"]).reset_index()
    m = m[m["size"] >= s.min_cell_prev]
    return (m.groupby(["region", "subject", "site", "cur", "prev"])["mean"].mean().reset_index()
            .groupby(["region", "subject", "cur", "prev"])["mean"].mean().reset_index())


def _prev_regress(S, w):
    rows = []
    for (reg, subj, cur), g in S.groupby(["region", "subject", "cur"]):
        g = g[np.isfinite(g[w]) & np.isfinite(g[f"tail_{w}"])]
        if len(g) < 50:
            continue
        codes, uniq = pd.factorize(g.site + "|" + g.session)
        ng = len(uniq)
        dm = lambda v: demean(np.asarray(v, float), codes, ng)  # noqa: E731
        pr = dm(g.prev_rewarded.astype(float))[:, 0]
        pre = dm(g.baseline_precue)[:, 0]
        r = dict(region=reg, subject=subj, cur=cur, window=w, n=len(g))
        for name, y, X in (("raw", g[w], [pr]), ("raw - model tail", g[f"{w}_tc"], [pr]),
                           ("raw ~ prevR + pre", g[w], [pr, pre]), ("bs", g[f"{w}_bs"], [pr]),
                           ("model tail at window", g[f"tail_{w}"], [pr]), ("pre", g.baseline_precue, [pr]),
                           ("model tail at cue", g.tail_cue, [pr])):
            b = np.linalg.lstsq(np.column_stack(X), dm(y)[:, 0], rcond=None)[0]
            r[name] = b[0]
            if name == "raw ~ prevR + pre":
                r["pre weight"] = b[1]
        rows.append(r)
    return pd.DataFrame(rows)


def response_by_prev(site_trials, trials4, signals4, windows4, inputs, mats, fit, s: Settings) -> dict:
    """Does the outcome response depend on the previous outcome beyond the pre-cue tail? S-4 rows of kept
    trials after a responded, non-auto-water trial; prev R - prev U per window, raw / baseline-subtracted
    / minus the held-out tail at the window centre; regressions within site-session."""
    regions = list(s.tail_regions)
    counts = []
    T = trials4[["subject", "ses_idx", "trial", "outcome", "responded", "auto_water", "kept",
                 "rewarded"]].sort_values(["ses_idx", "trial"])
    g = T.groupby("ses_idx")
    T["prev_ok"] = g.responded.shift(1, fill_value=False) & ~g.auto_water.shift(1, fill_value=False).astype(bool)
    T["prev_rewarded"] = g.rewarded.shift(1, fill_value=False).astype(bool)
    S = s4_signals(signals4)
    S = S[S.region.isin(regions)]
    st_ = site_trials[["subject", "session", "trial", "region", "site", "pre"]]
    st_ = st_[st_.region.isin(regions) & np.isfinite(st_.pre)]
    for reg in regions:
        x = S[S.region == reg]
        counts.append((reg, "S-4 signal rows (trials x site)", len(x), x.ses_idx.nunique(), x.subject.nunique(),
                       x.site.nunique()))
    S = S[S.site.isin(set(st_.site))].merge(T[["ses_idx", "trial", "outcome", "prev_ok", "prev_rewarded"]],
                                            on=["ses_idx", "trial"])
    for reg in regions:
        x = S[S.region == reg]
        counts.append((reg, "sites kept by the site rule", len(x), x.ses_idx.nunique(), x.subject.nunique(),
                       x.site.nunique()))
    S = S[S.kept.astype(bool)]
    for reg in regions:
        x = S[S.region == reg]
        counts.append((reg, "kept (responded, no auto water, not after it)", len(x), x.ses_idx.nunique(),
                       x.subject.nunique(), x.site.nunique()))
    S = S[S.prev_ok & np.isfinite(S.baseline_precue)]
    for reg in regions:
        x = S[S.region == reg]
        counts.append((reg, "previous trial responded, not auto water; pre-cue level", len(x), x.ses_idx.nunique(),
                       x.subject.nunique(), x.site.nunique()))
    S = S.rename(columns={"ses_idx": "session"})
    S["subject"] = S["subject"].astype(str)
    S["cur"] = np.where(S.rewarded, "R", "U")
    S["prev"] = np.where(S.prev_rewarded, "R", "U")
    centres = window_centres(windows4, regions)
    tr_out = T.set_index(["ses_idx", "trial"]).outcome
    tev = {}
    for ses in sorted(S.session.unique()):
        trials_s = inputs[ses]["trial"]
        outcome = tr_out.loc[ses].reindex(trials_s).to_numpy(float)
        tev[ses] = {f"{reg}:{w}": events(inputs[ses], s, outcome + c) for reg in regions for w, c in centres[reg].items()}
    KS = np.asarray(s.knots, float)
    parts = []
    for (reg, subj), x in S.groupby(["region", "subject"]):
        f = fit["folds"][(reg, subj)]
        ker, fold_of = f["fold_ker"], f["fold_of"]
        x = x.copy()
        for w in s.prev_windows:
            vals = np.full(len(x), np.nan)
            if w in centres[reg]:
                for ses, ix in x.groupby("session").indices.items():
                    trial_s, Ls, Ln, C, P = tev[ses][f"{reg}:{w}"]
                    pos = pd.Series(np.arange(len(trial_s)), index=trial_s).reindex(x.trial.to_numpy()[ix]).to_numpy()
                    vals[ix] = fir_block(Ls[pos], C[pos], KS, s.lmax) @ ker[fold_of[ses]]
            x[f"tail_{w}"] = vals
        vals = np.full(len(x), np.nan)
        for ses, ix in x.groupby("session").indices.items():
            trial_s, Ls, Ln, C, P = mats[ses]
            pos = pd.Series(np.arange(len(trial_s)), index=trial_s).reindex(x.trial.to_numpy()[ix]).to_numpy()
            vals[ix] = fir_block(Ls[pos], C[pos], KS, s.lmax) @ ker[fold_of[ses]]
        x["tail_cue"] = vals
        parts.append(x)
    S = pd.concat(parts, ignore_index=True)
    for w in s.prev_windows:
        S[f"{w}_tc"] = S[w] - S[f"tail_{w}"]
    counts = pd.DataFrame(counts, columns=["region", "step", "rows", "sessions", "mice", "sites"])
    for reg in regions:
        x = S[S.region == reg]
        for cur in ("R", "U"):
            for prev in ("R", "U"):
                y = x[(x.cur == cur) & (x.prev == prev)]
                counts.loc[len(counts)] = (reg, f"  current {cur}, previous {prev}", len(y), y.session.nunique(),
                                           y.subject.nunique(), y.site.nunique())
    cells, diffs = [], []
    for w in s.prev_windows:
        for kind, col in (("raw", w), ("bs", f"{w}_bs"), ("raw - model tail", f"{w}_tc")):
            c = _prev_mouse_cells(S, col, s)
            c["window"], c["kind"] = w, kind
            cells.append(c)
            d = _prev_mouse_diff(S, col, s)
            d["window"], d["kind"] = w, kind
            diffs.append(d)
    for col, kind in (("baseline_precue", "pre-cue level"), ("tail_cue", "model tail at cue")):
        d = _prev_mouse_diff(S, col, s)
        d["window"], d["kind"] = "-", kind
        diffs.append(d)
    for w in s.prev_windows:
        d = _prev_mouse_diff(S, f"tail_{w}", s)
        d["window"], d["kind"] = w, "model tail at window"
        diffs.append(d)
    cells = pd.concat(cells)
    diffs = pd.concat(diffs)
    ds = diffs.groupby(["region", "window", "kind", "cur"]).d.agg(
        mean="mean", mice="size", pos=lambda v: int((v > 0).sum()),
        p=lambda v: wilcoxon(v).pvalue if len(v) > 1 and np.any(v != 0) else np.nan).reset_index()
    cs = cells.groupby(["region", "window", "kind", "cur", "prev"])["mean"].mean().unstack("prev").reset_index()
    R = pd.concat([_prev_regress(S, w) for w in s.prev_windows], ignore_index=True)
    cols = ["raw", "bs", "raw - model tail", "raw ~ prevR + pre", "pre weight", "pre", "model tail at cue",
            "model tail at window"]
    rows = []
    for (reg, w, cur), g in R.groupby(["region", "window", "cur"]):
        r = dict(region=reg, window=w, cur=cur, mice=len(g))
        for c in cols:
            r[c] = g[c].mean()
            if c != "pre weight":
                r[f"{c} pos"] = int((g[c] > 0).sum())
                r[f"{c} p"] = wilcoxon(g[c]).pvalue
        rows.append(r)
    return dict(prev_counts=counts, prev_cells_per_mouse=cells, prev_diff_per_mouse=diffs, prev_diff_summary=ds,
                prev_cells_summary=cs, prev_regress_per_mouse=R, prev_regress_summary=pd.DataFrame(rows))


# ======================================================================================
# section 7: cue response by RT (precue_state_m12.cue_traces)
# ======================================================================================
def cue_traces(recs, inc, s: Settings) -> pd.DataFrame:
    """z - pre-cue level around the go cue on included trials with RT 0.3-0.45 s and 0.45-1 s (session
    mean when >= 5 trials), session -> site -> mouse (fip_19 cell 18)."""
    rt_bins = ((s.slow_rt_s, 0.45), (0.45, 1.0))
    lags = np.arange(-1.0, 1.5 + 1e-9, 1 / s.fs)
    rows = []
    by_ses = {x: g for x, g in inc[inc.region != "ME"].groupby("session")}
    for rec in recs:
        g_ses = by_ses.get(rec["ses_idx"])
        if g_ses is None:
            continue
        for site, g_site in g_ses.groupby("site"):
            ch = g_site["channel"].iloc[0]
            z = su.zscore(rec["z"][ch])
            for lo, hi in rt_bins:
                g = g_site[g_site["rt"].between(lo, hi)]
                if len(g) < 5:
                    continue
                seg = su.peri_event_grid(z, rec["t0"], s.fs, g["go_cue_time"].to_numpy(), lags)
                rows.append(dict(subject=str(rec["subject_id"]), site=site, region=g_site["region"].iloc[0],
                                 rt_bin=f"{lo:g}–{hi:g} s", trace=np.nanmean(seg - g["pre"].to_numpy()[:, None], 0)))
    df = pd.DataFrame(rows)
    out = []
    for (region, rt_bin), g in df.groupby(["region", "rt_bin"]):
        site = g.groupby(["subject", "site"])["trace"].apply(lambda t: np.mean(np.stack(t.to_numpy()), 0))
        animal = site.groupby(level="subject").apply(lambda t: np.mean(np.stack(t.to_numpy()), 0))
        for subj, tr in animal.items():
            out.append(pd.DataFrame(dict(region=region, rt_bin=rt_bin, subject=subj, lag=lags, value=tr)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["region", "rt_bin", "subject", "lag", "value"])


# ======================================================================================
# section 5: is stage 4's pre-cue dependence on Q the outcome history in seconds?
# (trial set copied from outcome_coding: site_rule_me, trial_set, signal_frame)
# ======================================================================================
S4_LICK_MEASURES = ["licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration"]
S4_WINDOWS = ["early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1", "rachel_0.33_1.5", "data_A"]


def _count(rows, tset, step, df):
    rows.append(dict(set=tset, step=step, rows=len(df), sessions=df["ses_idx"].nunique() if len(df) else 0,
                     sites=df["site"].nunique() if "site" in df else np.nan,
                     mice=df["subject"].nunique() if len(df) else 0,
                     trials=df[["ses_idx", "trial"]].drop_duplicates().shape[0] if "trial" in df and len(df) else 0))


def site_rule_me(table, me_root, log=None):
    """Stage 4's site rule: only sessions with usable ME count, FIP sites and ME as a site
    (outcome_coding.site_rule_me). Returns ``(keep, sites)``; ``keep`` = ``(ses_idx, signal)``."""
    me_ok = set(me_sessions(me_root, "BottomCamera"))
    rmap = dict(cfg.REGION_MAP)
    rmap[ME_TRACE] = "ME"
    sites, _, chans = select_sites_with_me(
        table, me_ok, need_me=True, me_channel=ME_TRACE, region_map=rmap,
        channel_order=list(cfg.CHANNEL_ORDER) + [cfg.fip_key(ME_TRACE)],
        regions=list(cfg.REGION_ORDER) + ["ME"], log=log)
    keep = pd.DataFrame([(x, cfg.fip_key(c)) for x, cs in chans.items() for c in cs],
                        columns=["ses_idx", "signal"]).drop_duplicates()
    return keep, sites


def s4_trial_set(trials, signals, keep, poor, s: Settings, counts) -> pd.DataFrame:
    """Stage 4's trial set (outcome_coding.trial_set, the bottom camera only)."""
    from shared import matching as mt
    tset = "section 5"
    me_ses = keep.loc[keep["signal"] == ME_TRACE, "ses_idx"].unique()
    t = trials[trials["ses_idx"].isin(set(me_ses))].copy()
    _count(counts, tset, "trials of sessions with a kept ME site", t)
    t = t[t["kept"]]
    _count(counts, tset, "  kept (responded, no auto water, not after auto water)", t)
    t = t[~t["ses_idx"].isin(poor)]
    _count(counts, tset, f"  poor_model_fit sessions out ({len(poor)} flagged in the asset)", t)
    t = t.dropna(subset=[s.expectation] + S4_LICK_MEASURES)
    _count(counts, tset, f"  with {s.expectation} and the lick measures", t)
    sd = t.groupby(["ses_idx", "rewarded"])[s.expectation].std().unstack().min(axis=1)
    flat = set(sd.index[~(sd >= s.s5_min_rpe_sd)])
    t = t[~t["ses_idx"].isin(flat)]
    _count(counts, tset, f"  RPE not flat (within-outcome SD >= {s.s5_min_rpe_sd}; {len(flat)} sessions out)", t)
    t = t[t.groupby(["ses_idx", "rewarded"])["trial"].transform("size") >= s.s5_min_cell]
    _count(counts, tset, f"  session x outcome cells >= {s.s5_min_cell} trials", t)
    cols = {"baseline_precue": "me_pre", "baseline_preoutcome": "me_preout", **{w: f"me_{w}" for w in S4_WINDOWS}}
    me = signals.loc[signals["signal"] == ME_TRACE, ["ses_idx", "trial"] + list(cols)].rename(columns=cols)
    t = t.merge(me, on=["ses_idx", "trial"], how="left")
    t = t.dropna(subset=[f"me_{w}" for w in ("early_0_0.5", "late_0.5_2", "full_0_2")])
    _count(counts, tset, "  with ME window values", t)
    t = t[t.groupby(["ses_idx", "rewarded"])["trial"].transform("size") >= s.s5_min_cell]
    _count(counts, tset, f"  cells still >= {s.s5_min_cell} trials = stage 4's trial set", t)
    return mt.add_bins(t.reset_index(drop=True), "Q_chosen", s.s5_q_bins, name="q_bin")


def s4_signal_frame(t, signals, keep, s: Settings, counts) -> pd.DataFrame:
    """One row per site x session x trial of ``t`` (outcome_coding.signal_frame): ``pre``, ``preout``,
    the window levels; ME sites ``<subject>|ME_bottom``."""
    tset = "section 5"
    sg = signals.merge(keep, on=["ses_idx", "signal"])
    sg = sg[sg["region"].isin(["PL", "latNAcc", "ME"])]
    cols = ["ses_idx", "trial", "region", "site", "signal", "baseline_precue", "baseline_preoutcome"] + S4_WINDOWS
    d = sg[cols].merge(t, on=["ses_idx", "trial"], how="inner")
    me = d["region"] == "ME"
    d.loc[me, "site"] = d.loc[me, "subject"].astype(str) + "|" + d.loc[me, "signal"]
    d = d.rename(columns={"baseline_precue": "pre", "baseline_preoutcome": "preout"})
    base = ["early_0_0.5", "late_0.5_2", "full_0_2"]
    need = ["pre", "me_pre", "rt", "trial_frac", s.expectation] + base + [f"me_{w}" for w in base] + \
        [f"licks_{w}" for w in base]
    _count(counts, tset, "site x session x trial rows", d)
    d = d.dropna(subset=need).reset_index(drop=True)
    _count(counts, tset, "  response, pre-cue level, ME and lick values finite (stage 4's rows)", d)
    return d


def s5_frame(d, inputs, mats, fit, s: Settings, counts) -> pd.DataFrame:
    """Section 5's covariates on stage 4's rows: the held-out tail at the pre-cue window (``tail_cue``)
    and at the centre of the response window (``tail_win``; events before the current go cue - 1 s),
    exponential tails with fixed tau (R, U, N; sensitivity), log seconds since the last outcome and
    since the last reward (elapsed time), the time since the previous outcome (``dt1``); rows with
    every covariate finite."""
    d = d.copy()
    d["subject"] = d["subject"].astype(str)
    d["session"] = d["ses_idx"]
    centre = {"full_0_2": 1.0, "early_0_0.5": 0.25, "late_0.5_2": 1.25}[s.s5_window]
    mats_win = {x: events(inputs[x], s, inputs[x]["outcome"] + centre) for x in sorted(d.session.unique())}
    d["tail_cue"] = fold_tails(fit, d, mats, s).to_numpy()
    d["tail_win"] = fold_tails(fit, d, mats_win, s).to_numpy()
    el = pd.concat([session_elapsed(inputs[x], s) for x in sorted(d.session.unique())], ignore_index=True)
    d = d.merge(el[["session", "trial", "s_lastR", "s_resp"]], on=["session", "trial"], how="left")
    d["log_s_lastR"], d["log_s_resp"] = np.log(d.s_lastR), np.log(d.s_resp)
    for tau in s.fixed_taus:
        for c, ty in enumerate(TYPES):
            d[f"exp{tau:g}_{ty}"] = np.nan
        for ses, ix in d.groupby("session").indices.items():
            trial_s, Ls, Ln, C, P = mats[ses]
            pos = pd.Series(np.arange(len(trial_s)), index=trial_s).reindex(d.trial.to_numpy()[ix]).to_numpy().astype(int)
            E = exp_block(Ls[pos], C[pos], tau, s.lmax)
            for c, ty in enumerate(TYPES):
                d.loc[d.index[ix], f"exp{tau:g}_{ty}"] = E[:, c]
    tr4 = pd.concat([pd.DataFrame(dict(session=x, trial=inputs[x]["trial"], go_cue=inputs[x]["go_cue"],
                                       outcome=inputs[x]["outcome"])) for x in sorted(d.session.unique())])
    tr4["prev_outcome"] = tr4.groupby("session").outcome.shift(1)
    tr4["dt1"] = tr4.go_cue - tr4.prev_outcome
    d = d.merge(tr4[["session", "trial", "dt1"]], on=["session", "trial"], how="left")
    lags = [f"R{k}" for k in range(1, s.n_lags + 1)]
    need = ["tail_cue", "tail_win", "log_s_lastR", "log_s_resp"] + lags
    _count(counts, "section 5", "  rows with a held-out tail (mouse x signal fitted), lags R1-R6, elapsed time", d.dropna(subset=need))
    # rows without every covariate are kept, flagged: the no-covariate fit is also run on all of stage 4's
    # rows (it reproduces stage 4's pre-cue slopes); every comparison uses the flagged rows only
    d["s5_ok"] = d[need].notna().all(axis=1)
    for reg in ("latNAcc", "PL", "ME"):
        _count(counts, "section 5", f"    {LABEL[reg]}", d[d.s5_ok & (d.region == reg)])
    w = s.s5_window
    d["post"] = d[w]
    d["change"] = d[w] - d["pre"]
    d["pre_tc"] = d["pre"] - d["tail_cue"]
    d["post_tc"] = d[w] - d["tail_win"]
    d["change_tc"] = d["post_tc"] - d["pre_tc"]
    d["pre_resp"] = d["pre"]
    return d


def s5_covsets(s: Settings) -> Dict[str, list]:
    lags = [f"R{k}" for k in range(1, s.n_lags + 1)]
    el = ["log_s_resp", "log_s_lastR"]
    out = {"none": [], "tail": ["tail_cue"], "lags + elapsed": lags + el, "tail + lags + elapsed": ["tail_cue"] + lags + el}
    for tau in s.fixed_taus:
        out[f"exp tail {tau:g} s"] = [f"exp{tau:g}_{ty}" for ty in TYPES]
    return out


def carryover(d: pd.DataFrame, s: Settings) -> dict:
    """Section 5. (a) pre-cue level by Q_chosen tercile (within session x current outcome) within the
    previous outcome and bins of the time since it; (b) the pre-cue RPE slope (stage 4's model) with
    each covariate set, and the identity; (c) slopes of pre, post and change with the held-out tail
    removed; the reward-history weights of change with and without the tail removed."""
    T = {}
    model = trm.Model(expectation=s.expectation)
    d_all, d = d, d[d["s5_ok"]].reset_index(drop=True)
    x = d.copy()
    # previous trial: rewarded, responded unrewarded, or no response (no outcome time)
    x["prev"] = np.where(~np.isfinite(x.dt1), "N", np.where(x["R1"] > 0, "R", "U"))
    x["dt_bin"] = pd.cut(x.dt1, list(s.s5_dt_bins)).astype(str)
    raw = []
    for keys in (["region", "prev"], ["region", "prev", "dt_bin"]):
        m = (x.groupby(keys + ["subject", "site", "ses_idx", "q_bin"])[["pre", "pre_tc", "tail_cue"]].mean()
             .groupby(level=keys + ["subject", "site", "q_bin"]).mean()
             .groupby(level=keys + ["subject", "q_bin"]).mean().reset_index())
        m["by"] = "+".join(keys[1:])
        raw.append(m)
    raw = pd.concat(raw, ignore_index=True)
    raw["dt_bin"] = raw["dt_bin"].fillna("all")
    T["s5_raw_tercile_mouse"] = raw
    hi = raw[raw.q_bin == s.s5_q_bins - 1].set_index(["region", "by", "prev", "dt_bin", "subject"])
    lo = raw[raw.q_bin == 0].set_index(["region", "by", "prev", "dt_bin", "subject"])
    dif = (hi[["pre", "pre_tc", "tail_cue"]] - lo[["pre", "pre_tc", "tail_cue"]]).dropna(how="all").reset_index()
    rows = []
    for k, g in dif.groupby(["region", "by", "prev", "dt_bin"]):
        for c in ("pre", "pre_tc", "tail_cue"):
            v = g[c].dropna()
            rows.append(dict(zip(["region", "by", "prev", "dt_bin"], k), measure=c, high_minus_low=v.mean(),
                             sem=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                             mice=len(v), mice_pos=int((v > 0).sum()), p=_wil(v)))
    T["s5_raw_tercile_summary"] = pd.DataFrame(rows)
    # (b) pre-cue RPE slope with covariates, and the identity
    fits, idents = [], []
    for nname, nuis in s.nuis.items():
        for cname, covs in s5_covsets(s).items():
            f = trm.fit_sessions(d, {"pre": "pre_resp"}, model, nuis, covs, conventions=("post",),
                                 min_trials=s.s5_min_trials, min_per_outcome=s.s5_min_per_outcome)
            fits.append(f.assign(nuisance=nname, covset=cname))
            if covs:
                idn = trm.decompose(d, {"pre": "pre_resp"}, model, nuis, covs, conventions=("post",),
                                    min_trials=s.s5_min_trials, min_per_outcome=s.s5_min_per_outcome)
                idents.append(idn.assign(nuisance=nname, covset=cname))
    for nname, nuis in s.nuis.items():   # stage 4's rows, no covariate: stage 4's pre-cue slopes
        f = trm.fit_sessions(d_all, {"pre": "pre_resp"}, model, nuis, (), conventions=("post",),
                             min_trials=s.s5_min_trials, min_per_outcome=s.s5_min_per_outcome)
        fits.append(f.assign(nuisance=nname, covset="none, all stage 4 rows"))
    fits = pd.concat(fits, ignore_index=True)
    T["s5_slope_fits"] = fits
    r = trm.summarise(fits, ["region", "nuisance", "covset"], ["reward", "rpe_rew", "rpe_unrew"])
    T["s5_slope_summary"], T["s5_slope_mouse"] = r["summary"], r["mouse"]
    T["s5_slope_change"] = trm.paired_change(r["mouse"], ["region", "nuisance", "covset"],
                                             ["reward", "rpe_rew", "rpe_unrew"], "covset", "none")
    idn = pd.concat(idents, ignore_index=True)
    T["s5_identity_max_resid"] = idn.groupby(["nuisance", "covset"]).resid.apply(lambda v: float(np.abs(v).max())).reset_index()
    prod = idn.groupby(["region", "subject", "site", "ses_idx", "nuisance", "covset", "task_term", "cov"]).product.first() \
        .unstack("cov")
    grp = {}
    for c in prod.columns:
        grp[c] = "tail" if c == "tail_cue" else "lags" if c.startswith("R") else "elapsed" if c.startswith("log_s") \
            else "exp tail"
    prod = prod.T.groupby(pd.Series(grp)).sum(min_count=1).T
    prod = prod.join(idn.groupby(["region", "subject", "site", "ses_idx", "nuisance", "covset", "task_term"]).change.first())
    prod = prod.reset_index()
    rr = []
    for (reg, nn, cn, term), g in prod.groupby(["region", "nuisance", "covset", "task_term"]):
        cols = [c for c in ("tail", "lags", "elapsed", "exp tail", "change") if c in g and g[c].notna().any()]
        sm = trm.summarise(g.assign(k=0), ["k"], cols)["summary"]
        rr.append(sm.drop(columns="k").assign(region=reg, nuisance=nn, covset=cn, task_term=term))
    T["s5_identity_summary"] = pd.concat(rr, ignore_index=True)
    # (c) pre, post and change with the held-out tail removed
    resp = {c: c for c in ("pre_resp", "post", "change", "pre_tc", "post_tc", "change_tc", "tail_cue", "tail_win")}
    out = []
    for nname, nuis in s.nuis.items():
        f = trm.fit_sessions(d, resp, model, nuis, (), conventions=("post",), min_trials=s.s5_min_trials,
                             min_per_outcome=s.s5_min_per_outcome)
        out.append(f.assign(nuisance=nname))
    tc = pd.concat(out, ignore_index=True)
    tc["response"] = tc["response"].replace({"pre_resp": "pre"})
    T["s5_tc_fits"] = tc
    r = trm.summarise(tc, ["region", "nuisance", "response"], ["reward", "rpe_rew", "rpe_unrew"])
    T["s5_tc_summary"], T["s5_tc_mouse"] = r["summary"], r["mouse"]
    # reward-history weights (lags 1..6) of pre, post, change with and without the tail removed
    hist = trm.Model(task="history", lags=tuple(f"R{k}" for k in range(s.n_lags + 1)))
    hresp = {c: c for c in ("pre_resp", "post", "change", "pre_tc", "change_tc")}
    hf = trm.fit_sessions(d, hresp, hist, s.nuis[s.s5_nuisance[0][0]], (), conventions=("post",),
                          min_trials=s.s5_min_trials)
    hf["response"] = hf["response"].replace({"pre_resp": "pre"})
    T["s5_history_fits"] = hf
    r = trm.summarise(hf, ["region", "response"], [f"R{k}" for k in range(s.n_lags + 1)] + ["hist_sum"])
    T["s5_history_summary"], T["s5_history_mouse"] = r["summary"], r["mouse"]
    return T


# ======================================================================================
# section 6: sensitivity
# ======================================================================================
def pre_window_fits(recs, chans, inputs, mats, s: Settings, n_jobs=4) -> dict:
    """The impulse model on the pre-cue level over other windows (``s.pre_windows``): held-out R2, time
    constants and the streak-curve slope per window (the -1..0 s fit is section 2's)."""
    cv, taus, slopes = [], [], []
    for win in s.pre_windows:
        sw = dataclasses.replace(s, baseline_win=tuple(win))
        _, site_w, _ = build_tables(recs, chans, sw, joint=s.selection == "pairs")
        rows, _ = impulse_rows(site_w, inputs, sw)
        f = impulse_fit(rows, mats, sw, n_jobs)
        sm = impulse_summary(f["kernels"], f["cv"], f["taus"], f["preds"], sw)
        lab = f"{win[0]:g}..{win[1]:g} s"
        cv.append(sm["impulse_cv_summary"].assign(window=lab))
        taus.append(f["taus"].assign(window=lab))
        slopes.append(sm["streak_slope_per_mouse"].assign(window=lab))
    return dict(sens_prewin_cv=pd.concat(cv, ignore_index=True), sens_prewin_taus=pd.concat(taus, ignore_index=True),
                sens_prewin_streak_slope=pd.concat(slopes, ignore_index=True))


# ======================================================================================
# run
# ======================================================================================
def _need(sections, *names):
    return any(n in sections for n in names)


def _counts_table(L, c_tables, impulse_counts, tail_counts, s5_counts) -> pd.DataFrame:
    rows = [dict(set="records", step=r.step, sessions=r.N, mice=r.animals) for r in L["log"].itertuples()]
    rows += [dict(set="fip_19 trial inclusion", step=r.step, trials=r.trials, sessions=r.sessions, mice=r.animals,
                  sites=r.sites) for r in c_tables.itertuples()]
    if impulse_counts is not None:
        rows += [dict(set="impulse rows (every site-trial with a pre-cue level)", step=r.step, n=r.n)
                 for r in impulse_counts.itertuples()]
    if tail_counts is not None:
        rows += [dict(set="last-outcome tail rows", step=r.step, n=r.n) for r in tail_counts.itertuples()]
    if s5_counts:
        rows += [dict(set=r["set"], step=r["step"], rows=r["rows"], sessions=r["sessions"], sites=r["sites"],
                      mice=r["mice"], trials=r["trials"]) for r in s5_counts]
    return pd.DataFrame(rows, columns=["set", "step", "rows", "trials", "sessions", "sites", "mice", "n"])


def run(settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
        table_dir: str = TABLE_DIR, sections: Optional[Sequence[str]] = None, n_jobs: int = 4,
        records: Optional[dict] = None, verbose: bool = True) -> dict:
    """Run the sections; returns a dict of tidy DataFrames (``counts`` holds N before and after every
    filter). ``records``: the output of :func:`load_records` (read if not given). No plotting."""
    s = settings
    sections = list(SECTIONS) if sections is None else list(sections)
    t_start = time.time()

    def say(msg):
        if verbose:
            print(f"[{time.time() - t_start:5.0f} s] {msg}", flush=True)
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    warnings.filterwarnings("ignore", message="invalid value encountered")
    L = load_records(s, data_dir, me_root, n_jobs) if records is None else records
    recs, chans = L["recs"], L["chans"]
    say(f"{len(recs)} records")
    trials, site, c_tab = build_tables(recs, chans, s, joint=s.selection == "pairs")
    trials["prev_rewarded"] = trials.groupby("session")["rewarded"].shift(1).astype(float)
    site = site.merge(trials[["session", "trial", "prev_rewarded"]], on=["session", "trial"], how="left")
    T = dict(trials=trials, site_trials=site, log=L["log"], site_list=L["sites"])
    say("trial tables built")
    inputs = all_inputs(recs, s, n_jobs)
    mats = all_events(inputs, s)
    say("events built")
    trials4, signals4 = s4.load(table_dir)
    windows4 = s4.load_windows(table_dir)
    imp_counts = tail_counts = None
    s5_counts = []
    fit = None
    if _need(sections, "tail", "tail_model", "behaviour", "carryover", "sensitivity", "supporting"):
        rows, imp_counts = impulse_rows(site, inputs, s)
        fit = impulse_fit(rows, mats, s, n_jobs)
        T.update(impulse_kernels=fit["kernels"], impulse_cv=fit["cv"], impulse_taus=fit["taus"],
                 impulse_preds=fit["preds"])
        T.update(impulse_summary(fit["kernels"], fit["cv"], fit["taus"], fit["preds"], s))
        say("impulse model fitted")
    if _need(sections, "raw", "sensitivity"):
        T.update(streak_means(site, inputs, s))
    if _need(sections, "raw", "tail", "behaviour"):
        d, tail_counts = tail_rows(site, trials4, signals4, s)
        T.update(reward_tail(d, s, n_jobs))
        T.pop("_tail_pred", None)
        say("last-outcome tail fitted")
    if _need(sections, "tail_model"):
        T.update(seconds_vs_trials(site, trials, mats, s, n_jobs))
        say("seconds vs trials done")
        T.update(kick_scaling(site, trials4, signals4, inputs, mats, poor_fit_sessions_s4(data_dir), s, n_jobs))
        say("kick scaling done")
    extra = None
    if _need(sections, "tail_model", "behaviour", "supporting"):
        extra = {k: session_extra(inputs[k], s) for k in sorted(inputs)}
    if _need(sections, "tail_model", "behaviour"):
        T.update(tail_parts(site, mats, extra, s, n_jobs))
        say("tail parts done")
    if _need(sections, "behaviour"):
        T.update(tail_rt_power(site, s))
        T.update(tail_vs_q(site, fit["preds"], inputs, s))
        say("tail vs RT and Q done")
    if _need(sections, "carryover", "sensitivity"):
        table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
        keep, _ = site_rule_me(table, me_root)
        t4 = trm.add_reward_lags(trm.add_trial_frac(trials4), s.n_lags)
        _count(s5_counts, "section 5", "S-4 table, every trial", t4)
        t = s4_trial_set(t4, signals4, keep, poor_fit_sessions_s4(data_dir), s, s5_counts)
        d5 = s4_signal_frame(t, signals4, keep, s, s5_counts)
        d5 = s5_frame(d5, inputs, mats, fit, s, s5_counts)
        T["s5_rows"] = d5
        T.update(carryover(d5, s))
        say("section 5 done")
    if _need(sections, "sensitivity"):
        sp = impulse_summary(fit["kernels"], fit["cv"], fit["taus"],
                             fit["preds"].assign(streak=fit["preds"]["streak_resp"]), s)
        T["sens_streak_resp_summary"] = sp["streak_obs_vs_pred_summary"]
        T["sens_streak_resp_slope"] = sp["streak_slope_per_mouse"]
        T.update(pre_window_fits(recs, chans, inputs, mats, s, n_jobs))
        say("sensitivity done")
    if _need(sections, "supporting"):
        T.update(response_by_prev(site, trials4, signals4, windows4, inputs, mats, fit, s))
        say("response by previous outcome done")
        T.update(impulse_events(site, mats, extra, s, n_jobs))
        say("licks and ME as events done")
        T.update(elapsed_time(site, trials, inputs, mats, s, n_jobs))
        say("elapsed time done")
        T["cue_traces"] = cue_traces(recs, site[site.include], s)
    T["counts"] = _counts_table(L, c_tab, imp_counts, tail_counts, s5_counts)
    T["headline"] = headline(T, s)
    say("done")
    return T


def headline(T: dict, s: Settings) -> pd.DataFrame:
    """The numbers the results document quotes, one row each (what, region, value, detail)."""
    rows = []

    def add(what, region, value, detail=""):
        rows.append(dict(what=what, region=region, value=float(value) if value is not None else np.nan, detail=detail))
    if "tail_raw_rew_minus_unrew" in T:
        for _, r in T["tail_raw_rew_minus_unrew"].iterrows():
            add(f"pre-cue rewarded - unrewarded, {r.tbin} s since outcome", r.region, r["mean"],
                f"{r.mice_positive}/{r.mice} mice positive, p {r.p_wilcoxon:.2g}")
    if "impulse_taus" in T:
        tt = T["impulse_taus"]
        for reg, g in tt.groupby("region"):
            for c in ("kernel_R_exp1_tau", "exp1_tau", "exp2_tau1", "exp2_tau2"):
                if c in g:
                    v = g[c].dropna()
                    add(f"{c} (s), median over mice", reg, v.median(), f"mean {v.mean():.3g}; IQR {v.quantile(.25):.3g}-"
                        f"{v.quantile(.75):.3g}; {len(v)} mice")
        K = T["impulse_kernels"]
        k5 = K[(K.model == "fir") & (K.lag == 5)].groupby(["region", "type"]).h.agg(["mean", "median", "size"])
        for (reg, ty), r in k5.iterrows():
            add(f"impulse kernel {ty} at 5 s (z), mean over mice", reg, r["mean"], f"median {r['median']:.3g}; {int(r['size'])} mice")
    if "impulse_cv_summary" in T:
        for _, r in T["impulse_cv_summary"].iterrows():
            add(f"held-out R2 {r.model}, median over mice", r.region, r.cv_r2_median, f"mean {r.cv_r2_mean:.4g}")
    if "streak_slope_summary" in T:
        for _, r in T["streak_slope_summary"].iterrows():
            add(f"streak curve observed on predicted ({r.model}): slope, median", r.region, r.slope_median,
                f"r median {r.r_median:.3g}; slope mean {r.slope_mean:.3g}")
    if "tail_fits_summary" in T:
        for _, r in T["tail_fits_summary"][T["tail_fits_summary"].model == "exp+resp"].iterrows():
            add("last-outcome tail tau (s), exp+resp, median", r.region, r.tau_median, f"mean {r.tau_mean:.3g}")
    if "tail_cv_summary" in T:
        for _, r in T["tail_cv_summary"].iterrows():
            add(f"last-outcome tail LOSO R2 {r.model}, median", r.region, r.cv_r2_median, f"mean {r.cv_r2_mean:.4g}")
    if "tail_rt_coupling_summary" in T:
        for _, r in T["tail_rt_coupling_summary"].iterrows():
            add(f"pre x log RT detrended r: {r.series}, mean over mice", r.region, r.mean_r,
                f"{r.mice_negative}/{r.mice} mice negative, p {r.p:.2g}")
    if "tvq_fits_summary" in T:
        for _, r in T["tvq_fits_summary"].iterrows():
            add(f"log RT held-out R2 {r.model}, mean over mice", "latNAcc", r.cv_r2_mean)
        for _, r in T["tvq_cv_increments"].iterrows():
            add(f"log RT held-out R2 gain {r.comparison}", "latNAcc", r["mean"], f"{r.mice_pos} mice, p {r.p:.2g}")
    if "svt_cv_summary" in T:
        for _, r in T["svt_cv_summary"].iterrows():
            add(f"seconds vs trials held-out R2 {r.model} ({r.target}), mean", "latNAcc", r["mean"])
    if "kick_cv_summary" in T:
        for _, r in T["kick_cv_summary"].iterrows():
            add(f"kick scaling gain vs fixed: {r.weight} {r.model} ({r.subset})", "latNAcc", r.gain_vs_fixed,
                f"{r.mice_pos} mice, p {r.p:.2g}")
    if "ev_reward_kernel_stats_summary" in T:
        for _, r in T["ev_reward_kernel_stats_summary"].iterrows():
            if r.stat == "early_5_10":
                add(f"reward kernel 5-10 s, {r.model} ({r.subset})", "latNAcc", r["mean"])
    if "el_cv_comparisons" in T:
        for _, r in T["el_cv_comparisons"].iterrows():
            add(f"elapsed-time held-out R2 gain {r.comparison} ({r.target})", "latNAcc", r["mean"],
                f"{r.mice_pos} mice, p {r.p:.2g}")
    if "s5_slope_summary" in T:
        for _, r in T["s5_slope_summary"].iterrows():
            if r.term in ("rpe_rew", "rpe_unrew"):
                add(f"pre-cue {r.term} slope, covariates {r.covset} ({r.nuisance})", r.region, r["mean"],
                    f"{r.n_pos}/{r.n_mice} mice positive, p {r.p:.2g}")
    if "s5_tc_summary" in T:
        for _, r in T["s5_tc_summary"].iterrows():
            if r.term in ("rpe_rew", "rpe_unrew"):
                add(f"{r.response} {r.term} slope ({r.nuisance})", r.region, r["mean"],
                    f"{r.n_pos}/{r.n_mice} mice positive, p {r.p:.2g}")
    return pd.DataFrame(rows)


# ======================================================================================
# plots (each takes the tables and an optional array of axes; one message per figure)
# ======================================================================================
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
PLOT_REGIONS = ["latNAcc", "PL", "ME"]


def _axes(ax, n, w=4.6, h=3.8, nrow=1):
    if ax is not None:
        return ax.figure, np.atleast_1d(ax).ravel()
    fig, a = plt.subplots(nrow, n // nrow, figsize=(w * n // nrow, h * nrow), squeeze=False)
    return fig, a.ravel()


def _regions(T, key, col="region"):
    have = set(T[key][col]) if key in T else set()
    return [r for r in PLOT_REGIONS if r in have]


def _n(df, reg=None, subj="subject") -> int:
    """Mice in ``df`` (rows of region ``reg`` when given)."""
    if df is None or not len(df):
        return 0
    g = df if reg is None else df[df["region"] == reg]
    return int(g[subj].nunique())


def _s5_rows(T, reg) -> str:
    """", {n:,} trials" of section 5's comparison rows of region ``reg`` (``s5_ok``), when the rows are in ``T``."""
    r = T.get("s5_rows")
    if r is None or "s5_ok" not in r:
        return ""
    return f", {int((r['s5_ok'].astype(bool) & (r['region'] == reg)).sum()):,} rows"


def _logx(a, ticks=(5, 7, 10, 15, 20, 30, 50)):
    a.set_xscale("log")
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xticks(list(ticks))
    a.set_xticklabels([f"{t:g}" for t in ticks])


def plot_raw(T, ax=None):
    """Pre-cue level after a rewarded vs an unrewarded trial, by time since that outcome."""
    regs = _regions(T, "tail_raw_bins")
    fig, axs = _axes(ax, len(regs))
    raw = T["tail_raw_bins"]
    for a, reg in zip(axs, regs):
        for R, c, lab in [(1.0, REW, "after reward"), (0.0, UNR, "after no reward")]:
            x = raw[(raw.region == reg) & (raw.R == R)]
            mid = [np.sqrt(iv.left * iv.right) for iv in x.tbin]
            a.errorbar(mid, x["mean"], x["sem"], color=c, marker="o", capsize=3, lw=2, label=lab)
        _logx(a)
        a.axhline(0, color="k", lw=0.5)
        x = raw[raw.region == reg]
        a.set(xlabel="time since the previous outcome (s)",
              title=f"{LABEL[reg]}\n{int(x['mice'].max())} mice, {int(x['trials'].sum()):,} trials")
    axs[0].set_ylabel("pre-cue level (z, −1–0 s)")
    axs[0].legend(frameon=False)
    fig.suptitle("Pre-cue level by the previous outcome and the time since it (mean ± SEM over mice)", y=1.02)
    fig.tight_layout()
    return fig


def plot_streaks(T, ax=None):
    """Pre-cue level by Rachel's streak (all trials), mouse means."""
    M = T["streak_means_per_mouse"]
    M = M[(M.trials == "all") & (M.streak_def == "streak")]
    regs = [r for r in PLOT_REGIONS if r in set(M.region)]
    fig, axs = _axes(ax, len(regs))
    for a, reg in zip(axs, regs):
        m = M[M.region == reg]
        for _, g in m.groupby("subject"):
            g = g.sort_values("k")
            a.plot(g.k, g["mean"], color="0.85", lw=0.8)
        x = m.groupby("k")["mean"].agg(["mean", "sem"])
        a.errorbar(x.index, x["mean"], x["sem"], color=COLOR[reg], marker="o", capsize=3, lw=2)
        a.axvline(0, color="k", lw=0.5)
        a.set(xlabel="streak before the trial\n(− no reward, + reward)",
              title=f"{LABEL[reg]}\n{m['subject'].nunique()} mice, {int(m['size'].sum()):,} trials")
    axs[0].set_ylabel("pre-cue level (z)")
    fig.suptitle("Pre-cue level by consecutive outcomes (grey: mice; colour: mean ± SEM)", y=1.02)
    fig.tight_layout()
    return fig


def plot_kernels(T, ax=None):
    """Impulse response of the pre-cue level to each outcome (free shape, outcomes summed)."""
    K = T["impulse_kernels"]
    K = K[K.model == "fir"]
    regs = [r for r in PLOT_REGIONS if r in set(K.region)]
    fig, axs = _axes(ax, len(regs))
    tau = T.get("impulse_taus")
    for a, reg in zip(axs, regs):
        for ty in TYPES:
            x = K[(K.region == reg) & (K.type == ty)].groupby("lag").h.agg(["mean", "sem"])
            a.errorbar(x.index, x["mean"], x["sem"], color=TCOL[ty], marker="o", ms=4, capsize=2, lw=2, label=TNAME[ty])
        a.axhline(0, color="k", lw=0.5)
        _logx(a, (5, 10, 20, 50, 100, 300))
        t = tau[tau.region == reg]["kernel_R_exp1_tau"].median() if tau is not None else np.nan
        # a time constant only where the reward kernel has a tail (NE has none: its fitted tau is noise)
        nm = f"{_n(K, reg)} mice"
        a.set(xlabel="time from the outcome (s)",
              title=f"{LABEL[reg]}, {nm}" if reg == "PL" else f"{LABEL[reg]}, {nm}\n(reward τ ≈ {t:.1f} s)")
    axs[0].set_ylabel("contribution to the pre-cue level (z)")
    axs[0].legend(frameon=False)
    fig.suptitle("Each outcome leaves a decaying tail in the pre-cue level (mean ± SEM over mice); nothing is "
                 "estimated before 5 s", y=1.02)
    fig.tight_layout()
    return fig


def plot_streak_prediction(T, ax=None):
    """Observed streak curve and the held-out prediction of the summed tails."""
    S = T["streak_obs_vs_pred_per_mouse"]
    regs = [r for r in PLOT_REGIONS if r in set(S.region)]
    fig, axs = _axes(ax, len(regs))
    series = [("obs", "observed", "k", "-"), ("pred_fir", "summed tails (held out)", None, "-"),
              ("pred_last_only", "last outcome only", None, ":")]
    for a, reg in zip(axs, regs):
        for m, lab, c, ls in series:
            x = S[(S.region == reg) & (S.series == m)].groupby("streak")["mean"].agg(["mean", "sem"])
            a.errorbar(x.index, x["mean"], x["sem"], color=c or COLOR[reg], ls=ls, marker="o" if m == "obs" else None,
                       capsize=2, lw=2, label=lab)
        a.axvline(0, color="k", lw=0.5)
        a.set_xticks(range(-6, 7, 2))
        ob = S[(S.region == reg) & (S.series == "obs")]
        a.set(xlabel="streak before the trial (− no reward, + reward)",
              title=f"{LABEL[reg]}\n{ob['subject'].nunique()} mice, {int(ob['size'].sum()):,} trials")
    axs[0].set_ylabel("pre-cue level within site-session (z)")
    axs[0].legend(frameon=False)
    fig.suptitle("The summed tails, fitted on other sessions, reproduce the streak curve", y=1.02)
    fig.tight_layout()
    return fig


def plot_rt(T, ax=None):
    """Pre-cue DA vs log RT before and after removing the tail; RT predicted by the tail and by Q."""
    fig, axs = _axes(ax, 2, w=5.6)
    rt = T["tail_rt_coupling_per_mouse"]
    rt = rt[rt.region == "latNAcc"]
    order = ["pre-cue level", "minus exp tail", "minus exp + response + 2-back", "fitted tail (exp + response)"]
    labs = ["pre-cue\nlevel", "minus\ntail", "minus tail\n+ resp + 2-back", "the tail\nitself"]
    for i, srs in enumerate(order):
        v = rt[rt.series == srs].r
        axs[0].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.1, .1, len(v)), v, color=COLOR["latNAcc"], s=18)
        axs[0].hlines(v.mean(), i - .25, i + .25, color="k", lw=2)
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set_xticks(range(len(order)), labs)
    axs[0].set_ylabel("detrended r with log RT (mouse)")
    axs[0].set_title(f"DA (latNAcc), {rt['subject'].nunique()} mice: the tail alone takes two thirds of r;\n"
                     "tail + response + 2-back take the rest", fontsize=9)
    w = T["tvq_fits_per_mouse"].pivot(index="subject", columns="model", values="cv_r2")
    ms = ["tail", "pre", "Q_sum", "Q_chosen", "tail + Q_sum"]
    for _, r in w[ms].iterrows():
        axs[1].plot(range(len(ms)), r.to_numpy(), color="0.85", lw=0.8)
    axs[1].plot(range(len(ms)), w[ms].mean().to_numpy(), color=COLOR["latNAcc"], marker="o", lw=2)
    axs[1].set_xticks(range(len(ms)), ["tail", "pre-cue\nDA", "Q_sum", "Q_chosen", "tail +\nQ_sum"])
    axs[1].set_ylabel("held-out R² of log RT")
    axs[1].set_title(f"log RT, {len(w)} mice: the tail and Q overlap;\neach adds to the other", fontsize=9)
    fig.tight_layout()
    return fig


def _bar_mice(a, mouse, groups, col, color, x0=0.0, width=0.8):
    vals = [mouse[mouse.covset == g][col].dropna() if "covset" in mouse else mouse[mouse.response == g][col].dropna()
            for g in groups]
    for i, v in enumerate(vals):
        a.bar(x0 + i, v.mean(), width, color=color, alpha=0.35)
        a.errorbar(x0 + i, v.mean(), v.std(ddof=1) / np.sqrt(len(v)), color="k", capsize=3)
        a.scatter(np.full(len(v), x0 + i) + np.random.default_rng(i).uniform(-.15, .15, len(v)), v, color=color, s=10, zorder=3)


def plot_carryover(T, ax=None, nuisance="trial_frac", term="rpe_unrew"):
    """Pre-cue RPE slope (stage 4's model) with the tail, or lagged rewards and elapsed time, as covariates."""
    M = T["s5_slope_mouse"]
    M = M[M.nuisance == nuisance]
    regs = [r for r in PLOT_REGIONS if r in set(M.region)]
    fig, axs = _axes(ax, len(regs))
    groups = ["none", "tail", "lags + elapsed", "tail + lags + elapsed"]
    for a, reg in zip(axs, regs):
        _bar_mice(a, M[M.region == reg], groups, term, COLOR[reg])
        a.axhline(0, color="k", lw=0.5)
        a.set_xticks(range(len(groups)), ["none", "tail", "lags +\nelapsed", "tail + lags\n+ elapsed"])
        a.set(title=f"{LABEL[reg]}\n{_n(M, reg)} mice{_s5_rows(T, reg)}")
    axs[0].set_ylabel(f"pre-cue slope on RPE, {'unrewarded' if term == 'rpe_unrew' else 'rewarded'} trials")
    fig.suptitle("Stage 4's pre-cue RPE slope with outcome history as covariates (mean ± SEM, mice)", y=1.02)
    fig.tight_layout()
    return fig


def plot_tail_removed(T, ax=None, nuisance="trial_frac", term="rpe_unrew"):
    """RPE slopes of the pre-cue level, the post-outcome level and the change, raw and with the tail removed."""
    M = T["s5_tc_mouse"]
    M = M[M.nuisance == nuisance]
    regs = [r for r in PLOT_REGIONS if r in set(M.region)]
    fig, axs = _axes(ax, len(regs), w=6.2)
    groups = ["pre", "pre_tc", "post", "post_tc", "change", "change_tc"]
    for a, reg in zip(axs, regs):
        _bar_mice(a, M[M.region == reg], groups, term, COLOR[reg])
        a.axhline(0, color="k", lw=0.5)
        a.set_xticks(range(len(groups)), ["pre", "pre\n− tail", "post", "post\n− tail", "change", "change\n− tails"])
        a.set(title=f"{LABEL[reg]}\n{_n(M, reg)} mice{_s5_rows(T, reg)}")
    axs[0].set_ylabel(f"slope on RPE, {'unrewarded' if term == 'rpe_unrew' else 'rewarded'} trials")
    fig.suptitle("Removing the held-out tail from the pre-cue and post-outcome levels", y=1.02)
    fig.tight_layout()
    return fig


def plot_history(T, ax=None, region="latNAcc"):
    """Reward-history weights of the pre-cue level, the change and the change with the tails removed."""
    M = T["s5_history_mouse"]
    M = M[M.region == region]
    fig, axs = _axes(ax, 1, w=6.4)
    a = axs[0]
    lags = [f"R{k}" for k in range(1, 7)]
    for resp, c, lab in (("pre", "0.5", "pre-cue level"), ("change", COLOR[region], "change (post − pre)"),
                         ("change_tc", "#E69F00", "change, tails removed")):
        g = M[M.response == resp][lags]
        a.errorbar(range(1, 7), g.mean(), g.std(ddof=1) / np.sqrt(len(g)), color=c, marker="o", capsize=3, lw=2, label=lab)
    a.axhline(0, color="k", lw=0.5)
    a.set(xlabel="trials back", ylabel="weight of a past reward (z)",
          title=f"{LABEL[region]}: reward-history weights, {M['subject'].nunique()} mice{_s5_rows(T, region)}")
    a.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_sensitivity(T, ax=None, nuisance="trial_frac", term="rpe_unrew"):
    """Pre-cue RPE slope with fixed-tau exponential tails as covariates; impulse fits by pre-cue window."""
    M = T["s5_slope_mouse"]
    M = M[(M.nuisance == nuisance) & (M.region == "latNAcc")]
    exp = sorted([g for g in set(M.covset) if g.startswith("exp tail")], key=lambda g: float(g.split()[2]))
    groups = ["none"] + exp + ["tail"]
    fig, axs = _axes(ax, 2, w=6.0)
    _bar_mice(axs[0], M, groups, term, COLOR["latNAcc"])
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set_xticks(range(len(groups)), ["none"] + [f"exp\nτ {g.split()[2]} s" for g in exp] + ["fitted\ntail"])
    axs[0].set(ylabel="pre-cue RPE slope, unrewarded",
               title=f"DA: one exponential tail per outcome type, {M['subject'].nunique()} mice")
    if "sens_prewin_cv" in T:
        cv = pd.concat([T["impulse_cv_summary"].assign(window="-1..0 s"), T["sens_prewin_cv"]])
        cv = cv[cv.model == "fir"]
        order = {"-0.5..0 s": 0, "-1..0 s": 1, "-2..0 s": 2}
        cv = cv.assign(o=cv.window.map(order)).sort_values("o")
        for i, reg in enumerate([r for r in PLOT_REGIONS if r in set(cv.region)]):
            x = cv[cv.region == reg]
            axs[1].plot([w.replace("..", "–") for w in x.window], x.cv_r2_median, marker="o", lw=2, color=COLOR[reg],
                        label=f"{LABEL[reg]}, {int(x['mice'].max())} mice")
        axs[1].set(xlabel="pre-cue window", ylabel="held-out R² (median, mice)", title="impulse model by window")
        axs[1].legend(frameon=False)
    fig.tight_layout()
    return fig


PLOTS = {"fig1_raw": ("tail_raw_bins", plot_raw), "fig1b_streaks": ("streak_means_per_mouse", plot_streaks),
         "fig2_kernels": ("impulse_kernels", plot_kernels),
         "fig3_streak_prediction": ("streak_obs_vs_pred_per_mouse", plot_streak_prediction),
         "fig4_rt": ("tvq_fits_per_mouse", plot_rt), "fig5_carryover": ("s5_slope_mouse", plot_carryover),
         "fig5b_tail_removed": ("s5_tc_mouse", plot_tail_removed), "fig5c_history": ("s5_history_mouse", plot_history),
         "fig6_sensitivity": ("s5_slope_mouse", plot_sensitivity)}


BIG = ("trials", "site_trials", "impulse_preds", "s5_rows")


def write(T: dict, s: Settings, out: str) -> None:
    """Tables (CSV; the per-trial tables as parquet, which ``precue_state_supp`` reads), PNGs and
    ``settings.json`` under ``out``."""
    os.makedirs(out, exist_ok=True)
    for k, v in T.items():
        if not isinstance(v, pd.DataFrame) or k.startswith("_"):
            continue
        if k in BIG:
            v.to_parquet(os.path.join(out, f"{k}.parquet"))
            continue
        keep = [c for c in v.columns if not (len(v) and isinstance(v[c].iloc[0], np.ndarray))]
        v[keep].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    for name, (need, fn) in PLOTS.items():
        if need in T:
            fig = fn(T)
            fig.savefig(os.path.join(out, f"{name}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
    with open(os.path.join(out, "settings.json"), "w") as fh:
        json.dump(json.loads(json.dumps(dataclasses.asdict(s), default=str)), fh, indent=1)


def main(out_dir: str = OUT_DIR, settings: Settings = Settings(), sections: Optional[Sequence[str]] = None,
         n_jobs: int = 4, data_dir: str = DATA_DIR, me_root: str = ME_ROOT, table_dir: str = TABLE_DIR) -> dict:
    """Run the sections and write ``<out_dir>/precue_state/`` (tables, PNGs, settings.json)."""
    t0 = time.time()
    out = os.path.join(out_dir, NAME)
    T = run(settings, data_dir, me_root, table_dir, sections, n_jobs)
    write(T, settings, out)
    print(f"wrote {out} in {time.time() - t0:.0f} s", flush=True)
    return T


# --------------------------------------------------------------------------------------
# Usage
#
#   CLI (from code/dane):
#       python -m analysis.precue_state                                    # every section, defaults
#       python -m analysis.precue_state --out-dir /root/capsule/scratch/dane/reorg --n-jobs 4  (--out: alias)
#       python -m analysis.precue_state --sections raw tail                # a subset
#       python -m analysis.precue_state --legacy M12                       # the old settings
#       python -m analysis.precue_state_supp                               # the fip_19 port etc., after this
#
#   Notebook:
#       ps = importlib.import_module("analysis.precue_state")             # from code/dane
#       L = ps.load_records(ps.Settings())                                # records (cached)
#       T = ps.run(ps.Settings(), sections=["raw", "tail"], records=L)    # tables only, no files
#       fig = ps.plot_kernels(T)
#       T = ps.main(out_dir="/root/capsule/scratch/dane/reorg")          # tables + PNGs + settings.json
#
#   Valid values:
#       sections   raw tail tail_model behaviour carryover sensitivity supporting (SECTIONS)
#       --legacy   M12 LEFTOVERS (LEGACY_*; checked in docs/dane_reorg/equiv_precue_state.py)
#       event_rule "reward_time" | "go_cue";  selection "sites" | "pairs"
#   Outputs: <out>/precue_state/<table>.csv, trials / site_trials / impulse_preds / s5_rows .parquet,
#   fig*.png, settings.json. Records are cached in RECORDS_CACHE. Inputs: DATA_DIR, ME_ROOT, TABLE_DIR.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 6: what sets the pre-cue level of DA, NE and movement")
    ap.add_argument("--out-dir", "--out", dest="out_dir", default=OUT_DIR)   # --out kept as an alias
    ap.add_argument("--sections", nargs="*", default=None, choices=list(SECTIONS))
    ap.add_argument("--legacy", default=None, choices=["M12", "LEFTOVERS"])
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    main(a.out_dir, globals()[f"LEGACY_{a.legacy}"] if a.legacy else Settings(), a.sections, min(a.n_jobs, 4))
