"""Stage 4's trial set and long frame, and the session records it reads (moved from ``analysis/outcome_coding.py``).

Used by stage 4 (``analysis/outcome_coding.py``) and its supporting file (``analysis/outcome_coding_supp.py``);
``analysis/precue_state.py`` holds a copy of the same rules (section 5) and can switch to this module.

* :func:`load_inputs` -- session table, the site rule counting only sessions with usable bottom-camera ME
  (:func:`site_rule_me`), ``poor_model_fit`` sessions (:func:`poor_fit_sessions`), the S-4 tables, the trial set
  ``t`` (:func:`trial_set`, one row per trial) and the long frame ``d`` (:func:`signal_frame`, one row per site x
  session x trial), with a ``counts`` list (n at every step).
* :func:`load_records` -- the per-session records on S-4's 20 Hz grid (M-9's cache, or built and cached).

The settings object ``s`` is stage 4's ``Settings`` (any object with ``me_trace``, ``side_trace``,
``expectation``, ``min_rpe_sd``, ``min_cell``, ``n_lags`` and ``records_cache``). The code is unchanged from
``outcome_coding`` at ``bc5fc36``; the equivalence script checks that ``d`` and ``counts`` are identical.
"""
from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared import paths as _paths
from shared import config as cfg
from shared import fip_sessions as fsn
from shared import matching as mt
from shared import trial_model as trm
from shared import trial_table as s4
from shared.motion_energy import me_sessions
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

__all__ = ["count_row", "poor_fit_sessions", "site_rule_me", "trial_set", "signal_frame", "load_inputs",
           "load_records", "read_record", "REGIONS", "LICK_MEASURES", "ALL_WINDOWS", "LABEL", "OUTCOME_NAME",
           "records_key", "read_records_cache", "read_m9_records", "write_records_cache", "build_m9_records", "StaleCache"]

DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = s4.TABLE_DIR

REGIONS = ["PL", "latNAcc", "ME"]
LABEL = {"PL": "NE (PL)", "latNAcc": "DA (latNAcc)", "ME": "ME (bottom)", "licks": "licks"}
OUTCOME_NAME = {True: "rewarded", False: "unrewarded"}
LICK_MEASURES = ["licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration"]
#: S-4 fixed windows (s from the outcome) and the data-driven one
ALL_WINDOWS = ["early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1", "rachel_0.33_1.5", "data_A"]


def count_row(rows, tset, step, df, extra=None):
    """One row of the ``counts`` table: rows, sessions, sites, mice, trials of ``df``."""
    r = dict(set=tset, step=step, rows=len(df), sessions=df["ses_idx"].nunique() if len(df) else 0,
             sites=df["site"].nunique() if "site" in df else np.nan,
             mice=df["subject"].nunique() if len(df) else 0,
             trials=df[["ses_idx", "trial"]].drop_duplicates().shape[0] if "trial" in df and len(df) else 0)
    if extra:
        r.update(extra)
    rows.append(r)


_count = count_row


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
              s, counts: list, tset: str = "main") -> pd.DataFrame:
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


def signal_frame(t: pd.DataFrame, signals: pd.DataFrame, keep: pd.DataFrame, s,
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


def load_inputs(s, data_dir: str = DATA_DIR, me_root: str = ME_ROOT, table_dir: str = TABLE_DIR) -> dict:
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


class StaleCache(ValueError):
    """A record cache without a key file, or whose key differs from the current one (review F-3)."""


def records_key(kind: str, data_dir: str, me_root: Optional[str]) -> dict:
    """The key of a record cache (review F-3): what the records are (``kind``: ``"m9"`` for M-9's records,
    ``"stage4"`` for :func:`read_record`'s), the inputs, the grid settings and the module constants
    (:func:`shared.fip_sessions.cache_fingerprint`). Stored beside the pickle as ``<cache>.key.json``, so
    the pickle keeps the plain list that ``fig/paper_2026_12/common.records`` reads."""
    return dict(kind=kind, data_dir=str(data_dir), me_root=str(me_root), fs=s4.FS, me_norm=s4.ME_NORM,
                trial_cols=list(s4.TRIAL_COLS), fingerprint=repr(fsn.cache_fingerprint()))


def read_records_cache(path: str, key: dict) -> list:
    """The records list of a cache whose key file matches ``key``; :class:`StaleCache` otherwise."""
    import json
    kp = path + ".key.json"
    if not os.path.exists(kp):
        raise StaleCache(f"{path} has no key file ({kp}): built before the cache keys (review F-3); rebuild it")
    with open(kp) as fh:
        stored = json.load(fh)
    if stored != json.loads(json.dumps(key)):
        diff = sorted(k for k in set(stored) | set(key) if stored.get(k) != json.loads(json.dumps(key)).get(k))
        raise StaleCache(f"{path}: cache key differs from the current one in {diff}; rebuild it")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def write_records_cache(path: str, recs: list, key: dict) -> None:
    """Write the records list and its key file (:func:`read_records_cache`)."""
    import json
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(recs, fh)
    with open(path + ".key.json", "w") as fh:
        json.dump(key, fh, indent=1)


def _read_m9(args):
    """M-9's record (``analysis.iti_kernel_prediction._read``, unchanged): the kept channels' z, bottom-camera
    ME, ME onsets at 100 Hz, licks, df_trials."""
    sel, data_dir, me_root, chans = args
    rec = fsn.load_sessions(sel, [data_dir], fs=s4.FS, window="stored", me_root=me_root,
                            camera="BottomCamera", me_norm=s4.ME_NORM, onset_fs=100.0,
                            trial_cols=s4.TRIAL_COLS, verbose=False)[0]
    keep = [c for c in rec["z"] if c in set(cfg.fip_key(c) for c in chans)]
    return dict(ses_idx=rec["ses_idx"], subject=str(rec["subject_id"]), t0=rec["t0"], n=rec["n"], n_lead=fsn.n_lead(rec),
                fs=rec["fs"], z={c: np.asarray(rec["z"][c], float) for c in keep},
                me=None if rec["me"] is None else np.asarray(rec["me"], float),
                me_status=rec["me_status"], me_onsets=rec["me_onsets"], licks=rec["licks"],
                trials=rec["trials"])


def build_m9_records(path: str, data_dir: str = DATA_DIR, me_root: str = ME_ROOT, n_jobs: int = 4) -> list:
    """Build M-9's record cache at ``path`` (``analysis.iti_kernel_prediction.load``'s rule: the site rule with
    usable bottom-camera ME, every region; sessions with ME and a kept site), with its key file. Returns the
    records."""
    table = session_table_from_asset(data_dir)
    me_ok = me_sessions(me_root, "BottomCamera")
    _, load_rows, chans = select_sites_with_me(table, me_ok, need_me=True, regions=list(cfg.REGION_ORDER))
    jobs = [(g, data_dir, me_root, chans[s_]) for s_, g in load_rows.groupby("ses_idx") if s_ in chans]
    with ProcessPoolExecutor(n_jobs) as ex:
        recs = list(ex.map(_read_m9, jobs))
    recs = [r for r in recs if r["me_status"] == "ok" and r["z"]]
    write_records_cache(path, recs, records_key("m9", data_dir, me_root))
    return recs


def read_m9_records(path: str, data_dir: str = DATA_DIR, me_root: str = ME_ROOT) -> list:
    """M-9's record cache at ``path`` after the key check (:func:`read_records_cache`; raises
    :class:`StaleCache`). For readers that take the cache as it is (stage 4 supp, stage 6 supp)."""
    return read_records_cache(path, records_key("m9", data_dir, me_root))


def load_records(s, keep: pd.DataFrame, table: pd.DataFrame, data_dir: str, me_root: Optional[str],
                 cache: str, n_jobs: int = 4) -> list:
    """Session records (S-4's grid: z-scored FIP on the stored rows, bottom-camera ME, licks,
    df_trials with S-4's columns). Read from ``s.records_cache`` (M-9's) when its key matches
    (:func:`read_records_cache`, review F-3), else from ``cache`` when its key matches, else built and
    cached at ``cache``. Only records with usable bottom-camera ME (``me_status == "ok"``) are returned."""
    recs = None
    if s.records_cache and os.path.exists(s.records_cache):
        try:
            recs = read_records_cache(s.records_cache, records_key("m9", data_dir, me_root))
        except StaleCache as e:
            print(f"records cache not used: {e}")
    if recs is None:
        key = records_key("stage4", data_dir, me_root)
        if os.path.exists(cache):
            try:
                return read_records_cache(cache, key)
            except StaleCache as e:
                print(f"records cache not used: {e}")
        jobs = [(table[table["ses_idx"] == ses][["ses_idx", "subject_id", "channel"]], data_dir, me_root)
                for ses in sorted(keep["ses_idx"].unique())]
        with ProcessPoolExecutor(n_jobs) as ex:
            recs = list(ex.map(read_record, jobs))
        write_records_cache(cache, recs, key)
    return [r for r in recs if r.get("me_status") == "ok"]


def read_record(args):
    """One session's record: ``(selection rows, data_dir, me_root)``; ``me_root=None`` reads no ME."""
    sel, data_dir, me_root = args
    rec = fsn.load_sessions(sel, [data_dir], fs=s4.FS, window="stored", me_root=me_root,
                            camera="BottomCamera", me_norm=s4.ME_NORM, onset_fs=None,
                            trial_cols=s4.TRIAL_COLS, verbose=False)[0]
    return dict(ses_idx=rec["ses_idx"], subject=str(rec["subject_id"]), t0=rec["t0"], n=rec["n"], n_lead=fsn.n_lead(rec),
                fs=rec["fs"], z={c: np.asarray(v, float) for c, v in rec["z"].items()},
                me=None if rec["me"] is None else np.asarray(rec["me"], float),
                me_status=rec.get("me_status"), licks=rec["licks"], trials=rec["trials"])


#: the stored outputs of every stage; a run writing into an existing stage folder here needs ``overwrite=True``
STORED_ROOT = _paths.STORED_ROOT


def guard_stored(out: str, overwrite: bool = False) -> None:
    """Refuse to write into an existing, non-empty stage folder under :data:`STORED_ROOT` unless ``overwrite``."""
    root = os.path.realpath(STORED_ROOT)
    p = os.path.realpath(out)
    if (p == root or p.startswith(root + os.sep)) and os.path.isdir(p) and os.listdir(p) and not overwrite:
        raise SystemExit(f"{out} holds stored outputs; pass --overwrite (overwrite=True) to replace them, "
                         "or write elsewhere with --out / --out-dir")


if __name__ == "__main__":
    # python -m shared.stage4_trials --build-records PATH [--data-dir ...] [--me-root ...] [--n-jobs 4]
    import argparse
    ap = argparse.ArgumentParser(description="Build M-9's session record cache with its key (review F-3)")
    ap.add_argument("--build-records", required=True)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--me-root", default=ME_ROOT)
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    r = build_m9_records(a.build_records, a.data_dir, a.me_root, a.n_jobs)
    print(f"wrote {len(r)} records to {a.build_records}")
