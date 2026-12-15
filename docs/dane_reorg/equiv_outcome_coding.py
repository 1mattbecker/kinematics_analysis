"""Equivalence of ``analysis.outcome_coding`` (stage 4, R-4) with the modules it replaces.

Each comparison runs the new entry point's function with ``LEGACY_*`` settings on the same rows as
the old computation and writes one row to ``docs/dane_reorg/equiv_outcome_coding.csv``: what, n
rows, max abs difference, pass at 1e-10 (rows present in only one table fail; NaN against NaN is
equal). The old side is either run live in this script or read from the old code's stored outputs:

  live in every run   the trial set and frame (c1 ``frame()``), M-10 steps 1 and 2 (matching)
  stored by default   c1 tables, M-7 step 2, M-8, M-9 steps 2-3, M-10 (d)

``--live DIR`` reruns the old code behind the stored outputs into ``DIR`` first and compares
against those instead: c1 (``main``), M-7 step 2 (``rpe_coding.main``), M-8
(``reward_history_movement.main``), M-9 step 3 (``iti_kernel_step3.main``, with its fixed-kernel
null) and step 2's two bound variants (``iti_kernel_step2.session_job``, without step 2's
refitted null, which the comparison does not read), M-10 (d) (``rpe_slope_timecourse.main``,
grid rebuilt). The M-10 step-1 "reference" rows compare the old code live against its own stored
output, so they show whether stored outputs went stale.

Old -> new:
  c1 (``docs/dane_ports/c1_ne_precue_check.py``)   frame / t, slopes, identity, kernels by outcome,
                                                     matching, raw terciles  (``LEGACY_C1``)
  M-7 step 2 (``rpe_coding.table_me_terms``)        terms by window, with ME, ME's own  (``LEGACY_M7``)
  M-8 (``reward_history_movement``)                 kernels (b windows) and RPE terms  (``LEGACY_M8``)
  M-9 steps 2-3 (``iti_kernel_step2/3``)            RPE terms of the kernel residual / prediction for
                                                     the default and the two bounds; fixed-kernel null
  M-10 steps 1-2 (``lick_matched_outcome(_step2)``) matched slopes, balance, survival
  M-10 (d) (``rpe_slope_timecourse``)               by-lag slopes and clusters; the session grid

Then the old-default vs new-default table of the headline numbers
(``docs/dane_reorg/equiv_outcome_coding_defaults.csv``).

Run from ``code/dane``::

    python ../../docs/dane_reorg/equiv_outcome_coding.py [--only frame c1 m7 m8 m9 m10 lag defaults]
        [--live /root/capsule/scratch/dane/reorg/equiv_outcome_live]
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import outcome_coding as oc               # noqa: E402
from shared import matching as mt                       # noqa: E402
from shared import trial_model as trm                   # noqa: E402
from shared import trial_table as s4                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(HERE, "equiv_outcome_coding.csv")
DEF_CSV = os.path.join(HERE, "equiv_outcome_coding_defaults.csv")
C1_DIR = "/root/capsule/scratch/dane/consolidation/c1"
C1_SCRIPT = os.path.join(HERE, "..", "dane_ports", "c1_ne_precue_check.py")
M7_DIR = "/root/capsule/scratch/dane/m7/rpe_coding_step2"
M8_DIR = "/root/capsule/scratch/dane/m8"
M9_DIR = "/root/capsule/scratch/dane/m9"
M10_DIR = "/root/capsule/scratch/dane/m10"
LAG_DIR = "/root/capsule/scratch/dane/m10/step2/time_resolved"
TOL = 1e-10
ROWS = []
LIVE = False      # set by --live: the stored-output directories above then point at fresh reruns


# --------------------------------------------------------------------------------------
# helpers (as equiv_shared.py)
# --------------------------------------------------------------------------------------
def _diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.where(both_nan, 0.0, np.abs(a - b))
    d = np.where(np.isnan(d), np.inf, d)
    return float(d.max()) if d.size else 0.0


def record(what, n, diff, note=""):
    ok = bool(diff <= TOL)
    if LIVE and not what.startswith("  (reference"):
        note = (note + " [old side rerun live]").strip()
    ROWS.append(dict(what=what, n_rows=int(n), max_abs_diff=diff, pass_1e10=ok, note=note))
    print(f"{'PASS' if ok else 'FAIL'}  {what}: n={n}, max |diff|={diff:.3g} {note}", flush=True)


def compare_frames(what, old, new, keys, cols, note=""):
    old = old[list(keys) + list(cols)].copy()
    new = new[list(keys) + list(cols)].copy()
    for k in keys:
        old[k] = old[k].astype(str)
        new[k] = new[k].astype(str)
    m = old.merge(new, on=list(keys), how="outer", suffixes=("_old", "_new"), indicator=True)
    only = (m["_merge"] != "both").sum()
    both = m[m["_merge"] == "both"]
    d = max([_diff(both[f"{c}_old"], both[f"{c}_new"]) for c in cols] + [0.0])
    if only:
        d = np.inf
        note = (note + f" {only} rows in one table only (old only {(m['_merge'] == 'left_only').sum()}, "
                f"new only {(m['_merge'] == 'right_only').sum()})").strip()
    record(what, len(both), d, note)
    return m


def _load_c1():
    spec = importlib.util.spec_from_file_location("c1", C1_SCRIPT)
    c1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c1)
    return c1


C1_CONV = {"subtracted": "change", "raw": "post", "pre-cue as covariate": "post_adj", "pre-cue level": "pre"}
C1_COV = {"none": "none", "ME change (M-7/8)": "ME change (legacy)", "ME level": "ME post",
          "ME pre-cue": "ME pre-cue", "ME level + pre-cue": "ME post + pre", "licks": "licks",
          "ME level + pre-cue + licks": "ME post + pre + licks",
          "ME change (M-8)": "ME change (legacy)", "ME change + licks (M-8)": "ME change + licks (legacy)"}
C1_MATCH = {"ME post (M-10)": "ME post, early q5 x late q5 (M-10 step 2 'me'; c1)",
            "ME pre-cue": "ME pre-cue q5 (c1)", "ME pre-cue + post": "ME pre x early x late q3 (c1)"}
C1_ME = {"me_early": "me_early_0_0.5", "me_late": "me_late_0.5_2", "me_full": "me_full_0_2",
         "me_bl_preoutcome": "me_preout"}


# --------------------------------------------------------------------------------------
# 0. --live: rerun the old code behind the stored outputs
# --------------------------------------------------------------------------------------
M9_STEP2_VARIANTS = ["raw_bottom", "cos_bottom_lick_nonout"]


def _m9_step2_terms(out_dir, n_jobs):
    """M-9 step 2's ``terms_sessions.csv`` for the two bound variants: ``iti_kernel_step2.main`` up to
    its session jobs (records, side set, projections, ``session_job``), without the refitted null
    (``n_shifts`` 0), on which step 2's main spends most of its 56 min and which no comparison reads."""
    import multiprocessing as mp
    from analysis import iti_kernel_prediction as ik
    from analysis import iti_kernel_step2 as k2
    from shared.motion_energy import me_sessions
    from shared.selection import session_table_from_asset
    from shared.sites import select_sites_with_me
    os.makedirs(out_dir, exist_ok=True)
    log = []
    _, recs, log = ik.load(ik.DATA_DIR, ik.ME_ROOT, k2.CACHE, n_jobs, log)
    table = session_table_from_asset(ik.DATA_DIR)
    both = set(me_sessions(ik.ME_ROOT, "BottomCamera")) & set(me_sessions(ik.ME_ROOT, k2.SIDE))
    _, _, side_chans = select_sites_with_me(table, both, need_me=True, regions=ik.REGIONS, log=[])
    k2.SIDE_OK = set(side_chans)
    k2.PROJ, _, _ = k2.projections(recs, ik.DATA_DIR, log)
    k2.RECS = recs
    with mp.get_context("fork").Pool(n_jobs) as pool:
        res = pool.map(k2.session_job, [(i, M9_STEP2_VARIANTS, 0) for i in range(len(recs))], chunksize=1)
    pd.DataFrame([r for x in res for r in x["terms"]]).to_csv(f"{out_dir}/terms_sessions.csv", index=False)


def run_old_live(live, n_jobs=4, which=("c1", "m7", "m8", "m9", "lag")):
    """Rerun the old code into ``live`` and point the stored-output directories at it."""
    global C1_DIR, M7_DIR, M8_DIR, M9_DIR, LAG_DIR, LIVE
    LIVE = True
    os.makedirs(live, exist_ok=True)
    times = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "c1" in which:
            t0 = time.time()
            c1 = _load_c1()
            c1.OUT = C1_DIR = os.path.join(live, "c1")
            c1.main()
            times["c1"] = time.time() - t0
        if "m7" in which:
            from analysis import rpe_coding as rc
            t0 = time.time()
            rc.main(oc.DATA_DIR, oc.ME_ROOT, out_dir=os.path.join(live, "m7"), fig_name="rpe_coding_step2",
                    n_jobs=n_jobs, verbose=False)
            M7_DIR = os.path.join(live, "m7", "rpe_coding_step2")
            times["m7"] = time.time() - t0
        if "m8" in which:
            from analysis import reward_history_movement as m8
            t0 = time.time()
            m8.main(oc.DATA_DIR, oc.ME_ROOT, s4.TABLE_DIR, out_dir=live, n_jobs=n_jobs)
            M8_DIR = os.path.join(live, "m8")
            times["m8"] = time.time() - t0
        if "m9" in which:
            from analysis import iti_kernel_step3 as k3
            t0 = time.time()
            M9_DIR = os.path.join(live, "m9")
            k3.main(out_dir=os.path.join(M9_DIR, "step3"), n_jobs=n_jobs)
            _m9_step2_terms(os.path.join(M9_DIR, "step2"), n_jobs)
            times["m9"] = time.time() - t0
        if "lag" in which:
            from analysis import rpe_slope_timecourse as rst
            t0 = time.time()
            LAG_DIR = os.path.join(live, "lag")
            os.makedirs(LAG_DIR, exist_ok=True)
            rst.main(out_dir=LAG_DIR)
            times["lag"] = time.time() - t0
    for k, v in times.items():
        print(f"old code {k} rerun live: {v:.0f} s", flush=True)
    pd.DataFrame([dict(old=k, seconds=round(v)) for k, v in times.items()]).to_csv(
        os.path.join(live, "rerun_times.csv"), index=False)


# --------------------------------------------------------------------------------------
# 1. trial set and frame vs c1 (= M-10 step 2's trial_set_me)
# --------------------------------------------------------------------------------------
def section_frame():
    c1 = _load_c1()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d_old, t_old, _, _ = c1.frame()
        inp = oc.load_inputs(oc.LEGACY_C1)
    d_new, t_new = inp["d"], inp["t"]
    t_old = t_old.rename(columns={**C1_ME, "me_bl_precue": "me_pre"})
    cols = ["rewarded", "RPE_earned", "rt", "trial_frac", "rpe_bin", "licks_0_2s", "licks_after_2s", "R0", "R6",
            "me_pre", "me_preout", "me_early_0_0.5", "me_late_0.5_2", "me_full_0_2"]
    compare_frames("trial set t (one row per trial) vs c1 frame()'s t = lick_matched_outcome_step2.trial_set_me",
                   t_old, t_new, ["ses_idx", "trial"], cols)
    d_old = d_old.rename(columns=C1_ME)
    cols = ["pre", "full_0_2", "early_0_0.5", "late_0.5_2", "me_pre", "me_full_0_2", "me_early_0_0.5",
            "me_late_0.5_2", "licks_full_0_2", "RPE_earned", "rt", "trial_frac", "rpe_bin"]
    compare_frames("long frame d (site x session x trial) vs c1 frame()", d_old, d_new,
                   ["region", "site", "ses_idx", "trial"], cols)
    return inp


# --------------------------------------------------------------------------------------
# 2. c1 tables
# --------------------------------------------------------------------------------------
def section_c1(inp):
    s = oc.LEGACY_C1
    d, t = inp["d"], inp["t"]
    c1w = ["full_0_2", "early_0_0.5", "late_0.5_2"]
    covs = ["none", "ME change (legacy)", "ME post", "ME pre-cue", "ME post + pre", "licks", "ME post + pre + licks"]
    wf = oc.window_fits(d, s, c1w, covs)
    inv = {v: k for k, v in C1_CONV.items()}
    old = pd.read_csv(f"{C1_DIR}/fits_sessions.csv", dtype={"subject": str})
    old["covset"] = old["covset"].map(C1_COV)
    old["convention"] = old["convention"].map(C1_CONV)
    new = wf.rename(columns={c: f"gain_{c}" for c in ("me_post", "me_pre", "me_bs", "licks")}).rename(
        columns={trm.G_PRE: "gain_pre"})
    gains = [c for c in old.columns if c.startswith("gain_")]
    for g in gains:
        if g not in new:
            new[g] = np.nan
    compare_frames("window_fits (LEGACY_C1) vs c1 fits_sessions.csv", old, new,
                   ["region", "subject", "site", "ses_idx", "window", "nuisance", "convention", "covset"],
                   oc.TERMS + gains + ["n"])
    summ, _ = oc._summ(wf, ["region", "window", "nuisance", "convention", "covset"],
                       oc.TERMS + ["me_post", "me_pre", "me_bs", "licks", "g_pre"])
    summ["term"] = summ["term"].map(lambda x: x if x in oc.TERMS else ("gain_pre" if x == "g_pre" else f"gain_{x}"))
    olds = pd.read_csv(f"{C1_DIR}/slopes_summary.csv")
    olds["covset"] = olds["covset"].map(C1_COV)
    olds["convention"] = olds["convention"].map(C1_CONV)
    compare_frames("window_fits + summary (LEGACY_C1) vs c1 slopes_summary.csv", olds, summ,
                   ["region", "window", "nuisance", "convention", "covset", "term"], ["mean", "p", "n_mice", "n_pos"])
    # identity
    idn = oc.identity(d, s, c1w, covsets=("ME change (legacy)", "ME post + pre"), conventions=("change",))
    record("identity (LEGACY_C1): max |sum of products - change| per fit", len(idn), float(idn["resid"].abs().max()))
    isum, _ = oc._summ(idn, ["region", "window", "nuisance", "covset", "cov", "task_term"],
                       ["gain", "cov_slope", "product", "change"])
    isum["term"] = isum["term"].replace({"cov_slope": "me_slope"})
    oi = pd.read_csv(f"{C1_DIR}/identity_summary.csv")
    oi["covset"] = oi["covset"].map(C1_COV)
    compare_frames("identity + summary vs c1 identity_summary.csv", oi, isum,
                   ["region", "window", "nuisance", "covset", "cov", "task_term", "term"], ["mean", "p", "n_mice", "n_pos"])
    # kernels by outcome (E2)
    hf = oc.history_fits(d, s, ["full_0_2"], covsets=("none", "ME change (legacy)", "ME change + licks (legacy)",
                                                       "ME post + pre", "ME post + pre + licks"))
    hf = hf[(hf["model"] == "intercept") & (hf["convention"] != "pre")]
    lags = [f"R{k}" for k in range(1, 7)]
    ok = pd.read_csv(f"{C1_DIR}/kernels_sessions.csv", dtype={"subject": str})
    ok["covset"] = ok["covset"].map(C1_COV)
    ok["convention"] = ok["convention"].map(C1_CONV)
    compare_frames("history_fits (LEGACY_C1, by outcome) vs c1 kernels_sessions.csv", ok, hf,
                   ["region", "subject", "site", "ses_idx", "split", "covset", "convention"], lags + ["hist_sum", "n"])
    ks, _ = oc._summ(hf, ["region", "split", "convention", "covset"], lags + ["hist_sum"])
    oks = pd.read_csv(f"{C1_DIR}/kernels_summary.csv")
    oks["covset"] = oks["covset"].map(C1_COV)
    oks["convention"] = oks["convention"].map(C1_CONV)
    compare_frames("history_fits + summary vs c1 kernels_summary.csv", oks, ks,
                   ["region", "split", "convention", "covset", "term"], ["mean", "p", "n_mice", "n_pos"])
    # matching
    mres = oc.matching(t, d, s, variants=list(C1_MATCH.values()), windows=["full_0_2"])
    sl = mres["slopes"]
    sl = sl[(sl["window"] == "full_0_2") | (sl["convention"] == "pre")]
    om = pd.read_csv(f"{C1_DIR}/matching_sessions.csv", dtype={"subject": str})
    om["variant"] = om["variant"].map(C1_MATCH)
    om["convention"] = om["convention"].map(C1_CONV)
    compare_frames("matching (c1 variants) vs c1 matching_sessions.csv", om, sl,
                   ["variant", "region", "subject", "site", "ses_idx", "outcome", "convention"], ["unmatched", "matched"])
    ms, _ = oc._summ(sl, ["region", "outcome", "convention", "variant"], ["unmatched", "matched"])
    oms = pd.read_csv(f"{C1_DIR}/matching_summary.csv")
    oms["variant"] = oms["variant"].map(C1_MATCH)
    oms["convention"] = oms["convention"].map(C1_CONV)
    compare_frames("matching + summary vs c1 matching_summary.csv", oms, ms,
                   ["region", "outcome", "convention", "variant", "term"], ["mean", "p", "n_mice", "n_pos"])
    sv = []
    for v, w in mres["weights"].items():
        sv.append(dict(variant=v, kept_unrew=w.loc[~w["rewarded"], "matched"].mean(),
                       kept_rew=w.loc[w["rewarded"], "matched"].mean(),
                       cells_ok=int(w.drop_duplicates(["ses_idx", "rewarded"])["cell_ok"].sum())))
    osv = pd.read_csv(f"{C1_DIR}/matching_survival.csv")
    osv["variant"] = osv["variant"].map(C1_MATCH)
    compare_frames("matching weights vs c1 matching_survival.csv", osv, pd.DataFrame(sv), ["variant"],
                   ["kept_unrew", "kept_rew", "cells_ok"])
    # raw terciles
    raw = oc.raw_tercile(d, "full_0_2").rename(columns={"change": "bs"})
    compare_frames("raw_tercile vs c1 raw_by_tercile.csv", pd.read_csv(f"{C1_DIR}/raw_by_tercile.csv", dtype={"subject": str}),
                   raw, ["region", "subject", "rewarded", "rpe_bin", "window"], ["pre", "post", "bs"])


# --------------------------------------------------------------------------------------
# 3. M-7 step 2: terms by window with ME (rpe_coding.table_me_terms)
# --------------------------------------------------------------------------------------
def _from_site_trials(resp, trials, me=None):
    """``rc.site_trials`` rows in the entry point's frame layout: raw windows, ``pre``; with
    ``me`` (ME_bottom ``site_trials`` rows) ``me_<w>`` raw and ``me_pre``."""
    from analysis import rpe_coding as rc
    ws = list(rc.WINDOW_SETS)
    d = resp.drop(columns=ws).rename(columns={f"{w}_raw": w for w in ws})
    lk = trials[["ses_idx", "trial"] + [c for c in trials.columns if c.startswith("licks_")]]
    d = d.merge(lk, on=["ses_idx", "trial"], how="left")
    if me is not None:
        m = me[["ses_idx", "trial", "pre"] + [f"{w}_raw" for w in ws]].rename(
            columns={"pre": "me_pre", **{f"{w}_raw": f"me_{w}" for w in ws}})
        d = d.merge(m, on=["ses_idx", "trial"], how="inner")
    return d


def section_m7():
    from analysis import rpe_coding as rc
    from shared import config as cfg
    from shared.motion_energy import me_sessions
    from shared.selection import session_table_from_asset
    from shared.sites import select_sites_with_me
    s = oc.LEGACY_M7
    trials, signals, _ = rc.load_table(s4.TABLE_DIR)
    table = session_table_from_asset(oc.DATA_DIR)
    me_ok = set(me_sessions(oc.ME_ROOT, "BottomCamera"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        poor = rc.poor_fit_sessions(oc.DATA_DIR, fallback=oc.DATA_DIR, log=[])
        _, _, chans_me = select_sites_with_me(table, me_ok, None, need_me=True, log=[])
        keep = pd.DataFrame([(a, cfg.fip_key(c)) for a, cs in chans_me.items() for c in cs], columns=["ses_idx", "signal"])
        resp_me, _ = rc.site_trials(trials, signals, keep, [], poor, "m7")
        keep_me, _ = oc.site_rule_me(table, oc.ME_ROOT)
        keep_me = keep_me[keep_me["signal"] == "ME_bottom"]
        me_resp, _ = rc.site_trials(trials, signals, keep_me, [], poor, "me")
    d = _from_site_trials(resp_me, trials, me_resp)
    wf = oc.window_fits(d, s, list(rc.WINDOW_SETS), ["none", "ME change (legacy)"], conventions=("change",))
    p = wf.pivot_table(index=["subject", "site", "region", "ses_idx", "window"], columns="covset",
                       values=oc.TERMS + ["n"]).reset_index()
    new = pd.DataFrame({k: p[k] for k in ["subject", "site", "region", "ses_idx", "window"]})
    for t in oc.TERMS:
        new[t] = p[(t, "none")]
        new[f"{t}_withME"] = p[(t, "ME change (legacy)")]
        new[f"{t}_change"] = new[f"{t}_withME"] - new[t]
    new["n"] = p[("n", "ME change (legacy)")]
    new["me_beta"] = wf[wf["covset"] == "ME change (legacy)"].set_index(
        ["ses_idx", "site", "window"])["me_bs"].reindex(pd.MultiIndex.from_frame(new[["ses_idx", "site", "window"]])).to_numpy()
    new = new.rename(columns={"ses_idx": "session"})
    old = pd.read_csv(f"{M7_DIR}/me_fip_sessions.csv", dtype={"subject": str})
    cols = oc.TERMS + [f"{t}_withME" for t in oc.TERMS] + [f"{t}_change" for t in oc.TERMS] + ["me_beta", "n"]
    compare_frames("window_fits (LEGACY_M7: change, none / ME change) vs M-7 step 2 me_fip_sessions.csv", old, new,
                   ["subject", "site", "region", "session", "window"], cols,
                   note="response = window raw - pre-cue here, the table's _bs column there")
    dm = me_resp.drop(columns=list(rc.WINDOW_SETS)).rename(columns={f"{w}_raw": w for w in rc.WINDOW_SETS})
    dm = dm.merge(trials[["ses_idx", "trial"] + [c for c in trials.columns if c.startswith("licks_")]],
                  on=["ses_idx", "trial"], how="left")
    dm = dm.assign(me_pre=dm["pre"], **{f"me_{w}": dm[w] for w in rc.WINDOW_SETS})
    wm = oc.window_fits(dm, s, list(rc.WINDOW_SETS), ["none"], conventions=("change",))
    old = pd.read_csv(f"{M7_DIR}/me_own_sessions.csv", dtype={"subject": str})
    compare_frames("window_fits (LEGACY_M7, ME as the response) vs M-7 step 2 me_own_sessions.csv", old,
                   wm.rename(columns={"ses_idx": "session"}), ["subject", "site", "region", "session", "window"],
                   oc.TERMS + ["n"])


# --------------------------------------------------------------------------------------
# 4. M-8: kernels (b windows) and RPE terms
# --------------------------------------------------------------------------------------
M8_COV = {"none": "none", "+ME": "ME change (legacy)", "+licks": "licks", "+ME+licks": "ME change + licks (legacy)"}


def section_m8():
    from analysis import reward_history_movement as m8
    from shared.motion_energy import me_sessions
    from shared.selection import session_table_from_asset
    s = oc.LEGACY_M8
    trials, signals, _ = m8.load_s4(s4.TABLE_DIR)
    defa = pd.read_parquet(f"{M8_DIR}/defa_windows.parquet")
    table = session_table_from_asset(oc.DATA_DIR)
    me_ok = set(me_sessions(oc.ME_ROOT, "BottomCamera"))
    poor = m8.poor_fit_sessions(oc.DATA_DIR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep_me, _ = m8.select(table, me_ok, need_me=True, log=[])
        d_me = m8.frame(trials, signals, defa, keep_me, [], "me").dropna(subset=["me__full_0_2"])
        r_me = m8.rpe_frame(d_me, poor, [], "me")
        keep_mes, _ = m8.select(table, me_ok, need_me=True, me_site=True, log=[])
        d_mes = m8.frame(trials, signals, defa, keep_mes, [], "mes")
        r_mes = m8.rpe_frame(d_mes[d_mes["region"] == "ME"], poor, [], "mes")
    old_k = pd.read_csv(f"{M8_DIR}/k_cov.csv", dtype={"subject": str})
    old_k = old_k[old_k["y"].isin(m8.B_WINDOWS) & old_k["covset"].isin(list(M8_COV)) & (old_k["model"] == "intercept")]
    old_k["covset"] = old_k["covset"].map(M8_COV)
    old_r = pd.read_csv(f"{M8_DIR}/rpe.csv", dtype={"subject": str})
    old_r = old_r[old_r["y"].isin(m8.B_WINDOWS)]
    old_r["covset"] = old_r["covset"].map(M8_COV)
    nk, nr = [], []
    allc = ["cov_me", "cov_licks", "rt"]

    def layout(x, w):          # M-8's response is the _bs column; pre = 0 makes post = change = it
        return x.assign(pre=0.0, me_pre=0.0, **{f"me_{w}": x[f"me__{w}"]})

    for w in m8.B_WINDOWS:
        dy = d_me.dropna(subset=[w] + m8.LAG_COLS + [m8._col(c, w) for c in allc])
        f = oc.history_fits(layout(dy, w), dataclasses.replace(s, conventions=("post",)), [w],
                            covsets=list(M8_COV.values()))
        f = f[(f["model"] == "intercept") & (f["split"] == "pooled")]
        nk.append(f.rename(columns={"me_bs": "cov_me", "licks": "cov_licks"}).assign(y=w))
        dy = r_me.dropna(subset=[w, m8.RPE_COL] + m8.RPE_NUISANCE + [m8._col(c, w) for c in ("cov_me", "cov_licks")])
        f = oc.window_fits(layout(dy, w), s, [w], list(M8_COV.values()), conventions=("post",))
        nr.append(f.rename(columns={"me_bs": "cov_me", "licks": "cov_licks"}).assign(y=w))
        # ME as the response (M-8's ME site frame): only the sets without ME
        dy = r_mes.dropna(subset=[w, m8.RPE_COL] + m8.RPE_NUISANCE + [m8._col("cov_licks", w)])
        f = oc.window_fits(layout(dy, w), s, [w], ["none", "licks"], conventions=("post",))
        nr.append(f.rename(columns={"licks": "cov_licks"}).assign(y=w))
    nk, nr = pd.concat(nk, ignore_index=True), pd.concat(nr, ignore_index=True)
    for c in ("cov_me", "cov_licks"):
        for x in (nk, nr):
            if c not in x:
                x[c] = np.nan
    cell = ["region", "subject", "site", "ses_idx"]
    compare_frames("history_fits (LEGACY_M8, pooled, b windows) vs M-8 k_cov.csv (none, +ME, +licks, +ME+licks)",
                   old_k, nk, cell + ["y", "covset"], m8.LAG_COLS + ["hist_sum", "cov_me", "cov_licks", "n"])
    compare_frames("window_fits (LEGACY_M8, b windows) vs M-8 rpe.csv", old_r, nr, cell + ["y", "covset"],
                   oc.TERMS + ["cov_me", "cov_licks", "n"])


# --------------------------------------------------------------------------------------
# 5. M-9: kernel residual terms and the fixed-kernel null
# --------------------------------------------------------------------------------------
M9_VARIANT = {"iti_me_lick": ("step3", "cos_bottom_lick_iti"), "lickfree_me": ("step2", "raw_bottom"),
              "nonout_me_lick": ("step2", "cos_bottom_lick_nonout")}


def section_m9(n_jobs=4):
    from analysis import rpe_coding as rc
    from shared import config as cfg
    s = oc.LEGACY_M9
    t0 = time.time()
    with open(oc.RECORDS_CACHE, "rb") as fh:
        recs = [r for r in pickle.load(fh) if r["me_status"] == "ok"]
    trials, signals, _ = rc.load_table(s4.TABLE_DIR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        poor = rc.poor_fit_sessions(oc.DATA_DIR, fallback=oc.DATA_DIR, log=[])
        keep = pd.DataFrame([(r["ses_idx"], cfg.fip_key(c)) for r in recs for c in r["z"]], columns=["ses_idx", "signal"])
        resp, _ = rc.site_trials(trials, signals, keep, [], poor, "m9", list(oc.KERNEL_WINDOWS[:4]))
    d = resp.drop(columns=list(oc.KERNEL_WINDOWS[:4]))
    proj = oc.projections(d, recs, s)
    sv = oc.session_values(recs, d, {}, s, list(oc.KERNELS), proj, n_jobs)
    print(f"M-9 session values {time.time() - t0:.0f} s", flush=True)
    kf, kx = oc.kernel_fits(d, sv["vals"], s, list(oc.KERNELS), list(oc.KERNEL_WINDOWS[:4]), conventions=("change",))
    sig = d.drop_duplicates(["ses_idx", "site"])[["ses_idx", "site", "signal"]]
    kf = kf.merge(sig, on=["ses_idx", "site"], how="left")
    for v, (step, name) in M9_VARIANT.items():
        old = pd.read_csv(f"{M9_DIR}/{step}/terms_sessions.csv", dtype={"subject": str})
        old = old[(old["variant"] == name) & old["kind"].isin(["pred", "resid"])].rename(
            columns={"session": "ses_idx", "channel": "signal"})
        new = kf[kf["variant"] == v].copy()
        n0 = len(old)
        dropped = old[~old["ses_idx"].isin(set(new["ses_idx"]))]
        old = old[old["ses_idx"].isin(set(new["ses_idx"]))]
        compare_frames(f"kernel_fits ({v}, change, LEGACY_M9) vs M-9 {step} terms_sessions.csv ({name}; pred, resid)",
                       old, new, ["ses_idx", "signal", "window", "kind"], oc.TERMS,
                       note=f"{len(recs)} records; rows = rpe_coding.site_trials of every record channel; "
                            f"old rows of sessions without a new fit dropped before the compare: "
                            f"{len(dropped)} of {n0} ({dropped['ses_idx'].nunique()} sessions)")
    ns = oc.null_summary(sv["null"], d, kf, s)
    old = pd.read_csv(f"{M9_DIR}/step3/null_fixed_summary.csv")
    old = old[old["variant"] == "cos_bottom_lick_iti"]
    n0 = len(ns)
    extra_w = sorted(set(ns["window"]) - set(old["window"]))
    ns = ns[ns["window"].isin(set(old["window"]))]
    compare_frames("null_summary (fixed-kernel shifted null, default kernel) vs M-9 step3 null_fixed_summary.csv",
                   old, ns, ["region", "term", "window"],
                   ["n_mice", "obs_change", "null_p2_5", "null_p97_5", "p_two_sided", "mice_above_null95", "n_shifts"],
                   note=f"new rows of windows the old table does not have dropped before the compare: "
                        f"{n0 - len(ns)} of {n0} ({', '.join(extra_w) or 'none'})")


# --------------------------------------------------------------------------------------
# 6. M-10 steps 1-2: matched slopes, balance, survival
# --------------------------------------------------------------------------------------
S2_VARIANT = {"lick": "licks fine (M-10 step 1; step 2 'lick')", "lick3": "licks fine + after 2 s (M-10 step 2 'lick3')",
              "me": "ME post, early q5 x late q5 (M-10 step 2 'me'; c1)",
              "lick3_me": "licks coarse + after 2 s + ME q3 (M-10 step 2 'lick3_me')"}
S1_VARIANT = {"fine": "licks fine (M-10 step 1; step 2 'lick')", "coarse": "licks coarse (M-10 step 1)"}
BAL_NAME = {"me_early_0_0.5": "me_early", "me_late_0.5_2": "me_late", "me_full_0_2": "me_full", "me_pre": "me_bl_precue",
            "me_preout": "me_bl_preoutcome"}


def _signal_frame_all(t, signals, keep):
    """Every kept signal's rows of ``t`` (no dropna): raw windows and ``pre`` (M-10's rows)."""
    sg = signals.merge(keep, on=["ses_idx", "signal"])
    d = sg[["ses_idx", "trial", "region", "site", "signal", "baseline_precue"] + oc.ALL_WINDOWS].merge(
        t[["ses_idx", "trial", "subject", "rewarded", "RPE_earned"]], on=["ses_idx", "trial"])
    me = d["region"] == "ME"
    d.loc[me, "site"] = d.loc[me, "subject"].astype(str) + "|" + d.loc[me, "signal"]
    return d.rename(columns={"baseline_precue": "pre"})


def section_m10(inp):
    """Old matching code run live on the same t (the stored M-10 outputs predate the S-4 v2 table)."""
    from analysis import lick_matched_outcome as lmo
    from analysis import lick_matched_outcome_step2 as s2
    s = oc.Settings()
    t = inp["t"]
    signals = inp["signals"]
    wins = list(lmo.WINDOWS)
    # step 2: the old functions read s2's column names
    t_old = t.rename(columns={v: k for k, v in C1_ME.items()}).rename(columns={"me_pre": "me_bl_precue"})
    strata = s2.variant_strata(t_old)
    sg = s2.signal_rows(signals, inp["keep"], wins)
    d = _signal_frame_all(t, signals, inp["keep"])
    mres = oc.matching(t, d, s, variants=list(S2_VARIANT.values()), windows=wins)
    sl = mres["slopes"]
    sl = sl[sl["convention"].isin(["change", "post"])].assign(
        baseline=lambda x: x["convention"].map({"change": "bs", "post": "raw"}),
        rewarded=lambda x: x["outcome"] == "rewarded")
    so, bo, svo = [], [], []
    for k, v in S2_VARIANT.items():
        tv = s2.match_on(t_old, strata[k])
        sess, _ = s2.response_terms(tv, sg, wins, ("bs", "raw"))
        so.append(sess.assign(variant=v))
        bo.append(s2.balance(tv).assign(variant=v))
        svo.append(lmo.survival(tv)[0].assign(variant=v))
    old = pd.concat(so, ignore_index=True).rename(columns={"slope_unmatched": "unmatched", "slope_matched": "matched"})
    compare_frames("matching (M-10 step 2 variants) vs lick_matched_outcome_step2.match_on + response_terms "
                   "(bs = change, raw = post; run live)", old, sl,
                   ["variant", "region", "site", "ses_idx", "rewarded", "window", "baseline"], ["unmatched", "matched"])
    bal = mres["balance"].assign(measure=lambda x: x["measure"].replace(BAL_NAME))
    bm = pd.concat([mt.balance_summary(g.drop(columns="variant"))[0].assign(variant=v)
                    for v, g in bal.groupby("variant")], ignore_index=True)
    ob = pd.concat(bo, ignore_index=True)
    n_ob, n_bm = len(ob), len(bm)
    only_old = sorted(set(ob["measure"]) - set(bm["measure"]))
    only_new = sorted(set(bm["measure"]) - set(ob["measure"]))
    ob = ob[ob["measure"].isin(set(bm["measure"]))]
    bm = bm[bm["measure"].isin(set(ob["measure"]))]
    compare_frames("matching balance (mouse means) vs lick_matched_outcome_step2.balance (run live)", ob, bm,
                   ["variant", "rewarded", "measure", "subject"], ["before", "after"],
                   note=f"measures in one table only dropped before the compare: old {n_ob - len(ob)} rows "
                        f"({', '.join(only_old) or 'none'}), new {n_bm - len(bm)} rows ({', '.join(only_new) or 'none'})")
    compare_frames("matching survival vs lick_matched_outcome.survival (step 2 variants, run live)",
                   pd.concat(svo, ignore_index=True), mres["survival"],
                   ["variant", "rewarded", "subject", "rpe_bin"], ["before", "matched", "matched_cell_ok"])
    # step 1: its own trial set (site rule without ME) and the fine / coarse lick strata
    from shared.selection import session_table_from_asset
    table = session_table_from_asset(oc.DATA_DIR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep1, _ = lmo.select(table, oc.ME_ROOT, log=[])
        poor = lmo.poor_fit_sessions(oc.DATA_DIR, [])
        trials1, _ = s4.load(s4.TABLE_DIR)
        t1 = lmo.add_rpe_bins(lmo.trial_set(trials1, keep1["ses_idx"].unique(), poor, []))
    d1 = _signal_frame_all(t1, signals, keep1)
    m1 = oc.matching(t1, d1, s, variants=list(S1_VARIANT.values()), windows=wins)["slopes"]
    m1 = m1[m1["convention"] == "change"].assign(rewarded=lambda x: x["outcome"] == "rewarded")
    for sc, v in S1_VARIANT.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            old = lmo.response_terms(lmo.match(t1, sc), signals, keep1).rename(
                columns={"slope_unmatched": "unmatched", "slope_matched": "matched"})
        compare_frames(f"matching (M-10 step 1, {sc}; its own trial set) vs lick_matched_outcome.match + "
                       "response_terms (run live)", old, m1[m1["variant"] == v],
                       ["region", "site", "ses_idx", "rewarded", "window"], ["unmatched", "matched"])
        st_ = pd.read_csv(f"{M10_DIR}/{sc}_sessions.csv", dtype={"subject": str}).rename(
            columns={"slope_unmatched": "unmatched", "slope_matched": "matched"})
        compare_frames(f"  (reference, old vs old) lick_matched_outcome run live vs its stored {sc}_sessions.csv",
                       st_, old, ["region", "site", "ses_idx", "rewarded", "window"], ["unmatched", "matched"],
                       note="a difference here is the old code's output drifting since it was stored")


# --------------------------------------------------------------------------------------
# 7. M-10 (d): by-lag slopes, clusters, grid
# --------------------------------------------------------------------------------------
def section_lag(inp=None, n_jobs=4):
    from analysis import rpe_slope_timecourse as rst
    s = oc.LEGACY_M10D
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, keep, sg, table = rst.trial_set(s4.TABLE_DIR, oc.DATA_DIR, oc.ME_ROOT, [])
    with open(f"{LAG_DIR}/grid_cache.pkl", "rb") as fh:
        grid = pickle.load(fh)
    cells = []
    for c in rst._cells(t, sg, grid):
        cells.append(dict(region=c["region"], site=c["site"], subject=c["subject"], ses_idx=c["ses_idx"],
                          cov=c["cov"], cue=c["cue"] + c["precue"][:, None], choice=c["choice"] + c["precue"][:, None],
                          pre=c["precue"]))
    t0 = time.time()
    lt = oc.lag_fits(cells, s, conventions=("change",))
    lag, clus, _ = oc.summarise_lags(lt, s)
    print(f"lag fits {len(cells)} cells, {time.time() - t0:.0f} s", flush=True)
    old = pd.read_csv(f"{LAG_DIR}/lag_slopes.csv").rename(columns={"nuis": "nuisance", "n_positive": "n_pos"})
    compare_frames("lag_fits + summarise_lags (LEGACY_M10D, change on raw = baselined + pre) vs M-10 (d) lag_slopes.csv",
                   old, lag, ["region", "align", "subset", "nuisance", "outcome", "lag"],
                   ["coverage", "mean", "sem", "p", "n_mice", "n_pos"], note=f"{len(cells)} site x session cells")
    oc_ = pd.read_csv(f"{LAG_DIR}/clusters.csv").rename(columns={"nuis": "nuisance"})
    compare_frames("cluster_signflip vs M-10 (d) clusters.csv", oc_, clus,
                   ["region", "align", "subset", "nuisance", "outcome", "start"], ["end", "mass", "p", "n_mice"])
    # the session grid: the entry point's records-built matrices vs M-10 (d)'s grid cache (raw)
    with open(oc.RECORDS_CACHE, "rb") as fh:
        recs = [r for r in pickle.load(fh) if r["me_status"] == "ok"]
    dd = sg.merge(t[["ses_idx", "trial", "subject"]], on=["ses_idx", "trial"]) if "subject" not in sg else sg
    need = {}
    for ses, sig in dd[["ses_idx", "signal"]].drop_duplicates().itertuples(index=False):
        need.setdefault(ses, {})[sig] = "ME" if sig.startswith("ME_") else oc.cfg.region_of(sig)
    s2 = dataclasses.replace(s, n_shifts=0)
    sv = oc.session_values(recs, dd.iloc[:0].assign(region=[]), need, s2, [], None, n_jobs)
    lc, lch = oc._lags(s.cue_lags), oc._lags(s.choice_lags)
    dmax, n = 0.0, 0
    for ses, r in grid.items():
        if ses not in sv["grid"]:
            continue
        trials_new, mats = sv["grid"][ses]
        for sig, m in r["sig"].items():
            if sig not in mats:
                continue
            idx = np.searchsorted(trials_new, r["trial"])
            a_c = np.asarray(m["cue"], float)
            b_c = mats[sig][0][idx].astype(float)[:, np.isin(oc._lags(s.cue_lags), rst.LAGS_CUE)]
            a_h = np.asarray(m["choice"], float)
            b_h = mats[sig][1][idx].astype(float)[:, np.isin(lch, rst.LAGS_CHOICE)]
            dmax = max(dmax, _diff(a_c, b_c), _diff(a_h, b_h))
            n += 1
    record("session grid (cue- and choice-aligned, records) vs M-10 (d) grid_cache.pkl", n, dmax,
           "float32 in both; same S-4 records")


# --------------------------------------------------------------------------------------
# 8. old default vs new default
# --------------------------------------------------------------------------------------
def section_defaults():
    T = oc.run(oc.Settings(), sections=["neural"], verbose=False)
    h = T["headline"]
    h.to_csv(DEF_CSV, index=False)
    print(f"wrote {DEF_CSV}")


def main():
    ap = argparse.ArgumentParser()
    allsec = ["frame", "c1", "m7", "m8", "m9", "m10", "lag", "defaults"]
    ap.add_argument("--only", nargs="*", default=allsec)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--live", default=None, help="rerun the old code behind the stored outputs into this folder")
    a = ap.parse_args()
    t_all = time.time()
    inp = None
    if a.live:
        run_old_live(a.live, a.n_jobs, [k for k in ("c1", "m7", "m8", "m9", "lag") if k in a.only])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.filterwarnings("ignore", message="An input array is constant")
        if {"frame", "c1", "m10"} & set(a.only):
            inp = section_frame()
        if "c1" in a.only:
            section_c1(inp)
        if "m7" in a.only:
            section_m7()
        if "m8" in a.only:
            section_m8()
        if "m9" in a.only:
            section_m9(a.n_jobs)
        if "m10" in a.only:
            section_m10(inp)
        if "lag" in a.only:
            section_lag(n_jobs=a.n_jobs)
        if "defaults" in a.only:
            section_defaults()
    df = pd.DataFrame(ROWS)
    if set(a.only) >= set(allsec) - {"defaults"}:
        df.to_csv(OUT_CSV, index=False)
        print(f"wrote {OUT_CSV}")
    if len(df):
        print(f"{int(df['pass_1e10'].sum())}/{len(df)} pass; {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
