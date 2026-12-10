"""Equivalence of the R-0 shared modules with the code they generalize (reorganization, 2026-12).

New: ``shared.trial_model``, ``shared.matching``, ``shared.movement_kernel`` and the additions to
``shared.task_model`` (``raised_cosine_basis``, ``ridge_fit``, ``task_residuals_masked``).
Old: ``shared.task_model.fit_rpe_terms``, ``docs/dane_ports/c1_ne_precue_check.py`` (its stored
tables), ``analysis.reward_history_movement``, ``analysis.rpe_coding``,
``analysis.rpe_slope_timecourse``, ``analysis.lick_matched_outcome(_step2)``,
``analysis.iti_kernel_prediction`` / ``_step2`` / ``_step3`` (and M-9's stored outputs).

Each comparison runs old and new on the same real rows and writes one row to
``docs/dane_reorg/equiv_shared.csv``: what, n rows, max abs difference, pass at 1e-10 (rows present
in only one of the two count as a failure; NaN against NaN is equal).

Run from ``code/dane``::

    python ../../docs/dane_reorg/equiv_shared.py [--only c1 m8 rc lag match kernel] [--n-kernel 40]

About 10 min with every section (the by-lag section reads M-10 (d)'s grid cache, the kernel section
M-9's record cache). Writes only the CSV next to this file and, for the c1 rerun check, nothing else.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from shared import matching as mt                       # noqa: E402
from shared import movement_kernel as mk                # noqa: E402
from shared import task_model as tm                     # noqa: E402
from shared import trial_model as trm                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(HERE, "equiv_shared.csv")
C1_DIR = "/root/capsule/scratch/dane/consolidation/c1"
C1_SCRIPT = os.path.join(HERE, "..", "dane_ports", "c1_ne_precue_check.py")
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = "/root/capsule/scratch/dane/s4/trial_table"
M8_DEFA = "/root/capsule/scratch/dane/m8/defa_windows.parquet"
M9_DIR = "/root/capsule/scratch/dane/m9"
GRID_CACHE = "/root/capsule/scratch/dane/m10/step2/time_resolved/grid_cache.pkl"
TOL = 1e-10
ROWS = []


# --------------------------------------------------------------------------------------
# comparison helpers
# --------------------------------------------------------------------------------------
def _diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.where(both_nan, 0.0, np.abs(a - b))
    d = np.where(np.isnan(d), np.inf, d)          # NaN against a number
    return float(d.max()) if d.size else 0.0


def record(what, n, diff, note=""):
    ok = bool(diff <= TOL)
    ROWS.append(dict(what=what, n_rows=int(n), max_abs_diff=diff, pass_1e10=ok, note=note))
    print(f"{'PASS' if ok else 'FAIL'}  {what}: n={n}, max |diff|={diff:.3g} {note}", flush=True)


def compare_frames(what, old, new, keys, cols, note=""):
    """Outer merge on ``keys``; rows in one table only are a failure (reported in note)."""
    old = old[list(keys) + list(cols)].copy()
    new = new[list(keys) + list(cols)].copy()
    for k in keys:                                  # common key dtypes
        old[k] = old[k].astype(str)
        new[k] = new[k].astype(str)
    m = old.merge(new, on=list(keys), how="outer", suffixes=("_old", "_new"), indicator=True)
    only = (m["_merge"] != "both").sum()
    both = m[m["_merge"] == "both"]
    d = max([_diff(both[f"{c}_old"], both[f"{c}_new"]) for c in cols] + [0.0])
    if only:
        d = np.inf
        note = (note + f" {only} rows in one table only "
                f"(old only {(m['_merge'] == 'left_only').sum()}, new only {(m['_merge'] == 'right_only').sum()})").strip()
    record(what, len(both), d, note)
    return m


def _load_c1():
    spec = importlib.util.spec_from_file_location("c1", C1_SCRIPT)
    c1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c1)
    return c1


# --------------------------------------------------------------------------------------
# 1. c1: fit_rpe_terms, slopes / identity / kernels
# --------------------------------------------------------------------------------------
C1_CONV = {"subtracted": "change", "raw": "post", "pre-cue as covariate": "post_adj",
           "pre-cue level": "pre"}


def section_c1():
    c1 = _load_c1()
    t0 = time.time()
    d, t, counts, _ = c1.frame()
    print(f"c1 frame: {len(d)} rows ({time.time() - t0:.0f} s)")
    cell = ["region", "subject", "site", "ses_idx"]

    # (a) vs shared.task_model.fit_rpe_terms, every site x session, 3 windows x 2 nuisance sets x
    #     2 covariate sets, change and post
    rows_old, rows_new = [], []
    for w in c1.WINDOWS:
        dw = d.assign(me_post=d[c1.ME_WIN[w]], y_change=d[w] - d["pre"])
        for nname, nuis in c1.NUIS.items():
            for cname, covs in (("none", []), ("ME level + pre-cue", ["me_post", "me_pre"])):
                sub = dw if not covs else dw[dw["region"] != "ME"]
                for key, g in sub.groupby(cell):
                    for yname, ycol in (("change", "y_change"), ("post", w)):
                        b = tm.fit_rpe_terms(g, ycol, c1.RPE, nuis + covs)
                        rows_old.append(dict(zip(cell, key), window=w, nuisance=nname, covset=cname,
                                             convention=yname, **b.to_dict()))
                new = trm.fit_sessions(sub, [w], trm.OUTCOME, nuis, covs, pre="pre",
                                       conventions=("change", "post"), cell=cell)
                rows_new.append(new.assign(window=w, nuisance=nname, covset=cname))
    old = pd.DataFrame(rows_old)
    new = pd.concat(rows_new, ignore_index=True)
    cols = ["intercept", "reward", "rpe_rew", "rpe_unrew", "rt", "trial_frac", "me_post", "me_pre", "n"]
    compare_frames("trial_model.fit_sessions vs task_model.fit_rpe_terms (c1 trial set, every site x session; "
                   "3 windows x 2 nuisance x {none, ME level + pre-cue} x {change, post})",
                   old, new, cell + ["window", "nuisance", "covset", "convention"], cols)

    # (b) c1 fit_all -> slopes_summary.csv, fits_sessions.csv
    sess = []
    for w in c1.WINDOWS:
        dw = d.assign(me_post=d[c1.ME_WIN[w]], me_bs=d[c1.ME_WIN[w]] - d["me_pre"], licks=d[f"licks_{w}"])
        for nname, nuis in c1.NUIS.items():
            for cname, covs in c1.COVSETS.items():
                sub = dw[dw["region"] != "ME"] if any(c.startswith("me_") for c in covs) else dw
                conv = ("pre", "change", "post", "post_adj") if cname == "none" else ("change", "post", "post_adj")
                f = trm.fit_sessions(sub, [w], trm.OUTCOME, nuis, covs, pre="pre", conventions=conv,
                                     cell=cell, min_trials=c1.MIN_TRIALS, min_per_outcome=1)
                f = f.rename(columns={c: f"gain_{c}" for c in covs}).rename(columns={trm.G_PRE: "gain_pre"})
                sess.append(f.assign(window=w, nuisance=nname, covset=cname))
    sess = pd.concat(sess, ignore_index=True)
    inv = {v: k for k, v in C1_CONV.items()}
    sess["convention"] = sess["convention"].map(inv)
    old_sess = pd.read_csv(f"{C1_DIR}/fits_sessions.csv", dtype={"subject": str})
    gains = [c for c in old_sess.columns if c.startswith("gain_")]
    keys = ["region", "subject", "site", "ses_idx", "window", "nuisance", "convention", "covset"]
    for g_ in gains:
        if g_ not in sess:
            sess[g_] = np.nan
    compare_frames("trial_model.fit_sessions vs c1 fits_sessions.csv (stored)", old_sess, sess, keys,
                   c1.TERMS + gains + ["n"])
    skeys = ["region", "window", "nuisance", "convention", "covset"]
    summ = trm.summarise(sess, skeys, c1.TERMS + gains)["summary"]
    old_summ = pd.read_csv(f"{C1_DIR}/slopes_summary.csv")
    compare_frames("trial_model.summarise vs c1 slopes_summary.csv (mean, p, n_mice, n_pos)",
                   old_summ, summ, skeys + ["term"], ["mean", "p", "n_mice", "n_pos"])

    # (c) identity
    ident = []
    for w in c1.WINDOWS:
        dw = d[d["region"] != "ME"].assign(me_post=d[c1.ME_WIN[w]], me_bs=d[c1.ME_WIN[w]] - d["me_pre"])
        for nname, nuis in c1.NUIS.items():
            for cname in ("ME change (M-7/8)", "ME level + pre-cue"):
                x = trm.decompose(dw, [w], trm.OUTCOME, nuis, c1.COVSETS[cname], pre="pre",
                                  conventions=("change",), cell=cell, min_trials=c1.MIN_TRIALS,
                                  min_per_outcome=1)
                ident.append(x.assign(window=w, nuisance=nname, covset=cname))
    ident = pd.concat(ident, ignore_index=True).rename(columns={"cov_slope": "me_slope"})
    record("trial_model.decompose: max |sum of products - change| per fit (exact identity)", len(ident),
           float(ident["resid"].abs().max()))
    ikeys = ["region", "window", "nuisance", "covset", "cov", "task_term"]
    isumm = trm.summarise(ident, ikeys, ["gain", "me_slope", "product", "change"])["summary"]
    old_i = pd.read_csv(f"{C1_DIR}/identity_summary.csv")
    compare_frames("trial_model.decompose + summarise vs c1 identity_summary.csv", old_i, isumm,
                   ikeys + ["term"], ["mean", "p", "n_mice", "n_pos"])

    # (d) kernels by outcome (E2)
    w = "full_0_2"
    dk = d.dropna(subset=["R0"] + c1.LAGS)
    dk = dk.assign(me_post=dk[c1.ME_WIN[w]], me_bs=dk[c1.ME_WIN[w]] - dk["me_pre"], licks=dk[f"licks_{w}"])
    covsets = {"none": [], "ME change (M-8)": ["me_bs"], "ME change + licks (M-8)": ["me_bs", "licks"],
               "ME level + pre-cue": ["me_post", "me_pre"],
               "ME level + pre-cue + licks": ["me_post", "me_pre", "licks"]}
    ks = []
    for cname, covs in covsets.items():
        sub = dk[dk["region"] != "ME"] if any(c.startswith("me_") for c in covs) else dk
        f = trm.fit_sessions(sub, [w], trm.HISTORY, (), covs, pre="pre",
                             conventions=("change", "post", "post_adj"), cell=cell, by_outcome=True,
                             min_trials=c1.MIN_TRIALS, min_trials_split=c1.MIN_OUTCOME)
        ks.append(f.assign(covset=cname))
    ks = pd.concat(ks, ignore_index=True)
    ks["convention"] = ks["convention"].map(inv)
    old_k = pd.read_csv(f"{C1_DIR}/kernels_sessions.csv", dtype={"subject": str})
    compare_frames("trial_model.fit_sessions (history, by outcome) vs c1 kernels_sessions.csv",
                   old_k, ks, ["region", "subject", "site", "ses_idx", "split", "covset", "convention"],
                   c1.LAGS + ["hist_sum", "n"])
    kk = ["region", "split", "convention", "covset"]
    ksum = trm.summarise(ks, kk, c1.LAGS + ["hist_sum"])["summary"]
    compare_frames("trial_model.summarise vs c1 kernels_summary.csv", pd.read_csv(f"{C1_DIR}/kernels_summary.csv"),
                   ksum, kk + ["term"], ["mean", "p", "n_mice", "n_pos"])
    return d, t


# --------------------------------------------------------------------------------------
# 2. M-8 reward_history_movement
# --------------------------------------------------------------------------------------
def section_m8():
    from analysis import reward_history_movement as m8
    from shared.motion_energy import me_sessions
    from shared.selection import session_table_from_asset
    trials, signals, _ = m8.load_s4(TABLE_DIR)
    defa = pd.read_parquet(M8_DEFA)
    table = session_table_from_asset(DATA_DIR)
    me_ok = set(me_sessions(ME_ROOT, "BottomCamera"))
    poor = m8.poor_fit_sessions(DATA_DIR)
    log = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep_all, _ = m8.select(table, me_ok, need_me=False, log=[])
        keep_me, _ = m8.select(table, me_ok, need_me=True, log=[])
        keep_mes, _ = m8.select(table, me_ok, need_me=True, me_site=True, log=[])
        d_all = m8.frame(trials, signals, defa, keep_all, log, "all")
        d_me = m8.frame(trials, signals, defa, keep_me, log, "me").dropna(subset=["me__full_0_2"])
        d_mes = m8.frame(trials, signals, defa, keep_mes, log, "mes")
    # trial_frac / reward lags from the shared helpers equal M-8's
    from shared import trial_table as s4
    t2 = trm.add_reward_lags(trm.add_trial_frac(s4.load(TABLE_DIR)[0]), m8.N_LAGS)
    cmp_cols = ["trial_frac"] + m8.LAG_COLS
    compare_frames("trial_model.add_trial_frac + add_reward_lags vs M-8 load_s4", trials, t2,
                   ["ses_idx", "trial"], cmp_cols)

    cell = ["region", "subject", "site", "ses_idx"]

    def new_kernels(d, ycols, covsets, intercept=True, model="intercept"):
        mdl = trm.HISTORY if intercept else trm.Model(task="history", intercept=False)
        out = []
        allc = sorted({c for cs in covsets.values() for c in cs})
        for y in ycols:
            need = [y] + m8.LAG_COLS + [m8._col(c, y) for c in allc]
            dy = d.dropna(subset=need)
            for name, covs in covsets.items():
                cc = [m8._col(c, y) for c in covs]
                f = trm.fit_sessions(dy, [y], mdl, (), cc, conventions=("post",), cell=cell,
                                     min_trials=m8.MIN_TRIALS)
                if f.empty:
                    continue
                f = f.rename(columns={m8._col(c, y): c for c in covs})
                out.append(f.assign(y=y, definition=m8.DEFINITION[y], covset=name, model=model))
        return pd.concat(out, ignore_index=True)

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old_all = pd.concat([m8.fit_kernels(d_all, m8.YCOLS, {"none": []}),
                             m8.fit_kernels(d_all, list(m8.DEFA_WINDOWS), {"none": []}, intercept=False,
                                            model="no_intercept")], ignore_index=True)
        old_cov = m8.fit_kernels(d_me, m8.YCOLS, m8.KERNEL_COVSETS)
        old_mes = m8.fit_kernels(d_mes, m8.YCOLS, m8.ME_KERNEL_COVSETS)
    print(f"M-8 old kernels {time.time() - t0:.0f} s")
    t0 = time.time()
    new_all = pd.concat([new_kernels(d_all, m8.YCOLS, {"none": []}),
                         new_kernels(d_all, list(m8.DEFA_WINDOWS), {"none": []}, False, "no_intercept")],
                        ignore_index=True)
    new_cov = new_kernels(d_me, m8.YCOLS, m8.KERNEL_COVSETS)
    new_mes = new_kernels(d_mes, m8.YCOLS, m8.ME_KERNEL_COVSETS)
    print(f"M-8 new kernels {time.time() - t0:.0f} s")
    kkeys = cell + ["y", "covset", "model"]
    kcols = m8.LAG_COLS + ["hist_sum"]
    for name, o, n, extra in (("k_all (with and without intercept)", old_all, new_all, []),
                              ("k_cov", old_cov, new_cov, ["cov_me", "cov_licks", "rt"]),
                              ("k_mes", old_mes, new_mes, ["cov_licks", "rt"])):
        compare_frames(f"trial_model.fit_sessions (history) vs M-8 fit_kernels, {name}", o, n, kkeys,
                       kcols + extra + ["n"])
        keys = ["region", "y", "definition", "covset", "model"]
        _, mo = m8.mouse_means(o, keys, kcols + extra)
        so = m8.summarise(mo, keys, kcols + extra)
        sn = trm.summarise(n, keys, kcols + extra)
        compare_frames(f"trial_model.summarise vs M-8 mouse_means + summarise, {name}", so, sn["summary"],
                       keys + ["term"], ["mean", "sem", "p", "n_mice"])
        so2 = so.rename(columns={"n_positive": "n_pos"})
        compare_frames(f"trial_model.summarise vs M-8 summarise (mice positive), {name}", so2, sn["summary"],
                       keys + ["term"], ["n_pos"])
        if name != "k_all (with and without intercept)":
            co = m8.change_vs_none(mo, keys, kcols)
            cn = trm.paired_change(sn["mouse"], keys, kcols, by="covset", ref="none")
            compare_frames(f"trial_model.paired_change vs M-8 change_vs_none, {name}", co, cn,
                           [k for k in keys if k != "covset"] + ["covset", "term"],
                           ["ref", "with_cov", "change", "p_change", "n_mice", "ratio"])

    # RPE fits
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_me = m8.rpe_frame(d_me, poor, [], "me")
        old_r = m8.fit_rpe(r_me, m8.YCOLS, m8.RPE_COVSETS)
    allc = sorted({c for cs in m8.RPE_COVSETS.values() for c in cs})
    out = []
    for y in m8.YCOLS:
        dy = r_me.dropna(subset=[y, m8.RPE_COL] + m8.RPE_NUISANCE + [m8._col(c, y) for c in allc])
        for name, covs in m8.RPE_COVSETS.items():
            cc = [m8._col(c, y) for c in covs]
            f = trm.fit_sessions(dy, [y], trm.OUTCOME, m8.RPE_NUISANCE, cc, cell=cell,
                                 min_trials=m8.MIN_TRIALS, min_per_outcome=1)
            out.append(f.rename(columns={m8._col(c, y): c for c in covs}).assign(y=y, covset=name))
    new_r = pd.concat(out, ignore_index=True)
    compare_frames("trial_model.fit_sessions vs M-8 fit_rpe (FIP, ME sessions)", old_r, new_r,
                   cell + ["y", "covset"], m8.RPE_TERMS + ["cov_me", "cov_licks", "n"])


# --------------------------------------------------------------------------------------
# 3. M-7 rpe_coding.site_rpe_terms (table path)
# --------------------------------------------------------------------------------------
def section_rc():
    from analysis import lick_matched_outcome_step2 as s2
    from analysis import rpe_coding as rc
    from shared.selection import session_table_from_asset
    trials, signals, _ = rc.load_table(TABLE_DIR)
    table = session_table_from_asset(DATA_DIR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep, _ = s2.select_me(table, ME_ROOT, log=[])
        poor = rc.poor_fit_sessions(DATA_DIR, fallback=DATA_DIR, log=[])
        resp, _ = rc.site_trials(trials, signals, keep, [], poor, "equiv", rc.WINDOW_SETS)
        sess, site, animal, summary = rc.site_rpe_terms(resp)
    cell = ["subject", "site", "region", "session"]
    new = trm.fit_sessions(resp, {w: f"{w}_raw" for w in rc.WINDOW_SETS}, trm.OUTCOME, rc.TABLE_NUISANCE,
                           pre="pre", conventions=("change", "post"), cell=cell)
    new["kind"] = new["convention"].map({"change": "bs", "post": "raw"})
    new = new.rename(columns={"response": "window"})
    compare_frames("trial_model.fit_sessions (change from raw - pre / post) vs rpe_coding.site_rpe_terms sessions "
                   "(bs columns of the table / raw)", sess, new, cell + ["kind", "window"],
                   ["intercept", "reward", "rpe_rew", "rpe_unrew", "rt", "trial_frac", "n"],
                   note="change = window_raw - pre here, the table's _bs column there")
    s = trm.summarise(new, ["region", "kind", "window"], rc.TERMS, session="session")["summary"]
    compare_frames("trial_model.summarise vs rpe_coding._site_animal + _summarise", summary,
                   s.rename(columns={"n_mice": "n_animals", "n_pos": "n_positive"}),
                   ["region", "kind", "window", "term"], ["mean", "sem", "p", "n_animals", "n_positive", "n_sites"])


# --------------------------------------------------------------------------------------
# 4. by-lag fit vs rpe_slope_timecourse
# --------------------------------------------------------------------------------------
def section_lag(n_cells=None):
    from analysis import rpe_slope_timecourse as rst
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, keep, sg, table = rst.trial_set(TABLE_DIR, DATA_DIR, ME_ROOT, [])
    with open(GRID_CACHE, "rb") as fh:
        grid = pickle.load(fh)
    cells = list(rst._cells(t, sg, grid))
    if n_cells:
        cells = cells[:n_cells]
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old = rst.lag_terms(cells)
    print(f"by-lag old: {len(cells)} cells, {time.time() - t0:.0f} s")
    t0 = time.time()
    d_post, d_chg = [], []
    oi = 0
    for c in cells:
        rew_all = c["cov"]["rewarded"].to_numpy(bool)
        rt = c["cov"]["rt"].to_numpy(float)
        for align in rst.ALIGNS:
            for sub in rst.RT_SUBSETS:
                if align == "cue" and sub != "all":
                    continue
                m = rt > rst.RT_SUBSETS[sub] if sub != "all" else np.ones(len(rt), bool)
                for nk, nuis in rst.NUIS_SETS.items():
                    o = old[oi]
                    oi += 1
                    assert (o["ses_idx"], o["align"], o["subset"], o["nuis"]) == (c["ses_idx"], align, sub, nk)
                    cov = c["cov"][m]
                    lags = rst.ALIGNS[align]
                    kw = dict(min_per_outcome=rst.MIN_PER_OUTCOME, min_sd=rst.MIN_RPE_SD, check_rank=True)
                    r = trm.fit_cell(cov, c[align][m], lags, trm.OUTCOME, nuis, conventions=("post",), **kw)
                    d_post.append(max(_diff(o["rpe_rew"], r["rpe_rew"]), _diff(o["rpe_unrew"], r["rpe_unrew"])))
                    raw = c[align][m] + c["precue"][m][:, None]
                    r2 = trm.fit_cell(cov, raw, lags, trm.OUTCOME, nuis, pre=c["precue"][m],
                                      conventions=("change",), **kw)
                    d_chg.append(max(_diff(o["rpe_rew"], r2["rpe_rew"]), _diff(o["rpe_unrew"], r2["rpe_unrew"])))
    n = len(old)
    print(f"by-lag new: {time.time() - t0:.0f} s")
    note = f"{len(cells)} site x session cells (all of M-10 (d)'s), 2 alignments, RT subsets, 3 nuisance sets"
    record("trial_model.fit_cell by lag (post on the baselined matrix) vs rpe_slope_timecourse.lag_terms", n,
           max(d_post), note)
    record("trial_model.fit_cell by lag (change = raw matrix - pre) vs rpe_slope_timecourse.lag_terms", n,
           max(d_chg), note + "; raw = baselined + pre, so rounding only")


# --------------------------------------------------------------------------------------
# 5. matching
# --------------------------------------------------------------------------------------
def section_match(t=None):
    from analysis import lick_matched_outcome as lmo
    from analysis import lick_matched_outcome_step2 as s2
    if t is None:
        t = _load_c1().frame()[1]
    t = t.reset_index(drop=True)
    tb = mt.add_bins(t.drop(columns=["rpe_bin"]), lmo.RPE_COL, lmo.N_BINS)
    record("matching.add_bins vs lick_matched_outcome.add_rpe_bins", len(t),
           float(np.abs(tb["rpe_bin"].to_numpy() - lmo.add_rpe_bins(t.drop(columns=["rpe_bin"]))["rpe_bin"].to_numpy()).max()))
    for col, k in (("me_early", 5), ("me_late", 3), ("me_bl_precue", 5)):
        record(f"matching.quantile_bins vs lick_matched_outcome_step2.qbin ({col}, {k})", len(t),
               float(np.abs(mt.quantile_bins(t, col, k) - s2.qbin(t, col, k)).max()))
    cols = ["stratum", "matched", "w", "cell_ok"]
    keys = ["ses_idx", "trial"]
    for scheme in ("fine", "coarse"):
        record(f"matching.lick_strata vs lick_matched_outcome.strata ({scheme})", len(t),
               float(np.abs(mt.lick_strata(t, scheme) - lmo.strata(t, scheme)).max()))
        o = lmo.match(t, scheme)
        n = mt.match(t, mt.lick_strata(t, scheme))
        compare_frames(f"matching.match vs lick_matched_outcome.match ({scheme})", o, n, keys, cols)
        so, co = lmo.survival(o)
        sn, cn = mt.survival(n)
        compare_frames(f"matching.survival vs lick_matched_outcome.survival ({scheme}), per bin", so, sn,
                       ["rewarded", "subject", "rpe_bin"], ["before", "matched", "matched_cell_ok"])
        compare_frames(f"matching.survival vs lick_matched_outcome.survival ({scheme}), cells", co, cn,
                       ["rewarded", "subject"], ["sessions", "sessions_ok"])
        bo, mo, _ = lmo.balance(o)
        bn = mt.balance(n, lmo.LICK_MEASURES + [lmo.RPE_COL])
        mn, _ = mt.balance_summary(bn)
        compare_frames(f"matching.balance vs lick_matched_outcome.balance ({scheme}), per cell", bo, bn,
                       ["rewarded", "subject", "ses_idx", "measure"], ["before", "after"])
        compare_frames(f"matching.balance_summary vs lick_matched_outcome.balance ({scheme}), mice", mo, mn,
                       ["rewarded", "measure", "subject"], ["before", "after"])
    strata = s2.variant_strata(t.assign(licks_after_2s=t["licks_to_next_cue"] - t["licks_0_2s"])
                               if "licks_after_2s" not in t else t)
    for v, s in strata.items():
        o = s2.match_on(t, s)
        n = mt.match(t, s)
        compare_frames(f"matching.match vs lick_matched_outcome_step2.match_on ({v})", o, n, keys, cols)
        compare_frames(f"matching.balance_summary vs lick_matched_outcome_step2.balance ({v})", s2.balance(o),
                       mt.balance_summary(mt.balance(n, s2.BAL_MEASURES))[0],
                       ["rewarded", "measure", "subject"], ["before", "after"])
        # slopes, weighted and not, on every usable cell (RPE vs the ME full window)
        dd = []
        for _, g in n[n["cell_ok"]].groupby(["ses_idx", "rewarded"]):
            x, y, w = (g[c].to_numpy(float) for c in (lmo.RPE_COL, "me_full", "w"))
            dd += [abs(lmo._slope(x, y) - mt.slope(x, y)), abs(lmo._slope(x, y, w) - mt.slope(x, y, w))]
        record(f"matching.slope vs lick_matched_outcome._slope ({v}; RPE -> me_full, every usable cell, "
               "unweighted and weighted)", len(dd), _diff(np.array(dd), np.zeros(len(dd))))


# --------------------------------------------------------------------------------------
# 6. movement kernel
# --------------------------------------------------------------------------------------
def section_kernel(n_sessions=8):
    from analysis import iti_kernel_prediction as ik
    from analysis import iti_kernel_step2 as k2
    t0 = time.time()
    with open(f"{M9_DIR}/cache/records.pkl", "rb") as fh:
        recs = pickle.load(fh)
    recs = [r for r in recs if r["me_status"] == "ok" and r["z"]]
    print(f"records: {len(recs)} ({time.time() - t0:.0f} s)")
    # spread the subset over mice
    by_subj = {}
    for r in recs:
        by_subj.setdefault(r["subject"], []).append(r)
    sub = []
    while len(sub) < n_sessions and any(by_subj.values()):
        for s in sorted(by_subj):
            if by_subj[s] and len(sub) < n_sessions:
                sub.append(by_subj[s].pop(0))
    note = f"{len(sub)} sessions ({len({r['subject'] for r in sub})} mice) of M-9's {len(recs)}"
    lb, Bb = tm.raised_cosine_basis()
    record("task_model.raised_cosine_basis vs iti_kernel_step2.raised_cosine_basis", Bb.size,
           max(_diff(lb, k2.COS_LAGS), _diff(Bb, k2.COS_B)))
    st_k1 = pd.read_pickle(f"{M9_DIR}/kernels.pkl")
    st_f1 = pd.read_csv(f"{M9_DIR}/kernel_fits_sessions.csv", dtype={"subject": str})
    st_k3 = pd.read_pickle(f"{M9_DIR}/step3/kernels.pkl")
    st_f3 = pd.read_csv(f"{M9_DIR}/step3/fits_sessions.csv", dtype={"subject": str})
    diffs = {k: [] for k in ("masks", "fits1", "kern1", "pred1", "win1", "stored_k1", "stored_f1",
                             "masks_cos", "lick", "design", "ops", "kern3", "pred3", "stored_k3",
                             "stored_f3", "terms", "masked_task", "masked_dense")}
    n_ch = 0
    n_no_rpe = 0
    k2.LICK_KEEP_CHOICE = True                          # step 3's rule
    for rec in sub:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # step 1: raw lags, lick-free ITI
            flo, mo = ik.session_masks(rec)
            fln, mn = mk.session_masks(rec, span=mk.ME_LAGS_S)
            diffs["masks"].append(max(float((mo[k] != mn[k]).sum()) for k in mo))
            ro, ko, po = ik.session_fits(rec, flo, mo)
            rn, kn, pn = mk.session_fits(rec, fln, mn, form="raw", fit_set="iti")
            ro, rn = pd.DataFrame(ro), pd.DataFrame(rn).rename(columns={"fit_s": "iti_s", "r2_fit_cv": "r2_iti_cv"})
            cols1 = ["iti_s", "outcome_s", "r2_iti_in", "r2_iti_cv", "r2_transfer", "r2_transfer_shape",
                     "offset_outcome", "r2_outcome_cv"]
            diffs["fits1"].append(max(_diff(ro[c], rn[c]) for c in cols1))
            for ch in ko:
                n_ch += 1
                diffs["kern1"].append(_diff(ko[ch], kn[ch]))
                diffs["pred1"].append(_diff(po[ch], pn[ch]))
                for x in (rec["z"][ch], rec["z"][ch] - pn[ch], pn[ch]):
                    a = ik.window_values(np.asarray(x, float), rec, flo)
                    b = mk.window_values(np.asarray(x, float), rec, fln, ik.WINDOWS)
                    diffs["win1"].append(max(_diff(a[c], b[c]) for c in ["baseline_precue"] + ik.WINDOWS))
                s = st_k1[(st_k1.session == rec["ses_idx"]) & (st_k1.channel == ch)]
                diffs["stored_k1"].append(_diff(np.asarray(s.iloc[0]["weight"]), kn[ch][1:]) if len(s) else np.inf)
                f = st_f1[(st_f1.session == rec["ses_idx"]) & (st_f1.channel == ch)]
                r = rn[rn.channel == ch]
                diffs["stored_f1"].append(max(_diff(f[c].to_numpy(), r[c].to_numpy()) for c in cols1)
                                          if len(f) else np.inf)
            # step 3 default: cosines, ME + lick rate, ITI span with licks
            flc, mc = k2._masks(rec)
            _, mcn = mk.session_masks(rec, span=mk.COS_SPAN)
            diffs["masks_cos"].append(max(float((mc["cos"][k] != mcn[k]).sum()) for k in mc["cos"]))
            lo, lo_n, lo_k = k2.lick_rate(rec)
            ln, ln_n, ln_k = mk.lick_rate(rec, keep_choice=True)
            diffs["lick"].append(max(_diff(lo, ln), abs(lo_n - ln_n), abs(lo_k - ln_k)))
            Xo = k2.design([rec["me"], lo], "cos")
            Xn = mk.design([rec["me"], ln], "cos")
            diffs["design"].append(_diff(Xo, Xn))
            opo, opn = k2.window_operator(rec, flc), mk.window_operator(rec, flc)
            diffs["ops"].append(max(float(abs(opo[w][0] - opn[w][0]).max()) for w in opo))
            chans = list(rec["z"])
            Y = np.column_stack([np.nan_to_num(rec["z"][c]) for c in chans])
            Bo = ik.fit(Xo, Y, mc["cos"]["iti_span"])
            rn3, kn3, pn3 = mk.session_fits(rec, flc, mcn, traces=[rec["me"], ln], form="cos", fit_set="iti_span")
            rn3 = pd.DataFrame(rn3)
            for j, ch in enumerate(chans):
                diffs["kern3"].append(max(_diff(k2.kernel_of(Bo[:, j], "cos", 2), mk.kernel_of(kn3[ch], "cos", 2)),
                                          _diff(Bo[:, j], kn3[ch])))
                diffs["pred3"].append(_diff(Xo @ Bo[:, j], pn3[ch]))
                s = st_k3[(st_k3.variant == "cos_bottom_lick_iti") & (st_k3.session == rec["ses_idx"])
                          & (st_k3.channel == ch)]
                kk = mk.kernel_of(kn3[ch], "cos", 2)
                if not len(s):              # step 2/3 fit only channels with an RPE trial set (PROJ)
                    n_no_rpe += 1
                    continue
                diffs["stored_k3"].append(max(_diff(np.asarray(s.iloc[0]["me"]), kk[0]),
                                              _diff(np.asarray(s.iloc[0]["lick"]), kk[1])))
                f = st_f3[(st_f3.variant == "cos_bottom_lick_iti") & (st_f3.session == rec["ses_idx"])
                          & (st_f3.channel == ch)]
                r = rn3[rn3.channel == ch]
                c3 = ["fit_s", "r2_fit_in", "r2_fit_cv", "r2_iti_in", "r2_transfer", "r2_transfer_shape",
                      "offset_outcome", "r2_outcome_cv"]
                diffs["stored_f3"].append(max(_diff(f[c].to_numpy(), r[c].to_numpy()) for c in c3))
                # window terms of the prediction: k2._terms vs mk.window_terms with a random projection
                P = np.random.default_rng(0).normal(size=(3, len(flc)))
                pos = np.arange(len(flc))
                diffs["terms"].append(_diff(k2._terms(opo, (pos, P), pn3[ch]),
                                            mk.window_terms(opn, pos, P, pn3[ch], k2.WINDOWS)))
            # task_residuals_masked(mask=None) == task_residuals
            pair = dict(da=rec["z"][chans[0]], ne=rec["z"][chans[-1]], t0=rec["t0"], fs=rec["fs"],
                        trials=rec["trials"], licks=rec["licks"])
            a = tm.task_residuals(pair)
            b = tm.task_residuals_masked(pair)
            diffs["masked_task"].append(max(_diff(a[k], b[k]) for k in a))
            # with a mask (the ITI span): sparse normal equations vs the dense ridge_fit on the same rows
            msk = mcn["iti_span"]
            c = tm.task_residuals_masked(pair, mask=msk)
            Xd = tm.event_design(pair).toarray()
            bd = tm.ridge_fit(Xd, tm.su.zscore(pair["da"]), msk)
            diffs["masked_dense"].append(max(_diff(c["da_beta"], bd), _diff(c["da_fit"], Xd @ bd)))
    labels = {
        "masks": "movement_kernel.session_masks vs iti_kernel_prediction.session_masks (samples differing)",
        "fits1": "movement_kernel.session_fits (raw, lick-free ITI) vs iti_kernel_prediction.session_fits: R² columns",
        "kern1": "  ... kernel coefficients", "pred1": "  ... whole-session prediction",
        "win1": "movement_kernel.window_values vs iti_kernel_prediction.window_values (raw, residual, prediction)",
        "stored_k1": "movement_kernel step-1 kernel vs M-9 stored kernels.pkl",
        "stored_f1": "movement_kernel step-1 R² vs M-9 stored kernel_fits_sessions.csv",
        "masks_cos": "movement_kernel.session_masks(COS_SPAN) vs iti_kernel_step2._masks['cos'] (samples differing)",
        "lick": "movement_kernel.lick_rate vs iti_kernel_step2.lick_rate (choice lick kept, step 3)",
        "design": "movement_kernel.design vs iti_kernel_step2.design (cos, ME + licks)",
        "ops": "movement_kernel.window_operator vs iti_kernel_step2.window_operator",
        "kern3": "movement_kernel step-3 default kernel (cos ME + lick, ITI span) vs iti_kernel_step2 fit / kernel_of",
        "pred3": "  ... prediction",
        "stored_k3": "movement_kernel step-3 ME and lick kernels vs M-9 step3 stored kernels.pkl",
        "stored_f3": "movement_kernel step-3 R² vs M-9 step3 stored fits_sessions.csv",
        "terms": "movement_kernel.window_terms vs iti_kernel_step2._terms",
        "masked_task": "task_model.task_residuals_masked(mask=None) vs task_model.task_residuals",
        "masked_dense": "task_model.task_residuals_masked(mask=ITI span) vs task_model.ridge_fit on the dense design "
                        "(coefficients, prediction)",
    }
    for k, v in diffs.items():
        nn = note
        if k in ("stored_k3", "stored_f3"):
            nn += (f"; {n_no_rpe} channels not compared: M-9 steps 2-3 fit only channels with an RPE "
                   "trial set (poor_model_fit sessions out), step 1 and the new code fit every channel")
        record(labels[k], len(v), max(v) if v else np.nan, nn)


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["c1", "m8", "rc", "lag", "match", "kernel"])
    ap.add_argument("--n-kernel", type=int, default=40)
    ap.add_argument("--n-lag-cells", type=int, default=0)
    a = ap.parse_args()
    t_all = time.time()
    t = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if "c1" in a.only:
            _, t = section_c1()
        if "m8" in a.only:
            section_m8()
        if "rc" in a.only:
            section_rc()
        if "lag" in a.only:
            section_lag(a.n_lag_cells or None)
        if "match" in a.only:
            section_match(t)
        if "kernel" in a.only:
            section_kernel(a.n_kernel)
    df = pd.DataFrame(ROWS)
    if set(a.only) == {"c1", "m8", "rc", "lag", "match", "kernel"}:
        df.to_csv(OUT_CSV, index=False)
        print(f"wrote {OUT_CSV}")
    print(f"{int(df['pass_1e10'].sum())}/{len(df)} pass; {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
