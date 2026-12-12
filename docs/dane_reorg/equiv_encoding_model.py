"""Equivalence of ``analysis.encoding_model`` (stage 3, R-3) with the modules it replaces.

Old: ``analysis.task_regression`` (M-3), ``analysis.residual_coupling`` (M-6),
``analysis.iti_kernel_prediction`` / ``_step2`` / ``_step3`` (M-9, kernel fits) and section 3 of
``docs/dane_ports/m14_effectors_raw.py`` (M-14).

Two kinds of comparison, each one row of ``docs/dane_reorg/equiv_encoding_model.csv`` (what, n rows,
max abs difference, pass at 1e-10; rows present in only one table count as a failure, NaN = NaN):

A. ``em.run`` with each ``LEGACY_*`` setting on every session, against the old modules' stored
   outputs (``/root/capsule/scratch/dane/{task_regression,residual_coupling,m9,m14}``).
B. The old M-3 and M-6 code run now on a few sessions, against ``em.run`` on the same sessions (the
   null draws then come from the same generator in the same order).

Then ``--default-dir`` (a finished default run, ``python -m analysis.encoding_model``) adds the table of
headline numbers under the old modules and under the new default
(``docs/dane_reorg/encoding_model_old_vs_new.csv``).

Run from ``code/dane``::

    python ../../docs/dane_reorg/equiv_encoding_model.py [--only A B C] [--n-jobs 4]

Caches the read records under ``/root/capsule/scratch/dane/reorg/encoding_model_equiv/``; writes
nothing else outside this folder.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per process (shared machine)

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import encoding_model as em            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(HERE, "equiv_encoding_model.csv")
OLD_NEW_CSV = os.path.join(HERE, "encoding_model_old_vs_new.csv")
CACHE = "/root/capsule/scratch/dane/reorg/encoding_model_equiv/cache"
OLD = "/root/capsule/scratch/dane"
DEFAULT_DIR = "/root/capsule/scratch/dane/reorg/encoding_model"
TOL = 1e-10
ROWS = []


# --------------------------------------------------------------------------------------
# helpers (as equiv_shared.py)
# --------------------------------------------------------------------------------------
def _diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
    return np.where(np.isnan(d), np.inf, d)


def record(what, n, diff, note=""):
    diff = float(np.max(diff)) if np.size(diff) else 0.0
    ROWS.append(dict(what=what, n_rows=int(n), max_abs_diff=diff, pass_1e10=bool(diff <= TOL), note=note))
    print(f"  {what}: n={n}, max|diff|={diff:.3g} {'PASS' if diff <= TOL else 'FAIL'} {note}", flush=True)


def compare_frames(what, old, new, keys, cols, note=""):
    """Outer merge on ``keys``; every column of ``cols`` compared (rows in one table only fail)."""
    old, new = old.copy(), new.copy()
    for k in keys:
        if old[k].dtype.kind == "f" or new[k].dtype.kind == "f":
            old[k], new[k] = old[k].astype(float).round(6), new[k].astype(float).round(6)
        else:
            old[k], new[k] = old[k].astype(str), new[k].astype(str)
    m = old[keys + cols].merge(new[keys + cols], on=keys, how="outer", suffixes=("_o", "_n"), indicator=True)
    only = int((m["_merge"] != "both").sum())
    d = [_diff(pd.to_numeric(m[c + "_o"], errors="coerce"), pd.to_numeric(m[c + "_n"], errors="coerce"))
         for c in cols]
    d = np.max(np.vstack(d), 0) if d else np.zeros(len(m))
    if only:
        d = np.r_[d, np.inf]
        note = f"{only} rows in one table only; " + note
    record(what, len(m), d, note)
    return m


def compare_arrays(what, old, new, keys, col_o, col_n, note=""):
    """Array columns, row by row on ``keys``."""
    m = old[keys + [col_o]].merge(new[keys + [col_n]], on=keys, how="outer", suffixes=("_o", "_n"),
                                  indicator=True)
    a, b = (col_o + "_o", col_n + "_n") if col_o == col_n else (col_o, col_n)
    d = []
    for x, y, how in zip(m[a], m[b], m["_merge"]):
        if how != "both" or (x is None) != (y is None):
            d.append(np.inf)
        elif x is None:
            d.append(0.0)
        else:
            x, y = np.asarray(x, float), np.asarray(y, float)
            d.append(np.inf if x.shape != y.shape else float(np.max(_diff(x, y))))
    record(what, len(m), np.asarray(d), note)


# --------------------------------------------------------------------------------------
# A. legacy runs against the stored old outputs
# --------------------------------------------------------------------------------------
def part_a(n_jobs, which=("M-3", "M-6", "M-9", "M-14")):
    if "M-3" in which:
        part_a_m3(n_jobs)
    if "M-6" in which:
        part_a_m6(n_jobs)
    if "M-9" in which:
        part_a_m9(n_jobs)
    if "M-14" in which:
        part_a_m14(n_jobs)


def part_a_m3(n_jobs):
    t = time.time()
    print("A. M-3 (LEGACY_M3) against task_regression/", flush=True)
    r = em.run(em.LEGACY_M3, sections=["variance"], n_jobs=n_jobs, cache_dir=CACHE, verbose=False)
    old = pd.read_csv(f"{OLD}/task_regression/sessions.csv")
    compare_frames("M-3 sessions: every measure (R² by model and fit, ME increment and its shifted-ME null, "
                   "licks added, RPE added and its shuffled null)", old, r["m3_sessions"], ["session", "channel"],
                   em.M3_MEASURES)
    compare_frames("M-3 sessions: has_rpe", old.assign(has_rpe=old["has_rpe"].astype(float)),
                   r["m3_sessions"].assign(has_rpe=r["m3_sessions"]["has_rpe"].astype(float)),
                   ["session", "channel"], ["has_rpe"])
    oldn = pd.read_csv(f"{OLD}/task_regression/numbers.csv")
    newn = r["m3_numbers"].reset_index()
    num = [c for c in oldn if c.startswith(("mean", "sem", "p ", "n "))]
    compare_frames("M-3 numbers: mean, SEM, p, n over animals and sites", oldn, newn, ["region", "measure"], num)
    pos = [c for c in oldn if c.startswith("positive")]
    same = all((oldn.set_index(["region", "measure"])[c] == newn.set_index(["region", "measure"]).loc[
        oldn.set_index(["region", "measure"]).index, c]).all() for c in pos)
    record("M-3 numbers: positive counts (text)", len(oldn), 0.0 if same else np.inf)
    oldk = pd.read_csv(f"{OLD}/task_regression/kernels_animals.csv")
    newk = r["kernels_continuous"]
    newk = newk[newk["model"].isin(oldk["model"].unique())]
    compare_frames("M-3 kernels by animal (every model, fit, regressor, lag)", oldk, newk,
                   ["region", "subject", "model", "fit", "regressor", "lag"], ["weight"])
    print(f"   {time.time() - t:.0f} s", flush=True)



def part_a_m6(n_jobs):
    t = time.time()
    print("A. M-6 (LEGACY_M6) against residual_coupling/", flush=True)
    r = em.run(em.LEGACY_M6, sections=["covariance"], n_jobs=n_jobs, cache_dir=CACHE, verbose=False)
    m6_against_stored(r)
    print(f"   {time.time() - t:.0f} s", flush=True)



def part_a_m9(n_jobs):
    t = time.time()
    print("A. M-9 (LEGACY_M9) against m9/, m9/step2/, m9/step3/", flush=True)
    r = em.run(em.LEGACY_M9, sections=["kernel"], n_jobs=n_jobs, cache_dir=CACHE, verbose=False)
    f = r["kernel_fits"]
    old = pd.read_csv(f"{OLD}/m9/kernel_fits_sessions.csv").rename(columns={"iti_s": "fit_s", "r2_iti_cv": "r2_fit_cv"})
    cols = ["fit_s", "outcome_s", "r2_iti_in", "r2_fit_cv", "r2_transfer", "r2_transfer_shape", "offset_outcome",
            "r2_outcome_cv"]
    compare_frames("M-9 step 1 fits (raw lags, lick-free ITI; every site x session)", old,
                   f[f["variant"] == "raw_me_lickfree"], ["session", "channel"], cols)
    cols = ["fit_s", "r2_fit_in", "r2_fit_cv", "r2_iti_in", "r2_transfer", "r2_transfer_shape", "offset_outcome",
            "r2_outcome_cv"]
    side_map = {"cos_bottom@side_set": "me_lickfree@side_set", "cos_side@side_set": "side_me_lickfree@side_set",
                "cos_whiskerpad@side_set": "wpad_me_lickfree@side_set", "cos_side": "side_me_lickfree@side_set",
                "cos_whiskerpad": "wpad_me_lickfree@side_set",
                "cos_bottom_lick_iti@side_set": "me_lick_iti@side_set",
                "cos_side_lick_iti@side_set": "side_me_lick_iti@side_set"}
    new_name = {v: k for k, v in em.OLD_KERNEL_NAME.items()}
    rpe_ses = set(r["kernel_fits"].loc[r["kernel_fits"]["variant"] == "me_lick_iti", "session"])
    for step in ("step2", "step3"):
        old = pd.read_csv(f"{OLD}/m9/{step}/fits_sessions.csv")
        for v, g in old.groupby("variant", sort=False):
            nv = side_map.get(v, new_name.get(v))
            ng = f[f["variant"] == nv]
            note = ""
            if v == "raw_bottom":
                ng = ng[ng["session"].isin(rpe_ses)]
                note = "step 2 refit step 1's kernel on the sessions with RPE only"
            compare_frames(f"M-9 {step} fits: {v} (new {nv})", g, ng, ["session", "channel"], cols, note)
    kern = r["kernels_between_trial_sessions"]
    old = pd.read_pickle(f"{OLD}/m9/kernels.pkl")
    compare_arrays("M-9 step 1 kernels (raw lags)", old, kern[kern["variant"] == "raw_me_lickfree"],
                   ["session", "channel"], "weight", "me")
    for step in ("step2", "step3"):
        old = pd.read_pickle(f"{OLD}/m9/{step}/kernels.pkl")
        for v, g in old.groupby("variant", sort=False):
            nv = new_name[v]
            ng = kern[kern["variant"] == nv]
            if v == "raw_bottom":
                ng = ng[ng["session"].isin(rpe_ses)]
            for part in ("me", "lick"):
                compare_arrays(f"M-9 {step} kernels: {v}, {part}", g, ng, ["session", "channel"], part, part)
    old = pd.read_csv(f"{OLD}/m9/step3/fit_summary.csv")
    new = r["kernel_summary"].copy()
    inv = {v: k for k, v in side_map.items() if "lick_iti" in k}
    new["variant"] = [inv.get(v, em.OLD_KERNEL_NAME.get(v, v)) for v in new["variant"]]
    old = old[old["measure"].isin(new["measure"].unique())]
    new = new[new["variant"].isin(old["variant"].unique()) & new["measure"].isin(old["measure"].unique())]
    compare_frames("M-9 step 3 fit summary (mouse mean, median, p, n mice, n positive)", old, new,
                   ["variant", "region", "measure"], ["mean", "median", "p", "n_mice", "n_positive"])
    oc = pd.read_csv(f"{OLD}/m9/iti_counts_sessions.csv")
    compare_frames("M-9 step 1 ITI and onset counts per session", oc, r["kernel_iti_counts"], ["session"],
                   [c for c in oc if c not in ("subject", "session")])
    ol = pd.read_csv(f"{OLD}/m9/step3/iti_licks_sessions.csv")
    compare_frames("M-9 step 3 ITI licking per session", ol, r["iti_licks_sessions"], ["session"],
                   [c for c in ol if c not in ("subject", "session")])
    ot = pd.read_pickle(f"{OLD}/m9/onset_traces.pkl")
    compare_arrays("M-9 step 1 onset traces (session means)", ot, r["kernel_onset_traces"],
                   ["session", "group", "channel"], "trace", "trace")
    print(f"   {time.time() - t:.0f} s", flush=True)



def part_a_m14(n_jobs):
    t = time.time()
    print("A. M-14 section 3 (LEGACY_M14) against m14/regression.csv", flush=True)
    r = em.run(em.LEGACY_M14, sections=["effectors"], n_jobs=n_jobs, cache_dir=CACHE, verbose=False)
    old = pd.read_csv(f"{OLD}/m14/regression.csv")
    cols = [c for c in old if c.startswith(("R2_", "unique_"))]
    compare_frames("M-14 section 3: CV R² and unique shares per site x session", old, r["effectors_sessions"],
                   ["ses_idx", "channel"], cols)
    print(f"   {time.time() - t:.0f} s", flush=True)


def m6_new_frames(r):
    """The new covariance tables under M-6's names."""
    mod = r["covariance_models"]
    names = {"raw": "raw", "M": "me", "E+L": "task", "E+L+M": "task_me"}
    w = mod[mod["model"].isin(names)].pivot_table(index=["subject", "session"], columns="model",
                                                  values=["r_res", "r2_da", "r2_ne"], dropna=False)
    sess = r["covariance_sessions"].set_index(["subject", "session"])
    out = pd.DataFrame(index=sess.index)
    for m, o in (("raw", "raw"), ("M", "minus_me"), ("E+L", "minus_task"), ("E+L+M", "minus_task_me")):
        out[o] = w[("r_res", m)]
    for s in ("da", "ne"):
        for m, o in (("E+L", "task"), ("M", "me"), ("E+L+M", "task_me")):
            out[f"{s}_r2_{o}"] = w[(f"r2_{s}", m)]
    out["r_all_raw"] = w[("r_res", "raw")]
    out["r_all_res"] = w[("r_res", "E+L")]
    out["r_all_fit"] = sess["r_all_fit"]
    out["n_samples"] = sess["n_samples"]
    for b in em.BAND_NAMES:
        for kind, tr in (("raw", "raw"), ("res", "E+L")):
            out[f"r_{kind}[{b}]"] = sess[f"r_{tr}[{b}]"]
            out[f"null_{kind}_median[{b}]"] = sess[f"null_{tr}_median[{b}]"]
            out[f"p_{kind}[{b}]"] = sess[f"p_{tr}[{b}]"]
    cm = mod[mod["model"].isin(names)].assign(model=lambda d: d["model"].map(names))
    cs = sess.rename(columns={"ME after task": "me_after_task", "ME first": "me_first", "task first": "task_first",
                              "task after ME": "task_after_me", "ME after task null": "me_after_task_null",
                              "ME after task vs null": "me_after_task_vs_null", "ME after task p": "me_after_task_p",
                              "ME first null": "me_first_null", "ME first vs null": "me_first_vs_null",
                              "ME first p": "me_first_p"})
    return out.reset_index(), cm, cs.reset_index()


def m6_against_stored(r):
    sess, cm, cs = m6_new_frames(r)
    old = pd.read_csv(f"{OLD}/residual_coupling/sessions.csv")
    compare_frames("M-6 sessions: residual r, R² of each fit, band r with null median and p, whole-signal r",
                   old, sess, ["session"], [c for c in old if c not in ("subject", "session")])
    old = pd.read_csv(f"{OLD}/residual_coupling/cov_models.csv")
    compare_frames("M-6 covariance terms by model (raw, task, ME, task + ME)", old, cm, ["session", "model"],
                   ["cov_total", "cov_fit", "cov_res", "cross", "sd_da_res", "sd_ne_res", "r_res"])
    old = pd.read_csv(f"{OLD}/residual_coupling/cov_sessions.csv")
    compare_frames("M-6 covariance split in both orders, shifted-ME nulls, split of Δr", old, cs, ["session"],
                   [c for c in old if c not in ("subject", "session")])
    old = pd.read_csv(f"{OLD}/residual_coupling/bands.csv")
    b = r["bands"]
    new = pd.DataFrame({"band": em.BAND_NAMES})
    for kind, tr in (("raw", "raw"), ("residual", "E+L")):
        g = b[b["trace"] == tr].set_index("band").loc[em.BAND_NAMES]
        new[f"{kind}_r"] = g["r"].to_numpy()
        new[f"{kind}_null_2.5"] = g["null_2_5"].to_numpy()
        new[f"{kind}_null_97.5"] = g["null_97_5"].to_numpy()
        new[f"{kind}_p"] = g["p"].to_numpy()
    compare_frames("M-6 bands by mouse (mean r, grand-mean null 2.5-97.5 %, Wilcoxon p)", old, new, ["band"],
                   [c for c in new if c != "band"])
    old = pd.read_csv(f"{OLD}/residual_coupling/cov_animals.csv")
    newa = r["covariance_mice"].copy()
    ren = {}
    for t in ("cov_total", "cov_fit", "cov_res", "cross", "sd_da_res", "sd_ne_res", "r_res", "sd_product"):
        for m, o in (("raw", "raw"), ("E+L", "task"), ("M", "me"), ("E+L+M", "task_me")):
            ren[f"{t}[{m}]"] = f"{t}[{o}]"
    ren.update({"ME after task": "me_after_task", "ME first": "me_first", "task first": "task_first",
                "task after ME": "task_after_me"})
    newa = newa.rename(columns=ren)
    cols = [c for c in old if c in newa and c != "subject" and not c.endswith("_p")]
    compare_frames("M-6 covariance terms and increments by mouse", old, newa, ["subject"], cols)


# --------------------------------------------------------------------------------------
# B. old code run now on a few sessions
# --------------------------------------------------------------------------------------
def part_b(n_jobs, n_ses=4):
    from analysis import residual_coupling as rcp
    from analysis import task_regression as trg
    from shared.motion_energy import me_sessions
    from shared.selection import session_table_from_asset
    table = session_table_from_asset(em.DATA_DIR)
    me_ok = me_sessions(em.ME_ROOT, "BottomCamera")
    t = time.time()
    print("B. M-3 run now on a few sessions", flush=True)
    sites, load_rows, chans = trg.select_sites(table, me_ok)
    ses = sorted(chans)[::60][:n_ses]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recs = trg.load(load_rows[load_rows["ses_idx"].isin(ses)], em.DATA_DIR, em.ME_ROOT, verbose=False)
        old = trg.run(recs, chans, sites, n_jobs=1, verbose=False)
    new = em.run(em.LEGACY_M3, sections=["variance"], sessions=ses, n_jobs=n_jobs, cache_dir=CACHE, verbose=False)
    compare_frames(f"M-3 run now ({len(ses)} sessions): every session measure", old["sessions"], new["m3_sessions"],
                   ["session", "channel"], em.M3_MEASURES)
    k = new["kernels_continuous"]
    compare_frames(f"M-3 run now ({len(ses)} sessions): kernels by animal", old["kernels_animal"],
                   k[k["model"].isin(old["kernels_animal"]["model"].unique())],
                   ["region", "subject", "model", "fit", "regressor", "lag"], ["weight"])
    print(f"   {time.time() - t:.0f} s", flush=True)
    t = time.time()
    print("B. M-6 run now on a few sessions", flush=True)
    kept, _ = rcp.select_pairs(table)
    kept = kept[kept["ses_idx"].isin(set(me_ok))]
    ses = sorted(kept["ses_idx"])[::30][:n_ses]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recs, roles = rcp.load(kept[kept["ses_idx"].isin(ses)], em.DATA_DIR, em.ME_ROOT, verbose=False)
        old = rcp.run(recs, roles)
    new = em.run(em.LEGACY_M6, sections=["covariance"], sessions=ses, n_jobs=n_jobs, cache_dir=CACHE, verbose=False)
    sess, cm, cs = m6_new_frames(new)
    o = old["sessions"]
    compare_frames(f"M-6 run now ({len(ses)} sessions): residual r, R², bands", o, sess, ["session"],
                   [c for c in o if c not in ("subject", "session")])
    o = old["cov_models"]
    compare_frames(f"M-6 run now ({len(ses)} sessions): covariance terms", o, cm, ["session", "model"],
                   ["cov_total", "cov_fit", "cov_res", "cross", "sd_da_res", "sd_ne_res", "r_res"])
    o = old["cov_sessions"]
    compare_frames(f"M-6 run now ({len(ses)} sessions): increments, nulls, Δr split", o, cs, ["session"],
                   [c for c in o if c not in ("subject", "session")])
    print(f"   {time.time() - t:.0f} s", flush=True)
    part_b_m9(n_jobs, n_ses)
    part_b_m14(n_jobs, n_ses)


def part_b_m9(n_jobs, n_ses=4):
    """M-9 step 1 (``_session_job``), step 2 and step 3 (``session_job`` with their globals) run now."""
    import multiprocessing as mp  # noqa: F401
    from analysis import iti_kernel_prediction as ik
    from analysis import iti_kernel_step2 as k2
    from analysis import iti_kernel_step3 as k3
    from shared.motion_energy import me_sessions
    from shared.selection import session_table_from_asset
    from shared.sites import select_sites_with_me
    t = time.time()
    print("B. M-9 steps 1-3 run now on a few sessions", flush=True)
    table = session_table_from_asset(em.DATA_DIR)
    me_ok = me_sessions(em.ME_ROOT, "BottomCamera")
    _, load_rows, chans = select_sites_with_me(table, me_ok, need_me=True, regions=ik.REGIONS, log=[])
    both = set(me_ok) & set(me_sessions(em.ME_ROOT, k2.SIDE))
    _, _, side_chans = select_sites_with_me(table, both, need_me=True, regions=ik.REGIONS, log=[])
    side_list = sorted(side_chans)
    ses = sorted(set(side_list[::50][:n_ses - 1]) | {sorted(chans)[7]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recs = [ik._read((load_rows[load_rows["ses_idx"] == s], em.DATA_DIR, em.ME_ROOT, chans[s])) for s in ses]
        old1 = [ik._session_job(r) for r in recs]
        k2.RECS, k2.SIDE_OK = recs, set(side_chans)
        k2.PROJ = k2.projections(recs, em.DATA_DIR, [])[0]
        k2.LICK_KEEP_CHOICE = False
        old2 = [k2.session_job((i, list(k2.KERNELS), 0)) for i in range(len(recs))]
        k2.KERNELS.update(k3.STEP3_KERNELS)
        k2.LICK_KEEP_CHOICE = True
        old3 = [k2.session_job((i, list(k3.STEP3_KERNELS), 0)) for i in range(len(recs))]
    new = em.run(em.LEGACY_M9, sections=["kernel"], sessions=ses, n_jobs=n_jobs, cache_dir=CACHE, verbose=False)
    f = new["kernel_fits"]
    kern = new["kernels_between_trial_sessions"]
    o = pd.DataFrame([r for x in old1 for r in x["rows"]]).rename(columns={"iti_s": "fit_s", "r2_iti_cv": "r2_fit_cv"})
    cols = ["fit_s", "outcome_s", "r2_iti_in", "r2_fit_cv", "r2_transfer", "r2_transfer_shape", "offset_outcome",
            "r2_outcome_cv"]
    compare_frames(f"M-9 step 1 run now ({len(ses)} sessions): fits", o, f[f["variant"] == "raw_me_lickfree"],
                   ["session", "channel"], cols)
    ok = pd.DataFrame([k for x in old1 for k in x["kernels"]])
    compare_arrays(f"M-9 step 1 run now ({len(ses)} sessions): kernels", ok, kern[kern["variant"] == "raw_me_lickfree"],
                   ["session", "channel"], "weight", "me")
    cols = ["fit_s", "r2_fit_in", "r2_fit_cv", "r2_iti_in", "r2_transfer", "r2_transfer_shape", "offset_outcome",
            "r2_outcome_cv"]
    new_name = {v: k for k, v in em.OLD_KERNEL_NAME.items()}
    side_new = {"side_me_lickfree", "wpad_me_lickfree", "side_me_lick_iti"}
    rpe_ses = set(f.loc[f["variant"] == "me_lick_iti", "session"])
    for step, old in (("step 2", old2), ("step 3", old3)):
        of = pd.DataFrame([r for x in old for r in x["fits"]])
        ok = pd.DataFrame([r for x in old for r in x["kernels"]])
        for v, g in of.groupby("variant", sort=False):
            nv = new_name[v]
            ng = f[f["variant"] == (nv + "@side_set" if nv in side_new else nv)]
            gk = kern[kern["variant"] == nv]
            if v == "raw_bottom":
                ng, gk = ng[ng["session"].isin(rpe_ses)], gk[gk["session"].isin(rpe_ses)]
            compare_frames(f"M-9 {step} run now ({len(ses)} sessions): fits {v}", g, ng, ["session", "channel"], cols)
            for part in ("me", "lick"):
                compare_arrays(f"M-9 {step} run now ({len(ses)} sessions): kernels {v}, {part}",
                               ok[ok["variant"] == v], gk, ["session", "channel"], part, part)
    print(f"   {time.time() - t:.0f} s", flush=True)


def part_b_m14(n_jobs, n_ses=4):
    """M-14 section 3 run now (its ``_extract`` into this script's cache folder, then ``_analyse``)."""
    t = time.time()
    print("B. M-14 section 3 run now on a few sessions", flush=True)
    spec = importlib.util.spec_from_file_location("m14", os.path.join(HERE, "..", "dane_ports", "m14_effectors_raw.py"))
    m14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m14)
    m14.CACHE = os.path.join(os.path.dirname(CACHE), "m14_cache")      # never the old module's folder
    os.makedirs(m14.CACHE, exist_ok=True)
    _, load_rows, chans = m14.selection([])
    ses = sorted(chans)[::55][:n_ses]
    regions = {ch: em.cfg.region_of(ch) for chs in chans.values() for ch in chs}
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in ses:
            m14._extract(load_rows[load_rows["ses_idx"] == s])
            d = m14.load_cache([s])[0]
            rows += m14._analyse((d, [c for c in chans[s] if c in d["z"]], regions))[4]
    old = pd.DataFrame(rows)
    new = em.run(em.LEGACY_M14, sections=["effectors"], sessions=ses, n_jobs=n_jobs, cache_dir=CACHE, verbose=False)
    cols = [c for c in old if c.startswith(("R2_", "unique_"))]
    compare_frames(f"M-14 section 3 run now ({len(ses)} sessions): CV R² and unique shares", old,
                   new["effectors_sessions"], ["ses_idx", "channel"], cols)
    print(f"   {time.time() - t:.0f} s", flush=True)


# --------------------------------------------------------------------------------------
# C. headline numbers: old modules against the new default
# --------------------------------------------------------------------------------------
def _mm(df, col, keys=("region",)):
    """Mouse mean, Wilcoxon p, mice positive, n mice from session rows (session -> site -> mouse)."""
    import shared.stats as st
    site = df.groupby(list(keys) + ["subject", "site"])[col].mean()
    mouse = site.groupby(level=list(keys) + ["subject"]).mean()
    out = {}
    for k, v in mouse.groupby(level=list(keys)):
        m, p, n = st.wilcoxon_animals(v.to_numpy(float))
        out[k] = (m, p, f"{int((v > 0).sum())}/{n}")
    return out


def part_c(default_dir):
    rows = []

    def add(stage, what, region, old, new):
        rows.append(dict(source=stage, measure=what, signal=region, old=old[0], old_p=old[1], old_positive=old[2],
                         new=new[0], new_p=new[1], new_positive=new[2]))

    on = pd.read_csv(f"{OLD}/task_regression/numbers.csv").set_index(["region", "measure"])
    vs = pd.read_csv(f"{default_dir}/variance_sessions.csv")
    nn = pd.read_csv(f"{default_dir}/m3_numbers.csv").set_index(["region", "measure"])
    pair = {"ME only": "R2cv: M alone", "events + licks": "R2cv: task model events + licks",
            "events + licks + ME": "R2cv: all three", "ME added to events + licks": "R2cv: M added last",
            "ME added to events + licks vs null": "ME added last vs null", "licks added": None,
            "RPE added vs null": None, "RPE added with ME vs null": None}
    for region in ("PL", "latNAcc"):
        for meas, newcol in pair.items():
            o = on.loc[(region, meas)]
            old = (o["mean (animals)"], o["p (animals)"], o["positive (animals)"])
            add("M-3", meas + " (new: same measure, default settings)", region, old,
                tuple(nn.loc[(region, meas), ["mean (animals)", "p (animals)", "positive (animals)"]]))
            if newcol:
                add("M-3", f"{meas} (new: {newcol})", region, old, _mm(vs, newcol)[region])
    oa = pd.read_csv(f"{OLD}/residual_coupling/numbers.csv")
    ocn = pd.read_csv(f"{OLD}/residual_coupling/cov_numbers.csv")
    nc = pd.read_csv(f"{default_dir}/covariance_summary.csv").set_index("measure")

    def old_row(tab, meas):
        r = tab[tab["measure"] == meas].iloc[0]
        return (r["mean"], r["p"], r["animals_positive"])

    def new_row(meas):
        r = nc.loc[meas]
        return (r["mean"], r["p"], r["mice_positive"])

    for o_m, n_m in (("DA–NE r, raw", "r_res[raw]"), ("DA–NE r, minus_me", "r_res[M]"), ("DA–NE r, minus_task", "r_res[E+L]"),
                     ("DA–NE r, minus_task_me", "r_res[E+L+M]")):
        add("M-6", f"{o_m} (new: {n_m})", "DA–NE", old_row(oa, o_m), new_row(n_m))
    for o_m, n_m in (("C: task first, cov_fit[task]", "task first"), ("C: ME after task, Δcov_fit", "ME after task"),
                     ("D: ME first, cov_fit[me]", "ME first"), ("D: task after ME, Δcov_fit", "task after ME"),
                     ("− task → − task − ME (C): Δr", "dr[task_to_task_me]"),
                     ("− task → − task − ME (C): numerator part Δc / s_before", "num[task_to_task_me]"),
                     ("− task → − task − ME (C): denominator part c_after (1/s_after − 1/s_before)",
                      "den[task_to_task_me]")):
        add("M-6", f"{o_m} (new: {n_m})", "DA–NE", old_row(ocn, o_m), new_row(n_m))
    ob = pd.read_csv(f"{OLD}/residual_coupling/bands.csv").set_index("band")
    nb = pd.read_csv(f"{default_dir}/bands.csv")
    for b in em.BAND_NAMES:
        g = nb[(nb["trace"] == "E+L") & (nb["band"] == b)].iloc[0]
        add("M-6", f"task-residual r, {b}", "DA–NE",
            (ob.loc[b, "residual_r"], ob.loc[b, "residual_p"], ob.loc[b, "residual_positive"]),
            (g["r"], g["p"], g["positive"]))
    o9 = pd.read_csv(f"{OLD}/m9/step3/fit_summary.csv")
    n9 = pd.read_csv(f"{default_dir}/kernel_summary.csv")
    for region in ("PL", "latNAcc"):
        for meas in ("r2_fit_cv", "r2_transfer", "offset_outcome", "r2_outcome_cv"):
            o = o9[(o9["variant"] == "cos_bottom_lick_iti") & (o9["region"] == region) & (o9["measure"] == meas)].iloc[0]
            n = n9[(n9["variant"] == "me_lick_iti") & (n9["region"] == region) & (n9["measure"] == meas)].iloc[0]
            add("M-9", f"between-trial kernel {meas}", region,
                (o["mean"], o["p"], f"{o['n_positive']}/{o['n_mice']}"), (n["mean"], n["p"], f"{n['n_positive']}/{n['n_mice']}"))
    o14 = pd.read_csv(f"{OLD}/m14/regression.csv").rename(columns={"subject_id": "subject"})
    n14 = pd.read_csv(f"{default_dir}/effectors_sessions.csv").rename(columns={"subject_id": "subject"})
    for meas in ("R2_all", "unique_lick", "unique_bottom", "unique_side", "unique_wpad", "R2_side"):
        o, n = _mm(o14, meas), _mm(n14, meas)
        for region in ("PL", "latNAcc"):
            add("M-14", meas, region, o[region], n[region])
    out = pd.DataFrame(rows)
    out.to_csv(OLD_NEW_CSV, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=["A", "B", "C"])
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--default-dir", default=DEFAULT_DIR)
    a = p.parse_args()
    t0 = time.time()
    if "B" in a.only:
        part_b(a.n_jobs)
    if "B9" in a.only:
        part_b_m9(a.n_jobs)
    if "B14" in a.only:
        part_b_m14(a.n_jobs)
    if "A" in a.only:
        part_a(a.n_jobs)
    for m in ("M-3", "M-6", "M-9", "M-14"):
        if "A" + m[2:] in a.only:
            part_a(a.n_jobs, (m,))
    if ROWS:
        prev = pd.read_csv(OUT_CSV) if os.path.exists(OUT_CSV) and set(a.only) != {"A", "B", "C"} else None
        out = pd.DataFrame(ROWS)
        if prev is not None:
            out = pd.concat([prev[~prev["what"].isin(out["what"])], out], ignore_index=True)
        out.to_csv(OUT_CSV, index=False)
        print(f"{int(out['pass_1e10'].sum())}/{len(out)} comparisons within 1e-10")
    if "C" in a.only:
        part_c(a.default_dir)
    print(f"run time {time.time() - t0:.0f} s")
