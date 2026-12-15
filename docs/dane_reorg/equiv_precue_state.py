"""Equivalence of ``analysis.precue_state`` (stage 6, R-6) with the M-12 code it replaces.

Everything old is run live here (stored outputs under ``scratch/dane/m12`` may be stale):

  old module   ``analysis.precue_state_m12.main`` (the copied record cache, 5 chunks; at most 4 reader
               processes) -> trials / site_trials and the fip_19 tables
  old scripts  ``docs/dane_ports/m12_*.py`` / ``m12l2_*.py`` with their path constants patched to
               read that live old output and write under ``EQ/old/``; the leftovers npz cache is
               rebuilt live (``m12_leftovers_cache``)
  new          ``precue_state.run`` with ``LEGACY_M12`` (old module, impulse, streaks, reward tail,
               tail vs RT, tail vs Q) and ``LEGACY_LEFTOVERS`` (seconds vs trials, kick scaling,
               tail parts, licks and ME as events, response by previous outcome, elapsed time),
               on the same records; ``precue_state_supp.run`` on the new LEGACY_M12 tables

Each table pair is compared on its key columns (every non-float column) and its float columns:
one row of ``docs/dane_reorg/equiv_precue_state.csv`` per table (what, n rows, max abs diff, pass at
1e-10; rows in only one table fail; NaN against NaN is equal). Then the old-default vs new-default
headline table (``equiv_precue_state_defaults.csv``) from ``headline`` of the LEGACY_M12 run and the
default run (``<OUT>/precue_state/headline.csv``, written by ``python -m analysis.precue_state``).

Run from ``code/dane``::

    python ../../docs/dane_reorg/equiv_precue_state.py [--only old new compare defaults]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                          # noqa: E402
import concurrent.futures as cf                          # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
import warnings                                          # noqa: E402

import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
PORTS = os.path.normpath(os.path.join(HERE, "..", "dane_ports"))
sys.path.insert(0, PORTS)
from analysis import precue_state as ps                 # noqa: E402
from analysis import precue_state_supp as sp            # noqa: E402

EQ = "/root/capsule/scratch/dane/reorg/precue_state/equiv"
OLD = f"{EQ}/old"
NEW_M12 = f"{EQ}/new_m12"
NEW_LEFT = f"{EQ}/new_leftovers"
DEFAULT_OUT = "/root/capsule/scratch/dane/reorg/precue_state"
OUT_CSV = os.path.join(HERE, "equiv_precue_state.csv")
DEF_CSV = os.path.join(HERE, "equiv_precue_state_defaults.csv")
TOL = 1e-10
ROWS = []


# --------------------------------------------------------------------------------------
# helpers (as equiv_outcome_coding.py)
# --------------------------------------------------------------------------------------
def _diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.where(both_nan, 0.0, np.abs(a - b))
    d = np.where(np.isnan(d), np.inf, d)
    return float(d.max()) if d.size else 0.0


def record(what, n, diff, note=""):
    ok = bool(diff <= TOL)
    ROWS.append(dict(what=what, n_rows=int(n), max_abs_diff=diff, pass_1e10=ok, note=note))
    print(f"{'PASS' if ok else 'FAIL'}  {what}: n={n}, max |diff|={diff:.3g} {note}", flush=True)


def _read(path):
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def compare(what, old, new, keys=None, drop=(), round_new=None, note=""):
    """Compare two tables: keys = common non-float columns (or given), values = common float columns.
    Unique keys: outer merge; otherwise both sorted by keys and compared row by row."""
    if isinstance(old, str):
        old = _read(old)
    if isinstance(new, str):
        new = _read(new)
    old, new = old.copy(), new.copy()
    if "Unnamed: 0" in old.columns:
        extra = [c for c in new.columns if c not in old.columns]
        old = old.rename(columns={"Unnamed: 0": extra[0] if extra else "index"})
    common = [c for c in old.columns if c in new.columns and c not in drop]
    miss = sorted(set(old.columns) - set(new.columns) - set(drop))
    if miss:
        note = (note + f" old columns not in new: {miss}").strip()
    num = lambda df, c: pd.api.types.is_float_dtype(df[c])  # noqa: E731
    if keys is None:
        keys = [c for c in common if not (num(old, c) or num(new, c))]
    cols = [c for c in common if c not in keys]
    for df in (old, new):
        for k in keys:
            df[k] = df[k].astype(str).str.replace(r"\.0$", "", regex=True)
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    if round_new is not None:
        new[cols] = new[cols].round(round_new)
    if len(old) != len(new):
        note = (note + f" rows old {len(old)} new {len(new)}").strip()
    if keys and not old.duplicated(keys).any() and not new.duplicated(keys).any():
        m = old[keys + cols].merge(new[keys + cols], on=keys, how="outer", suffixes=("_o", "_n"), indicator=True)
        both = m[m["_merge"] == "both"]
        d = max([_diff(both[f"{c}_o"], both[f"{c}_n"]) for c in cols] + [0.0])
        only = int((m["_merge"] != "both").sum())
        if only:
            d = np.inf
            note = (note + f" {only} rows in one table only").strip()
        record(what, len(both), d, note)
        return
    if len(old) != len(new):
        record(what, min(len(old), len(new)), np.inf, note)
        return
    o = old.sort_values(keys, kind="stable").reset_index(drop=True) if keys else old.reset_index(drop=True)
    n = new.sort_values(keys, kind="stable").reset_index(drop=True) if keys else new.reset_index(drop=True)
    d = max([_diff(o[c], n[c]) for c in cols] + [0.0])
    if keys and not (o[keys].to_numpy() == n[keys].to_numpy()).all():
        d, note = np.inf, (note + " keys differ").strip()
    record(what, len(o), d, (note + " (row by row, keys not unique)").strip())


def _cap_pool():
    """At most 4 worker processes, whatever an old script asks for."""
    real = cf.ProcessPoolExecutor

    class Capped(real):
        def __init__(self, max_workers=None, *a, **k):
            super().__init__(min(max_workers or 4, 4), *a, **k)
    cf.ProcessPoolExecutor = Capped
    return Capped


# --------------------------------------------------------------------------------------
# 1. old code, live
# --------------------------------------------------------------------------------------
def run_old():
    capped = _cap_pool()
    t0 = time.time()
    from analysis import precue_state_m12 as old
    old_dir = f"{OLD}/precue_state"
    if not os.path.exists(f"{old_dir}/numbers.csv"):
        old.main(ps.DATA_DIR, me_root=ps.ME_ROOT, out_dir=OLD, n_jobs=5, cache_dir=ps.RECORDS_CACHE, verbose=False)
    print(f"old module done ({time.time() - t0:.0f} s)", flush=True)
    site_trials, m12_trials = f"{old_dir}/site_trials.parquet", f"{old_dir}/trials.parquet"

    import m12_leftovers_cache as lc
    lc.OUT = f"{OLD}/leftovers/cache"
    lc.ProcessPoolExecutor = capped
    lc.main(4)
    import m12_leftovers_common as cm
    cm.CACHE, cm.SITE_TRIALS, cm.M12_TRIALS, cm.OUT = lc.OUT, site_trials, m12_trials, f"{OLD}/leftovers"
    print(f"leftovers cache done ({time.time() - t0:.0f} s)", flush=True)

    def go(mod, out, **paths):
        m = __import__(mod)
        for k, v in paths.items():
            setattr(m, k, v)
        m.OUT = out
        if hasattr(m, "ProcessPoolExecutor"):
            m.ProcessPoolExecutor = capped
        os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "_done")):
            return m
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m.main(n_jobs=4)
            except TypeError:
                m.main()
        open(os.path.join(out, "_done"), "w").close()
        print(f"{mod} done ({time.time() - t0:.0f} s)", flush=True)
        return m

    go("m12_streaks", f"{OLD}/streaks", SITE_TRIALS=site_trials)
    go("m12_impulse", f"{OLD}/impulse", SITE_TRIALS=site_trials)
    go("m12_reward_tail", f"{OLD}/reward_tail", SITE_TRIALS=site_trials)
    src = open(os.path.join(PORTS, "m12_tail_rt_power.py")).read()
    src = src.replace("/root/capsule/scratch/dane/m12/precue_state/site_trials.parquet", site_trials) \
             .replace("/root/capsule/scratch/dane/m12/reward_tail", f"{OLD}/reward_tail")
    exec(compile(src, "m12_tail_rt_power.py", "exec"), {"__name__": "m12_tail_rt_power"})
    go("m12_tail_vs_q", f"{OLD}/tail_vs_q", SITE_TRIALS=site_trials,
       HELDOUT=f"{OLD}/impulse/heldout_predictions.parquet")
    go("m12_seconds_vs_trials", f"{OLD}/leftovers/seconds_vs_trials")
    go("m12_impulse_events", f"{OLD}/leftovers/impulse_events")
    go("m12_response_by_prev", f"{OLD}/leftovers/response_by_prev")
    go("m12l2_elapsed_time", f"{OLD}/leftovers2/elapsed_time")
    go("m12l2_kick_scaling", f"{OLD}/leftovers2/kick_scaling")
    go("m12l2_tail_parts", f"{OLD}/leftovers2/tail_parts")


# --------------------------------------------------------------------------------------
# 2. new code, LEGACY settings, same records
# --------------------------------------------------------------------------------------
def run_new():
    t0 = time.time()
    L = ps.load_records(ps.LEGACY_M12)
    T = ps.run(ps.LEGACY_M12, sections=["raw", "tail", "behaviour", "supporting"], records=L)
    ps.write(T, ps.LEGACY_M12, f"{NEW_M12}/precue_state")
    print(f"new LEGACY_M12 done ({time.time() - t0:.0f} s)", flush=True)
    res = sp.main(NEW_M12, verbose=False)
    print(f"new supp done ({time.time() - t0:.0f} s)", flush=True)
    T = ps.run(ps.LEGACY_LEFTOVERS, sections=["tail_model", "supporting"], records=L)
    ps.write(T, ps.LEGACY_LEFTOVERS, f"{NEW_LEFT}/precue_state")
    print(f"new LEGACY_LEFTOVERS done ({time.time() - t0:.0f} s)", flush=True)
    return res


# --------------------------------------------------------------------------------------
# 3. comparisons
# --------------------------------------------------------------------------------------
M12_PAIRS = [  # (old dir under OLD, old file, new file under NEW_M12/precue_state, options)
    ("impulse", "kernels_per_mouse.csv", "impulse_kernels.csv", {}),
    ("impulse", "cv_r2_per_mouse.csv", "impulse_cv.csv", {}),
    ("impulse", "taus_per_mouse.csv", "impulse_taus.csv", {}),
    ("impulse", "heldout_predictions.parquet", "impulse_preds.parquet", {}),
    ("impulse", "cv_r2_summary.csv", "impulse_cv_summary.csv", {}),
    ("impulse", "taus_summary.csv", "impulse_taus_summary.csv", {}),
    ("impulse", "streak_obs_vs_pred_per_mouse.csv", "streak_obs_vs_pred_per_mouse.csv", {}),
    ("impulse", "streak_obs_vs_pred_summary.csv", "streak_obs_vs_pred_summary.csv", {}),
    ("impulse", "streak_slope_per_mouse.csv", "streak_slope_per_mouse.csv", {}),
    ("streaks", "counts.csv", "streak_counts.csv", {}),
    ("streaks", "streak_means_per_mouse.csv", "streak_means_per_mouse.csv", {}),
    ("streaks", "streak_site_session_rho.csv", "streak_site_session_rho.csv", {}),
    ("streaks", "streak_rho_summary.csv", "streak_rho_summary.csv", {}),
    ("reward_tail", "1_raw_bins.csv", "tail_raw_bins.csv", {}),
    ("reward_tail", "1_raw_rewarded_minus_unrewarded.csv", "tail_raw_rew_minus_unrew.csv", {}),
    ("reward_tail", "2_fits_per_mouse.csv", "tail_fits_per_mouse.csv", {}),
    ("reward_tail", "2_fits_summary.csv", "tail_fits_summary.csv", {}),
    ("reward_tail", "3_cv_r2_per_mouse.csv", "tail_cv_per_mouse.csv", {}),
    ("reward_tail", "3_cv_r2_summary.csv", "tail_cv_summary.csv", {}),
    ("reward_tail", "3_residuals_by_bin.csv", "tail_residuals_by_bin.csv", {}),
    ("reward_tail", "4_rt_coupling_per_mouse.csv", "tail_rt_coupling_per_mouse.csv", {}),
    ("reward_tail", "4_rt_coupling_summary.csv", "tail_rt_coupling_summary.csv", {}),
    ("reward_tail", "5_tail_rt_power.csv", "tail_rt_power_per_mouse.csv", {}),
    ("reward_tail", "5_rt_gap_by_bin.csv", "tail_rt_gap_by_bin.csv", {}),
    ("tail_vs_q", "counts.csv", "tvq_counts.csv", dict(steps=True)),
    ("tail_vs_q", "correlations.csv", "tvq_correlations.csv",
     dict(round_new=4, note="old script rounds this table to 4 decimals before writing; new rounded the same")),
    ("tail_vs_q", "fits_per_mouse.csv", "tvq_fits_per_mouse.csv", {}),
    ("tail_vs_q", "fits_summary.csv", "tvq_fits_summary.csv", {}),
    ("tail_vs_q", "cv_increments.csv", "tvq_cv_increments.csv", {}),
]
LEFT_PAIRS = [
    ("leftovers/seconds_vs_trials", "counts.csv", "svt_counts.csv", dict(steps=True, skip_old=1)),
    ("leftovers/seconds_vs_trials", "cv_r2_per_mouse.csv", "svt_cv_per_mouse.csv", {}),
    ("leftovers/seconds_vs_trials", "kernels_per_mouse.csv", "svt_kernels_per_mouse.csv", {}),
    ("leftovers/seconds_vs_trials", "exp_params_per_mouse.csv", "svt_exp_params_per_mouse.csv", {}),
    ("leftovers/seconds_vs_trials", "cv_r2_summary.csv", "svt_cv_summary.csv", {}),
    ("leftovers/seconds_vs_trials", "cv_comparisons.csv", "svt_cv_comparisons.csv", {}),
    ("leftovers/seconds_vs_trials", "exp_params_summary.csv", "svt_exp_params_summary.csv", {}),
    ("leftovers/seconds_vs_trials", "raw_cells_per_mouse.csv", "svt_raw_cells_per_mouse.csv", {}),
    ("leftovers/seconds_vs_trials", "raw_cells_summary.csv", "svt_raw_cells_summary.csv", {}),
    ("leftovers/seconds_vs_trials", "raw_slopes_per_mouse.csv", "svt_raw_slopes_per_mouse.csv", {}),
    ("leftovers/seconds_vs_trials", "raw_slopes_summary.csv", "svt_raw_slopes_summary.csv", {}),
    ("leftovers/impulse_events", "counts.csv", "ev_counts.csv", {}),
    ("leftovers/impulse_events", "cv_r2_per_mouse.csv", "ev_cv_per_mouse.csv", {}),
    ("leftovers/impulse_events", "kernels_per_mouse.csv", "ev_kernels_per_mouse.csv", {}),
    ("leftovers/impulse_events", "lick_me_kernels_per_mouse.csv", "ev_lick_me_kernels_per_mouse.csv", {}),
    ("leftovers/impulse_events", "cv_r2_summary.csv", "ev_cv_summary.csv", {}),
    ("leftovers/impulse_events", "reward_kernel_stats_per_mouse.csv", "ev_reward_kernel_stats_per_mouse.csv", {}),
    ("leftovers/impulse_events", "reward_kernel_stats_summary.csv", "ev_reward_kernel_stats_summary.csv", {}),
    ("leftovers/impulse_events", "kernels_mean.csv", "ev_kernels_mean.csv", dict(pivot_new=True)),
    ("leftovers/impulse_events", "lick_me_kernels_mean.csv", "ev_lick_me_kernels_mean.csv", {}),
    ("leftovers/response_by_prev", "counts.csv", "prev_counts.csv", dict(steps=True)),
    ("leftovers/response_by_prev", "cells_per_mouse.csv", "prev_cells_per_mouse.csv", {}),
    ("leftovers/response_by_prev", "prev_diff_per_mouse.csv", "prev_diff_per_mouse.csv", {}),
    ("leftovers/response_by_prev", "prev_diff_summary.csv", "prev_diff_summary.csv", {}),
    ("leftovers/response_by_prev", "cells_summary.csv", "prev_cells_summary.csv", {}),
    ("leftovers/response_by_prev", "regress_per_mouse.csv", "prev_regress_per_mouse.csv", {}),
    ("leftovers/response_by_prev", "regress_summary.csv", "prev_regress_summary.csv", {}),
    ("leftovers2/elapsed_time", "counts.csv", "el_counts.csv", dict(steps=True)),
    ("leftovers2/elapsed_time", "elapsed_corr_rt_rows.csv", "el_corr_rt_rows.csv", {}),
    ("leftovers2/elapsed_time", "cv_r2_per_mouse.csv", "el_cv_per_mouse.csv", {}),
    ("leftovers2/elapsed_time", "term_curves_per_mouse.csv", "el_term_curves_per_mouse.csv", {}),
    ("leftovers2/elapsed_time", "cv_r2_summary.csv", "el_cv_summary.csv", {}),
    ("leftovers2/elapsed_time", "cv_comparisons.csv", "el_cv_comparisons.csv", {}),
    ("leftovers2/elapsed_time", "raw_cells_per_mouse.csv", "el_raw_cells_per_mouse.csv", {}),
    ("leftovers2/elapsed_time", "raw_cells_summary.csv", "el_raw_cells_summary.csv", {}),
    ("leftovers2/elapsed_time", "raw_slopes_per_mouse.csv", "el_raw_slopes_per_mouse.csv", {}),
    ("leftovers2/elapsed_time", "raw_slopes_summary.csv", "el_raw_slopes_summary.csv", {}),
    ("leftovers2/kick_scaling", "counts.csv", "kick_counts.csv", dict(steps=True)),
    ("leftovers2/kick_scaling", "event_weights_per_mouse.csv", "kick_event_weights.csv", {}),
    ("leftovers2/kick_scaling", "raw_slopes_per_mouse.csv", "kick_raw_slopes_per_mouse.csv", {}),
    ("leftovers2/kick_scaling", "raw_slopes_summary.csv", "kick_raw_slopes_summary.csv", {}),
    ("leftovers2/kick_scaling", "raw_quintiles_per_mouse.csv", "kick_raw_quintiles_per_mouse.csv", {}),
    ("leftovers2/kick_scaling", "cv_r2_per_mouse.csv", "kick_cv_per_mouse.csv", {}),
    ("leftovers2/kick_scaling", "kernels_per_mouse.csv", "kick_kernels_per_mouse.csv", {}),
    ("leftovers2/kick_scaling", "cv_r2_summary.csv", "kick_cv_summary.csv", {}),
    ("leftovers2/kick_scaling", "cv_vs_shuffle.csv", "kick_cv_vs_shuffle.csv", {}),
    ("leftovers2/kick_scaling", "kernel_bands_summary.csv", "kick_kernel_bands_summary.csv", {}),
    ("leftovers2/tail_parts", "counts.csv", "parts_counts.csv", dict(steps=True)),
    ("leftovers2/tail_parts", "da_model_r2_per_mouse.csv", "parts_da_r2_per_mouse.csv", {}),
    ("leftovers2/tail_parts", "raw_correlations.csv", "parts_raw_correlations.csv", {}),
    ("leftovers2/tail_parts", "fits_per_mouse.csv", "parts_fits_per_mouse.csv", {}),
    ("leftovers2/tail_parts", "fits_summary.csv", "parts_fits_summary.csv", dict(fmt_parts=True)),
    ("leftovers2/tail_parts", "cv_increments.csv", "parts_cv_increments.csv", {}),
]
SUPP = ["readiness", "readiness_animals", "pre_rt", "pre_rt_summary", "tau_profile", "best_tau", "mediation",
        "mediation_summary", "cue_rt", "cue_rt_summary", "tonic_phasic_summary", "numbers", "control_coupling",
        "control_coupling_summary", "control_mediation_summary", "covariate_relations_summary",
        "since_outcome_quantiles"]


def _special(o, n, kw):
    """Layout differences that carry no numbers (each noted in the csv row):
    ``steps``: counts tables whose step labels were reworded (M-12 -> neutral); compared row by row on
    the numbers. ``skip_old``: leading rows of the old table the new one does not recompute.
    ``pivot_new``: the new table is long (lag, h), the old one wide. ``fmt_parts``: the old summary
    wrote each coefficient as one string "mean (k/n neg, p ...)"; the new one has three columns."""
    o, n = _read(o), _read(n)
    note = []
    if kw.pop("steps", False):
        o, n = o.drop(columns="step"), n.drop(columns="step")
        note.append("step labels reworded; compared row by row on the numbers")
    k = kw.pop("skip_old", 0)
    if k:
        note.append(f"old table's first {k} row(s) (site-trials of every region, 320,656) not recomputed")
        o = o.iloc[k:].reset_index(drop=True)
    if kw.pop("pivot_new", False):
        n = n.pivot_table(index=["subset", "model", "type"], columns="lag", values="h", sort=False).reset_index()
        n.columns = [c if isinstance(c, str) else str(float(c)) for c in n.columns]
        note.append("new table long (lag, h), pivoted to the old wide layout")
    if kw.pop("fmt_parts", False):
        out = n[["model", "cv_r2_mean", "cv_r2_median"]].copy()
        for c in [c for c in o.columns if c.startswith("b_")]:
            out[c] = [f"{m:+.4f} ({neg} neg, p {p:.2g})" if pd.notna(m) else np.nan
                      for m, neg, p in zip(n[c], n[f"{c}_neg"], n[f"{c}_p"])]
        n = out
        note.append("old coefficient strings rebuilt from the new columns (exact string match)")
    kw["note"] = "; ".join(note)
    return o, n


def run_compare():
    od, nd = f"{OLD}/precue_state", f"{NEW_M12}/precue_state"
    o_t, n_t = pd.read_parquet(f"{od}/trials.parquet"), pd.read_parquet(f"{nd}/trials.parquet")
    compare("old module: trials (one row per trial, every column)", o_t, n_t[[c for c in o_t if c in n_t]],
            keys=["session", "trial"])
    o_s, n_s = pd.read_parquet(f"{od}/site_trials.parquet"), pd.read_parquet(f"{nd}/site_trials.parquet")
    compare("old module: site_trials (site x trial, every column)", o_s, n_s[[c for c in o_s if c in n_s]],
            keys=["session", "site", "trial"])
    nc = pd.read_csv(f"{nd}/counts.csv")
    nc = nc[nc["set"] == "fip_19 trial inclusion"].rename(columns={"mice": "animals"})
    compare("old module: counts (N at each filter step)", f"{od}/counts.csv", nc, keys=["step"])
    compare("old module: cue_traces (§6)", f"{od}/cue_traces.csv", f"{nd}/cue_traces.csv")
    for name in SUPP:
        compare(f"old module -> supp: {name}", f"{od}/{name}.csv", f"{nd}/supp/{name}.csv")
    for pairs, root in ((M12_PAIRS, NEW_M12), (LEFT_PAIRS, NEW_LEFT)):
        for odir, of, nf, kw in pairs:
            o, n = f"{OLD}/{odir}/{of}", f"{root}/precue_state/{nf}"
            if not (os.path.exists(o) and os.path.exists(n)):
                record(f"{odir}/{of} -> {nf}", 0, np.inf, f"missing: old {os.path.exists(o)} new {os.path.exists(n)}")
                continue
            compare(f"{odir}/{of} -> {nf}", *_special(o, n, kw), **kw)
    # stage 4 consistency: section 5's no-covariate pre-cue slopes on all of stage 4's rows (default run)
    s6 = pd.read_csv(f"{DEFAULT_OUT}/s5_slope_summary.csv")
    s6 = s6[s6.covset == "none, all stage 4 rows"]
    s4w = pd.read_csv(os.path.join(os.path.dirname(DEFAULT_OUT), "outcome_coding", "window_summary.csv"))
    s4w = s4w[(s4w.convention == "pre") & (s4w.covset == "none") & (s4w.window == "full_0_2")
              & s4w.term.isin(["reward", "rpe_rew", "rpe_unrew"])]
    compare("stage 4 consistency: pre-cue slopes, no covariate, all stage 4 rows vs outcome_coding window_summary "
            "(convention pre)", s4w[["region", "nuisance", "term", "mean", "sem", "p", "n_mice", "n_sessions"]],
            s6[["region", "nuisance", "term", "mean", "sem", "p", "n_mice", "n_sessions"]],
            keys=["region", "nuisance", "term"])
    pd.DataFrame(ROWS).to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}: {sum(r['pass_1e10'] for r in ROWS)}/{len(ROWS)} pass")


# --------------------------------------------------------------------------------------
# 4. old defaults vs new defaults
# --------------------------------------------------------------------------------------
def run_defaults():
    old = pd.concat([pd.read_csv(f"{NEW_M12}/precue_state/headline.csv"),
                     pd.read_csv(f"{NEW_LEFT}/precue_state/headline.csv")]).drop_duplicates(["what", "region"])
    new = pd.read_csv(f"{DEFAULT_OUT}/headline.csv")
    # rows the M-12 code produced (LEGACY_M12 run: sections raw, tail, behaviour, supporting); section 5 is
    # new and has no old value. The new default adds ME to the impulse and tail fits (other regions'
    # fits are per mouse and region, so unchanged) and puts unresponded rewarded trials at the reward time.
    m = old.merge(new, on=["what", "region"], how="left", suffixes=(" M-12 (LEGACY_M12)", " new default"))
    m["difference"] = m["value new default"] - m["value M-12 (LEGACY_M12)"]
    m.to_csv(DEF_CSV, index=False)
    print(f"{len(m)} rows; {int((m['difference'].abs() > 1e-12).sum())} differ; "
          f"{int(m['value new default'].isna().sum())} without a new value")
    print(m[m["difference"].abs() > 1e-12].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["old", "new", "compare", "defaults"])
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if "old" in a.only:
        run_old()
    if "new" in a.only:
        run_new()
    if "compare" in a.only:
        run_compare()
    if "defaults" in a.only:
        run_defaults()
