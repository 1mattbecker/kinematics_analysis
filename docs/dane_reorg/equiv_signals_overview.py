"""Equivalence of ``analysis/signals_overview.py`` (+ ``_supp``) with the old modules it replaces.

Run from ``code/dane``:  ``python ../../docs/dane_reorg/equiv_signals_overview.py [--default-from FOLDER]``

Each old computation and the new entry point with ``LEGACY`` run on the same sessions; every numeric column
of every table is compared (max |old - new| over rows matched on their key columns; rows and NaN placement
must match). Pass: <= 1e-10. Writes ``equiv_signals_overview.csv`` next to this file, then the old-default
vs new-default headline table (``equiv_signals_overview_defaults.csv``); ``--default-from`` reads the default
run's ``headline.parquet`` from that folder instead of recomputing it; ``--previous-default-from`` appends the rows
that changed since an earlier default run (column ``comparison``).

Old -> new:
  analysis/me_task.py (M-1)                -> signals_overview: clock, me_outcome, me_value, me_value_cv, side_camera
  analysis/movement_responses.py (M-2)     -> signals_overview: movement_types, me_onsets (pairs; sites)
  analysis/task_responses.py (fip_15 port) -> signals_overview: task_traces, task_traces_rpe (table path);
                                              signals_overview_supp: rachel_check (notebook path, traces)
  docs/dane_ports/m16_cue_startle_*.py     -> signals_overview_supp: cue_zoom
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os
import pickle
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import me_task as m1  # noqa: E402
from analysis import movement_responses as m2  # noqa: E402
from analysis import signals_overview as so  # noqa: E402
from analysis import signals_overview_supp as sos  # noqa: E402
from analysis import task_responses as m15  # noqa: E402
from shared.motion_energy import me_sessions  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-10
SCRATCH = "/root/capsule/scratch/dane/reorg/signals_overview/equiv"
ROWS = []


def compare(what, old, new, keys):
    """One row per numeric column: n rows (old / new / matched), max |old - new|, NaN mismatches, pass."""
    try:
        _compare(what, old, new, keys)
    except Exception as e:  # record, do not stop the other checks
        ROWS.append(dict(what=what, column=f"ERROR {type(e).__name__}: {e}", n_old=len(old), n_new=len(new),
                         n_matched=0, nan_mismatch=0, max_abs_diff=np.nan, passed=False))
        print(f"{what:60s} ERROR {e}", flush=True)


def _compare(what, old, new, keys):
    old, new = old.reset_index(drop=True).copy(), new.reset_index(drop=True).copy()
    for k in keys:
        old[k], new[k] = old[k].astype(str), new[k].astype(str)
    dup = old.duplicated(keys).any() or new.duplicated(keys).any()
    if dup:
        raise ValueError(f"{what}: keys {keys} not unique")
    m = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    matched = m["_merge"] == "both"
    cols = [c for c in old.columns if c not in keys and c in new.columns
            and pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c])]
    for c in cols:
        a = m.loc[matched, f"{c}_old"].astype(float).to_numpy()
        b = m.loc[matched, f"{c}_new"].astype(float).to_numpy()
        both = np.isfinite(a) & np.isfinite(b)
        nan_mis = int((np.isfinite(a) != np.isfinite(b)).sum())
        d = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        ROWS.append(dict(what=what, column=c, n_old=len(old), n_new=len(new), n_matched=int(matched.sum()),
                         nan_mismatch=nan_mis, max_abs_diff=d,
                         passed=bool(d <= TOL and nan_mis == 0 and matched.all())))
    if not cols:
        ROWS.append(dict(what=what, column="(rows only)", n_old=len(old), n_new=len(new),
                         n_matched=int(matched.sum()), nan_mismatch=0, max_abs_diff=0.0, passed=bool(matched.all())))
    r = pd.DataFrame([x for x in ROWS if x["what"] == what])
    print(f"{what:60s} rows {len(old)}/{len(new)}/{int(matched.sum())}  max diff {r.max_abs_diff.max():.2e}  "
          f"{'PASS' if r.passed.all() else 'FAIL'}", flush=True)


def cached(name, fn):
    """Pickle ``fn()`` under SCRATCH so a rerun of this script skips the slow reads."""
    path = os.path.join(SCRATCH, f"{name}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    out = fn()
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return out


def long_groups(d, lags, extra=None):
    """``{(sig, group): (subjects, animals x lags)}`` -> long."""
    rows = []
    for (sig, grp), (subs, arr) in d.items():
        grp = grp if isinstance(grp, str) else " ".join(grp)
        for s, tr in zip(subs, np.atleast_2d(arr)):
            rows.append(pd.DataFrame(dict(signal=sig, group=grp, subject=str(s), lag_i=np.arange(len(lags)),
                                          lag_s=lags, value=tr)))
    out = pd.concat(rows, ignore_index=True)
    return out.assign(**(extra or {}))


def add_lag_index(df, by):
    df = df.copy()
    df["lag_i"] = df.groupby(by).cumcount()
    return df


# ======================================================================================
def check_me_task(new):
    print("== me_task (M-1) ==", flush=True)
    t0 = time.time()
    def old_m1():
        inv = m1.inventory_sessions(so.DATA_DIR, so.ME_ROOT)
        recs = m1.prepare_sessions(m1.load_sessions(inv, so.ME_ROOT, n_jobs=4, verbose=False))
        with contextlib.redirect_stdout(io.StringIO()):
            return inv, m1.run(recs)
    inv, res = cached("old_m1", old_m1)
    print(f"  old M-1 run {time.time() - t0:.0f} s", flush=True)
    compare("me_task: inventory", inv.drop(columns=["path"]), new["me_inventory"], ["ses_idx"])
    compare("me_task: clock by session", res["clock"], new["clock_sessions"], ["session", "camera"])
    lags = so._lags(so.LEGACY.clock_lags, so.LEGACY.me_fs)
    assert np.allclose(lags, m1.CLOCK_LAGS)
    o = add_lag_index(so._records_long(res["clock_rec"], lags), ["session", "camera"])
    n = add_lag_index(new["clock_traces"], ["session", "camera"])
    compare("me_task: clock traces (session)", o, n, ["subject", "session", "camera", "lag_i"])
    for align, rec, lg in (("go_cue", res["cue"], m1.CUE_LAGS), ("choice", res["choice"], m1.CHOICE_LAGS)):
        o = add_lag_index(so._records_long(rec, lg, align), ["session", "camera", "cond"])
        nn = new["me_outcome_traces"]
        nn = add_lag_index(nn[nn["align"] == align], ["session", "camera", "cond"])
        compare(f"me_task: {align} traces by outcome (session)", o, nn, ["session", "camera", "cond", "lag_i"])
    for rule, key in (("any trials", "outcome_any"), (">= 3 trials", "outcome_min")):
        nn = new["me_outcome_sessions"]
        compare(f"me_task: outcome window by session ({rule})", res[key], nn[nn["rule"] == rule].drop(columns="rule"),
                ["session", "camera", "cond"])
    compare("me_task: Q_chosen correlations by session", res["q_corr"], new["q_corr"], ["session", "camera", "predictor"])
    compare("me_task: Q_chosen CV R2 by session", res["q_cv"], new["q_cv"], ["session", "camera", "set"])
    qt = pd.concat([t.assign(camera=k[1]) for k, t in res["q_tables"].items()], ignore_index=True)
    compare("me_task: Q trial table", qt, new["q_trials"], ["session", "camera", "trial"])
    compare("me_task: numbers", res["numbers"], new["me_numbers"], ["section", "measure", "camera"])


def check_movement(new_pairs, new_sites, table):
    print("== movement_responses (M-2) ==", flush=True)
    t0 = time.time()
    kept, _ = m2.select_pairs(table)
    res = cached("old_m2_pairs", lambda: m2.run(*m2.load(kept, so.DATA_DIR, verbose=False)))
    res["lags"] = so._lags(so.LEGACY.eta_lags, so.LEGACY.fs)
    vals, trs, nums = so.movement_tidy(res, "pairs")
    print(f"  old M-2 pairs {time.time() - t0:.0f} s", flush=True)
    compare("movement (pairs): numbers", res["numbers"].reset_index(), new_pairs["movement_numbers_m2"],
            ["section", "measure"])
    k = ["level", "signal", "subject", "site", "session", "measure"]
    compare("movement (pairs): values (session, animal)", vals, new_pairs["movement_values"].drop(columns="rule"), k)
    k = ["unit", "signal", "measure", "subject", "lag_i"]
    compare("movement (pairs): traces (animal)", add_lag_index(trs, k[:-1]),
            add_lag_index(new_pairs["movement_traces"].drop(columns="rule"), k[:-1]), k)
    compare("movement (pairs): summary", nums, new_pairs["movement_numbers"].drop(columns="rule"),
            ["signal", "measure", "unit"])

    t0 = time.time()
    sites, load_rows, chans = m2.select_sites(table, me_sessions(so.ME_ROOT, m2.CAMERA))
    sres = cached("old_m2_sites", lambda: m2.run_sites(
        m2.load_sites(load_rows, so.DATA_DIR, so.ME_ROOT, verbose=False), chans, sites))
    sres["lags"] = so._lags(so.LEGACY.eta_lags, so.LEGACY.fs)
    # the old site traces keep arrays without row names: compare them by row position within each key
    vals, _trs, nums = so.movement_tidy({**sres, "traces": {"sites": {}, "animals": {}}}, "sites")
    nlag = len(sres["lags"])
    trs = pd.concat([pd.DataFrame(dict(unit=u, signal=so.SIG_OF_REGION[reg], measure=meas,
                                       row_i=np.repeat(np.arange(len(np.atleast_2d(arr))), nlag),
                                       lag_i=np.tile(np.arange(nlag), len(np.atleast_2d(arr))),
                                       value=np.atleast_2d(arr).ravel()))
                     for u, d in sres["traces"].items() for (meas, reg), arr in d.items()], ignore_index=True)
    print(f"  old M-2 sites {time.time() - t0:.0f} s", flush=True)
    compare("movement (sites): numbers", sres["numbers"].reset_index(), new_sites["movement_numbers_m2"], ["region", "measure"])
    k = ["level", "signal", "subject", "site", "session", "measure"]
    compare("movement (sites): values (session, site, animal)", vals,
            new_sites["movement_values"].drop(columns="rule"), k)
    nt = new_sites["movement_traces"].drop(columns="rule").copy()
    nt["row_i"] = nt.groupby(["unit", "signal", "measure"]).cumcount() // nlag
    nt["lag_i"] = nt.groupby(["unit", "signal", "measure", "row_i"]).cumcount()
    compare("movement (sites): traces (site, animal; by row position)", trs, nt.drop(columns="subject"),
            ["unit", "signal", "measure", "row_i", "lag_i"])
    compare("movement (sites): summary", nums, new_sites["movement_numbers"].drop(columns="rule"),
            ["signal", "measure", "unit"])


def check_task_responses(new, table):
    print("== task_responses (fip_15 port, table path) ==", flush=True)
    t0 = time.time()
    def old_tr():
        with contextlib.redirect_stdout(io.StringIO()):
            poor = m15.poor_fit_sessions(so.DATA_DIR, m15.POOR_FIT_FALLBACK)
            site_trials, items, _pt, _x = m15.load_table_source(table, so.DATA_DIR)
            site_trials, excluded = m15.rpe_flags(site_trials, poor)
            out_tr, out_n = m15.group_traces(items, site_trials, m15.by_outcome)
            rpe_tr, rpe_n = m15.group_traces(items, site_trials, m15.by_rpe_group(excluded))
        return items[0]["lags"], excluded, out_tr, out_n, rpe_tr, rpe_n
    lags, excluded, out_tr, out_n, rpe_tr, rpe_n = cached("old_task_responses", old_tr)
    print(f"  old table path {time.time() - t0:.0f} s", flush=True)
    k = ["signal", "group", "subject", "lag_i"]
    nt = new["task_traces"]
    nt = add_lag_index(nt[(nt["align"] == "outcome") & (nt["signal"] != "ME")].drop(columns="align"), k[:-1])
    compare("task_responses: outcome traces by outcome (animal)", long_groups(out_tr, lags), nt, k)
    nr = add_lag_index(new["task_traces_rpe"].drop(columns="align"), k[:-1])
    compare("task_responses: outcome traces by RPE group (animal)", long_groups(rpe_tr, lags), nr, k)
    nc = new["task_trace_counts"]
    nc = nc[(nc["align"] == "outcome") & (nc["sig"] != "ME")].drop(columns="align")
    compare("task_responses: trials per session x site x group", out_n, nc, ["sig", "group", "site", "session"])
    compare("task_responses: RPE-group trials per session x site", rpe_n, new["task_trace_rpe_counts"],
            ["sig", "group", "site", "session"])
    ex = pd.DataFrame(dict(session=sorted(excluded)))
    compare("task_responses: RPE-group sessions excluded", ex, new["rpe_excluded"][["session"]], ["session"])


def check_rachel(new_supp):
    print("== task_responses (notebook path) / rachel_check ==", flush=True)
    t0 = time.time()
    table = session_table_from_asset(sos.DATA_DIR_3CH)
    kept, _ = m15.select_pairs(table)
    def old_nb():
        with contextlib.redirect_stdout(io.StringIO()):
            trials, items = m15.load_notebook(kept, sos.DATA_DIR_3CH)
        return items[0]["lags"], m15.group_traces(items, trials, m15.by_outcome)[0]
    lags, d = cached("old_notebook", old_nb)
    print(f"  old notebook path {time.time() - t0:.0f} s", flush=True)
    k = ["signal", "group", "subject", "lag_i"]
    compare("rachel_check: outcome traces by outcome (notebook path, animal)", long_groups(d, lags),
            add_lag_index(new_supp["rachel_traces"], k[:-1]), k)
    c = new_supp["rachel_etr_compare"]
    ROWS.append(dict(what="rachel_check: our ETR vs alignment.event_triggered_response (trial x lag)",
                     column="data_z_norm", n_old=int(c["values"].sum()), n_new=int(c["values"].sum()),
                     n_matched=int(c["values"].sum()), nan_mismatch=int(c["nan_mismatch"].sum()),
                     max_abs_diff=float(c["max_abs_diff"].max()),
                     passed=bool(c["max_abs_diff"].max() <= TOL and c["nan_mismatch"].sum() == 0)))


def check_m16(new_supp, T_new, TR_new):
    print("== M-16 cue_startle ==", flush=True)
    path = os.path.join(HERE, "..", "dane_ports", "m16_cue_startle_raw.py")
    spec = importlib.util.spec_from_file_location("m16_raw", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old.ROOT = os.path.join(SCRATCH, "m16_old")      # write the old outputs here, not over the step's own
    os.makedirs(old.ROOT, exist_ok=True)
    t0 = time.time()
    if not os.path.exists(os.path.join(old.ROOT, "trial_scalars.parquet")):
        with contextlib.redirect_stdout(io.StringIO()):
            old.main()
    T, TR = cached("old_m16_load", old.load)
    print(f"  old M-16 {time.time() - t0:.0f} s", flush=True)
    A_old = pd.read_parquet(os.path.join(old.ROOT, "trial_scalars.parquet"))
    compare("M-16: trial scalars", A_old, new_supp["cue_trials"], ["ses", "trial"])
    compare("M-16: latencies (old CSV; float32 peak written to 7 digits)", pd.read_csv(os.path.join(old.ROOT, "latencies_per_animal.csv")),
            new_supp["cue_latencies"], ["signal", "cond", "subj"])
    # the CSV keeps float32 peaks to 7 digits; the same loop as old main() on the old traces, in memory:
    lat = []
    for sig in sos.TRACE_SIGNALS:
        for c in ("kept", "noresp", "rt1", "rt3", "step1", "step3", "lat1", "lat3"):
            Am, subs = old.animal_traces(TR, sig, c)
            x = old.lags_of(sig)
            for a_, row in zip(subs, Am):
                if sig.startswith("ME"):
                    row = row - np.nanmean(row[(x >= -0.5) & (x < 0)])
                hm, pk_t, pk = old.half_max_latency(x, row, 0.0, 1.0)
                lat.append(dict(signal=sig, cond=c, subj=a_, half_max=hm, peak_t=pk_t, peak=pk))
    compare("M-16: latencies (old main()'s loop in memory)", pd.DataFrame(lat), new_supp["cue_latencies"],
            ["signal", "cond", "subj"])
    compare("M-16: step vs response rho", pd.read_csv(os.path.join(old.ROOT, "step_vs_response_rho.csv")),
            new_supp["cue_step_rho"], ["signal", "window", "subset", "x"])
    compare("M-16: pre-cue ME vs baseline rho", pd.read_csv(os.path.join(old.ROOT, "pre_me_vs_baseline_rho.csv")),
            new_supp["cue_pre_me_rho"], ["signal", "y", "subset", "x"])
    compare("M-16: response by step group", pd.read_csv(os.path.join(old.ROOT, "response_by_step_group.csv")),
            new_supp["cue_step_groups"], ["signal", "window", "group"])
    rows = []
    for sig in sos.TRACE_SIGNALS + ["NE_grid", "DA_grid"]:
        for c in sos.TRACE_CONDS:
            Am, subs = old.animal_traces(TR, sig, c)
            for a, row in zip(subs, Am):
                rows.append(pd.DataFrame(dict(signal=sig, cond=c, subject=a, lag_i=np.arange(len(row)), value=row)))
    o = pd.concat(rows, ignore_index=True)
    compare("M-16: cue-aligned traces (animal)", o,
            add_lag_index(new_supp["cue_traces"], ["signal", "cond", "subject"]), ["signal", "cond", "subject", "lag_i"])


# ======================================================================================
def headline_defaults(legacy_headline, default_from, previous_from=None):
    if default_from:
        new = pd.read_parquet(os.path.join(default_from, "headline.parquet"))
    else:
        new = so.run(so.Settings(), verbose=False)["headline"]
    k = ["section", "measure", "signal"]
    m = legacy_headline.merge(new, on=k, how="outer", suffixes=(" (old default)", " (new default)"))
    cols = k + [f"{c} ({w} default)" for c in ("mean", "p", "n") for w in ("old", "new")]
    out = m[[c for c in cols if c in m]].assign(comparison="LEGACY vs default")
    if previous_from:
        # rows that the 2026-12-12 defaults (instructed baseline before the go cue, auto-water bouts out) change:
        # the previous default run (2026-12-11) as "old", the current default as "new"
        prev = pd.read_parquet(os.path.join(previous_from, "headline.parquet"))
        d = prev.merge(new, on=k, how="outer", suffixes=(" (old default)", " (new default)"))
        a, b = d["mean (old default)"].astype(float), d["mean (new default)"].astype(float)
        changed = ~(np.isclose(a, b, rtol=0, atol=1e-12) | (a.isna() & b.isna()))
        d = d[changed][[c for c in cols if c in d]].assign(comparison="default 2026-12-11 vs default 2026-12-12")
        out = pd.concat([out, d], ignore_index=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--default-from")
    ap.add_argument("--previous-default-from", help="a folder with an earlier default run's headline.parquet; "
                    "rows that changed since are appended (comparison column)")
    args = ap.parse_args()
    os.makedirs(SCRATCH, exist_ok=True)
    t_all = time.time()
    table = session_table_from_asset(so.DATA_DIR)
    secs = [s for s in so.SECTIONS if s != "example"]
    new = cached("new_legacy", lambda: so.run(so.LEGACY, sections=secs, verbose=False))
    new_sites = cached("new_legacy_sites", lambda: so.run(
        replace(so.LEGACY, movement_selection="sites", site_need_me=True),
        sections=["movement_types", "me_onsets"], verbose=False))
    print(f"new LEGACY runs {time.time() - t_all:.0f} s", flush=True)
    T_new, TR_new, _ = cached("new_cue", lambda: sos.load_cue_sessions(sos.LEGACY))
    new_supp = sos.cue_tables(T_new, TR_new, sos.LEGACY)
    new_supp.update(cached("new_rachel", lambda: sos.run(sos.LEGACY, sections=["rachel_check"], verbose=False)))
    check_me_task(new)
    check_movement(new, new_sites, table)
    check_task_responses(new, table)
    check_rachel(new_supp)
    check_m16(new_supp, T_new, TR_new)
    out = pd.DataFrame(ROWS)
    out.to_csv(os.path.join(HERE, "equiv_signals_overview.csv"), index=False)
    s = out.groupby("what").agg(columns=("column", "size"), max_abs_diff=("max_abs_diff", "max"),
                                nan_mismatch=("nan_mismatch", "sum"), passed=("passed", "all"))
    with pd.option_context("display.width", 200, "display.max_colwidth", 90):
        print(s.to_string())
        print(out[~out["passed"]].to_string())
    d = headline_defaults(new["headline"], args.default_from, args.previous_default_from)
    d.to_csv(os.path.join(HERE, "equiv_signals_overview_defaults.csv"), index=False)
    print(f"total {time.time() - t_all:.0f} s")
