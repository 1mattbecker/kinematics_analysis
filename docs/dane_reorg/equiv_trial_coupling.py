"""Equivalence of ``analysis/trial_coupling.py`` with the old modules it replaces.

Run from ``code/dane``:  ``python ../../docs/dane_reorg/equiv_trial_coupling.py [--default-from FOLDER]``

The old computations run live (nothing is read from stored outputs) and the new entry point runs with the matching
``LEGACY_*`` settings on the same rows; every numeric column of every compared table is matched on its key columns
(rows and NaN placement must match) and the largest |old - new| is recorded. Pass: <= 1e-10. Writes
``equiv_trial_coupling.csv`` next to this file, then the old-default vs new-default headline table
(``equiv_trial_coupling_defaults.csv``); ``--default-from`` reads the default run's tables from that folder.

Old -> new:
  analysis/rpe_coding.py sections 3-5, table path (run_table's pair part: site_trials, pair_wide, rpe_terms, tuning,
      trial_coupling, coupling_controls, baselines)          -> trial_coupling, LEGACY_M7: engine, tuning, precue
  analysis/task_coupling.py (fip_15 coupling step 1: load_pair_trials, coupling, summarize, latency_vs_rt)
                                                             -> trial_coupling, LEGACY_FIP15: engine, timing
  analysis/task_coupling_timing.py (step 2: peri_choice, outcome_timing, coupling, summarize, shared_fraction,
      covariate_correlations)                                -> trial_coupling, LEGACY_FIP15_STEP2: engine, timing
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import rpe_coding as rpc  # noqa: E402
from analysis import task_coupling as tc1  # noqa: E402
from analysis import task_coupling_timing as tc2  # noqa: E402
from analysis import trial_coupling as new  # noqa: E402
from shared import config as cfg  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-10
DATA_DIR = new.DATA_DIR
TABLE_DIR = new.TABLE_DIR
N_JOBS = 4
ROWS = []


def compare(what, old, new_, keys):
    """One row per numeric column: n rows, max |old - new|, NaN mismatches, pass."""
    try:
        _compare(what, old, new_, keys)
    except Exception as e:  # record, do not stop the other checks
        ROWS.append(dict(what=what, column=f"ERROR {type(e).__name__}: {e}", n_old=len(old), n_new=len(new_),
                         n_matched=0, nan_mismatch=0, max_abs_diff=np.nan, passed=False))
        print(f"{what:60s} ERROR {e}", flush=True)


def _compare(what, old, new_, keys):
    old, new_ = old.reset_index(drop=True).copy(), new_.reset_index(drop=True).copy()
    for k in keys:
        old[k], new_[k] = old[k].astype(str), new_[k].astype(str)
    if old.duplicated(keys).any() or new_.duplicated(keys).any():
        raise ValueError(f"keys {keys} not unique")
    m = old.merge(new_, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    matched = m["_merge"] == "both"
    cols = [c for c in old.columns if c not in keys and c in new_.columns
            and pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new_[c])]
    for c in cols:
        a = m.loc[matched, f"{c}_old"].astype(float).to_numpy()
        b = m.loc[matched, f"{c}_new"].astype(float).to_numpy()
        both = np.isfinite(a) & np.isfinite(b)
        nan_mis = int((np.isfinite(a) != np.isfinite(b)).sum())
        d = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        ROWS.append(dict(what=what, column=c, n_old=len(old), n_new=len(new_), n_matched=int(matched.sum()),
                         nan_mismatch=nan_mis, max_abs_diff=d,
                         passed=bool(d <= TOL and nan_mis == 0 and matched.all())))
    ok = all(r["passed"] for r in ROWS if r["what"] == what)
    print(f"{what:70s} rows {len(old)}/{len(new_)}/{int(matched.sum())}  "
          f"max {max([r['max_abs_diff'] for r in ROWS if r['what'] == what] + [0]):.2e}  {'ok' if ok else 'FAIL'}",
          flush=True)


# --------------------------------------------------------------------------------------
# M-7 sections 3-5 (rpe_coding, table path)
# --------------------------------------------------------------------------------------
def old_m7():
    """The pair part of ``rpe_coding.run_table``, live."""
    log = []
    table = session_table_from_asset(DATA_DIR)
    poor = rpc.poor_fit_sessions(DATA_DIR, DATA_DIR, log)
    trials, signals, _ = rpc.load_table(TABLE_DIR)
    kept_pairs, _ = rpc.select_pairs(table, None, log=log)
    roles = {s: {"da": cfg.fip_key(d), "ne": cfg.fip_key(n), "side": side}
             for s, d, n, side in zip(kept_pairs["ses_idx"], kept_pairs["da"], kept_pairs["ne"], kept_pairs["side"])}
    pkeep = pd.DataFrame([(s, r[k]) for s, r in roles.items() for k in ("da", "ne")], columns=["ses_idx", "signal"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        presp_long, pkept_long = rpc.site_trials(trials, signals, pkeep, log, poor, "pair rule")
        presp, pkept = rpc.pair_wide(presp_long, roles), rpc.pair_wide(pkept_long, roles)
        W = rpc.WINDOW_SETS
        p_rpe_sess, _, _ = rpc.rpe_terms(presp, W, rpc.TABLE_NUISANCE)
        tun = rpc.tuning(p_rpe_sess, presp, W, rpc.TABLE_NUISANCE)
        presp2, coup_sess, coup_animal, coup_summary = rpc.trial_coupling(presp, W)
        ctrl = rpc.coupling_controls(presp, log, W, rpc.TABLE_CONTROLS)
        bl = rpc.baselines(pkept, log)
    return dict(presp=presp, tuning=tun, coupling=(coup_sess, coup_animal, coup_summary), controls=ctrl, baselines=bl)


def _cached(name, fn):
    """During development only (``EQUIV_CACHE`` set): keep an old result between runs. The recorded run is live."""
    import pickle
    d = os.environ.get("EQUIV_CACHE")
    if not d:
        return fn()
    path = os.path.join(d, f"{name}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    out = fn()
    os.makedirs(d, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return out


def check_m7():
    t0 = time.time()
    o = _cached("old_m7", old_m7)
    print(f"old M-7 done ({time.time() - t0:.0f} s)", flush=True)
    t = new.run(new.LEGACY_M7, sections=["removal", "tuning", "precue"], n_jobs=N_JOBS, verbose=False)
    W = list(new.LEGACY_M7.windows)
    # rows
    a = o["presp"][["session", "trial"]].assign(x=1.0)
    b = t["analysis_trials"][["session", "trial"]].assign(x=1.0)
    compare("M-7: response trials (pair rule)", a, b, ["session", "trial"])
    # section 4: per session, total / rewarded / unrewarded / residual r per window
    C = t["coupling_sessions"]
    rows = []
    for (subj, ses), g in C.groupby(["subject", "session"]):
        d = dict(subject=subj, session=ses)
        for w in W:
            h = g[g["measure"] == f"size_{w}"]
            for kind, (grp, cs, split) in {"total": ("coupling", "none", "total"),
                                           "rewarded": ("coupling", "none", "rewarded"),
                                           "unrewarded": ("coupling", "none", "unrewarded"),
                                           "residual": ("coupling", "residual", "total")}.items():
                v = h[(h["group"] == grp) & (h["covset"] == cs) & (h["split"] == split)]["partial"]
                d[f"{kind}_{w}"] = v.iloc[0] if len(v) else np.nan
        rows.append(d)
    new4 = pd.DataFrame(rows)
    compare("M-7 §4: DA-NE r per session (total / within outcome / residual)", o["coupling"][0], new4,
            ["subject", "session"])
    na = new4.groupby("subject")[[c for c in new4 if c not in ("subject", "session")]].mean().reset_index()
    compare("M-7 §4: per mouse", o["coupling"][1].reset_index(), na, ["subject"])
    # summary: mean and p from the new summarize (per measure, split, covset)
    S = t["coupling_summary"]
    old_s = o["coupling"][2].reset_index()
    rows = []
    for _, r in old_s.iterrows():
        grp, cs, split = {"total": ("coupling", "none", "total"), "rewarded": ("coupling", "none", "rewarded"),
                          "unrewarded": ("coupling", "none", "unrewarded"),
                          "residual": ("coupling", "residual", "total")}[r["correlation"]]
        s = S[(S["group"] == grp) & (S["covset"] == cs) & (S["split"] == split) & (S["measure"] == f"size_{r['window']}")]
        rows.append(dict(window=r["window"], correlation=r["correlation"], mean_r=s["partial"].iloc[0],
                         p=s["partial_p"].iloc[0], n=s["n_mice"].iloc[0],
                         n_positive=int(s["mice_partial_pos"].iloc[0].split("/")[0])))
    compare("M-7 §4: summary (mean r, p, n, mice > 0)", old_s[["window", "correlation", "mean_r", "p", "n",
                                                              "n_positive"]], pd.DataFrame(rows),
            ["window", "correlation"])
    # section 4b: controls
    rows = []
    for (subj, ses), g in C[C["group"] == "controls"].groupby(["subject", "session"]):
        d = dict(subject=subj, session=ses)
        for _, r in g.iterrows():
            d[f"{r['covset']}|{r['window']}"] = r["partial"]
        rows.append(d)
    new4b = pd.DataFrame(rows)
    compare("M-7 §4b: residual r with each control, per session", o["controls"][0], new4b, ["subject", "session"])
    os_ = o["controls"][2].reset_index()
    rows = []
    A = t["coupling_mice"]
    for _, r in os_.iterrows():
        s = S[(S["group"] == "controls") & (S["covset"] == r["model"]) & (S["measure"] == f"size_{r['window']}")]
        base = A[(A["group"] == "controls") & (A["covset"] == "outcome + RPE") & (A["measure"] == f"size_{r['window']}")]
        cur = A[(A["group"] == "controls") & (A["covset"] == r["model"]) & (A["measure"] == f"size_{r['window']}")]
        dv = cur.set_index("subject")["partial"] - base.set_index("subject")["partial"]
        from shared import stats as st
        dm, dp = (0.0, np.nan) if r["model"] == "outcome + RPE" else st.wilcoxon_animals(dv)[:2]
        rows.append(dict(window=r["window"], model=r["model"], mean_r=s["partial"].iloc[0], p=s["partial_p"].iloc[0],
                         n=s["n_mice"].iloc[0], change_vs_outcome_rpe=dm, p_change=dp))
    compare("M-7 §4b: summary (mean r, p, change vs outcome + RPE)",
            os_[["window", "model", "mean_r", "p", "n", "change_vs_outcome_rpe", "p_change"]], pd.DataFrame(rows),
            ["window", "model"])
    # section 3: tuning
    ts_o, ta_o, coef_o, _, _, tsum_o = o["tuning"]
    compare("M-7 §3: trial-level r of the outcome + RPE predictions, per session", ts_o, t["tuning_sessions"],
            ["subject", "session"])
    compare("M-7 §3: per mouse", ta_o.reset_index(), t["tuning_mice"], ["subject"])
    co = coef_o.copy()
    co.columns = [f"{a}_{b}" for a, b in co.columns]
    compare("M-7 §3: coefficients per session (wide)", co.reset_index(), t["tuning_coef"],
            ["subject", "session", "window"])
    compare("M-7 §3: summary (trial, session, animal level)", tsum_o.reset_index(), t["tuning_summary"],
            ["window", "level", "term"])
    # section 5: pre-cue levels
    bs_o, ba_o, bsum_o, bv_o = o["baselines"]
    compare("M-7 §5: pre-cue level coupling and value, per session", bs_o, t["precue_sessions"],
            ["subject", "session"])
    compare("M-7 §5: per mouse", ba_o.reset_index(), t["precue_mice"], ["subject"])
    compare("M-7 §5: summary", bsum_o.reset_index(), t["precue_summary"], ["measure"])
    compare("M-7 §5: pre-cue level by Q_sum quintile", bv_o.reset_index(), t["precue_by_value"], ["subject", "q_bin"])
    return t


# --------------------------------------------------------------------------------------
# fip_15 coupling step 1 and 2
# --------------------------------------------------------------------------------------
def check_fip15():
    t0 = time.time()
    T, C1, A1, S1, Sl, lat_sum = _cached("old_fip15_1", _old_step1)
    print(f"old fip_15 step 1 done ({time.time() - t0:.0f} s)", flush=True)
    t = new.run(new.LEGACY_FIP15, sections=["removal", "timing"], n_jobs=N_JOBS, verbose=False)
    C = t["coupling_sessions"].copy()
    C["measure_old"] = C["measure"]
    compare("fip_15 step 1: coupling per session (size and latency; raw, partial, n)",
            C1, C.rename(columns={})[["subject", "session", "measure", "split", "covset", "raw", "partial", "n"]],
            ["subject", "session", "measure", "split", "covset"])
    A = t["coupling_mice"]
    compare("fip_15 step 1: per mouse", A1, A[["measure", "split", "covset", "subject", "raw", "partial", "n"]],
            ["measure", "split", "covset", "subject"])
    S = t["coupling_summary"].rename(columns={"n_mice": "n_animals", "mice_partial_pos": "animals_partial_pos"})
    compare("fip_15 step 1: summary", S1, S, ["measure", "split", "covset"])
    compare("fip_15 step 1: latency vs RT per session", Sl, t["latency_rt_sessions"],
            ["subject", "session", "sig", "outcome"])
    compare("fip_15 step 1: latency vs RT summary", lat_sum, t["latency_rt_summary"], ["sig", "outcome"])

    t0 = time.time()
    T2, C2, A2, S2, F2, CC = _cached("old_fip15_2", lambda: _old_step2(T))
    print(f"old fip_15 step 2 done ({time.time() - t0:.0f} s)", flush=True)
    t2 = new.run(new.LEGACY_FIP15_STEP2, sections=["removal", "timing", "covariates"], n_jobs=N_JOBS, verbose=False)
    # per-trial timing
    tcols = ["da_rew_peak_t", "da_rew_peak_v", "da_dip_t", "da_dip_v", "da_dip_depth", "da_dip_below_pre",
             "da_fall_t", "da_lat_out", "ne_lat_out", "da_lat_cue", "ne_lat_cue", "da_lat_choice", "ne_lat_choice"]
    bcols = ["da_ok_rew", "da_ok_dip", "da_ok_fall", "da_ok_out", "ne_ok_out", "da_ok_cue", "ne_ok_cue"]
    o = T2[["session", "trial"] + tcols + bcols].copy()
    nn = t2["analysis_trials"]
    nn_full = new_timing_trials(new.LEGACY_FIP15_STEP2)
    for c in bcols:
        o[c] = o[c].astype(float)
        nn_full[c] = nn_full[c].astype(float)
    compare("fip_15 step 2: per-trial timing measures", o, nn_full[["session", "trial"] + tcols + bcols],
            ["session", "trial"])
    C = t2["coupling_sessions"]
    compare("fip_15 step 2: coupling per session (raw, partial, n; detrend 0/50/20)", C2,
            C[["subject", "session", "measure", "split", "covset", "detrend", "raw", "partial", "n"]],
            ["subject", "session", "measure", "split", "covset", "detrend"])
    compare("fip_15 step 2: per mouse", A2,
            t2["coupling_mice"][["measure", "split", "covset", "detrend", "subject", "raw", "partial", "n",
                                 "n_sessions"]], ["measure", "split", "covset", "detrend", "subject"])
    compare("fip_15 step 2: summary", S2, t2["coupling_summary"], ["measure", "split", "covset", "detrend"])
    compare("fip_15 step 2: movement-shared fraction (bootstrap over mice)", F2, t2["coupling_fraction"],
            ["measure", "split", "covset", "detrend"])
    cc = t2["covariate_correlations"]
    compare("fip_15 step 2: covariate correlations", CC, cc[cc["conv"] == "change"],
            ["window", "split", "pair"])
    return t, t2


def _old_step1():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T, _ = tc1.load_pair_trials(DATA_DIR, TABLE_DIR, n_jobs=N_JOBS)
        C1 = tc1.coupling(T)
        A1, S1 = tc1.summarize(C1)
        Sl = tc1.latency_vs_rt(T)
        Al, lat_sum = tc1.latency_vs_rt_animals(Sl)
    return T, C1, A1, S1, Sl, lat_sum


def _old_step2(T):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T = T.sort_values(["session", "trial"]).reset_index(drop=True)
        P = tc2.peri_choice(T, DATA_DIR, N_JOBS)
        T2 = tc2.outcome_timing(T, P)
        T2 = tc2.poor_fit_flags(T2, DATA_DIR, [])
        C2 = tc2.coupling(T2)
        A2, S2 = tc2.summarize(C2)
        F2 = tc2.shared_fraction(A2)
        CC = tc2.covariate_correlations(T2)
    return T2, C2, A2, S2, F2, CC


def new_timing_trials(settings):
    """The new per-trial timing columns on every kept pair trial (run's internals, for the per-trial check)."""
    table = session_table_from_asset(DATA_DIR)
    roles, _ = new.select_pairs(table, settings)
    T = new.build_pair_trials(roles, TABLE_DIR, settings, new.poor_fit_sessions(DATA_DIR))
    T, P = new.add_grid_timing(T, roles, table, DATA_DIR, settings, N_JOBS)
    return new.outcome_timing(T, P, settings)


# --------------------------------------------------------------------------------------
# old default vs new default
# --------------------------------------------------------------------------------------
def defaults_table(t_m7, t1, t2, default_from=None):
    """Each headline number under the old default (its module's own choices) and the new default (``Settings()``),
    primary window 0-2 s and Rachel's 0.33-1 s."""
    if default_from:
        rd = lambda n: pd.read_parquet(os.path.join(default_from, f"{n}.parquet"))  # noqa: E731
        S, F, T3, B = rd("coupling_summary"), rd("coupling_fraction"), rd("triple_summary"), rd("precue_summary")
    else:
        d = new.run(new.Settings(), sections=["removal", "triple", "precue"], n_jobs=N_JOBS, verbose=False)
        S, F, T3, B = d["coupling_summary"], d["coupling_fraction"], d["triple_summary"], d["precue_summary"]
    rows = []

    def s_get(tab, grp, meas, split, cs, conv="change", dt=0, col="partial"):
        g = tab[(tab["group"] == grp) & (tab["measure"] == meas) & (tab["split"] == split) & (tab["covset"] == cs)
                & (tab["detrend"] == dt) & (tab["conv"] == conv)]
        return (g[col].iloc[0], g[col.replace("partial", "partial_p").replace("raw", "raw_p")].iloc[0],
                g["n_mice"].iloc[0]) if len(g) else (np.nan, np.nan, np.nan)

    def f_get(tab, grp, meas, split, cs, conv="change", dt=0):
        g = tab[(tab["group"] == grp) & (tab["measure"] == meas) & (tab["split"] == split) & (tab["covset"] == cs)
                & (tab["detrend"] == dt) & (tab["conv"] == conv)]
        return g["fraction"].iloc[0] if len(g) else np.nan

    def add(what, old_src, old, new_src, new_):
        rows.append(dict(measure=what, old_default=old_src, old_value=old[0], old_p=old[1], old_mice=old[2],
                         new_default=new_src, new_value=new_[0], new_p=new_[1], new_mice=new_[2]))
    S7, S1, S2, F2 = t_m7["coupling_summary"], t1["coupling_summary"], t2["coupling_summary"], t2["coupling_fraction"]
    for w in ("full_0_2", "rachel_0.33_1", "early_0_0.5", "late_0.5_2"):
        m = f"size_{w}"
        for split in ("rewarded", "unrewarded"):
            add(f"{w}, {split}: r of the changes, no covariate", "M-7 (pair rows, all trials with RPE)",
                s_get(S7, "coupling", m, split, "none"), "analysis set, change",
                s_get(S, "removal", m, split, "none", "change"))
            add(f"{w}, {split}: r of the changes, no covariate", "fip_15 step 2 (kept trials)",
                s_get(S2, "coupling", m, split, "none"), "analysis set, post level",
                s_get(S, "removal", m, split, "none", "post"))
            add(f"{w}, {split}: r with movement", "fip_15 step 2: ME post level + licks",
                s_get(S2, "coupling", m, split, "movement"), "ME post + pre-cue + licks, change",
                s_get(S, "removal", m, split, "movement", "change"))
            add(f"{w}, {split}: share removed by movement", "fip_15 step 2: ME post level + licks",
                (f_get(F2, "coupling", m, split, "movement"), np.nan, np.nan), "ME 2 terms + licks, change",
                (f_get(F, "removal", m, split, "movement", "change"), np.nan, np.nan))
            add(f"{w}, {split}: r given movement + RPE (+ RT)", "fip_15 step 2: movement + RT + RPE",
                s_get(S2, "coupling", m, split, "movement_rt_rpe"), "ME 2 terms + licks + RPE + drift, no RT",
                s_get(S, "removal", m, split, "together", "change"))
            add(f"{w}, {split}: r given RPE", "fip_15 step 2", s_get(S2, "coupling", m, split, "rpe"),
                "analysis set, change", s_get(S, "removal", m, split, "rpe", "change"))
            add(f"{w}, {split}: r detrended (50 trials)", "fip_15 step 2",
                s_get(S2, "coupling", m, split, "none", dt=50), "analysis set, change",
                s_get(S, "removal", m, split, "none", "change", 50))
        add(f"{w}, all trials: residual r after outcome + RPE", "M-7 (rt + trial_frac not in it)",
            s_get(S7, "coupling", m, "total", "residual"), "analysis set, change",
            s_get(S, "all_trials", m, "total", "outcome_rpe", "change"))
    for split in ("rewarded", "unrewarded"):
        add(f"timing ρ (DA reward peak / dip vs NE peak), {split}", "fip_15 step 2 (kept trials)",
            s_get(S2, "coupling", "lat_out", split, "none", "timing"), "analysis set (not recomputed by default "
                                                                       "here; see the main run)", (np.nan,) * 3)
    B7 = t_m7["precue_summary"].set_index("measure")
    Bn = B.set_index("measure")
    for c in ("r_raw", "r_resid", "r_slow"):
        add(f"pre-cue level r: {c}", "M-7 §5", (B7.loc[c, "mean"], B7.loc[c, "p"], B7.loc[c, "n"]),
            "same rule (kept, poor fit out)", (Bn.loc[c, "mean"], Bn.loc[c, "p"], Bn.loc[c, "n"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--default-from", default=None, help="folder of the default run's tables")
    a = p.parse_args()
    t_start = time.time()
    t_m7 = check_m7()
    t1, t2 = check_fip15()
    out = pd.DataFrame(ROWS)
    out.to_csv(os.path.join(HERE, "equiv_trial_coupling.csv"), index=False)
    print(f"\n{int(out['passed'].sum())} of {len(out)} columns pass at {TOL:g}")
    print(out.groupby("what")[["passed"]].all().to_string())
    D = defaults_table(t_m7, t1, t2, a.default_from)
    D.to_csv(os.path.join(HERE, "equiv_trial_coupling_defaults.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200):
        print(D.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"total {time.time() - t_start:.0f} s")
