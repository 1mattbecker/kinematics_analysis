"""Equivalence of the stage 6 tail sections (``analysis/precue_state_supp.py``, T1-T6) with the WIP scripts of
``code/dane/fig/wip_2026_12_14`` (I-2), and of the stage 6 outputs before and after moving the impulse primitives
to ``shared/impulse_basis.py``.

Writes ``docs/dane_reorg/equiv_stage6_wip.csv``: one row per compared quantity, the WIP (old) value, the new value,
the largest absolute difference, and whether the difference is deliberate (``kind``: same / deliberate / check).

Inputs (all read only):
  * new: ``<NEW>/precue_state/supp_tail/`` (``python -m analysis.precue_state_supp --part tail --out-dir <NEW>
    --stage-dir /root/capsule/scratch/dane/reorg/precue_state``);
  * WIP: ``scratch/dane/tail_deck/movement_control_mouse.csv`` (stored) and the WIP functions rerun in process
    (``psth_by_q``, ``variance_table``, ``t0_post_outcome``, ``fig_tail_summary``, ``example_session``; they read
    ``scratch/dane/reorg/precue_state/`` and M-9's record cache and write nothing when called this way);
  * stage 6 before / after: ``scratch/dane/reorg/precue_state/`` against a rerun of ``analysis.precue_state`` and
    the supp's fip_19 part in ``<NEW>/rerun/precue_state/``.

Run from ``code/dane``:  python -W ignore ../../docs/dane_reorg/equiv_stage6_wip.py [--new <NEW>] [--skip-rerun]
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "..", "code", "dane")
sys.path.insert(0, CODE)
REORG = "/root/capsule/scratch/dane/reorg/precue_state"
WIP_OUT = "/root/capsule/scratch/dane/tail_deck"
OUT_CSV = os.path.join(HERE, "equiv_stage6_wip.csv")
ROWS = []


def _diff(o, n):
    """Largest |o - n| over the cells where both are finite, and the number of cells whose NaN / inf
    pattern differs (a NaN against a number counts as a difference instead of being skipped)."""
    o, n = np.asarray(o, float), np.asarray(n, float)
    if not (o.size and n.size and o.shape == n.shape):
        return np.nan, -1
    fo, fn = np.isfinite(o), np.isfinite(n)
    both_nan = np.isnan(o) & np.isnan(n)
    mism = int(((fo != fn) | (~fo & ~fn & ~both_nan & (o != n))).sum())
    both = fo & fn
    return (float(np.abs(o[both] - n[both]).max()) if both.any() else 0.0), mism


def add(what, old, new, kind="same", note=""):
    o, n = np.asarray(old, float), np.asarray(new, float)
    diff, mism = _diff(o, n)
    ROWS.append(dict(what=what, old=float(o.ravel()[0]) if o.size == 1 else np.nan,
                     new=float(n.ravel()[0]) if n.size == 1 else np.nan, max_abs_diff=diff,
                     nan_mismatch=mism, n=int(o.size), kind=kind, note=note))


def shared_basis():
    """tent / demean / lsq / folds: the pre-move definitions (git, commit before the move) vs shared."""
    src = subprocess.run(["git", "show", "7bd1046:code/dane/analysis/precue_state.py"], cwd=HERE,
                         capture_output=True, text=True, check=True).stdout
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("ps_old", f.name)
    old = importlib.util.module_from_spec(spec)
    sys.modules["ps_old"] = old
    spec.loader.exec_module(old)
    from shared import impulse_basis as ib
    rng = np.random.default_rng(1)
    knots = np.asarray(old.KNOTS, float)
    lag = np.where(rng.random((400, 30)) < 0.1, np.nan, rng.uniform(0, 400, (400, 30)))
    add("shared: tent (400 x 30 lags, 10 % NaN)", old.tent(lag, knots), ib.tent(lag, knots))
    A = rng.normal(size=(500, 7)); codes = rng.integers(0, 20, 500)
    add("shared: demean", old.demean(A, codes, 20), ib.demean(A, codes, 20))
    y = rng.normal(size=500)
    add("shared: lsq", old.lsq(A, y), ib.lsq(A, y))
    ses = rng.choice([f"s{i:03d}" for i in range(37)], 500)
    add("shared: folds", old.folds(ses, 5), ib.folds(ses, 5))
    # event_tent_sums = precue_state's events() + fir_block() on one session
    # a session-like layout: each trial's event follows its own go cue (as outcomes do)
    cue = np.cumsum(rng.uniform(4, 12, 400)); ev_c = rng.integers(0, 3, 400)
    ev_t = cue + np.where(ev_c == 2, 0.0, rng.uniform(0.2, 2.0, 400))
    inp = dict(go_cue=cue, ev_t=ev_t, ev_c=ev_c, trial=np.arange(400))
    s = old.Settings()
    tr, Ls, Ln, C, P = old.events(inp, s)
    a = old.fir_block(Ls, C, knots, s.lmax)
    b = ib.event_tent_sums(cue - 0.5, cue - 1.0, ev_t, ev_c, knots, s.lmax, 3)
    add("shared: event_tent_sums vs events() + fir_block() (400 trials)", a, b)


def wip_vs_new(new_dir):
    from fig.wip_2026_12_14 import fig_tail_deck as td
    N = lambda name: pd.read_csv(os.path.join(new_dir, f"{name}.csv"), dtype={"subject": str})
    # ---- T1 ----
    old = pd.read_csv(os.path.join(WIP_OUT, "movement_control_mouse.csv"), dtype={"subject": str})
    new = N("t1_mouse").rename(columns={"b_tail_cue": "tail"})
    for col in ("q", "tail", "r2"):
        j = old.merge(new, on=["region", "subject", "set"], suffixes=("_o", "_n"))
        add(f"T1 per mouse {col} (4 WIP sets x DA, NE)", j[col + "_o"], j[col + "_n"],
            note=f"{len(j)} mouse x set rows")
    os_ = pd.read_csv(os.path.join(WIP_OUT, "movement_control_summary.csv"))
    ns = N("t1_summary").replace({"what": {"b_tail_cue": "tail"}})
    j = os_.merge(ns, on=["region", "set", "what"], suffixes=("_o", "_n"))
    for col in ("mean", "sem", "mice_pos", "p"):
        add(f"T1 summary {col}", j[col + "_o"], j[col + "_n"])
    sm = ns[(ns.what == "q") & (ns.region == "latNAcc")].set_index("set")["mean"]
    add("T1 DA value slope, no covariate", 0.5359555557235195, sm["none"])
    add("T1 DA value slope, held-out tail (stored tail_cue)", 0.09455617335935108, sm["tail"])
    add("T1 DA value slope, 'reward tail' of the comparison: stored (WIP) vs refitted on ME sessions",
        sm["tail"], sm["reward tail"], "deliberate",
        "Settings.reward_tail='refit': the reward tail refitted on the same rows and folds as the movement tail")
    eq = N("t1_equivalence")
    for _, r in eq.iterrows():
        add(f"T1 rebuild: {r.what}", 0.0, r.max_abs_diff, "check", f"{int(r.rows)} rows")
    c = N("tail_counts")
    add("T1 rows: s5_ok", 325208, c[c.step.str.contains("s5_ok")].rows.iloc[0])
    add("T1 rows: with previous trial and covariates (WIP 311,928)", 311928,
        c[c.step.str.contains("= the WIP rows")].rows.iloc[0])
    # ---- T2 ----
    r, lags = td.psth_by_q()
    newt = N("t2_traces")
    for reg in ("latNAcc", "PL"):
        for q in range(3):
            g = r[(r.region == reg) & (r.q3 == q)]
            site = g.groupby(["subject", "site"])["trace"].apply(lambda s: np.nanmean(np.vstack(s), 0))
            mouse = site.groupby("subject").apply(lambda s: np.nanmean(np.vstack(s), 0))
            o = np.vstack(mouse.to_numpy())
            n = newt[(newt.region == reg) & (newt.q3 == q)].pivot_table(index="subject", columns="lag",
                                                                          values="value").loc[mouse.index].to_numpy()
            add(f"T2 {reg} Q bin {q}: mouse traces", o, n, note=f"{o.shape[0]} mice x {o.shape[1]} lags")
    # ---- T3 ----
    d = td.rows()
    vm = td.variance_table(d)
    nv = N("t3_variance_per_mouse")
    nv = nv[nv.kind.str.startswith("in sample, free")]
    j = vm.merge(nv, on=["region", "subject"], suffixes=("_o", "_n"))
    for col in ("Q", "tail", "both", "Q_after_tail", "tail_after_Q", "r_q_tail"):
        add(f"T3 in sample per mouse {col}", j[col + "_o"], j[col + "_n"], note=f"{len(j)} mouse rows")
    ns3 = N("t3_variance_summary")
    for kind in ("in sample, one gain per mouse", "cross-validated, one gain per mouse"):
        x = ns3[(ns3.kind == kind) & (ns3.region == "latNAcc")].set_index("what")["mean"]
        add(f"T3 DA Q after tail: WIP in sample (free gains) vs {kind}",
            vm[vm.region == "latNAcc"]["Q_after_tail"].mean(), x["Q_after_tail"], "deliberate",
            "cross-validation (5 folds by session) needs one gain per mouse")
    # ---- T5 ----
    import matplotlib
    matplotlib.use("Agg")
    fig, out = td.t0_post_outcome()
    nt = N("t5_traces")
    for (var, nm), v in out.items():
        rw = nm == "rewarded"
        n = nt[(nt["var"] == var) & (nt["rewarded"] == rw) & (nt.subject != "coverage")]
        n = n.pivot_table(index="subject", columns="lag", values="value").mean(0).to_numpy()
        # the new default computes to 15 s (Settings.post_lags; the WIP to 20 s): compare the common lags
        add(f"T5 {var} {nm}: mouse-mean trace, common lags", v["m"][:len(n)], n,
            note=f"{len(n)} of the WIP's {len(v['m'])} lags (-2 to {(len(n) - 1) * 0.05 - 2:.0f} s)")
        cn = N("t5_counts")
        add(f"T5 {var} {nm}: trials", v["trials"], cn[cn.step == f"{var}, {nm} (kept, responded)"].trials.iloc[0])
    # ---- T4 ----
    fig, info = td.fig_tail_summary()
    f4 = N("t4_fits")
    w = f4.iloc[0]
    add("T4 two-exponential fit to the mean kernel (a1, tau1, a2, tau2)",
        [info["fit"][k] for k in ("a_fast", "tau_fast", "a_slow", "tau_slow")],
        [w.a_fast, w.tau_fast, w.a_slow, w.tau_slow])
    sp = N("t4_spread").set_index("what")["value"]
    add("T4 tail percentiles 5/25/50/75/95", [info["tail_pct"][k] for k in ("p5", "p25", "p50", "p75", "p95")],
        [sp[f"held-out tail at the go cue, p{q}"] for q in (5, 25, 50, 75, 95)])
    add("T4 tail trials", info["n_trials"], sp["held-out tail, trials"])
    add("T4 cue peak: hard-coded CUE_PEAK vs T2 (mid-Q DA, max 0-1 s)", td.CUE_PEAK,
        sp["DA go-cue peak, mid-Q tercile (T2)"], "deliberate", "read from T2; the constant was rounded")
    rp = pd.read_csv("/root/capsule/scratch/dane/rpe_rachel/traces.csv", dtype={"subject": str})
    rp = rp[(rp.region == "latNAcc") & (rp["kind"] == "raw") & (rp["bin"] == 4)]
    rp_m = rp.groupby(["subject", "site", "lag_s"]).value.mean().groupby(["subject", "lag_s"]).mean() \
        .groupby("lag_s").mean()
    add("T4 reward peak: hard-coded REWARD_PEAK vs rpe_rachel traces (bin 4, raw, max)", td.REWARD_PEAK,
        rp_m.max(), "check", "where the constant came from")
    add("T4 reward peak: hard-coded REWARD_PEAK vs T5 (rewarded kept trials, outcome-aligned, max 0-2 s)",
        td.REWARD_PEAK, sp["DA outcome peak, rewarded (T5)"], "deliberate",
        "all rewarded kept trials from this module, not Rachel's middle rewarded RPE bin (stage 4's I-3 output)")
    # ---- T6 ----
    ses, sig, rr, nn = td.example_session(d)
    ce = N("t6_example_candidates")
    p = ce[ce.pick].iloc[0]
    add("T6 example session r(pre, tail)", rr, p.r, note=f"{ses} {sig} (WIP) vs {p.session} {p.signal} (new)")
    add("T6 example session trials", nn, p.n)


def stage6_unchanged(new_root, skip):
    """Every table of stage 6 (main and fip_19 supp) before (reorg) and after the move (rerun)."""
    rerun = os.path.join(new_root, "rerun")
    if not skip:
        subprocess.run([sys.executable, "-W", "ignore", "-m", "analysis.precue_state", "--out-dir", rerun,
                        "--n-jobs", "4"], cwd=CODE, check=True)
        subprocess.run([sys.executable, "-W", "ignore", "-m", "analysis.precue_state_supp", "--part", "fip19",
                        "--out-dir", rerun], cwd=CODE, check=True)
    worst, n_tab, n_cells, n_mism = 0.0, 0, 0, 0
    for sub in ("", "supp"):
        for f in sorted(glob.glob(os.path.join(REORG, sub, "*.csv")) + glob.glob(os.path.join(REORG, sub, "*.parquet"))):
            g = os.path.join(rerun, "precue_state", sub, os.path.basename(f))
            if not os.path.exists(g):
                ROWS.append(dict(what=f"stage 6 {sub or 'main'}: {os.path.basename(f)} missing in rerun",
                                 kind="check"))
                continue
            rd = pd.read_parquet if f.endswith(".parquet") else pd.read_csv
            a, b = rd(f), rd(g)
            if a.shape != b.shape or list(a.columns) != list(b.columns):
                add(f"stage 6 {sub or 'main'}: {os.path.basename(f)} shape", a.shape, b.shape, "check")
                continue
            num = a.select_dtypes("number").columns
            d, mism = _diff(a[num].to_numpy(float), b[num].to_numpy(float)) if len(num) and len(a) else (0.0, 0)
            oth = [c for c in a.columns if c not in num]
            same = bool((a[oth].astype(str).to_numpy() == b[oth].astype(str).to_numpy()).all()) if oth else True
            worst = max(worst, float(d) if np.isfinite(d) else 0.0)
            n_mism += max(mism, 0)
            n_tab += 1
            n_cells += a.size
            if d > 1e-10 or mism or not same:
                ROWS.append(dict(what=f"stage 6 {sub or 'main'}: {os.path.basename(f)}", old=0.0, new=d,
                                 max_abs_diff=d, nan_mismatch=mism, n=a.size, kind="check",
                                 note="non-numeric columns differ" if not same else ""))
    ROWS.append(dict(what=f"stage 6 tables before vs after the move to shared/impulse_basis ({n_tab} tables, "
                          f"{n_cells:,} cells)", old=0.0, new=worst, max_abs_diff=worst, nan_mismatch=n_mism,
                     n=n_tab, kind="same", note="main + fip_19 supp; NaN / inf pattern compared cell by cell"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="/root/capsule/scratch/dane/r_stage6_supp")
    ap.add_argument("--skip-rerun", action="store_true")
    a = ap.parse_args()
    os.chdir(CODE)
    shared_basis()
    wip_vs_new(os.path.join(a.new, "precue_state", "supp_tail"))
    stage6_unchanged(a.new, a.skip_rerun)
    out = pd.DataFrame(ROWS)
    out.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(max_colwidth=90))
