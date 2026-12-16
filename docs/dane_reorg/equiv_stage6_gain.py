"""Equivalence of stage 6's T7 (``analysis/precue_state_supp.py``, section ``tail_gain``: the tail's gain in the
post-outcome level and the tail's split-half reliability) with stage 4's omission-floor gain tables and the independent
check of stage 4 (I-4), and of stage 6's 135 stored tables with a rerun on this branch.

Writes ``docs/dane_reorg/equiv_stage6_gain.csv``: one row per compared table or quantity, the largest absolute
difference over cells where both are finite, the cells whose NaN / inf pattern differs, and n.

Inputs (read only):
  * new: ``<NEW>/precue_state/supp_tail/t7_*.csv`` (``python -m analysis.precue_state_supp --part tail --sections
    tail_gain --out-dir <NEW> --stage-dir /root/capsule/scratch/dane/reorg/precue_state``);
  * stage 4: ``scratch/dane/r_stage4_supp/outcome_coding/supp/floor_gain*.csv`` (``analysis/outcome_coding_supp.py``,
    section ``omission_floor``; the stored stage folder after promotion);
  * the check: ``docs/dane_reorg/check_stage4_supp_c4a_reliability.csv``, ``..._c4a2_disattenuated.csv``;
  * stage 6 before / after: ``scratch/dane/reorg/precue_state/`` against ``<NEW>/rerun/precue_state/``.

Run from ``code/dane``:  python -W ignore ../../docs/dane_reorg/equiv_stage6_gain.py [--new <NEW>] [--skip-rerun]
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "..", "code", "dane")
REORG = "/root/capsule/scratch/dane/reorg/precue_state"
S4 = "/root/capsule/scratch/dane/r_stage4_supp/outcome_coding/supp"
OUT_CSV = os.path.join(HERE, "equiv_stage6_gain.csv")
ROWS = []


def _diff(o, n):
    """Largest |o - n| over cells where both are finite, and the cells whose NaN / inf pattern differs."""
    o, n = np.asarray(o, float), np.asarray(n, float)
    if not (o.size and n.size and o.shape == n.shape):
        return np.nan, -1
    fo, fn = np.isfinite(o), np.isfinite(n)
    both_nan = np.isnan(o) & np.isnan(n)
    mism = int(((fo != fn) | (~fo & ~fn & ~both_nan & (o != n))).sum())
    both = fo & fn
    return (float(np.abs(o[both] - n[both]).max()) if both.any() else 0.0), mism


def add(what, old, new, note=""):
    d, m = _diff(old, new)
    ROWS.append(dict(what=what, max_abs_diff=d, nan_mismatch=m, n=int(np.asarray(old).size), note=note))


def gain_vs_stage4(new):
    N = lambda f: pd.read_csv(os.path.join(new, f), dtype={"subject": str})
    O = lambda f: pd.read_csv(os.path.join(S4, f), dtype={"mouse": str})
    a, b = N("t7_gain.csv"), O("floor_gain.csv")
    j = b.merge(a, on=["signal", "outcome", "start", "term"], suffixes=("_o", "_n"), how="outer", validate="1:1")
    for c in ("fits", "mean", "mice", "mice_above", "against", "p"):
        add(f"t7_gain vs stage 4 floor_gain: {c}", j[c + "_o"], j[c + "_n"], f"{len(a)} / {len(b)} rows")
    a, b = N("t7_gain_mouse.csv"), O("floor_gain_mouse.csv").rename(columns={"mouse": "subject"})
    j = b.merge(a, on=["signal", "outcome", "start", "term", "subject"], how="outer", validate="1:1")
    add("t7_gain_mouse vs stage 4 floor_gain_mouse: value", j["value_x"], j["value_y"], f"{len(a)} / {len(b)} rows")
    a, b = N("t7_gain_k0.csv"), O("floor_gain_k0.csv")
    j = b.merge(a, on=["signal", "outcome"], suffixes=("_o", "_n"), how="outer", validate="1:1")
    for c in ("k_zero_median", "k_zero_min", "k_zero_max", "mice_below_1", "mice"):
        add(f"t7_gain_k0 vs stage 4 floor_gain_k0: {c}", j[c + "_o"], j[c + "_n"])


def reliability_vs_check(new):
    r = pd.read_csv(os.path.join(new, "t7_reliability_mouse.csv"), dtype={"subject": str})
    c = pd.read_csv(os.path.join(HERE, "check_stage4_supp_c4a_reliability.csv"), dtype={"subject": str})
    j = c.merge(r, on="subject", how="outer", suffixes=("_o", "_n"))
    for k in ("r_raw", "r_within", "sb_raw", "sb_within"):
        add(f"t7_reliability_mouse vs check c4a: {k}", j[k + "_o"], j[k + "_n"], f"{len(j)} mice")
    d = pd.read_csv(os.path.join(new, "t7_disattenuated_mouse.csv"), dtype={"subject": str})
    c = pd.read_csv(os.path.join(HERE, "check_stage4_supp_c4a2_disattenuated.csv"), dtype={"subject": str})
    j = c.merge(d, on=["outcome", "subject"], how="outer")
    add("t7_disattenuated_mouse vs check c4a2: uncorrected RPE slope", j["uncorrected_rpe_x"], j["uncorrected_rpe_y"],
        f"{len(j)} mouse x outcome rows")
    add("t7_disattenuated_mouse vs check c4a2: corrected RPE slope", j["rel_within_rpe"], j["corrected_rpe"])
    add("t7_disattenuated_mouse vs check c4a2: uncorrected tail gain", j["uncorrected_tail"], j["uncorrected_tail_gain"])
    add("t7_disattenuated_mouse vs check c4a2: corrected tail gain", j["rel_within_tail"], j["corrected_tail_gain"])
    ck = pd.read_csv(os.path.join(new, "t7_reliability_check.csv"))
    for _, x in ck.iterrows():
        ROWS.append(dict(what=f"T7 check: {x.what}", max_abs_diff=x.max_abs_diff, nan_mismatch=0, n=int(x.rows)))


def stage6_unchanged(root, skip):
    rerun = os.path.join(root, "rerun")
    if not skip:
        subprocess.run([sys.executable, "-W", "ignore", "-m", "analysis.precue_state", "--out-dir", rerun,
                        "--n-jobs", "4"], cwd=CODE, check=True)
        subprocess.run([sys.executable, "-W", "ignore", "-m", "analysis.precue_state_supp", "--part", "fip19",
                        "--out-dir", rerun], cwd=CODE, check=True)
    worst, n_tab, n_cells, n_mism, bad = 0.0, 0, 0, 0, []
    for sub in ("", "supp"):
        for f in sorted(glob.glob(os.path.join(REORG, sub, "*.csv")) + glob.glob(os.path.join(REORG, sub, "*.parquet"))):
            g = os.path.join(rerun, "precue_state", sub, os.path.basename(f))
            rd = pd.read_parquet if f.endswith(".parquet") else pd.read_csv
            if not os.path.exists(g):
                bad.append(f"{os.path.basename(f)} missing")
                continue
            a, b = rd(f), rd(g)
            if a.shape != b.shape or list(a.columns) != list(b.columns):
                bad.append(f"{os.path.basename(f)} shape")
                continue
            num = a.select_dtypes("number").columns
            d, m = _diff(a[num].to_numpy(float), b[num].to_numpy(float)) if len(num) and len(a) else (0.0, 0)
            oth = [c for c in a.columns if c not in num]
            if oth and not bool((a[oth].astype(str).to_numpy() == b[oth].astype(str).to_numpy()).all()):
                bad.append(f"{os.path.basename(f)} non-numeric")
            worst, n_mism = max(worst, d), n_mism + max(m, 0)
            n_tab, n_cells = n_tab + 1, n_cells + a.size
    ROWS.append(dict(what=f"stage 6 tables, stored vs rerun on this branch ({n_tab} tables, {n_cells:,} cells)",
                     max_abs_diff=worst, nan_mismatch=n_mism, n=n_tab, note="; ".join(bad) or "main + fip_19 supp"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="/root/capsule/scratch/dane/r_stage6_wording")
    ap.add_argument("--skip-rerun", action="store_true")
    a = ap.parse_args()
    os.chdir(CODE)
    new = os.path.join(a.new, "precue_state", "supp_tail")
    gain_vs_stage4(new)
    reliability_vs_check(new)
    stage6_unchanged(a.new, a.skip_rerun)
    out = pd.DataFrame(ROWS)
    out.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(max_colwidth=100))
