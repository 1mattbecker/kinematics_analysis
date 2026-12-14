"""Does movement carry the value dependence of pre-cue DA, and does the tail's value part contain movement?

Per site x session OLS of the pre-cue level (1 s before the go cue) on Q_chosen + trial fraction, with covariate sets:
none; movement (pre-cue ME, log s from the last lick to this go cue, licks between the previous choice and this cue);
tail (stage 6's held-out tail); tail + movement. Reports the Q coefficient and the tail coefficient, averaged
session -> site -> mouse, Wilcoxon over mice; and the within-session R2 of each set. Rows: stage 6 section 5
(``s5_ok``) whose previous trial is in the table (for the lick history).
Writes ``scratch/dane/tail_deck/movement_control_{mouse,summary}.csv``.  Run from ``code/dane``:
python -m fig.wip_2026_12_14.tail_movement_control
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")   # stored tables; set DANE_SCRATCH to a local copy
S6 = os.path.join(SCRATCH, "reorg/precue_state")
OUT = os.path.join(SCRATCH, "tail_deck")
MOVE = ["me_pre", "log_since_lick", "prev_licks"]
SETS = {"none": [], "movement": MOVE, "tail": ["tail_cue"], "tail + movement": ["tail_cue"] + MOVE}


def table():
    d = pd.read_parquet(os.path.join(S6, "s5_rows.parquet")).sort_values(["site", "session", "trial"])
    g = d.groupby(["site", "session"])
    for c in ("time_to_next_cue", "last_lick_after_choice", "licks_to_next_cue", "trial"):
        d["prev_" + c] = g[c].shift(1)
    # previous trial's choice -> this go cue, minus its choice -> its last lick before this cue
    d["log_since_lick"] = np.log(np.maximum(d["prev_time_to_next_cue"] - d["prev_last_lick_after_choice"], 0.05))
    d["prev_licks"] = d["prev_licks_to_next_cue"]
    n0 = int(d["s5_ok"].sum())
    d = d[d["s5_ok"] & (d["prev_trial"] == d["trial"] - 1)].dropna(subset=MOVE + ["pre", "Q_chosen", "tail_cue"])
    return d, n0


def fits(d):
    rows = []
    for (reg, site, ses, subj), g in d[d["region"].isin(["latNAcc", "PL"])].groupby(
            ["region", "site", "session", "subject"]):
        if len(g) < 50:
            continue
        y = g["pre"].to_numpy(float)
        for name, cov in SETS.items():
            X = np.column_stack([np.ones(len(g)), g["Q_chosen"], g["trial_frac"]] + [g[c] for c in cov])
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            e = y - X @ b
            r = dict(region=reg, site=site, session=ses, subject=subj, set=name, q=b[1], r2=1 - e.var() / y.var(),
                     tail=b[3] if "tail_cue" in cov else np.nan)
            rows.append(r)
    f = pd.DataFrame(rows)
    return (f.groupby(["region", "subject", "site", "set"])[["q", "tail", "r2"]].mean()
             .groupby(["region", "subject", "set"]).mean().reset_index())


def summary(m):
    out = []
    for (reg, s), g in m.groupby(["region", "set"]):
        for col in ("q", "tail", "r2"):
            v = g[col].dropna().to_numpy(float)
            if not len(v):
                continue
            p = wilcoxon(v).pvalue if col != "r2" and len(v) > 5 else np.nan
            out.append(dict(region=reg, set=s, what=col, mean=v.mean(), sem=v.std(ddof=1) / np.sqrt(len(v)),
                            mice=len(v), mice_pos=int((v > 0).sum()), p=p))
    return pd.DataFrame(out)


def main():
    d, n0 = table()
    print(f"rows: s5_ok {n0} -> with previous trial and covariates {len(d)}; sessions {d.session.nunique()}, "
          f"mice {d.subject.nunique()}")
    m = fits(d)
    s = summary(m)
    m.to_csv(os.path.join(OUT, "movement_control_mouse.csv"), index=False)
    s.to_csv(os.path.join(OUT, "movement_control_summary.csv"), index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
