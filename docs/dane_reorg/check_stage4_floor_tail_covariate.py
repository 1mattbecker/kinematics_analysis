"""Does stage 6's "tail-removed DA RPE slope" survive when the tail enters with a free slope?

Stage 6 section 5(c) subtracts the held-out tail from the post-outcome level (``post_tc = post - tail_win``), which
assumes the post level follows the tail with slope 1. Stage 4's omission-floor section finds slopes well below 1
for DA after an omission. Here, on stage 6's own rows (``reorg/precue_state/s5_rows.parquet``, ``s5_ok``), per
site x session OLS within outcome:

  A  post    ~ 1 + RPE + trial_frac                 (raw)
  B  post_tc ~ 1 + RPE + trial_frac                 (stage 6: tail subtracted, slope 1)
  C  post    ~ 1 + RPE + tail_win + trial_frac      (tail as a covariate, slope fitted)

RPE coefficient (and the tail coefficient of C); site x session fits with >= 20 trials; session -> site -> mouse
means; Wilcoxon over mice. Writes ``check_stage4_floor_tail_covariate.csv`` next to this file.

Run: /opt/conda/bin/python docs/dane_reorg/check_stage4_floor_tail_covariate.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

S5 = "/root/capsule/scratch/dane/reorg/precue_state/s5_rows.parquet"
MIN_TRIALS = 20
cols = ["ses_idx", "site", "subject", "region", "rewarded", "RPE_earned", "trial_frac", "post", "post_tc", "tail_win",
        "s5_ok"]
d = pd.read_parquet(S5, columns=cols)
n0 = len(d)
d = d[d["s5_ok"].fillna(False).astype(bool)].dropna(subset=cols[4:-1])
print(f"site-trial rows {n0} -> s5_ok and finite {len(d)}")
assert np.allclose(d["post_tc"], d["post"] - d["tail_win"], atol=1e-6), "post_tc is not post - tail_win"


def ols(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


rows = []
for (reg, rew, subj, site, ses), g in d.groupby(["region", "rewarded", "subject", "site", "ses_idx"]):
    if len(g) < MIN_TRIALS:
        continue
    one, r, tf, tw = np.ones(len(g)), g["RPE_earned"].to_numpy(), g["trial_frac"].to_numpy(), g["tail_win"].to_numpy()
    bA = ols(g["post"].to_numpy(), np.column_stack([one, r, tf]))
    bB = ols(g["post_tc"].to_numpy(), np.column_stack([one, r, tf]))
    bC = ols(g["post"].to_numpy(), np.column_stack([one, r, tw, tf]))
    rows.append(dict(region=reg, rewarded=rew, subject=subj, site=site, ses_idx=ses, n=len(g), A_rpe=bA[1],
                     B_rpe=bB[1], C_rpe=bC[1], C_tail=bC[2]))
F = pd.DataFrame(rows)
vals = ["A_rpe", "B_rpe", "C_rpe", "C_tail"]
M = F.groupby(["region", "rewarded", "subject", "site"])[vals].mean().groupby(["region", "rewarded", "subject"]).mean()
out = []
for (reg, rew), g in M.groupby(level=["region", "rewarded"]):
    for v in vals:
        x = g[v].to_numpy()
        ref = 1.0 if v == "C_tail" else 0.0
        out.append(dict(region=reg, outcome="rewarded" if rew else "unrewarded", term=v, mean=x.mean(),
                        mice_above=int((x > ref).sum()), mice=len(x), against=ref, p=wilcoxon(x - ref).pvalue,
                        fits=int(F[(F.region == reg) & (F.rewarded == rew)].shape[0])))
R = pd.DataFrame(out)
R.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_stage4_floor_tail_covariate.csv"), index=False)
pd.set_option("display.width", 200)
print(R.round(4).to_string(index=False))
