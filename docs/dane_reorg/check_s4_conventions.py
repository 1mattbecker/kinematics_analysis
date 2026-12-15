"""Checker script, stage 4: baseline conventions on the builder's window_fits table.

Checks, on every site x session fit: change = post - pre exactly for every coefficient, and
post_adj = post - g_pre * pre (Frisch-Waugh) with g_pre the coefficient of the pre-cue level.
Run: python docs/dane_reorg/check_s4_conventions.py [folder with window_fits.csv]
"""
import sys
import numpy as np
import pandas as pd

folder = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/reorg/outcome_coding"
w = pd.read_csv(f"{folder}/window_fits.csv", dtype={"subject": str})
print(len(w), w.convention.value_counts().to_dict(), w.split.value_counts().to_dict())
key = ["region", "subject", "site", "ses_idx", "split", "window", "nuisance", "covset"]
terms = ["intercept", "reward", "rpe_rew", "rpe_unrew", "trial_frac", "me_post", "me_pre", "licks", "me_bs", "rt"]
P = {c: w[w.convention == c].set_index(key) for c in ["pre", "post", "change", "post_adj"]}
idx = P["change"].index.intersection(P["post"].index).intersection(P["pre"].index)
print("cells", len(idx))
mx = {}
for t in terms:
    a = P["change"].loc[idx, t]
    b = P["post"].loc[idx, t] - P["pre"].loc[idx, t]
    d = (a - b).abs()
    mx[t] = (float(np.nanmax(d)) if d.notna().any() else None, int(a.notna().sum()))
print("change - (post-pre):", mx)
idx2 = P["post_adj"].index.intersection(P["post"].index).intersection(P["pre"].index)
pa = P["post_adj"].loc[idx2]
print("g_pre non-null: post_adj", pa.g_pre.notna().mean(), "others", [P[c].g_pre.notna().mean() for c in ["pre", "post", "change"]])
mx = {}
for t in terms:
    a = pa[t]
    b = P["post"].loc[idx2, t] - pa.g_pre * P["pre"].loc[idx2, t]
    d = (a - b).abs()
    mx[t] = (float(np.nanmax(d)) if d.notna().any() else None, int(a.notna().sum()))
print("post_adj - (post - g*pre):", mx)
print(pa.g_pre.describe())
