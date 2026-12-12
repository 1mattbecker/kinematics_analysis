"""Checker script, stage 5: print the table values behind the numbers of stage5_trial_coupling.md.

Run: python docs/dane_reorg/check_s5_numbers.py [folder]
Read against the document by hand; mismatches are listed in docs/dane_reorg/check_stage5.md.
"""
import sys
import numpy as np
import pandas as pd

F = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/reorg/trial_coupling/trial_coupling"
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 50)
cs = pd.read_csv(f"{F}/coupling_summary.csv")
cf = pd.read_csv(f"{F}/coupling_fraction.csv")
ses = pd.read_parquet(f"{F}/coupling_sessions.parquet")
print(ses.columns.tolist())
print(cs.group.unique(), cs.split.unique(), cs.covset.unique(), cs.conv.unique(), cs.detrend.unique(), cs.window.unique())
print("--- section 1: per-session r, removal group, covset none, detrend 0")
x = ses[(ses.group == "removal") & (ses.covset == "none") & (ses.detrend == 0) & (ses.measure == "size_full_0_2")]
print(x.columns.tolist())
for conv in ["change", "post", "post_adj", "pre"]:
    for sp in ["rewarded", "unrewarded"]:
        y = x[(x.conv == conv) & (x.split == sp)]
        r = y["partial"]
        print(conv, sp, "n", len(y), "median %.3f share>0 %.0f%%" % (r.median(), 100 * (r > 0).mean()))
print("--- 0.33-1 s change")
for sp in ["rewarded", "unrewarded"]:
    y = ses[(ses.group == "removal") & (ses.covset == "none") & (ses.detrend == 0) & (ses.measure == "size_rachel_0.33_1") & (ses.conv == "change") & (ses.split == sp)]
    print(sp, len(y), "median %.3f share>0 %.0f%%" % (y["partial"].median(), 100 * (y["partial"] > 0).mean()))
print("--- removal tables")
for meas in ["size_full_0_2", "size_rachel_0.33_1"]:
    z = cs[(cs.group == "removal") & (cs.measure == meas) & (cs.conv == "change") & (cs.detrend == 0)]
    f = cf[(cf.group == "removal") & (cf.measure == meas) & (cf.conv == "change") & (cf.detrend == 0)]
    m = z.merge(f[["split", "covset", "fraction", "ci_lo", "ci_hi"]], on=["split", "covset"], how="left")
    print(meas)
    print(m[["split", "covset", "n_mice", "n_sessions", "raw", "partial", "partial_p", "mice_partial_pos", "fraction", "ci_lo", "ci_hi"]].round(3).to_string())
