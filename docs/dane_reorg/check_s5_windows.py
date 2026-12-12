"""Checker script, stage 5: coupling by window x convention from coupling_summary / coupling_fraction.

Open point (b): how robust is the 0-2 s coupling across conventions, compared with 0.33-1 s?
Prints, per window, outcome and convention: raw r (no covariate), r given movement (ME + licks),
r given all (no RT), their Wilcoxon p and mice positive, and the share removed with its bootstrap CI.
Run: python docs/dane_reorg/check_s5_windows.py [folder]
"""
import sys
import pandas as pd

F = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/reorg/trial_coupling/trial_coupling"
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
cs = pd.read_csv(f"{F}/coupling_summary.csv")
cf = pd.read_csv(f"{F}/coupling_fraction.csv")
x = cs[(cs.group == "removal") & (cs.detrend == 0) & cs.measure.str.startswith("size_") & cs.conv.isin(["change", "post", "post_adj"])
       & cs.covset.isin(["none", "movement", "together"])]
f = cf[(cf.group == "removal") & (cf.detrend == 0) & cf.covset.isin(["movement", "together"])][["measure", "conv", "split", "covset", "fraction", "ci_lo", "ci_hi"]]
x = x.merge(f, on=["measure", "conv", "split", "covset"], how="left")
for sp in ["rewarded", "unrewarded"]:
    print("=====", sp)
    for w in ["full_0_2", "early_0_0.5", "late_0.5_2", "rachel_0.33_1", "rachel_0.33_1.5", "data_A"]:
        y = x[(x.measure == f"size_{w}") & (x.split == sp)]
        print("--", w)
        out = y.pivot_table(index="conv", columns="covset", values=["partial", "partial_p", "fraction", "ci_lo", "ci_hi"]).round(3)
        print(out.to_string())
        print("   mice positive:", {(r.conv, r.covset): r.mice_partial_pos for r in y.itertuples()})
