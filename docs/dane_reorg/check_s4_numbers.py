"""Checker script, stage 4: print the table values behind the numbers of stage4_outcome_coding.md.

Run: python docs/dane_reorg/check_s4_numbers.py [folder]   (default: the builder's output folder)
Each line: label, mean, p, n_pos/n_mice.  Read against the document by hand; mismatches are listed
in docs/dane_reorg/check_stage4.md.
"""
import sys
import numpy as np
import pandas as pd

F = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/reorg/outcome_coding"
rd = lambda n: pd.read_csv(f"{F}/{n}.csv", dtype={"subject": str})  # noqa: E731
W = rd("window_summary")


def w(region, term, conv, cov="none", win="full_0_2", nuis="trial_frac", label=""):
    r = W[(W.region == region) & (W.term == term) & (W.convention == conv) & (W.covset == cov)
          & (W.window == win) & (W.nuisance == nuis)]
    if len(r) != 1:
        print(f"  !! {label or (region, term, conv, cov, win, nuis)}: {len(r)} rows")
        return
    r = r.iloc[0]
    print(f"{label or (region, term, conv, cov, win, nuis)!s:70s} {r['mean']:+.3f}  p={r['p']:.3g}  {int(r.n_pos)}/{int(r.n_mice)}")


print("--- section 2 and 3")
for reg in ["PL", "latNAcc", "ME"]:
    for term in ["rpe_rew", "rpe_unrew"]:
        for conv in ["pre", "post", "change", "post_adj"]:
            w(reg, term, conv)
print("--- movement: licks and rt as response")
for term in ["rpe_rew", "rpe_unrew"]:
    w("licks", term, "post", win="licks_full_0_2", cov="none", nuis="trial_frac", label=f"licks 0-2 {term}")
    w("licks", term, "post", win="licks_full_0_2", cov="none", nuis="rt+trial_frac", label=f"licks 0-2 {term} rt+tf")
for term in ["rpe_rew", "rpe_unrew"]:
    r = W[(W.window == "rt") & (W.term == term)]
    print(r[["region", "nuisance", "covset", "convention", "mean", "p", "n_pos", "n_mice"]].to_string())
print("--- section 4 methods (NE)")
M = rd("methods_summary")
M = M[(M.region.isin(["PL", "latNAcc"])) & (M.nuisance == "trial_frac")]
print(M[M.term.isin(["rpe_rew", "rpe_unrew"])][["region", "method", "convention", "term", "mean", "p", "n_pos", "n_mice"]].to_string())
print("--- covariates NE / DA")
for reg in ["PL", "latNAcc"]:
    for cov in ["ME post + pre", "ME post + pre + licks"]:
        for conv in ["post", "change"]:
            for term in ["rpe_rew", "rpe_unrew"]:
                w(reg, term, conv, cov)
print("--- kernel transfer")
print(rd("kernel_transfer_summary").to_string())
print("--- kernel null")
try:
    print(rd("kernel_null").head(0))
except Exception as e:
    print(e)
print("--- matching survival / balance")
ms = rd("match_survival")
print(ms.head(3).to_string())
bs = rd("match_balance_summary")
print(bs[bs.variant.str.contains("default")].to_string())
print("--- tc window")
T = rd("tc_window_summary")
print(T[(T.term.isin(["rpe_rew", "rpe_unrew"])) & (T.convention == "change")][["region", "nuisance", "response", "term", "mean", "p", "n_pos", "n_mice"]].to_string())
print("--- history")
H = rd("history_summary")
print(H[(H.term == "hist_sum") & (H.window == "full_0_2")][["region", "nuisance", "covset", "convention", "split", "mean", "p", "n_pos", "n_mice"]].to_string())
print("--- lick rho")
print(rd("lick_rho_summary").to_string())
print("--- e3")
print(rd("e3_noresp_summary").to_string())
print(rd("e3_peak_summary").to_string())
print(rd("e3_peak_match_summary").to_string())
print("--- pair vs site")
P = rd("pair_vs_site_change")
print(P.to_string())
print("--- sens side")
S = rd("sens_side_summary")
S = S[(S.window == "full_0_2") & (S.region == "PL") & S.term.isin(["rpe_unrew"]) & (S.nuisance == "trial_frac")]
print(S[["camera", "covset", "convention", "mean", "p", "n_pos", "n_mice"]].to_string())
print("--- sens windows")
SW = rd("sens_window_summary")
print(SW.head(3).to_string())
