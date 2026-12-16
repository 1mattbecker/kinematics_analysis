"""Check 4(b), 4(c) and 6: the RPE slope of the post-outcome level (``post``, stage 6's window mean) with the starting
level subtracted at a FIXED slope k (tail ``tail_win``; and the measured pre-cue level ``pre``), per site x session
OLS within outcome (post - k x start ~ 1 + RPE + trial_frac; >= 20 trials), session -> site -> mouse, Wilcoxon over mice.
k = 0 is the raw slope, k = 1 is stage 6's convention. Also the fitted-slope forms (tail as covariate; pre-cue as
covariate) for DA, NE and ME (check 6)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

cols = ["ses_idx", "site", "subject", "region", "rewarded", "RPE_earned", "trial_frac", "post", "tail_win", "pre", "s5_ok"]
d = pd.read_parquet(S5, columns=cols)
n0 = len(d)
d = d[d.s5_ok.fillna(False).astype(bool)].dropna(subset=cols[4:-1])
print(f"site-trial rows {n0} -> s5_ok and finite {len(d)}")
print(d.groupby(["region", "rewarded"]).agg(rows=("post", "size"), sessions=("ses_idx", "nunique"), mice=("subject", "nunique")))
KS = [0.0, 0.25, 0.5, 0.56, 0.79, 1.0]
rows = []
fits = {}
for (reg, rew, m, site, ses), g in d.groupby(["region", "rewarded", "subject", "site", "ses_idx"]):
    if len(g) < 20:
        continue
    y = g.post.to_numpy(float)
    one = np.ones(len(g))
    base = np.column_stack([one, g.RPE_earned, g.trial_frac])
    out = dict(region=reg, rewarded=rew, subject=m, site=site, ses=ses, n=len(g))
    for start in ("tail_win", "pre"):
        x = g[start].to_numpy(float)
        for k in KS:
            out[f"{start}_k{k}"] = np.linalg.lstsq(base, y - k * x, rcond=None)[0][1]
        b = np.linalg.lstsq(np.column_stack([base, x]), y, rcond=None)[0]
        out[f"{start}_cov_rpe"], out[f"{start}_cov_slope"] = b[1], b[3]
        # the same on the residual after removing both
    fits[len(fits)] = out
F = pd.DataFrame.from_dict(fits, orient="index")
vc = [c for c in F.columns if c.startswith(("tail_win", "pre_"))]
M = F.groupby(["region", "rewarded", "subject", "site"])[vc].mean().groupby(["region", "rewarded", "subject"]).mean()
out = []
for (reg, rew), g in M.groupby(level=["region", "rewarded"]):
    for c in vc:
        x = g[c].to_numpy()
        ref = 1.0 if c.endswith("cov_slope") else 0.0
        out.append(dict(region=reg, outcome="rewarded" if rew else "unrewarded", term=c, mean=x.mean(), mice_above=int((x > ref).sum()),
                        mice=len(x), p=wil(x, ref), fits=int(((F.region == reg) & (F.rewarded == rew)).sum())))
R = pd.DataFrame(out)
R.to_csv(OUT + "/c4b_fixed_k.csv", index=False)
pd.set_option("display.width", 250)
for reg in ("latNAcc", "PL", "ME"):
    for oc in ("unrewarded", "rewarded"):
        r = R[(R.region == reg) & (R.outcome == oc)].set_index("term")
        print(f"\n{reg} {oc}: RPE slope with start subtracted at fixed k (mean, mice>0/n, p)")
        for start in ("tail_win", "pre"):
            print("  ", start, "  ".join(f"k={k}: {r.loc[f'{start}_k{k}','mean']:+.3f} ({int(r.loc[f'{start}_k{k}','mice_above'])}/{int(r.loc[f'{start}_k{k}','mice'])}, p {r.loc[f'{start}_k{k}','p']:.3g})" for k in KS))
            print("      covariate: RPE", f"{r.loc[f'{start}_cov_rpe','mean']:+.3f} ({int(r.loc[f'{start}_cov_rpe','mice_above'])}/{int(r.loc[f'{start}_cov_rpe','mice'])}, p {r.loc[f'{start}_cov_rpe','p']:.3g})",
                  " fitted slope", f"{r.loc[f'{start}_cov_slope','mean']:.3f} (vs 1 p {r.loc[f'{start}_cov_slope','p']:.3g})")
# the k at which the RPE slope crosses 0, per mouse (DA unrewarded), for the tail
x = M.loc[("latNAcc", False)]
k0 = -x["tail_win_k0.0"] / ((x["tail_win_k1.0"] - x["tail_win_k0.0"]))  # linear in k: slope(k)=s0 + k*(s1-s0)
print("\nDA unrewarded: k at which the tail-subtracted RPE slope is 0, per mouse (median, range):", round(float(k0.median()), 2), round(float(k0.min()), 2), round(float(k0.max()), 2))
print("share of mice with crossing k < 1:", int((k0 < 1).sum()), "/", len(k0))
F.to_pickle(OUT + "/c4b_fits.pkl")
M.to_pickle(OUT + "/c4b_mouse.pkl")
