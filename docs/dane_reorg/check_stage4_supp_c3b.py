"""F3 from scratch: within-session SD of the DA omission minimum, of the level before and of the rewarded peak in each tail
quintile (quintiles within mouse x outcome; SD over the trials of a site x session x bin cell with >= 5 trials; session ->
site -> mouse mean), and the time of the minimum by quintile."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

s5, Z, D, P, n_all = load()
mn, mx, dip, anyf = measures(Z)
fin = np.isfinite(Z)
s5["minimum"], s5["maximum"], s5["dip"] = mn, mx, dip
s5["t_min"] = np.where(anyf, LAGS[np.argmin(np.where(fin, Z, np.inf), 1)], np.nan)
s5 = s5[s5.region == "latNAcc"]
for rew, cols in ((False, ["minimum", "dip", "preout", "t_min", "maximum"]), (True, ["maximum", "preout", "minimum"])):
    x = s5[s5.rewarded == rew].copy()
    x["bin"] = x.groupby("subject")["tail_win"].transform(lambda v: qbin(v, 5))
    g = x.groupby(["subject", "site", "ses_idx", "bin"])
    n = g.size()
    sd = g[cols].std(ddof=1)
    sd = sd[n >= 5]
    m = sd.groupby(["subject", "site", "bin"]).mean().groupby(["subject", "bin"]).mean().groupby("bin").mean()
    mean_t = g[["t_min"]].mean().groupby(["subject", "bin"]).mean().groupby("bin").mean() if "t_min" in cols else None
    print("rewarded" if rew else "unrewarded", "within-session SD by tail quintile (mean of mice; cells >= 5 trials: %d of %d)" % (int((n >= 5).sum()), len(n)))
    print(m.round(3).T.to_string())
    if mean_t is not None:
        print("mean time of the minimum (s) by quintile:", mean_t.t_min.round(2).tolist())
    # slope of SD on tail bin mean per mouse
    sdm = sd.groupby(["subject", "site", "bin"]).mean().groupby(["subject", "bin"]).mean()
    tm = g[["tail_win"]].mean().groupby(["subject", "bin"]).mean()
    for c in cols[:3]:
        b = [slope(tm.loc[mm, "tail_win"].to_numpy(), sdm.loc[mm, c].to_numpy()) for mm in sdm.index.get_level_values(0).unique()]
        print(f"  slope of the SD of {c} on the tail: {np.nanmean(b):+.3f} ({int((np.array(b) > 0).sum())}/15 > 0, p {wil(b):.3g})")
