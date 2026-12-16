"""Check 5: F1 tested without any baseline. Within DA unrewarded trials, regress the raw post-outcome minimum (and the dip
mean, time below 0 z, width below half depth, time of the minimum) on RPE (= -Q_chosen for omissions), per site x session
with trial_frac (>= 20 trials), session -> site -> mouse, Wilcoxon over mice. Three forms: raw; + held-out tail; + pre-cue
level. Also the rewarded peak on RPE for contrast, and NE's minimum."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

s5, Z, D, P, n_all = load()
mn, mx, dip, anyf = measures(Z)
fin = np.isfinite(Z)
step = 0.05
s5["minimum"], s5["maximum"], s5["dip"] = mn, mx, dip
s5["t_min"] = np.where(anyf, LAGS[np.argmin(np.where(fin, Z, np.inf), 1)], np.nan)
s5["below0"] = (fin & (Z < 0)).sum(1) * step
thr = s5.preout.to_numpy() - 0.5 * (s5.preout.to_numpy() - mn)
s5["width_half"] = (fin & (Z < thr[:, None])).sum(1) * step
s5["depth"] = s5.minimum - s5.preout
s5 = s5[anyf & s5[["preout", "tail_win", "pre", "RPE_earned"]].notna().all(1)].copy()
print("rows", len(s5))
rows = []
for (reg, rew), x in s5.groupby(["region", "rewarded"]):
    print(reg, "rewarded" if rew else "unrewarded", "rows", len(x), "sessions", x.ses_idx.nunique(), "mice", x.subject.nunique(),
          "Q_chosen range (5-95%)", np.round(x.Q_chosen.quantile([0.05, 0.95]).to_numpy(), 2))
    for form, extra in (("raw", []), ("+tail", ["tail_win"]), ("+pre-cue", ["pre"])):
        for meas in ("minimum", "dip", "t_min", "below0", "width_half", "depth", "maximum"):
            fits = {}
            for (m, site, ses), g in x.groupby(["subject", "site", "ses_idx"]):
                if len(g) < 20 or g.RPE_earned.std() < 1e-6:
                    continue
                A = np.column_stack([np.ones(len(g)), g.RPE_earned, g.trial_frac] + [g[c] for c in extra])
                fits[(m, site, ses)] = np.linalg.lstsq(A, g[meas].to_numpy(float), rcond=None)[0][1]
            f = pd.Series(fits).dropna()
            mm = f.groupby(level=[0, 1]).mean().groupby(level=0).mean()
            rows.append(dict(region=reg, outcome="rewarded" if rew else "unrewarded", form=form, measure=meas, slope_on_RPE=mm.mean(),
                             mice_pos=int((mm > 0).sum()), mice=len(mm), p=wil(mm), fits=len(f),
                             sessions_pos=int((f > 0).sum()),
                             slope_on_Q=-mm.mean() if not rew else -mm.mean()))
R = pd.DataFrame(rows)
R.to_csv(OUT + "/c5_rpe_dependence.csv", index=False)
pd.set_option("display.width", 250)
print(R[(R.region == "latNAcc")].round(4).to_string(index=False))
print(R[(R.region == "PL") & (R.measure.isin(["minimum", "dip", "maximum"]))].round(4).to_string(index=False))
