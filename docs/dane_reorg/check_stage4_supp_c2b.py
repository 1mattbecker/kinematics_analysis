"""Check 2, variance: is the small trial-to-trial SD of the omission minimum (F3) what taking a minimum does anyway?
Within-session SD (cells with >= 5 trials, session -> site -> mouse) of: the real DA unrewarded minimum; the trace at fixed
lags; the dip-window mean; the simulated minimum (rewarded trace + mean unrewarded-minus-rewarded trace, check 2)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

s5, Z, D, P, n_all = load()
ix = np.where(s5.region.to_numpy() == "latNAcc")[0]
s5 = s5.iloc[ix].reset_index(drop=True)
Z = Z[ix].astype(float)
rew = s5.rewarded.to_numpy(bool)
delta = {m: np.nanmean(Z[i][~rew[i]], 0) - np.nanmean(Z[i][rew[i]], 0) for m, i in s5.groupby("subject").indices.items()}


def within_sd(vals, rows):
    x = rows.assign(v=vals)
    g = x.groupby(["subject", "site", "ses_idx"])["v"]
    sd = g.std(ddof=1)[g.size() >= 5]
    return sd.groupby(["subject", "site"]).mean().groupby("subject").mean().mean()


u = ~rew
ru = s5[u].reset_index(drop=True)
mn_u = measures(Z[u])[0]
print("real unrewarded: SD of minimum %.3f; SD of dip-window mean %.3f" % (within_sd(mn_u, ru), within_sd(measures(Z[u])[2], ru)))
for lag in (0.25, 0.5, 0.75, 1.0, 1.2, 1.5, 1.9):
    j = int(round(lag / 0.05))
    v = Z[u][:, j]
    ok = np.isfinite(v)
    print(f"   SD of the trace at {lag:.2f} s: {within_sd(v[ok], ru[ok].reset_index(drop=True)):.3f}  (n {int(ok.sum())})")
print("   SD of the level before:", round(within_sd(ru.preout.to_numpy(), ru), 3))
Zr = Z[rew] + np.vstack([delta[m][None, :] for m in s5.subject[rew]])
rr = s5[rew].reset_index(drop=True)
print("SIM A (rewarded + dip): SD of minimum %.3f; of dip-window mean %.3f; of trace at 1.2 s %.3f" % (
    within_sd(measures(Zr)[0], rr), within_sd(measures(Zr)[2], rr), within_sd(Zr[:, 24][np.isfinite(Zr[:, 24])], rr[np.isfinite(Zr[:, 24])].reset_index(drop=True))))
# phase-randomised-free alternative: the unrewarded trace minus the trial's own level shift, SD of minimum if min were min of white noise of the same SD
