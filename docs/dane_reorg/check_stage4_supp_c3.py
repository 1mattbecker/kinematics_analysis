"""Check 3: is the omission floor a z-score or dF/F artefact, and where does the minimum sit in the session's own
distribution of the signal?

(a) dF/F: F1 repeated with the asset's ``data`` column (no z), within site x session (slope of the unrewarded
minimum and of the level before on the tail, in dF/F per z of tail), and on bins within mouse; percentile of each trial's
minimum in the session's own distribution of the signal (identical in z and dF/F: monotone), by tail quintile, per mouse.
(b) dependence of the minimum on the sensor's baseline brightness (session mean dF/F) and on the session SD, across sessions.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

s5, Z, D, P, n_all = load()
si = P["sessinfo"].set_index(["ses_idx", "signal"])
mn, mx, dip, anyf = measures(Z)
mnd, mxd, dipd, _ = measures(D)
s5["min_z"], s5["min_d"], s5["dip_z"], s5["dip_d"] = mn, mnd, dip, dipd
s5 = s5[anyf & s5[["preout", "tail_win"]].notna().all(1)].copy()
keep = s5.index.to_numpy()
s5 = s5.reset_index(drop=True)
# sessions' own signal distribution
mean = np.array([si.loc[(a, b), "dff_mean"] for a, b in zip(s5.ses_idx, s5.signal)])
sd = np.array([si.loc[(a, b), "dff_sd"] for a, b in zip(s5.ses_idx, s5.signal)])
s5["dff_mean"], s5["dff_sd"] = mean, sd
s5["before_d"] = s5.preout * sd + mean
# does zscore(dff) = (dff - mean) / sd (population SD)? check on the minimum
print("max |min_z - (min_d - mean)/sd| :", float(np.nanmax(np.abs(s5.min_z - (s5.min_d - mean) / sd))))
pct = np.empty(len(s5))
for (ses, sig), ix in s5.groupby(["ses_idx", "signal"]).indices.items():
    srt = P["traces"][(ses, sig, "sortz")]
    pct[ix] = np.searchsorted(srt, s5.min_z.to_numpy()[ix]) / len(srt) * 100
s5["pct_min"] = pct
s5["p1_z"] = [si.loc[(a, b), "z_p1"] for a, b in zip(s5.ses_idx, s5.signal)]
s5["p5_z"] = [si.loc[(a, b), "z_p5"] for a, b in zip(s5.ses_idx, s5.signal)]
da = s5[(s5.region == "latNAcc")].copy()
un = da[da.rewarded == False].copy()
print("DA unrewarded rows", len(un), "sessions", un.ses_idx.nunique(), "mice", un.subject.nunique())
un["bin"] = un.groupby("subject")["tail_win"].transform(lambda v: qbin(v, 5))
# percentile of the minimum by tail bin; session -> site -> mouse -> mean; plus distribution over mice
g = un.groupby(["subject", "site", "ses_idx", "bin"])[["pct_min", "min_z", "p1_z", "p5_z", "tail_win"]].mean().groupby(["subject", "bin"]).mean()
tab = g.groupby("bin").mean()
print("percentile of the unrewarded minimum in the session's own distribution, by tail quintile (mean of 15 mice):\n", tab.round(2))
pm = g.reset_index().pivot(index="subject", columns="bin", values="pct_min")
print("per mouse percentile by bin\n", pm.round(1).to_string())
# the fraction of trials whose minimum is below the session's 1st / 5th percentile
print("share of trials with minimum below session p1 / p5 / p10:",
      round(float((un.min_z < un.p1_z).mean()), 3), round(float((un.min_z < un.p5_z).mean()), 3), round(float((un.pct_min < 10).mean()), 3))
print("median over trials of percentile:", round(float(un.pct_min.median()), 2), " (all unrewarded)")
# rewarded minimum percentile for reference
rw = da[da.rewarded == True]
print("rewarded trials: median percentile of the minimum", round(float(rw.pct_min.median()), 2))
# (a) dF/F slopes within site-session
rows = []
for (m, site, ses), gg in un.groupby(["subject", "site", "ses_idx"]):
    if len(gg) < 20:
        continue
    A = np.column_stack([np.ones(len(gg)), gg.tail_win, gg.trial_frac])
    r = dict(subject=m, site=site, ses_idx=ses)
    for c in ("before_d", "min_d", "dip_d", "min_z", "preout", "dip_z"):
        r[c] = np.linalg.lstsq(A, gg[c].to_numpy(float), rcond=None)[0][1]
    r["sd"] = gg.dff_sd.iloc[0]
    rows.append(r)
S = pd.DataFrame(rows)
M = S.groupby(["subject", "site"]).mean(numeric_only=True).groupby("subject").mean()
print("sessions", len(S), " per-mouse mean slopes on tail (dF/F per z of tail for *_d; z per z for z):\n", M.round(4).to_string())
rat = M.min_d / M.before_d
print("dF/F: slope of minimum / slope of level before on the tail, per mouse:", rat.round(2).to_dict())
print("mean over mice: min_d", round(M.min_d.mean(), 4), "before_d", round(M.before_d.mean(), 4), "ratio of means", round(M.min_d.mean() / M.before_d.mean(), 3),
      "; mice min_d>0", int((M.min_d > 0).sum()), "p", wil(M.min_d), "; z: min", round(M.min_z.mean(), 3), "before", round(M.preout.mean(), 3))
print("per-session ratio (min_d slope / before_d slope) median", round(float((S.min_d / S.before_d).median()), 3))
# bins in dF/F per mouse (across sessions, no z-scoring)
sl = {}
for m, gg in un.groupby("subject"):
    b = gg.groupby("bin")[["tail_win", "min_d", "before_d"]].mean()
    sl[m] = (slope(b.tail_win.to_numpy(), b.min_d.to_numpy()), slope(b.tail_win.to_numpy(), b.before_d.to_numpy()))
sl = pd.DataFrame(sl, index=["min_d", "before_d"]).T
print("dF/F, bins pooled over trials of a mouse (no z-scoring): slope min", round(sl.min_d.mean(), 4), "before", round(sl.before_d.mean(), 4), "ratio of means", round(sl.min_d.mean() / sl.before_d.mean(), 3))
# (b) brightness / SD dependence across sessions
ss = un.groupby(["subject", "site", "ses_idx"])[["min_z", "min_d", "dff_mean", "dff_sd", "pct_min", "tail_win"]].mean().reset_index()
ss["floor_abs"] = ss.min_d  # absolute dF/F of the minimum
from scipy.stats import spearmanr
print("sessions", len(ss))
for a, b in (("min_z", "dff_mean"), ("min_z", "dff_sd"), ("min_d", "dff_mean"), ("min_d", "dff_sd"), ("pct_min", "dff_mean"), ("pct_min", "dff_sd")):
    r_all = spearmanr(ss[a], ss[b])
    dm = ss.assign(x=ss[a] - ss.groupby("subject")[a].transform("mean"), y=ss[b] - ss.groupby("subject")[b].transform("mean"))
    r_in = spearmanr(dm.x, dm.y)
    # per mouse
    pm_ = [spearmanr(g_[a], g_[b])[0] for _, g_ in ss.groupby("subject") if len(g_) > 8]
    print(f"  {a} vs {b}: all sessions rho {r_all[0]:.2f} (p {r_all[1]:.1e}); within mouse rho {r_in[0]:.2f} (p {r_in[1]:.1e}); per-mouse median rho {np.median(pm_):.2f}")
print("min_z across sessions: mean", round(ss.min_z.mean(), 3), "SD", round(ss.min_z.std(), 3), "; SD of min in dF/F", round(ss.min_d.std(), 4), "; SD of the session mean dF/F", round(ss.dff_mean.std(), 4), "; mean session SD", round(ss.dff_sd.mean(), 4))
un[["subject", "site", "ses_idx", "bin", "pct_min"]].to_pickle(OUT + "/c3_pct.pkl")
pm.to_csv(OUT + "/c3_pct_per_mouse.csv")
S.to_csv(OUT + "/c3_dff_slopes_sessions.csv", index=False)
