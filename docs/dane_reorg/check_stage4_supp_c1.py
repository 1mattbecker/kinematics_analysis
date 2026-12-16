"""Check 1 (and 7's inputs): F1 from scratch. Per-trial DA minimum and dip mean 0-2 s after the outcome against the held-out
tail, by quintile bins within mouse (trial-pooled bin means; session -> site -> mouse bin means = the builder's) and as
trial-level regression within site x session (y ~ 1 + tail + trial_frac, >= 20 trials; session -> site -> mouse)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

s5, Z, D, P, n_all = load()
print("rows DA+NE (stage 4 frame x s5_rows):", n_all, "-> s5_ok", len(s5))
mn, mx, dip, anyf = measures(Z)
s5["minimum"], s5["maximum"], s5["dip"], s5["anyf"] = mn, mx, dip, anyf
print("rows with no post-outcome sample:", int((~anyf).sum()))
n1 = len(s5)
s5 = s5[s5.anyf & s5[["preout", "tail_win", "pre"]].notna().all(1)].copy()
print("rows with a sample and level before / tail / pre-cue finite:", n1, "->", len(s5))
da = s5[s5.region == "latNAcc"].copy()
for oc in (False, True):
    x = da[da.rewarded == oc]
    print("DA", "rewarded" if oc else "unrewarded", "rows", len(x), "sessions", x.ses_idx.nunique(), "sites",
          x.site.nunique(), "mice", x.subject.nunique())
ys = {"before": "preout", "minimum": "minimum", "dip0.7-1.2": "dip", "maximum": "maximum", "mean0-2": "full_0_2"}
res = []
for oc in (False, True):
    x = da[da.rewarded == oc].copy()
    x["bin"] = x.groupby("subject")["tail_win"].transform(lambda v: qbin(v, 5))
    for name, col in ys.items():
        sa, sb, sc = {}, {}, {}
        for m, g in x.groupby("subject"):
            b = g.groupby("bin")[["tail_win", col]].mean()
            sa[m] = slope(b.tail_win.to_numpy(), b[col].to_numpy())
            b2 = g.groupby(["bin", "site", "ses_idx"])[["tail_win", col]].mean().groupby(["bin", "site"]).mean().groupby("bin").mean()
            sb[m] = slope(b2.tail_win.to_numpy(), b2[col].to_numpy())
        for (m, site, ses), g in x.groupby(["subject", "site", "ses_idx"]):
            if len(g) < 20:
                continue
            A = np.column_stack([np.ones(len(g)), g.tail_win, g.trial_frac])
            sc[(m, site, ses)] = np.linalg.lstsq(A, g[col].to_numpy(float), rcond=None)[0][1]
        scs = pd.Series(sc)
        scm = scs.groupby(level=[0, 1]).mean().groupby(level=0).mean()
        sa, sb = pd.Series(sa), pd.Series(sb)
        res.append(dict(outcome="rewarded" if oc else "unrewarded", measure=name,
                        a_mean=sa.mean(), a_pos=int((sa > 0).sum()), a_p0=wil(sa), a_p1=wil(sa, 1),
                        b_mean=sb.mean(), b_pos=int((sb > 0).sum()), b_p0=wil(sb), b_p1=wil(sb, 1),
                        c_mean=scm.mean(), c_pos=int((scm > 0).sum()), c_p0=wil(scm), c_p1=wil(scm, 1),
                        c_fits=len(scs), mice=len(sa)))
R = pd.DataFrame(res)
R.to_csv(OUT + "/c1_slopes.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(R.round(3).to_string(index=False))
x = da[da.rewarded == False].copy()
x["bin"] = x.groupby("subject")["tail_win"].transform(lambda v: qbin(v, 5))
q = x.groupby(["subject", "site", "ses_idx", "bin"])[["tail_win", "preout", "minimum", "dip", "Q_chosen"]].mean() \
    .groupby(["subject", "bin"]).mean().groupby("bin").mean()
print("unrewarded quintile means (session->site->mouse->mean)\n", q.round(3))
x = da[da.rewarded == True].copy()
x["bin"] = x.groupby("subject")["tail_win"].transform(lambda v: qbin(v, 5))
print("rewarded\n", x.groupby(["subject", "site", "ses_idx", "bin"])[["tail_win", "preout", "maximum"]].mean()
      .groupby(["subject", "bin"]).mean().groupby("bin").mean().round(3))
s5.to_pickle(OUT + "/rows.pkl")
