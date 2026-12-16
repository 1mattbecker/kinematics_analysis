"""Check 4(a), second half: disattenuated tail and RPE slopes of the DA post-outcome level (errors-in-variables).

Per mouse x outcome, site x session fixed effects (all demeaned within site x session), post ~ RPE + trial_frac + tail
(pooled over the mouse's sessions). The tail's within-session variance is reduced by (1 - reliability) before solving
(Sigma_xx - diag(0, 0, s2e); reliability = the Spearman-Brown within-session split-half value of the mouse from
``check_stage4_supp_c4a.py``, also run at the worst case 0.8 and 0.7). Reported with the uncorrected pooled fit and the
per-session-averaged fit (the check script's definition)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

REL = pd.read_csv(OUT + "/c4a_reliability.csv").set_index("subject")
REL.index = REL.index.astype(str)
cols = ["ses_idx", "site", "subject", "region", "rewarded", "RPE_earned", "trial_frac", "post", "tail_win", "s5_ok"]
d = pd.read_parquet(S5, columns=cols)
d = d[(d.region == "latNAcc") & d.s5_ok.fillna(False).astype(bool)].dropna(subset=cols[4:-1])
d["subject"] = d.subject.astype(str)
d["ss"] = d.site + "|" + d.ses_idx


def fe_fit(g, lam):
    """Pooled FE regression of post on RPE, trial_frac, tail; tail within-variance reduced by (1 - lam)."""
    X = g[["RPE_earned", "trial_frac", "tail_win"]].to_numpy(float)
    y = g.post.to_numpy(float)
    codes, _ = pd.factorize(g.ss)
    ng = codes.max() + 1
    cnt = np.bincount(codes, minlength=ng).astype(float)
    Xd = X - np.column_stack([(np.bincount(codes, X[:, k], minlength=ng) / cnt)[codes] for k in range(3)])
    yd = y - (np.bincount(codes, y, minlength=ng) / cnt)[codes]
    S = Xd.T @ Xd / len(yd)
    s = Xd.T @ yd / len(yd)
    S2 = S.copy()
    S2[2, 2] -= (1 - lam) * S[2, 2]
    return np.linalg.solve(S2, s)


out = []
for (rew, m), g in d.groupby(["rewarded", "subject"]):
    r = dict(outcome="rewarded" if rew else "unrewarded", subject=m, n=len(g))
    for lab, lam in (("uncorrected", 1.0), ("rel_within", float(REL.loc[m, "sb_within"])), ("rel_0.8", 0.8), ("rel_0.7", 0.7)):
        b = fe_fit(g, lam)
        r[f"{lab}_rpe"], r[f"{lab}_tail"] = b[0], b[2]
    out.append(r)
R = pd.DataFrame(out)
R.to_csv(OUT + "/c4a2_disattenuated.csv", index=False)
for oc, g in R.groupby("outcome"):
    print(f"\nDA {oc}: mice {len(g)}, rows {int(g.n.sum())}")
    for lab in ("uncorrected", "rel_within", "rel_0.8", "rel_0.7"):
        rp, tl = g[f"{lab}_rpe"], g[f"{lab}_tail"]
        print(f"  {lab:12s} RPE slope {rp.mean():+.3f} ({int((rp > 0).sum())}/{len(g)} > 0, p {wil(rp):.3g})   tail slope {tl.mean():.3f} (vs 1 p {wil(tl, 1):.3g})")
print("\nmean within-session reliability used (Spearman-Brown):", round(float(REL.sb_within.mean()), 3), "range", round(float(REL.sb_within.min()), 3), round(float(REL.sb_within.max()), 3))
