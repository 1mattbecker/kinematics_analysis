"""Checker script, stage 5: recompute the change-coupling decomposition from the analysis trial table.

For sessions of the 0-2 s window: r_change = [cov(Dpost,Npost) - cov(Dpost,Npre) - cov(Dpre,Npost)
+ cov(Dpre,Npre)] / (sd(Dpost - Dpre) sd(Npost - Npre)); the four terms (each divided by the same SD product)
must add to r_change, and the shares of the four terms add to 100%.  Compared with triple_sessions.
Run: python docs/dane_reorg/check_s5_decomposition.py [folder]
"""
import sys
import numpy as np
import pandas as pd

F = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/reorg/trial_coupling/trial_coupling"
a = pd.read_parquet(f"{F}/analysis_trials.parquet")
ts = pd.read_parquet(f"{F}/triple_sessions.parquet")
tm = pd.read_csv(f"{F}/triple_mice.csv", dtype={"subject": str})
ts["subject"] = ts["subject"].astype(str)
a["subject"] = a["subject"].astype(str)
rng = np.random.default_rng(3)
sess = rng.choice(a["session"].unique(), 5, replace=False)
rows = []
for w in ["full_0_2", "rachel_0.33_1"]:
    for ses in sess:
        for rew in (True, False):
            g = a[(a.session == ses) & (a.rewarded == rew)]
            Dpo, Npo = g[f"da_{w}_post"].to_numpy(), g[f"ne_{w}_post"].to_numpy()
            D0, N0 = g["da_pre"].to_numpy(), g["ne_pre"].to_numpy()
            cov = lambda x, y: np.cov(x, y, ddof=1)[0, 1]  # noqa: E731
            den = np.std(Dpo - D0, ddof=1) * np.std(Npo - N0, ddof=1)
            t = dict(pp=cov(Dpo, Npo) / den, ppre=-cov(Dpo, N0) / den, prep=-cov(D0, Npo) / den, prepre=cov(D0, N0) / den)
            r = np.corrcoef(Dpo - D0, Npo - N0)[0, 1]
            tot = sum(t.values())
            s = ts[(ts.session == ses) & (ts.window == w) & (ts.split == ("rewarded" if rew else "unrewarded"))].iloc[0]
            rows.append(dict(window=w, session=ses, rewarded=rew, n=len(g), r_change=r, sum_terms=tot,
                             shares_sum=sum(v / tot for v in t.values()),
                             pp=t["pp"], post_pre=t["ppre"], pre_post=t["prep"], pre_pre=t["prepre"],
                             tab_r=s.r_change, tab_pp=s.t_post_post, tab_post_pre=-s.t_post_pre, tab_pre_post=-s.t_pre_post,
                             tab_pre_pre=s.t_pre_pre))
o = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(o.round(4).to_string())
print("max |r - sum terms|:", (o.r_change - o.sum_terms).abs().max())
print("max |shares - 1|:", (o.shares_sum - 1).abs().max())
print("max |r - table r|:", (o.r_change - o.tab_r).abs().max())
print("max |terms - table terms|:", max((o.pp - o.tab_pp).abs().max(), (o.post_pre - o.tab_post_pre).abs().max(),
                                        (o.pre_post - o.tab_pre_post).abs().max(), (o.pre_pre - o.tab_pre_pre).abs().max()))
# mouse-level: shares of mouse means, and the mean of per-session shares
for w in ["full_0_2", "rachel_0.33_1"]:
    for sp in ["rewarded", "unrewarded"]:
        x = tm[(tm.window == w) & (tm.split == sp)]
        m = x[["t_post_post", "t_post_pre", "t_pre_post", "t_pre_pre"]].mean()
        print(w, sp, "mouse-mean terms (sign-flipped for cross terms):", round(m.t_post_post, 3), round(-m.t_post_pre, 3),
              round(-m.t_pre_post, 3), round(m.t_pre_pre, 3), "sum", round(m.t_post_post - m.t_post_pre - m.t_pre_post + m.t_pre_pre, 3),
              "r_change mouse mean", round(x.r_change.mean(), 3))
