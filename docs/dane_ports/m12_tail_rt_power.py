"""M-12 reward tail, check: if the pre-cue DA level itself set RT, how much should RT slow as the reward tail decays?

Per mouse (DA lateral NAc, M-12 included trials after a responded trial):
- b_all: within site-session slope of log lick RT on pre-cue DA (log RT per z), all trials.
- dDA: pre-cue DA after a reward with > 20 s since it minus with < 6 s.
- pred_dRT = b_all * dDA (the slowing the DA-RT slope predicts); obs_dRT: the observed change in log RT.
- b_pre_rew, b_logdt_rew: previous-rewarded trials only, log RT on pre-cue DA and log time since outcome
  together (within site-session).
Run:  python docs/dane_ports/m12_tail_rt_power.py   -> scratch/dane/m12/reward_tail/5_tail_rt_power.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

d = pd.read_parquet("/root/capsule/scratch/dane/m12/precue_state/site_trials.parquet")
d = d[d.include & (d.region == "latNAcc") & (d.prev_responded == True) & np.isfinite(d.pre)  # noqa: E712
      & np.isfinite(d.log_rt) & np.isfinite(d.since_outcome)].copy()
d["ss"] = d.site + "|" + d.session


def dm(x, g):
    return x - x.groupby(g).transform("mean")


rows = []
for subj, g in d.groupby("subject"):
    y, p = dm(g.log_rt, g.ss).to_numpy(), dm(g.pre, g.ss).to_numpy()
    b_all = np.polyfit(p, y, 1)[0]
    r = g[g.prev_rewarded == 1]
    X = np.column_stack([dm(r.pre, r.ss), dm(np.log(r.since_outcome), r.ss)])
    b_pre, b_dt = np.linalg.lstsq(X, dm(r.log_rt, r.ss).to_numpy(), rcond=None)[0]
    early, late = r[r.since_outcome < 6], r[r.since_outcome > 20]
    dDA = late.pre.mean() - early.pre.mean()
    rows.append(dict(subject=subj, b_all=b_all, dDA=dDA, pred_dRT=b_all * dDA,
                     obs_dRT=late.log_rt.mean() - early.log_rt.mean(), b_pre_rew=b_pre, b_logdt_rew=b_dt,
                     n_early=len(early), n_late=len(late)))
x = pd.DataFrame(rows)
x.to_csv("/root/capsule/scratch/dane/m12/reward_tail/5_tail_rt_power.csv", index=False)
print(x.round(3).to_string(index=False))
for c in ["b_all", "dDA", "pred_dRT", "obs_dRT", "b_pre_rew", "b_logdt_rew"]:
    print(f"{c}: median {x[c].median():.3f}, {(x[c] > 0).sum()}/{len(x)} > 0, p {wilcoxon(x[c]).pvalue:.3g}")
print(f"obs - pred: median {(x.obs_dRT - x.pred_dRT).median():.3f}, p {wilcoxon(x.obs_dRT - x.pred_dRT).pvalue:.3g}")

# RT gap (after no reward - after a reward) vs DA gap per dt bin, per mouse; share of the RT gap the
# within-session DA-RT slope (median b_all) would account for.
d["tbin"] = pd.cut(d.since_outcome, [5, 6, 7, 8, 10, 13, 20, 60])
m = (d.groupby(["tbin", "prev_rewarded", "subject"], observed=True)
     .agg(rt=("log_rt", "mean"), pre=("pre", "mean"), n=("log_rt", "size")).reset_index())
m = m[m.n >= 20]
p = m.pivot_table(index=["tbin", "subject"], columns="prev_rewarded", values=["rt", "pre"], observed=True).dropna()
gap = pd.DataFrame({"rt_gap": p[("rt", 0.0)] - p[("rt", 1.0)], "da_gap": p[("pre", 1.0)] - p[("pre", 0.0)]})
gap["pred_rt_gap"] = -x.b_all.median() * gap.da_gap
s = gap.groupby("tbin", observed=True).agg(
    mice=("rt_gap", "size"), rt_gap=("rt_gap", "mean"), mice_faster=("rt_gap", lambda v: int((v > 0).sum())),
    p=("rt_gap", lambda v: wilcoxon(v).pvalue), da_gap=("da_gap", "mean"), pred_rt_gap=("pred_rt_gap", "mean"))
s["share_via_slope"] = s.pred_rt_gap / s.rt_gap
s.to_csv("/root/capsule/scratch/dane/m12/reward_tail/5_rt_gap_by_bin.csv")
print(s.round(3).to_string())
