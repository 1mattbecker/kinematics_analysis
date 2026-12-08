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
