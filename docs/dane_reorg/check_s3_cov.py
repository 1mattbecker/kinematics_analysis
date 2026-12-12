"""Stage 3 checker: DA-NE residual r, covariance order sums and the change-in-r split, recomputed with numpy
directly on the design (no Gram trick), for a few sessions; plus the mouse-level sums in the stored tables.

Run from code/dane:  python ../../docs/dane_reorg/check_s3_cov.py [OUT_FOLDER_WITH_TABLES]
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
from analysis import encoding_model as em            # noqa: E402
from shared import task_model as tm                  # noqa: E402
from shared import signal as su                      # noqa: E402

NEW = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/reorg/encoding_model"
recs = {r["ses_idx"]: r for r in pickle.load(open("/root/capsule/scratch/dane/reorg/encoding_model/cache/"
                                                  "records_session_da1de8da.pkl", "rb"))}
S0 = em.Settings()
sel = em.select(S0)
pairs = sel["pairs"].set_index("ses_idx")
cs = pd.read_csv(f"{NEW}/covariance_sessions.csv").set_index("session")
cm = pd.read_csv(f"{NEW}/covariance_models.csv")

# 1. mouse-level and session-level identities in the stored tables
t = cs
print("sessions", len(t))
a = (t["E first"] + t["L after E"] + t["M after E+L"]).values
b = (t["M first"] + t["L after M"] + t["E after L+M"]).values
cfit = cm[cm.model == "E+L+M"].set_index("session")
print("max |first+second+third - cov_fit[E+L+M]| task order", np.abs(a - cfit.loc[t.index, "cov_fit"].values).max(),
      " movement order", np.abs(b - cfit.loc[t.index, "cov_fit"].values).max())
print("max |raw - fit - cross - res| (all models)",
      np.abs(cm.cov_total - cm.cov_fit - cm.cross - cm.cov_res).max())
print("max |cross| E+L, M, E+L+M", cm[cm.model.isin(["E+L", "M", "E+L+M"])].cross.abs().max())
print("mean (raw - all) :", (cm[cm.model == 'raw'].set_index('session').cov_total
                              - cfit.cov_fit).mean(), " mean resid cov", cfit.cov_res.mean())

# 2. independent refit
rows = []
for ses in list(t.index[[2, 30, 60, 90]]):
    rec = recs[ses]
    pr = pairs.loc[ses]
    pair = em.session_pair(rec, S0)
    ev = em.EVENTS + ["lick"]
    S = tm.event_design(pair, S0.kernel_s, tm.task_events(pair, ev)).toarray()
    M = tm.lagged_columns(rec["me"], S0.fs, S0.me_lags_s)
    Y = np.column_stack([su.zscore(rec["z"][pr["da"]]), su.zscore(rec["z"][pr["ne"]])])
    fit = {}
    for name, X in [("E+L", S), ("E+L+M", np.hstack([S, M])), ("M", np.hstack([S[:, -1:], M]))]:
        beta = np.linalg.solve(X.T @ X + 1e-3 * np.eye(X.shape[1]), X.T @ Y)
        fit[name] = X @ beta
    out = {"session": ses}
    r = {}
    for name, f in fit.items():
        res = Y - f
        r[name] = np.corrcoef(res[:, 0], res[:, 1])[0, 1]
        out[f"r_res[{name}]"] = r[name]
        out[f"stored r_res[{name}]"] = cm[(cm.session == ses) & (cm.model == name)].r_res.iloc[0]
        out[f"cov_fit[{name}]"] = np.cov(f[:, 0], f[:, 1], bias=True)[0, 1]
        out[f"stored cov_fit[{name}]"] = cm[(cm.session == ses) & (cm.model == name)].cov_fit.iloc[0]
    # change in r from task to task+ME and its split (numerator: residual cov; denominator: SDs)
    ra, rb = Y - fit["E+L"], Y - fit["E+L+M"]
    ca, cb = np.cov(ra.T, bias=True)[0, 1], np.cov(rb.T, bias=True)[0, 1]
    sa, sb = ra.std(0).prod(), rb.std(0).prod()
    out["dr"] = cb / sb - ca / sa
    out["num"] = (cb - ca) / sa
    out["den"] = cb * (1 / sb - 1 / sa)
    out["stored dr"] = cs.loc[ses, "dr[task_to_task_me]"]
    out["stored num"] = cs.loc[ses, "num[task_to_task_me]"]
    out["stored den"] = cs.loc[ses, "den[task_to_task_me]"]
    rows.append(out)
df = pd.DataFrame(rows).set_index("session").T
print(df.to_string())
dif = max(abs(df.loc[k].astype(float) - df.loc["stored " + k].astype(float)).max()
          for k in ["dr", "num", "den"])
dif = max(dif, *[abs(df.loc[k].astype(float) - df.loc["stored " + k].astype(float)).max()
                 for k in df.index if k.startswith(("r_res", "cov_fit"))])
print("max |independent - stored|", dif)
# 3. the 72 / 28 split from mouse means
mm = pd.read_csv(f"{NEW}/covariance_mice.csv")
for c in ["dr[task_to_task_me]", "num[task_to_task_me]", "den[task_to_task_me]"]:
    print(c, mm[c].mean() if c in mm else "n/a")
print("num/dr", mm["num[task_to_task_me]"].mean() / mm["dr[task_to_task_me]"].mean(),
      "mean of mouse ratios", (mm["num[task_to_task_me]"] / mm["dr[task_to_task_me]"]).mean(),
      "median of mouse ratios", (mm["num[task_to_task_me]"] / mm["dr[task_to_task_me]"]).median())
print(mm[["subject", "dr[task_to_task_me]", "num[task_to_task_me]", "den[task_to_task_me]"]].round(4).to_string())
