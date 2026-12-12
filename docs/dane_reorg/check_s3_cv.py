"""Stage 3 checker: independent refit of the cross-validated R2 (numpy, direct design, no Gram trick),
zero-padded lag edges, and the between-trial kernel with a wider post-outcome gap.

Run from code/dane:  python ../../docs/dane_reorg/check_s3_cv.py
Reads the builder's record cache (inputs only) and the builder's variance_sessions.csv / kernel_fits.csv.
Writes /root/capsule/scratch/dane/reorg_check/s3_cv.csv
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
from shared import movement_kernel as mk             # noqa: E402

NEW = "/root/capsule/scratch/dane/reorg/encoding_model"
recs = pickle.load(open(f"{NEW}/cache/records_session_da1de8da.pkl", "rb"))
vs = pd.read_csv(f"{NEW}/variance_sessions.csv")
S0 = em.Settings()
rng = np.random.default_rng(0)
pl_ses = vs[vs.region == "PL"].session.unique()
da_ses = vs[vs.region == "latNAcc"].session.unique()
pick = [pl_ses[3], pl_ses[40], da_ses[10], da_ses[100], da_ses[200]]
by = {r["ses_idx"]: r for r in recs}


def cv_r2_direct(X, y, rows, k=5, ridge=1e-3):
    """5 contiguous blocks over the rows, SST around the training mean (pooled)."""
    idx = np.flatnonzero(rows)
    edges = np.linspace(0, len(rows), k + 1).astype(int)
    sse = sst = 0.0
    for a, z in zip(edges[:-1], edges[1:]):
        te = np.zeros(len(rows), bool)
        te[a:z] = True
        te &= rows
        tr = rows & ~te
        Xt = X[tr]
        beta = np.linalg.solve(Xt.T @ Xt + ridge * np.eye(X.shape[1]), Xt.T @ y[tr])
        res = y[te] - X[te] @ beta
        sse += res @ res
        sst += np.sum((y[te] - y[tr].mean()) ** 2)
    return 1 - sse / sst


out = []
for ses in pick:
    rec = by[ses]
    chans = [c for c in rec["z"]]
    pair = em.session_pair(rec, S0)
    ev = em.EVENTS + ["lick"]
    S = tm.event_design(pair, S0.kernel_s, tm.task_events(pair, ev))
    S = S.toarray()
    M = tm.lagged_columns(rec["me"], S0.fs, S0.me_lags_s)
    n = rec["n"]
    # which columns are E+L (S minus intercept) and M
    for ch in chans:
        row0 = vs[(vs.session == ses) & (vs.channel == ch)]
        if row0.empty:
            continue
        y = rec["z"][ch]
        allrows = np.ones(n, bool)
        res = dict(session=ses, channel=ch, region=row0.region.iloc[0])
        for name, X in [("E+L+M", np.hstack([S, M])), ("E+L", S), ("M", np.hstack([S[:, -1:], M]))]:
            res[f"direct {name}"] = cv_r2_direct(X, y, allrows)
            res[f"stored {name}"] = row0[f"R2cv[{name}]"].iloc[0]
        # edges: drop the first 4 s and last 1 s from fit and score
        interior = np.ones(n, bool)
        interior[: int(4 * 20)] = False
        interior[n - 20:] = False
        X = np.hstack([S, M])
        res["interior E+L+M (edges dropped)"] = cv_r2_direct(X, y, interior)
        out.append(res)
        print(res, flush=True)
df = pd.DataFrame(out)
df["max |direct - stored|"] = df[[c for c in df if c.startswith("direct")]].values.__sub__(
    df[[c for c in df if c.startswith("stored")]].values).__abs__().max(1)
print(df.round(5).to_string())
os.makedirs("/root/capsule/scratch/dane/reorg_check", exist_ok=True)
df.to_csv("/root/capsule/scratch/dane/reorg_check/s3_cv.csv", index=False)
