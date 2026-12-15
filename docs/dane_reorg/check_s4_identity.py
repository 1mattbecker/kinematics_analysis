"""Checker script, stage 4: refit a few site x session cells directly with numpy OLS.

Independent of shared.trial_model: builds the design by hand, fits post, pre, change, post_adj with and
without ME covariates, and checks (1) change = post - pre for every coefficient with covariates,
(2) post_adj has the pre-cue level as a regressor and its coefficient equals g_pre,
(3) the identity: change in a task coefficient when covariates are added = -sum(gain_k * slope of
covariate k on the task terms).  Also: the identity on the entry point's tables (max residual).
Run from code/dane:  python ../../docs/dane_reorg/check_s4_identity.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import outcome_coding as oc  # noqa: E402

s = oc.Settings()
inp = oc.load_inputs(s)
d = inp["d"]
d = d[d["region"] != "ME"]
w = "full_0_2"
dw = oc._with_window(d, w)
cells = dw.groupby(["region", "site", "ses_idx"]).size().reset_index()
rng = np.random.default_rng(1)
pick = cells.iloc[rng.choice(len(cells), 8, replace=False)]


def task_X(g):
    r = g["rewarded"].astype(float).to_numpy()
    x = g["RPE_earned"].to_numpy()
    return np.column_stack([np.ones(len(g)), r, x * r, x * (1 - r), g["trial_frac"].to_numpy()])


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


rows = []
for _, c in pick.iterrows():
    g = dw[(dw["site"] == c["site"]) & (dw["ses_idx"] == c["ses_idx"])]
    X0 = task_X(g)
    post, pre = g[w].to_numpy(), g["pre"].to_numpy()
    for covs in (["me_post", "me_pre"], ["me_post", "me_pre", "licks"]):
        C = g[covs].to_numpy()
        X = np.column_stack([X0, C])
        b_post, b_pre, b_chg = ols(X, post), ols(X, pre), ols(X, post - pre)
        Xa = np.column_stack([X, pre])
        b_adj = ols(Xa, post)
        # (1) change = post - pre
        e1 = np.abs(b_chg - (b_post - b_pre)).max()
        # (2) post_adj coefficient on pre = g, and FWL: b_adj[:k] = b_post - g * b_pre
        gpre = b_adj[-1]
        e2 = np.abs(b_adj[:-1] - (b_post - gpre * b_pre)).max()
        # (3) identity: task coef with covariates minus without = -sum gain_k * (slope of cov k on task terms)
        b_post0 = ols(X0, post)
        diff = b_post[:5] - b_post0
        gains = b_post[5:]
        slopes = np.vstack([ols(X0, C[:, k]) for k in range(C.shape[1])])  # k x 5
        e3 = np.abs(diff + gains @ slopes).max()
        # change convention identity
        b_chg0 = ols(X0, post - pre)
        gains_c = b_chg[5:]
        e3c = np.abs((b_chg[:5] - b_chg0) + gains_c @ slopes).max()
        rows.append(dict(site=c["site"], ses=c["ses_idx"], covs="+".join(covs), n=len(g), chg_vs_post_minus_pre=e1,
                         adj_fwl=e2, identity_post=e3, identity_change=e3c, g_pre=gpre))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.to_string())
print("max errors:", out[["chg_vs_post_minus_pre", "adj_fwl", "identity_post", "identity_change"]].max().to_dict())

# compare with entry point's own fit for one of the cells
from shared import trial_model as trm  # noqa: E402
c = pick.iloc[0]
g = dw[(dw["site"] == c["site"]) & (dw["ses_idx"] == c["ses_idx"])]
f = trm.fit_sessions(g, [w], oc._model(s), ["trial_frac"], ["me_post", "me_pre"], pre="pre",
                     conventions=("pre", "post", "change", "post_adj"), min_trials=50, min_per_outcome=1)
print(f[["convention", "rpe_rew", "rpe_unrew", "me_post", "me_pre", "g_pre"]])
X = np.column_stack([task_X(g), g[["me_post", "me_pre"]].to_numpy()])
print("hand post", ols(X, g[w].to_numpy())[[2, 3, 5, 6]])
print("hand adj ", ols(np.column_stack([X, g["pre"].to_numpy()]), g[w].to_numpy())[[2, 3, 5, 6, 7]])
