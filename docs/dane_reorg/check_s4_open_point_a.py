"""Checker script, stage 4, open point (a): RT > 0.3 s subset on the cue-aligned slope time course.

1. How many trials the subset removes (trial set of the entry point, per outcome and in all).
2. The cue-aligned RPE slope (post convention, trial_frac) at lags 0-0.3 s (before the outcome on every kept
   trial) on all trials and on RT > 0.3 s trials, per region and outcome, mouse mean (session -> site -> mouse) and
   Wilcoxon p over mice; the outcome-aligned slope on the same subsets for reference (lag -0.2 .. 0).
Uses the M-10 (d) session grid cache (the same one the equivalence script reads) and the entry point's lag_fits
logic with the cue / subset skip removed.
Run from code/dane:  python ../../docs/dane_reorg/check_s4_open_point_a.py
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import outcome_coding as oc  # noqa: E402
from analysis import rpe_slope_timecourse as rst  # noqa: E402
from shared import stats as st  # noqa: E402
from shared import trial_model as trm  # noqa: E402

s = oc.Settings()
inp = oc.load_inputs(s)
t = inp["t"]
print("trial set", len(t), "trials; RT <= 0.3 s:", int((t.rt <= 0.3).sum()), "(%.1f%%)" % (100 * (t.rt <= 0.3).mean()))
print(t.groupby("rewarded")["rt"].agg(n="size", n_rt_le_03=lambda x: int((x <= 0.3).sum()), pct=lambda x: 100 * (x <= 0.3).mean()))
print("sessions with < 10 trials of an outcome after the subset:",
      int((t[t.rt > 0.3].groupby(["ses_idx", "rewarded"]).size() < 10).sum()))
print("median RT", t.rt.median(), "; % RT<=0.3 by mouse (min, max):", t.groupby("subject")["rt"].apply(lambda x: 100 * (x <= 0.3).mean()).agg(["min", "max"]).round(0).to_dict())

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    t_old, keep, sg, table = rst.trial_set(oc.s4.TABLE_DIR, oc.DATA_DIR, oc.ME_ROOT, [])
with open(f"{oc.LAG_DIR if hasattr(oc, 'LAG_DIR') else '/root/capsule/scratch/dane/m10/step2/time_resolved'}/grid_cache.pkl", "rb") as fh:
    grid = pickle.load(fh)
lags_c = np.array(rst.LAGS_CUE)
lags_h = np.array(rst.LAGS_CHOICE)
rows = []
model = trm.Model(expectation="RPE_earned")
for c in rst._cells(t_old, sg, grid):
    rew = c["cov"]["rewarded"].to_numpy(bool)
    rt = c["cov"]["rt"].to_numpy(float)
    pre = c["precue"]
    # rst._cells subtracts the pre-cue level; add it back: the post (unsubtracted) convention
    for align, lags, mat in (("cue", lags_c, c["cue"] + pre[:, None]), ("choice", lags_h, c["choice"] + pre[:, None])):
        for sub, thr in (("all", 0.0), ("rt>0.3", 0.3)):
            m = rt > thr if sub != "all" else np.ones(len(rt), bool)
            r = trm.fit_cell(c["cov"][m], mat[m], list(range(len(lags))), model, ["trial_frac"], pre=pre[m],
                             conventions=("post",), min_per_outcome=10, min_sd=0.05, check_rank=True)
            for conv, g in r.groupby("convention", sort=False):
                rows.append(dict(region=c["region"], site=c["site"], subject=c["subject"], ses=c["ses_idx"], align=align,
                                 subset=sub, rpe_rew=g["rpe_rew"].to_numpy(), rpe_unrew=g["rpe_unrew"].to_numpy(),
                                 n=int(m.sum())))
lt = pd.DataFrame(rows)
out = []
for (reg, align, sub), g in lt.groupby(["region", "align", "subset"]):
    lags = lags_c if align == "cue" else lags_h
    for term, name in (("rpe_rew", "rewarded"), ("rpe_unrew", "unrewarded")):
        site = g.groupby(["subject", "site"])[term].apply(lambda x: np.nanmean(np.stack(x), 0))
        mouse = site.groupby(level=0).apply(lambda x: np.nanmean(np.stack(x), 0))
        A = np.stack(mouse.to_numpy())
        if align == "cue":
            sel = (lags >= -0.001) & (lags <= 0.301)
        else:
            sel = (lags >= -0.201) & (lags <= 0.001)
        v = np.nanmean(A[:, sel], 1)          # per mouse: mean slope over the lags
        mean, p, n = st.wilcoxon_animals(v)
        out.append(dict(region=reg, align=align, subset=sub, outcome=name, window="cue 0-0.3" if align == "cue" else "choice -0.2-0",
                        n_mice=n, mean_slope=mean, p=p, n_pos=int((v > 0).sum()), n_trials_in_fits=int(g["n"].sum())))
o = pd.DataFrame(out)
pd.set_option("display.width", 250)
print(o.round(3).to_string())
