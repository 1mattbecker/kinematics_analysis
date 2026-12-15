"""Stage 3 checker: do the between-trial training samples see task-period movement through the kernel's lag window?

The default fit set is [outcome + 3 s, next cue - 0.5 s). The cosine kernel spans -1.36 ... +3.35 s, so a training
sample at time t reads ME and licks from t - 3.35 s (inside the outcome period for the first 3.35 s of the fit set)
to t + 1.36 s (inside the next trial's task period for the last 0.86 s).  This script refits the default variant
('me_lick_iti', ME + lick rate, cosine basis) with a "clean" fit set whose lag window never touches the task
period: [outcome + 6.4 s, next cue - 1.4 s), and with intermediate gaps, and scores the same task and outcome
periods as the module.

Run from code/dane:  python ../../docs/dane_reorg/check_s3_leak.py [N_SESSIONS_OR_0_FOR_ALL]
Output: /root/capsule/scratch/dane/reorg_check/s3_leak_sessions.csv, s3_leak_summary.csv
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
from shared import movement_kernel as mk             # noqa: E402
from shared import config as cfg                     # noqa: E402

NEW = "/root/capsule/scratch/dane/reorg/encoding_model"
recs = pickle.load(open(f"{NEW}/cache/records_session_da1de8da.pkl", "rb"))
nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if nmax:
    recs = recs[:: max(1, len(recs) // nmax)][:nmax]
S0 = em.Settings()
chans_by = {}
vs = pd.read_csv(f"{NEW}/variance_sessions.csv")
for ses, g in vs.groupby("session"):
    chans_by[ses] = list(g["channel"])
form, span, basis = em.kernel_basis("cos", S0)
VARIANTS = {"default (3.0, 0.5)": (3.0, 0.5), "gap 4.5 / 0.5": (4.5, 0.5), "gap 6.4 / 1.4 (clean)": (6.4, 1.4),
            "default, random 35% of 60-s chunks": (3.0, 0.5)}
SUB = "default, random 35% of 60-s chunks"
rows = []
for k, rec in enumerate(recs):
    chans = chans_by.get(rec["ses_idx"])
    if not chans:
        continue
    fl, base = mk.session_masks(rec, span=span)
    lick = mk.lick_rate(rec, keep_choice=True)[0]
    for name, (after, before) in VARIANTS.items():
        _, m2 = mk.session_masks(rec, span=span, iti_after_s=after, iti_before_cue_s=before)
        masks = dict(base)
        masks["iti_span"] = m2["iti_span"]
        if name == SUB:      # same amount of data as the clean set, same samples as the default otherwise
            rg = np.random.default_rng(1)
            keep = np.repeat(rg.random(len(masks["iti_span"]) // 1200 + 1) < 0.35, 1200)[: len(masks["iti_span"])]
            masks["iti_span"] = masks["iti_span"] & keep
        # the task and outcome periods stay the default's; only the fit set changes
        r, _ = em.kernel_fits(rec, chans, [rec["me"], lick], form, basis, masks, "iti_span", fl)
        for x in r:
            rows.append(dict(variant=name, **{c: x[c] for c in ("subject", "session", "channel", "region", "fit_s",
                                                                  "r2_fit_cv", "r2_transfer", "r2_task",
                                                                  "offset_outcome", "offset_task")}))
    if k % 20 == 0:
        print(k, len(recs), flush=True)
df = pd.DataFrame(rows)
os.makedirs("/root/capsule/scratch/dane/reorg_check", exist_ok=True)
df.to_csv("/root/capsule/scratch/dane/reorg_check/s3_leak_sessions.csv", index=False)
# site -> mouse mean (as the module), then mean over mice
cols = ["fit_s", "r2_fit_cv", "r2_transfer", "r2_task", "offset_outcome", "offset_task"]
site = df.groupby(["variant", "region", "subject", "channel"])[cols].mean()
mouse = site.groupby(["variant", "region", "subject"]).mean()
summ = mouse.groupby(["variant", "region"]).agg(["mean"]).droplevel(1, axis=1)
summ["n_mice"] = mouse.groupby(["variant", "region"]).size()
summ["n_fits"] = df.groupby(["variant", "region"]).size()
print(summ.round(3).to_string())
summ.to_csv("/root/capsule/scratch/dane/reorg_check/s3_leak_summary.csv")
