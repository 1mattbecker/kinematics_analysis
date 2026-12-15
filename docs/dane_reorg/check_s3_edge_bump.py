"""Stage 3 checker: the DA lick kernel's rise at +3 s lag (kernels.png, between_trial_kernel.png): is it the fit set's
3 s gap after the outcome?  Mean DA lick-kernel weight at lags 2.5-3.3 s, default vs clean fit set, every third session."""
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

NEW = "/root/capsule/scratch/dane/reorg/encoding_model"
recs = pickle.load(open(f"{NEW}/cache/records_session_da1de8da.pkl", "rb"))[::3]
vs = pd.read_csv(f"{NEW}/variance_sessions.csv")
S0 = em.Settings()
form, span, basis = em.kernel_basis("cos", S0)
lags = basis[0]
out = {}
for rec in recs:
    g = vs[(vs.session == rec["ses_idx"]) & (vs.region == "latNAcc")]
    if g.empty:
        continue
    chans = list(g.channel)
    fl, base = mk.session_masks(rec, span=span)
    lick = mk.lick_rate(rec, keep_choice=True)[0]
    X = mk.design([rec["me"], lick], "cos", basis=basis)
    for name, (a, b) in {"default": (3.0, 0.5), "clean": (6.4, 1.4)}.items():
        _, m2 = mk.session_masks(rec, span=span, iti_after_s=a, iti_before_cue_s=b)
        for ch in chans:
            y = np.nan_to_num(rec["z"][ch])
            k = mk.kernel_of(mk.fit(X, y, m2["iti_span"]), "cos", 2, basis=basis)[1]
            out.setdefault(name, []).append(k)
for name, ks in out.items():
    k = np.mean(ks, 0)
    sel = (lags >= 2.5) & (lags <= 3.3)
    pk = (lags >= 0) & (lags <= 0.3)
    print(name, "n fits", len(ks), "mean lick kernel at +2.5..3.3 s:", round(k[sel].mean(), 5),
          "peak 0-0.3 s:", round(k[pk].max(), 5), "mean at -1.0..-0.5 s:",
          round(k[(lags >= -1.0) & (lags <= -0.5)].mean(), 5))
