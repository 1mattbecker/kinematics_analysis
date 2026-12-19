"""NE after the outcome: what is shared between movement and RPE, and what is each one's own.

Question
    NE follows movement (Fig 1-3) and is graded by RPE within an outcome (Fig 6). How much of the trial-to-trial
    variance of NE's response goes with movement only, with RPE only, and with both?

Inputs
    Stage 6 section 5 rows (``reorg/precue_state/s5_rows.parquet``; stage 4's trial set) and M-9's session records.
Rows used
    NE (PL) rows with usable bottom-camera motion energy, a response and an RPE; (site, session, outcome) cells of
    20 or more trials.
Per trial
    ``response``: mean NE 0 to 2 s after the outcome, as recorded (cut at the next go cue).
    ``movement``: the same window mean of the trace predicted by the between-trial movement model
    (:func:`common.kernel_prediction`: motion energy and lick rate, fitted per site and session on time between
    trials). ``remainder`` = response - movement.
Measures (per mouse and outcome, site and session means removed)
    Variance explained (R²) of ``response`` by ``movement`` alone, by RPE alone, and by both in one regression.
    ``only movement`` = both - RPE alone; ``only RPE`` = both - movement alone; ``shared`` = movement alone + RPE
    alone - both (can be negative when each hides the other).
    RPE slope of ``response``, of ``movement`` and of ``remainder`` (they add up).
Outputs (``scratch/dane/paper_panels/ne_partition/``)
    ``mouse.csv``, ``tests.csv``, ``counts.csv``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_ne_partition
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from fig.paper_2026_12 import common as cm
from shared import stats as st

PANEL = "ne_partition"
WIN = cm.lags(0.0, 1.95)
MIN_CELL = 20


def rows():
    cols = ["ses_idx", "trial", "region", "site", "signal", "subject", "outcome", "next_cue", "rewarded",
            "RPE_earned", "me_bottom_ok"]
    d = pd.read_parquet(os.path.join(cm.S6, "s5_rows.parquet"), columns=cols)
    d = d[d["region"] == "PL"]
    counts = [cm._count("stage 6 section 5 rows (stage 4's rows), NE", d)]
    d = d[d["me_bottom_ok"].astype(bool) & d["RPE_earned"].notna() & d["outcome"].notna()].copy()
    d["subject"] = d["subject"].astype(str)
    recs = {r["ses_idx"]: r for r in cm.records()}
    d = d[d["ses_idx"].isin(recs)].copy()
    d["response"], d["movement"] = np.nan, np.nan
    for (ses, sig), g in d.groupby(["ses_idx", "signal"]):
        rec = recs[ses]
        if sig not in rec["z"]:
            continue
        obs, pred = cm.kernel_prediction(rec, [sig])[sig]
        io = cm.s4.window_intended(g["outcome"].to_numpy(), g["next_cue"].to_numpy(), WIN)   # coverage rule
        d.loc[g.index, "response"] = cm.s4._window_mean(cm.peri(obs, rec, g["outcome"], g["next_cue"], WIN), WIN, 0, 2,
                                                        intended=io)
        d.loc[g.index, "movement"] = cm.s4._window_mean(cm.peri(pred, rec, g["outcome"], g["next_cue"], WIN), WIN, 0, 2,
                                                        intended=io)
    d = d.dropna(subset=["response", "movement"]).copy()
    counts.append(cm._count("usable motion energy, with a response and its movement prediction", d))
    n = d.groupby(["site", "ses_idx", "rewarded"])["trial"].transform("size")
    d = d[n >= MIN_CELL].copy()
    counts.append(cm._count(f"site x session x outcome cells with >= {MIN_CELL} trials", d))
    d["remainder"] = d["response"] - d["movement"]
    return d, pd.concat(counts, ignore_index=True)


def _r2(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ b) ** 2).sum() / (y ** 2).sum()


def per_mouse(d):
    out = []
    for (mouse, rew), g in d.groupby(["subject", "rewarded"]):
        cell = [g["site"], g["ses_idx"]]
        dm = {c: (g[c] - g.groupby(cell)[c].transform("mean")).to_numpy(float)
              for c in ("response", "movement", "remainder", "RPE_earned")}
        y, m, r = dm["response"], dm["movement"][:, None], dm["RPE_earned"][:, None]
        r2m, r2r, r2b = _r2(y, m), _r2(y, r), _r2(y, np.column_stack([m, r]))
        slope = {c: float(np.linalg.lstsq(r, dm[c], rcond=None)[0][0]) for c in ("response", "movement", "remainder")}
        out.append(dict(mouse=mouse, outcome="rewarded" if rew else "unrewarded", trials=len(g),
                        sessions=g["ses_idx"].nunique(), r2_movement=r2m, r2_rpe=r2r, r2_both=r2b,
                        only_movement=r2b - r2r, only_rpe=r2b - r2m, shared=r2m + r2r - r2b,
                        slope_response=slope["response"], slope_movement=slope["movement"],
                        slope_remainder=slope["remainder"]))
    return pd.DataFrame(out)


def tests(m):
    out = []
    for oc, g in m.groupby("outcome"):
        for c in ("r2_movement", "r2_rpe", "r2_both", "only_movement", "shared", "only_rpe", "slope_response",
                  "slope_movement", "slope_remainder"):
            mean, p, n = st.wilcoxon_animals(g[c].to_numpy())
            out.append(dict(outcome=oc, measure=c, mean=mean, median=g[c].median(), mice_positive=int((g[c] > 0).sum()),
                            mice=n, p_wilcoxon=p))
    return pd.DataFrame(out)


def main():
    d, counts = rows()
    m = per_mouse(d)
    t = tests(m)
    out = cm.out_dir(PANEL)
    m.to_csv(os.path.join(out, "mouse.csv"), index=False)
    t.to_csv(os.path.join(out, "tests.csv"), index=False)
    counts.to_csv(os.path.join(out, "counts.csv"), index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        print(counts.to_string(index=False))
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
