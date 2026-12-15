"""Section 3 gap 3: the omission floor test. Does DA after an omission fall to a common level (a floor), or by a fixed
amount from where the tail left it (a response added to the tail)?

Inputs
    Stage 6 section 5 rows (``scratch/dane/reorg/precue_state/s5_rows.parquet``) and M-9's session records.
Rows used
    Stage 6 section 5's comparison rows (``s5_ok``: stage 4's trial set with every section 5 covariate; DA 24 sites
    in 15 mice, 251 sessions), unrewarded trials only. ME: the same rows for the bottom-camera ME (15 mice).
Per trial
    ``tail``: the held-out tail prediction at the outcome (stage 6's ``tail_win``: kernels fitted without the
    trial's session, outcomes before the current go cue - 1 s, evaluated at the outcome + 1 s, the centre of the
    0-2 s window). ``before``: level just before the outcome (S-4 ``baseline_preoutcome``, -0.2 to 0 s).
    DA ``minimum``: minimum of DA 0-2 s after the outcome as recorded (z; cut at the next go cue). ``drop`` =
    minimum - before. ME: ``mean_0_2s`` (S-4 ``full_0_2``, the 0-2 s mean) in place of the minimum, ``change`` =
    mean_0_2s - before; ME bins use ME's own tail.
Bins
    (a) quintiles of ``tail`` within mouse (all its sites and sessions pooled); (b) terciles of ``tail`` within mouse,
    then terciles of ``Q_chosen`` within mouse x tail tercile. Trials -> session -> site -> mouse.
Readings
    A common floor: the minimum is the same in every tail bin (slope of the minimum on the bin's tail ~ 0) and the drop
    follows the starting level. A fixed response added to the tail: the drop is the same in every bin and the minimum
    follows the tail. ``slopes.csv`` gives, per mouse, the OLS slope over the five bins of each measure on the bin's
    mean tail and on its mean ``before`` level.
Outputs (``scratch/dane/paper_panels/floor/``)
    ``summary_tail_quintiles.csv``, ``summary_tail_by_q.csv`` (per mouse and bin: mean tail, before, minimum or
    0-2 s mean, drop or change, Q_chosen, trials, sessions, sites), ``slopes.csv``, ``tests.csv``, ``counts.csv``,
    ``quicklook.png``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_floor
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fig.paper_2026_12 import common as cm  # noqa: E402
from shared import stats as st  # noqa: E402

PANEL = "floor"
WIN = cm.lags(0.0, 1.95)            # 0 <= t < 2 s at 20 Hz
NAMES = {"latNAcc": ("DA", "minimum", "drop"), "ME": ("ME", "mean_0_2s", "change")}


def rows():
    cols = ["ses_idx", "trial", "region", "site", "signal", "subject", "outcome", "next_cue", "rewarded", "Q_chosen",
            "RPE_earned", "preout", "full_0_2", "tail_win", "s5_ok"]
    d = pd.read_parquet(os.path.join(cm.S6, "s5_rows.parquet"), columns=cols)
    d = d[d["region"].isin(list(NAMES))]
    counts = [cm._count("stage 6 section 5 rows (stage 4's rows), DA latNAcc and ME", d)]
    d = d[d["s5_ok"]]
    counts.append(cm._count("with every section 5 covariate (s5_ok)", d))
    d = d[~d["rewarded"]].copy()
    counts.append(cm._count("unrewarded", d))
    d["subject"] = d["subject"].astype(str)
    recs = {r["ses_idx"]: r for r in cm.records()}
    d["minimum"] = np.nan
    da = d["region"] == "latNAcc"
    for (ses, sig), g in d[da].groupby(["ses_idx", "signal"]):
        rec = recs[ses]
        M = cm.peri(rec["z"][sig], rec, g["outcome"], g["next_cue"], WIN)
        with np.errstate(all="ignore"):
            d.loc[g.index, "minimum"] = np.where(np.isfinite(M).any(1), np.nanmin(np.where(np.isfinite(M), M, np.inf), 1),
                                                 np.nan)
    d.loc[da, "drop"] = d.loc[da, "minimum"] - d.loc[da, "preout"]
    d.loc[~da, "mean_0_2s"] = d.loc[~da, "full_0_2"]
    d.loc[~da, "change"] = d.loc[~da, "full_0_2"] - d.loc[~da, "preout"]
    n0 = len(d)
    need_da = da & d[["minimum", "preout", "tail_win"]].notna().all(1)
    need_me = ~da & d[["mean_0_2s", "preout", "tail_win"]].notna().all(1)
    d = d[need_da | need_me].copy()
    counts.append(cm._count("with the response measure, the level before the outcome and the tail", d,
                            excluded=f"{n0 - len(d)} rows"))
    return d, pd.concat(counts, ignore_index=True)


def _bin_within(x: pd.Series, k: int) -> pd.Series:
    return pd.qcut(x.rank(method="first"), k, labels=False)


def summarise(d, keys, k_cols):
    out = []
    for reg, (sig, resp, dlt) in NAMES.items():
        g = d[d["region"] == reg]
        ses = (g.groupby(keys + ["subject", "site", "ses_idx"])
               .agg(tail=("tail_win", "mean"), before=("preout", "mean"), response=(resp, "mean"),
                    response_minus_before=(dlt, "mean"), Q_chosen=("Q_chosen", "mean"), trials=("trial", "size"))
               .reset_index().rename(columns={"subject": "mouse", "ses_idx": "session"}))
        m = cm.to_mouse(ses, keys, ["tail", "before", "response", "response_minus_before", "Q_chosen"])
        m.insert(0, "signal", sig)
        m["response_measure"] = resp
        m["response_minus_before_measure"] = dlt
        out.append(m)
    return pd.concat(out, ignore_index=True)


def slopes(q5):
    out = []
    for (sig, mouse), g in q5.groupby(["signal", "mouse"]):
        for x in ("tail", "before"):
            for y in ("before", "response", "response_minus_before"):
                if x == y:
                    continue
                b = np.polyfit(g[x], g[y], 1)[0] if g[x].nunique() > 1 else np.nan
                out.append(dict(signal=sig, mouse=mouse, x=x, y=y, slope=b, bins=len(g)))
    return pd.DataFrame(out)


def tests(q5, q3, sl):
    out = []
    for sig, g in q5.groupby("signal"):
        for v in ("tail", "before", "response", "response_minus_before"):
            out += [dict(table="tail quintiles", **r) for r in
                    cm.paired_test(g.assign(signal_=sig), "tail_bin", 4, 0, ["signal_"], value=v)]
    for (sig, x, y), g in sl.groupby(["signal", "x", "y"]):
        m, p, n = st.wilcoxon_animals(g["slope"].to_numpy())
        out.append(dict(table="slope over the five tail bins", signal_=sig, contrast=f"slope of {y} on {x}",
                        measure=y, mean=m, mice_positive=int((g["slope"] > 0).sum()), mice=n, p_wilcoxon=p))
        if y in ("response", "response_minus_before"):
            m1, p1, _ = st.wilcoxon_animals(g["slope"].to_numpy() - 1)
            out.append(dict(table="slope over the five tail bins", signal_=sig,
                            contrast=f"slope of {y} on {x}, minus 1", measure=y, mean=m1,
                            mice_positive=int((g["slope"] > 1).sum()), mice=n, p_wilcoxon=p1))
    for sig, g in q3.groupby("signal"):
        avg = g.groupby(["mouse", "q_bin"])[["tail", "before", "response", "response_minus_before", "Q_chosen"]].mean()
        avg = avg.reset_index()
        for v in ("Q_chosen", "tail", "before", "response", "response_minus_before"):
            out += [dict(table="Q terciles within tail tercile (averaged over tail terciles)", **r) for r in
                    cm.paired_test(avg.assign(signal_=sig), "q_bin", 2, 0, ["signal_"], value=v)]
    return pd.DataFrame(out).rename(columns={"signal_": "signal"})


def quicklook(q5, q3, path):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for i, sig in enumerate(("DA", "ME")):
        a = axs[i, 0]
        g = q5[q5.signal == sig]
        for v, c in (("tail", "tab:red"), ("before", "0.5"), ("response", "k"), ("response_minus_before", "tab:blue")):
            w = g.pivot(index="mouse", columns="tail_bin", values=v)
            m, se, _ = st.mean_sem(w.to_numpy(float))
            a.errorbar(w.columns, m, se, color=c, marker="o", label=v)
        a.set_title(f"{sig}, unrewarded, by tail quintile ({g.mouse.nunique()} mice)", loc="left")
        a.set_xlabel("tail quintile (within mouse)"); a.legend(frameon=False, fontsize=8)
        a = axs[i, 1]
        g = q3[q3.signal == sig]
        for tb, ls in zip(range(3), (":", "--", "-")):
            for v, c in (("response", "k"), ("response_minus_before", "tab:blue")):
                w = g[g.tail_bin == tb].pivot(index="mouse", columns="q_bin", values=v)
                m, se, _ = st.mean_sem(w.to_numpy(float))
                a.errorbar(w.columns + 0.05 * tb, m, se, color=c, ls=ls, marker="o",
                           label=f"{v}, tail tercile {tb}")
        a.set_xlabel("Q_chosen tercile within tail tercile"); a.legend(frameon=False, fontsize=6)
        a.set_title(f"{sig}: by Q within tail tercile", loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    out = cm.out_dir(PANEL)
    d, counts = rows()
    d["tail_bin"] = d.groupby(["region", "subject"])["tail_win"].transform(lambda x: _bin_within(x, 5))
    q5 = summarise(d, ["tail_bin"], None)
    d["tail_bin"] = d.groupby(["region", "subject"])["tail_win"].transform(lambda x: _bin_within(x, 3))
    d["q_bin"] = d.groupby(["region", "subject", "tail_bin"])["Q_chosen"].transform(lambda x: _bin_within(x, 3))
    q3 = summarise(d, ["tail_bin", "q_bin"], None)
    sl = slopes(q5)
    t = tests(q5, q3, sl)
    q5.to_csv(os.path.join(out, "summary_tail_quintiles.csv"), index=False)
    q3.to_csv(os.path.join(out, "summary_tail_by_q.csv"), index=False)
    sl.to_csv(os.path.join(out, "slopes.csv"), index=False)
    t.to_csv(os.path.join(out, "tests.csv"), index=False)
    counts.to_csv(os.path.join(out, "counts.csv"), index=False)
    quicklook(q5, q3, os.path.join(out, "quicklook.png"))
    print(counts.to_string())
    print(q5.groupby(["signal", "tail_bin"])[["tail", "before", "response", "response_minus_before", "trials"]]
          .mean().round(3).to_string())
    print(t.to_string())


if __name__ == "__main__":
    main()
