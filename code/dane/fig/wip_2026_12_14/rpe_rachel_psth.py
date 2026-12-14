"""Rachel's RPE PSTH recipe on stage 4's trial set, drawn with and without her baseline subtraction.

Her recipe (``analysis/psth_by_subject_and_group.py`` + ``rachel_analysis_utils.analysis_utils.enrich_df_trials``
+ ``aind_dynamic_foraging_data_utils.enrich_dfs.remove_tonic_df_fip``):

* groups: ``RPE-binned3`` = ``RPE_earned`` cut at fixed edges -1, -2/3, -1/3, 0, 1/3, 2/3, 1 (six bins; the three
  negative ones are unrewarded trials, RPE = -Q_chosen; the three positive ones rewarded, RPE = 1 - Q_chosen);
* aligned to ``choice_time_in_session``, window -1 to 4 s, continuous signal (no cut at the go cue);
* ``data_z_norm``: z-scored signal minus each trial's mean over the 1 s before the go cue;
* a (session, bin) cell needs >= 5 trials; session mean -> site mean -> mean ± SEM over sites.

Here: stage 4's trials and records (``outcome_coding``), DA latNAcc, NE PL, ME bottom camera. Writes
``scratch/dane/rpe_rachel/``.

Run from ``code/dane``:  python -m fig.wip_2026_12_14.rpe_rachel_psth [--from-csv]
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import outcome_coding as oc  # noqa: E402
from shared import stats as st  # noqa: E402
from shared import trial_table as s4  # noqa: E402

SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")   # stored tables; set DANE_SCRATCH to a local copy
OUT = os.path.join(SCRATCH, "rpe_rachel")
EDGES = np.r_[np.arange(-1, 0.99, 1 / 3), 1.001]          # Rachel's bin edges (for drawing; groups: rpe_group)
LABELS = ["-1 to -0.67", "-0.67 to -0.33", "-0.33 to 0", "0 to 0.33", "0.33 to 0.67", "0.67 to 1"]
#: unrewarded bins dark -> light grey as RPE rises to 0; rewarded light -> dark gold as RPE rises
COLORS = ["#2b2b2b", "#6e6e6e", "#b0b0b0", "#ecd28f", "#c9962b", "#7a5400"]
SIG = {"latNAcc": "DA", "PL": "NE", "ME": "ME"}
YLAB = {"latNAcc": "DA (z)", "PL": "NE (z)", "ME": "ME (SD above floor)"}
FS_LAGS = np.round(np.arange(-1.0, 4.0 + 1e-9, 0.05), 3)
MIN_TRIALS = 5


def rpe_group(rpe, rewarded) -> np.ndarray:
    """Six RPE groups, sorted by outcome first: 0-2 unrewarded, 3-5 rewarded, thirds of RPE within the outcome.

    Unrewarded trials have RPE = -Q_chosen in [-1, 0] and rewarded trials RPE = 1 - Q_chosen in [0, 1]. Cutting
    on RPE alone put unrewarded trials with Q_chosen = 0 (RPE exactly 0) into the lowest rewarded group, because
    the computed edge at 0 is -2e-16. Thirds are right-closed with the lowest value included.
    """
    rpe, rewarded = np.asarray(rpe, float), np.asarray(rewarded, bool)
    third = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    un = pd.cut(rpe, third - 1.0, right=True, labels=False, include_lowest=True)
    rw = pd.cut(rpe, third, right=True, labels=False, include_lowest=True)
    return np.where(rewarded, rw + 3, un)


def traces(n_jobs: int = 4) -> pd.DataFrame:
    s = oc.Settings()
    inp = oc.load_inputs(s, oc.DATA_DIR, oc.ME_ROOT, oc.TABLE_DIR)
    d = inp["d"].copy()
    d["bin"] = rpe_group(d["RPE_earned"], d["rewarded"])
    recs = {r["ses_idx"]: r for r in oc.load_records(s, inp["keep"], inp["table"], oc.DATA_DIR, oc.ME_ROOT,
                                                       oc.OUT_DIR, n_jobs)}
    pre_lags = np.round(np.arange(-1.0, -1e-9, 0.05), 3)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for (ses, sig, reg, site, subj), g in d.groupby(["ses_idx", "signal", "region", "site", "subject"]):
            rec = recs.get(ses)
            if rec is None:
                continue
            x = np.asarray(rec["me"], float) if reg == "ME" else rec["z"].get(sig)
            if x is None:
                continue
            g = g.dropna(subset=["bin", "choice_time", "go_cue"])
            inf = np.full(len(g), np.inf)
            mat = s4.peri(x, rec["t0"], rec["fs"], g["choice_time"].to_numpy(float), inf, FS_LAGS)
            pre = np.nanmean(s4.peri(x, rec["t0"], rec["fs"], g["go_cue"].to_numpy(float), inf, pre_lags), 1)
            b = g["bin"].to_numpy(int)
            for k in np.unique(b):
                sel = b == k
                if sel.sum() < MIN_TRIALS:
                    continue
                for kind, m in (("raw", mat[sel]), ("baselined", mat[sel] - pre[sel, None])):
                    rows.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, bin=int(k), kind=kind,
                                     n=int(sel.sum()), trace=np.nanmean(m, 0), pre=np.nanmean(pre[sel])))
    x = pd.DataFrame(rows)
    ses = x[["region", "subject", "site", "ses_idx", "bin", "kind", "n"]].copy()
    ses["trace"] = [np.asarray(v, float) for v in x["trace"]]
    pd.to_pickle(ses, os.path.join(OUT, "session_traces.pkl"))
    keys = ["region", "bin", "kind"]
    site = x.groupby(keys + ["subject", "site"])["trace"].apply(lambda v: np.nanmean(np.stack(v), 0))
    out = [pd.DataFrame(dict(zip(keys + ["subject", "site"], k), lag_s=FS_LAGS, value=v)) for k, v in site.items()]
    pre = x[x["kind"] == "raw"].groupby(["region", "bin", "subject", "site"])["pre"].mean().reset_index()
    n = x[x["kind"] == "raw"].groupby(["region", "bin"]).agg(trials=("n", "sum"), sessions=("ses_idx", "nunique"),
                                                              sites=("site", "nunique")).reset_index()
    return pd.concat(out, ignore_index=True), pre, n


def plot(tr: pd.DataFrame, pre: pd.DataFrame) -> plt.Figure:
    regs = ["latNAcc", "PL", "ME"]
    fig, axs = plt.subplots(3, 3, figsize=(12, 9.5), gridspec_kw=dict(width_ratios=[1, 1, 0.55]))
    for i, reg in enumerate(regs):
        for j, kind in enumerate(("raw", "baselined")):
            a = axs[i, j]
            for k in range(6):
                w = tr[(tr["region"] == reg) & (tr["kind"] == kind) & (tr["bin"] == k)].pivot(
                    index="site", columns="lag_s", values="value")
                if w.empty:
                    continue
                m, se, _ = st.mean_sem(w.to_numpy(float))
                xx = w.columns.to_numpy(float)
                a.plot(xx, m, color=COLORS[k], lw=1.6, label=LABELS[k])
                a.fill_between(xx, m - se, m + se, color=COLORS[k], alpha=0.2, lw=0)
            a.axvline(0, color="k", lw=0.7)
            a.axhline(0, color="0.6", lw=0.6, ls=":")
            a.set_xlim(-1, 4)
            nsite = tr[(tr["region"] == reg)]["site"].nunique()
            what = "no baseline subtraction" if kind == "raw" else "minus 1 s before go cue (Rachel's PSTH)"
            a.set_title(f"{SIG[reg]} ({nsite} sites): {what}", loc="left", fontsize=10)
            a.set_ylabel(YLAB[reg])
            if i == 2:
                a.set_xlabel("time from choice (s)")
        lo = min(axs[i, 0].get_ylim()[0], axs[i, 1].get_ylim()[0])
        hi = max(axs[i, 0].get_ylim()[1], axs[i, 1].get_ylim()[1])
        axs[i, 0].set_ylim(lo, hi)
        axs[i, 1].set_ylim(lo, hi)
        # pre-cue level by bin (what the baseline subtraction removes)
        a = axs[i, 2]
        p = pre[pre["region"] == reg]
        for k in range(6):
            v = p[p["bin"] == k]["pre"].to_numpy(float)
            m, se, _ = st.mean_sem(v[:, None])
            a.bar(k, m[0], yerr=se[0], color=COLORS[k], capsize=2)
        a.axhline(0, color="k", lw=0.5)
        a.set_xticks(range(6), ["-1", "", "", "", "", "1"])
        a.set_xlabel("RPE bin")
        a.set_title("pre-cue level\n(what is subtracted)", loc="left", fontsize=10)
    axs[0, 0].legend(title="RPE bin (− = unrewarded)", frameon=False, fontsize=8, title_fontsize=8, loc="upper right")
    for a in axs.ravel():
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def main(from_csv: bool = False):
    os.makedirs(OUT, exist_ok=True)
    if from_csv:
        tr = pd.read_csv(os.path.join(OUT, "traces.csv"))
        pre = pd.read_csv(os.path.join(OUT, "precue.csv"))
    else:
        tr, pre, n = traces()
        tr.to_csv(os.path.join(OUT, "traces.csv"), index=False)
        pre.to_csv(os.path.join(OUT, "precue.csv"), index=False)
        n.to_csv(os.path.join(OUT, "counts.csv"), index=False)
        print(n.to_string())
    fig = plot(tr, pre)
    fig.savefig(os.path.join(OUT, "rachel_recipe_raw_vs_baselined.png"), dpi=200)


if __name__ == "__main__":
    main(from_csv="--from-csv" in sys.argv)
