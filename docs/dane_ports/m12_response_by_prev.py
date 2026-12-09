"""M-12 leftover 2: does the outcome response depend on the previous trial's outcome, beyond the pre-cue tail?

Rows: S-4 version 2 ``signals.parquet``, DA lateral NAc and NE PL, sites kept by M-12's site rule; trials ``kept``
(responded, not auto water, not after auto water) whose previous trial was responded and not auto water, so both
outcomes are earned reward (R) or no reward (U).

Raw: response in each S-4 window, raw and baseline-subtracted (``_bs`` = minus the measured pre-cue level), by
current x previous outcome; prev R - prev U per site-session (>= 5 trials per cell), site-session -> site -> mouse,
Wilcoxon over mice.

Model: the impulse model (free shape, R / U / N, ``m12_impulse``) is refitted per mouse on the pre-cue level of
every site-trial, held out by session (the impulse model's folds). Its kernels give each trial's predicted tail at
the centre of each outcome window, from the earlier trials' outcomes (``tail_w``), and at the pre-cue window
(``tail_cue``). Then, per mouse within site-session, for current R and current U separately, the prev R coefficient
in: raw ~ prevR; raw - tail_w ~ prevR (the model's tail removed); raw ~ prevR + pre (the measured baseline with a
free weight); _bs ~ prevR.

Outputs ``scratch/dane/m12/leftovers/response_by_prev/``. Run: python docs/dane_ports/m12_response_by_prev.py [N_JOBS]
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m12_leftovers_common as cm  # noqa: E402

OUT = f"{cm.OUT}/response_by_prev"
REGIONS = {"latNAcc": "DA (lateral NAc)", "PL": "NE (PL)"}
WINS = ["early_0_0.5", "rachel_0.33_1", "data_A", "late_0.5_2", "full_0_2"]
MIN_CELL = 5
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def window_centres():
    w = pd.read_csv(f"{cm.S4}/windows.csv")
    fixed = {r.window: (r.start_s + r.end_s) / 2 for r in w[w.group == "all"].itertuples()}
    return {reg: {**fixed, "data_A": float(((w.group == reg) & (w.window == "data_A")).pipe(
        lambda m: (w[m].start_s + w[m].end_s).iloc[0] / 2))} for reg in REGIONS}


def tail_events(args):
    """Event matrices at each window centre (outcome + centre) for one session."""
    ses, outcome, centres = args
    out = {}
    for w, c in centres.items():
        out[w] = cm.events(ses, ref_times=outcome + c)
    return ses, out


def fit_kernels(args):
    """Held-out free-shape kernels per fold for one mouse x region, fitted on the pre-cue level."""
    reg, subj, d, M = args
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = cm.demean(d.pre.to_numpy(float), codes, ng)[:, 0]
    trend = cm.demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    X = cm.demean(cm.fir_block(M["Ls"], M["C"], cm.KNOTS_S, cm.LMAX_S), codes, ng)
    A = np.column_stack([X, trend])
    fold = cm.folds(d.session.to_numpy())
    fold_of = dict(zip(d.session, fold))
    ker = {}
    for f in range(cm.NFOLD):
        tr = fold != f
        if tr.all():
            continue
        ker[f] = cm.lsq(A[tr], y[tr])[:-1]
    full = cm.lsq(A, y)[:-1]
    return reg, subj, ker, fold_of, full


def main(n_jobs=8):
    os.makedirs(OUT, exist_ok=True)
    counts = []
    T = pd.read_parquet(f"{cm.S4}/trials.parquet",
                        columns=["subject", "ses_idx", "trial", "outcome", "responded", "auto_water", "kept",
                                 "rewarded"]).sort_values(["ses_idx", "trial"])
    g = T.groupby("ses_idx")
    T["prev_ok"] = g.responded.shift(1, fill_value=False) & ~g.auto_water.shift(1, fill_value=False).astype(bool)
    T["prev_rewarded"] = g.rewarded.shift(1, fill_value=False).astype(bool)
    S = pd.read_parquet(f"{cm.S4}/signals.parquet")
    S = S[S.region.isin(REGIONS)]
    st = pd.read_parquet(cm.SITE_TRIALS, columns=["subject", "session", "trial", "region", "site", "pre"])
    st = st[st.region.isin(REGIONS) & np.isfinite(st.pre)].copy()
    sites = set(st.site)
    for reg in REGIONS:
        x = S[S.region == reg]
        counts.append((reg, "S-4 signal rows (trials x site)", len(x), x.ses_idx.nunique(), x.subject.nunique(),
                       x.site.nunique()))
    S = S[S.site.isin(sites)].merge(T[["ses_idx", "trial", "outcome", "prev_ok", "prev_rewarded"]],
                                    on=["ses_idx", "trial"])
    for reg in REGIONS:
        x = S[S.region == reg]
        counts.append((reg, "sites kept by M-12's site rule", len(x), x.ses_idx.nunique(), x.subject.nunique(),
                       x.site.nunique()))
    S = S[S.kept.astype(bool)]
    for reg in REGIONS:
        x = S[S.region == reg]
        counts.append((reg, "kept (responded, no auto water, not after it)", len(x), x.ses_idx.nunique(),
                       x.subject.nunique(), x.site.nunique()))
    S = S[S.prev_ok & np.isfinite(S.baseline_precue)]
    for reg in REGIONS:
        x = S[S.region == reg]
        counts.append((reg, "previous trial responded, not auto water; pre-cue level", len(x), x.ses_idx.nunique(),
                       x.subject.nunique(), x.site.nunique()))
    S = S.rename(columns={"ses_idx": "session"})
    S["cur"] = np.where(S.rewarded, "R", "U")
    S["prev"] = np.where(S.prev_rewarded, "R", "U")

    # kernels on the pre-cue level (impulse rows), held out by session
    sessions = sorted(set(st.session))
    mats = cm.session_events_all(sessions, n_jobs=n_jobs)
    st["group"] = st.site + "|" + st.session
    jobs = []
    for (reg, subj), gg in st.groupby(["region", "subject"]):
        gg = gg.sort_values(["session", "site", "trial"]).reset_index(drop=True)
        jobs.append((reg, subj, gg, cm.stack_rows(gg, mats)))
    with ProcessPoolExecutor(n_jobs) as ex:
        kers = list(ex.map(fit_kernels, jobs))
    KER = {(r, s): (k, fo, full) for r, s, k, fo, full in kers}
    kout = pd.DataFrame([dict(region=r, subject=s, type=cm.TYPES[c], lag=cm.KNOTS_S[k],
                              h=full[c * len(cm.KNOTS_S) + k])
                         for (r, s), (_, _, full) in KER.items() for c in range(3) for k in range(len(cm.KNOTS_S))])
    kout.to_csv(f"{OUT}/kernels_full_fit.csv", index=False)

    # predicted tail at each window centre, and at the pre-cue window
    centres = window_centres()
    tr_out = T.set_index(["ses_idx", "trial"]).outcome
    tail_jobs = []
    for ses in sorted(S.session.unique()):
        trials_s = cm.load_cache(ses)["trial"]
        outcome = tr_out.loc[ses].reindex(trials_s).to_numpy(float)
        allc = {f"{reg}:{w}": c for reg in REGIONS for w, c in centres[reg].items()}
        tail_jobs.append((ses, outcome, allc))
    with ProcessPoolExecutor(n_jobs) as ex:
        tev = dict(ex.map(tail_events, tail_jobs, chunksize=4))
    nk = len(cm.KNOTS_S)
    parts = []
    for (reg, subj), x in S.groupby(["region", "subject"]):
        ker, fold_of, _ = KER[(reg, subj)]
        x = x.copy()
        for w in WINS:
            vals = np.full(len(x), np.nan)
            for ses, ix in x.groupby("session").indices.items():
                trial_s, Ls, Ln, C, P = tev[ses][f"{reg}:{w}"]
                pos = pd.Series(np.arange(len(trial_s)), index=trial_s).reindex(x.trial.to_numpy()[ix]).to_numpy()
                Xw = cm.fir_block(Ls[pos], C[pos], cm.KNOTS_S, cm.LMAX_S)
                vals[ix] = Xw @ ker[fold_of[ses]]
            x[f"tail_{w}"] = vals
        vals = np.full(len(x), np.nan)
        for ses, ix in x.groupby("session").indices.items():
            trial_s, Ls, Ln, C, P = mats[ses]
            pos = pd.Series(np.arange(len(trial_s)), index=trial_s).reindex(x.trial.to_numpy()[ix]).to_numpy()
            vals[ix] = cm.fir_block(Ls[pos], C[pos], cm.KNOTS_S, cm.LMAX_S) @ ker[fold_of[ses]]
        x["tail_cue"] = vals
        parts.append(x)
    S = pd.concat(parts, ignore_index=True)
    for w in WINS:
        S[f"{w}_tc"] = S[w] - S[f"tail_{w}"]           # raw minus the model's tail at the window
    S.to_parquet(f"{OUT}/rows.parquet")
    counts = pd.DataFrame(counts, columns=["region", "step", "rows", "sessions", "mice", "sites"])
    for reg in REGIONS:
        x = S[S.region == reg]
        for cur in ("R", "U"):
            for prev in ("R", "U"):
                y = x[(x.cur == cur) & (x.prev == prev)]
                counts.loc[len(counts)] = (reg, f"  current {cur}, previous {prev}", len(y), y.session.nunique(),
                                           y.subject.nunique(), y.site.nunique())
    counts.to_csv(f"{OUT}/counts.csv", index=False)
    pd.set_option("display.width", 250)
    print(counts.to_string(index=False))
    analyse(S)


def mouse_diff(S, col):
    """prev R - prev U of ``col`` per current outcome: site-session -> site -> mouse."""
    m = S.groupby(["region", "subject", "site", "session", "cur", "prev"])[col].agg(["mean", "size"]).reset_index()
    m = m[m["size"] >= MIN_CELL]
    w = m.pivot_table(index=["region", "subject", "site", "session", "cur"], columns="prev", values="mean").dropna()
    w["d"] = w["R"] - w["U"]
    w = w.reset_index()
    return (w.groupby(["region", "subject", "site", "cur"]).d.mean().reset_index()
            .groupby(["region", "subject", "cur"]).d.mean().reset_index())


def mouse_cells(S, col):
    m = S.groupby(["region", "subject", "site", "session", "cur", "prev"])[col].agg(["mean", "size"]).reset_index()
    m = m[m["size"] >= MIN_CELL]
    return (m.groupby(["region", "subject", "site", "cur", "prev"])["mean"].mean().reset_index()
            .groupby(["region", "subject", "cur", "prev"])["mean"].mean().reset_index())


def regress(S, w):
    """Per mouse x current outcome, within site-session: prev R coefficient in four models."""
    rows = []
    for (reg, subj, cur), g in S.groupby(["region", "subject", "cur"]):
        g = g[np.isfinite(g[w]) & np.isfinite(g[f"tail_{w}"])]
        if len(g) < 50:
            continue
        codes, uniq = pd.factorize(g.site + "|" + g.session)
        ng = len(uniq)
        dm = lambda v: cm.demean(np.asarray(v, float), codes, ng)  # noqa: E731
        pr = dm(g.prev_rewarded.astype(float))[:, 0]
        pre = dm(g.baseline_precue)[:, 0]
        r = dict(region=reg, subject=subj, cur=cur, window=w, n=len(g))
        for name, y, X in (("raw", g[w], [pr]), ("raw - model tail", g[f"{w}_tc"], [pr]),
                           ("raw ~ prevR + pre", g[w], [pr, pre]), ("bs", g[f"{w}_bs"], [pr]),
                           ("model tail at window", g[f"tail_{w}"], [pr]), ("pre", g.baseline_precue, [pr]),
                           ("model tail at cue", g.tail_cue, [pr])):
            b = np.linalg.lstsq(np.column_stack(X), dm(y)[:, 0], rcond=None)[0]
            r[name] = b[0]
            if name == "raw ~ prevR + pre":
                r["pre weight"] = b[1]
        rows.append(r)
    return pd.DataFrame(rows)


def analyse(S):
    pd.set_option("display.width", 250)
    # raw cell means and differences
    cells, diffs = [], []
    for w in WINS:
        for kind, col in (("raw", w), ("bs", f"{w}_bs"), ("raw - model tail", f"{w}_tc")):
            c = mouse_cells(S, col)
            c["window"], c["kind"] = w, kind
            cells.append(c)
            d = mouse_diff(S, col)
            d["window"], d["kind"] = w, kind
            diffs.append(d)
    for col, kind in (("baseline_precue", "pre-cue level"), ("tail_cue", "model tail at cue")):
        d = mouse_diff(S, col)
        d["window"], d["kind"] = "-", kind
        diffs.append(d)
    for w in WINS:
        d = mouse_diff(S, f"tail_{w}")
        d["window"], d["kind"] = w, "model tail at window"
        diffs.append(d)
    cells = pd.concat(cells)
    diffs = pd.concat(diffs)
    cells.to_csv(f"{OUT}/cells_per_mouse.csv", index=False)
    diffs.to_csv(f"{OUT}/prev_diff_per_mouse.csv", index=False)
    ds = diffs.groupby(["region", "window", "kind", "cur"]).d.agg(
        mean="mean", mice="size", pos=lambda v: int((v > 0).sum()),
        p=lambda v: wilcoxon(v).pvalue if len(v) > 1 and np.any(v != 0) else np.nan).reset_index()
    ds.to_csv(f"{OUT}/prev_diff_summary.csv", index=False)
    print("\n== prev R - prev U (mouse mean), by current outcome ==")
    print(ds.round(4).to_string(index=False))
    cs = cells.groupby(["region", "window", "kind", "cur", "prev"])["mean"].mean().unstack("prev").reset_index()
    cs.to_csv(f"{OUT}/cells_summary.csv", index=False)
    # regressions
    R = pd.concat([regress(S, w) for w in WINS], ignore_index=True)
    R.to_csv(f"{OUT}/regress_per_mouse.csv", index=False)
    cols = ["raw", "bs", "raw - model tail", "raw ~ prevR + pre", "pre weight", "pre", "model tail at cue",
            "model tail at window"]
    rows = []
    for (reg, w, cur), g in R.groupby(["region", "window", "cur"]):
        r = dict(region=reg, window=w, cur=cur, mice=len(g))
        for c in cols:
            r[c] = g[c].mean()
            if c != "pre weight":
                r[f"{c} pos"] = int((g[c] > 0).sum())
                r[f"{c} p"] = wilcoxon(g[c]).pvalue
        rows.append(r)
    RS = pd.DataFrame(rows)
    RS.to_csv(f"{OUT}/regress_summary.csv", index=False)
    print("\n== prev R coefficient (within site-session), mean over mice ==")
    print(RS[["region", "window", "cur", "mice"] + [c for c in RS.columns if c in cols or c.endswith(" p")]]
          .round(4).to_string(index=False))
    figures(cells, diffs, R)


def figures(cells, diffs, R):
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
    for i, reg in enumerate(REGIONS):
        for j, kind in enumerate(("raw", "bs", "raw - model tail")):
            a = ax[i, j]
            for k, w in enumerate(WINS):
                for cur, mk in (("R", "o"), ("U", "s")):
                    d = diffs[(diffs.region == reg) & (diffs.kind == kind) & (diffs.window == w) & (diffs.cur == cur)]
                    xpos = k + (-0.15 if cur == "R" else 0.15)
                    a.scatter(np.full(len(d), xpos) + np.random.default_rng(k).uniform(-.05, .05, len(d)), d.d,
                              s=6, color=cm.TCOL[cur], alpha=0.6)
                    a.errorbar(xpos, d.d.mean(), d.d.sem(), color="k", marker=mk, ms=4, capsize=2)
            a.axhline(0, color="k", lw=0.5)
            a.set_xticks(range(len(WINS)))
            a.set_xticklabels([w.replace("_", "\n", 1) for w in WINS], fontsize=6)
            a.set_title(f"{REGIONS[reg]}: {kind}", fontsize=8)
            if j == 0:
                a.set_ylabel("prev rewarded − prev unrewarded (z)")
        # pre-cue level and model tail differences as reference lines
        for cur, ls in (("R", "-"), ("U", "--")):
            d = diffs[(diffs.region == reg) & (diffs.kind == "pre-cue level") & (diffs.cur == cur)].d.mean()
            ax[i, 0].axhline(d, color=cm.TCOL[cur], ls=ls, lw=0.8)
    fig.suptitle("1. Outcome response, previous rewarded − previous unrewarded, per mouse (orange: current "
                 "rewarded, grey: current unrewarded; mean ± SEM over mice).\nLeft: raw window; middle: minus the "
                 "measured pre-cue level (S-4 standard); right: minus the impulse model's held-out tail at the "
                 "window. Lines on the left: the pre-cue level's own difference.", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_prev_diff.png")
    plt.close(fig)

    # fig2 cell means, early window and rachel window
    fig, ax = plt.subplots(2, 4, figsize=(13, 6))
    for i, reg in enumerate(REGIONS):
        for j, (w, kind) in enumerate((("early_0_0.5", "raw"), ("early_0_0.5", "bs"), ("data_A", "raw"),
                                       ("data_A", "bs"))):
            a = ax[i, j]
            c = cells[(cells.region == reg) & (cells.window == w) & (cells.kind == kind)]
            for cur in ("R", "U"):
                for subj, g in c[c.cur == cur].groupby("subject"):
                    g = g.set_index("prev").reindex(["U", "R"])
                    a.plot([0, 1], g["mean"], color=cm.TCOL[cur], lw=0.4, alpha=0.5)
                m = c[c.cur == cur].groupby("prev")["mean"].agg(["mean", "sem"]).reindex(["U", "R"])
                a.errorbar([0, 1], m["mean"], m["sem"], color=cm.TCOL[cur], marker="o", lw=2, capsize=2,
                           label=f"current {'rewarded' if cur == 'R' else 'unrewarded'}")
            a.set_xticks([0, 1])
            a.set_xticklabels(["prev unrewarded", "prev rewarded"])
            a.set_title(f"{REGIONS[reg]}: {w} {kind}", fontsize=8)
            if j == 0:
                a.set_ylabel("response (z)")
        ax[i, 0].legend(fontsize=6, frameon=False)
    fig.suptitle("2. Outcome response by current and previous outcome (mice thin, mean ± SEM)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_cells.png")
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
