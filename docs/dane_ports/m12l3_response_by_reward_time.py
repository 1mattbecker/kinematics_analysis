"""M-12 leftovers 3: does the outcome response depend on the time since the last reward?

If value decays with elapsed time, a reward after a long gap meets a lower Q_chosen (larger positive RPE) and an
omission after a long gap a smaller negative RPE: both responses rise with the gap, by the same amount.

Rows: S-4 version 2 ``signals.parquet``, DA lateral NAc and NE PL, sites kept by M-12's site rule, trials ``kept``
(responded, not auto water, not after auto water) with a pre-cue level and an earlier earned reward in the session.

Per trial (from ``trials.parquet``, every trial of the session):

- ``s_lastR``: seconds from the outcome of the most recent earlier *earned* reward to this trial's go cue (auto
  water does not count as a reward; Matt 2026-12-15);
- ``n_back``: trials since that reward (1 = the previous trial was rewarded); no-response trials count.

Tail: the impulse model (free shape, R / U / N; ``m12_response_by_prev.fit_kernels``) is refitted per mouse on
the pre-cue level and held out by session; it predicts each trial's tail at the centre of each outcome window from
the earlier trials' outcomes (``tail_<window>``). ``<window>_tc`` = raw - that tail.

Raw: pre-cue level, response raw, minus the model tail (``_tc``) and minus the measured pre-cue level (``_bs``) by
``s_lastR`` bin, for current rewarded (R) and unrewarded (U) trials; all trials, split by ``n_back``, and split by
Q_chosen tercile (terciles per mouse x current outcome). Cells: mouse means (>= MIN_CELL site-trials), then
mean +- SEM over mice.

Slopes: per mouse x current outcome, within site-session with a linear trial trend, the coefficient of
log(s_lastR): alone; with ``n_back`` dummies; with Q_chosen (the fitted trial-based agent's expectation held
fixed); with both; and Q_chosen x log(s_lastR) (does the Q_chosen slope shrink with the gap?). Also n_back at
fixed time. The Q models drop ``poor_model_fit`` sessions (Q is NaN there). Wilcoxon over mice.

Outputs ``scratch/dane/m12/leftovers3/response_by_reward_time/``.
Run: python docs/dane_ports/m12l3_response_by_reward_time.py [N_JOBS]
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
import m12_response_by_prev as rp  # noqa: E402

OUT = "/root/capsule/scratch/dane/m12/leftovers3/response_by_reward_time"
REGIONS = {"latNAcc": "DA (lateral NAc)", "PL": "NE (PL)"}
WINS = ["early_0_0.5", "data_A", "late_0.5_2", "full_0_2"]
#: s_lastR bin edges (s); the shortest reward-to-go-cue interval is ~4.5 s
BINS = np.array([4.5, 6.5, 8.5, 11, 15, 21, 29, 44, 69, 119])
NB_MAX = 6          # n_back dummies: 1..5, 6+
MIN_CELL = 20       # site-trials per mouse cell
MIN_SLOPE = 200     # site-trials per mouse x current outcome for a slope
CUR = {"R": "#E69F00", "U": "#666666"}
XL = "time since the last earned reward (s)"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def trial_times():
    """Every trial with ``s_lastR`` (last earned reward's outcome -> this go cue), ``n_back``, Q_chosen."""
    T = pd.read_parquet(f"{cm.S4}/trials.parquet",
                        columns=["subject", "ses_idx", "trial", "go_cue", "outcome", "rewarded", "auto_water",
                                 "kept", "Q_chosen"])
    T = T.sort_values(["ses_idx", "trial"]).reset_index(drop=True)
    rew = T.rewarded.to_numpy(bool)
    T["_tw"] = np.where(rew, T.outcome, np.nan)
    T["_iw"] = np.where(rew, T.groupby("ses_idx").cumcount(), np.nan)
    # auto water given without an earned reward on that trial: not a reward for the clock, but flagged
    T["_aw"] = (T.auto_water.to_numpy(bool) & ~rew).astype(int)
    g = T.groupby("ses_idx")
    last_t = g._tw.transform(lambda x: x.shift(1).ffill())
    last_i = g._iw.transform(lambda x: x.shift(1).ffill())
    T["s_lastR"] = T.go_cue - last_t
    T["n_back"] = g.cumcount() - last_i
    cum = g._aw.cumsum() - T._aw                       # unearned auto water before this trial
    at_last = cum.where(rew).groupby(T.ses_idx).transform(lambda x: x.shift(1).ffill())
    T["auto_between"] = (cum - at_last) > 0            # ... since the last earned reward
    return T.drop(columns=["_tw", "_iw", "_aw"])


def sem(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def wil(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return wilcoxon(x).pvalue if len(x) >= 6 and np.any(x != 0) else np.nan


def slopes(d, col):
    """One mouse x current outcome: coefficients within site-session, linear trial trend in every model."""
    d = d[np.isfinite(d[col])]
    out = {}
    if len(d) < MIN_SLOPE:
        return out

    def fit(d, terms):
        codes, uniq = pd.factorize(d.group)
        ng = len(uniq)
        X = cm.demean(np.column_stack(terms + [d.trial.to_numpy(float)]), codes, ng)
        keep = X.std(0) > 1e-9
        y = cm.demean(d[col].to_numpy(float), codes, ng)[:, 0]
        b = np.full(X.shape[1], np.nan)
        b[keep] = cm.lsq(X[:, keep], y)
        return b

    def parts(d):
        logs = np.log(d.s_lastR.to_numpy(float))
        nb = np.minimum(d.n_back.to_numpy(int), NB_MAX)
        nbd = [(nb == k).astype(float) for k in range(2, NB_MAX + 1)]
        return logs, nbd

    logs, nbd = parts(d)
    out["time"] = fit(d, [logs])[0]
    out["time | n_back"] = fit(d, [logs] + nbd)[0]
    b = np.digitize(d.s_lastR.to_numpy(float), BINS[1:-1])
    out["n_back | time"] = fit(d, [d.n_back.clip(upper=10).to_numpy(float)]
                               + [(b == k).astype(float) for k in range(1, len(BINS) - 1)])[0]
    q = d[np.isfinite(d.Q_chosen)]
    if len(q) >= MIN_SLOPE:
        logs, nbd = parts(q)
        Q = q.Q_chosen.to_numpy(float)
        out["time (Q rows)"] = fit(q, [logs])[0]
        out["Q alone"] = fit(q, [Q])[0]
        bq = fit(q, [logs, Q])
        out["time | Q"], out["Q | time"] = bq[0], bq[1]
        out["time | Q, n_back"] = fit(q, [logs, Q] + nbd)[0]
        lc, Qc = logs - logs.mean(), Q - Q.mean()
        out["Q x time"] = fit(q, [lc, Qc, lc * Qc])[2]
    return out


def add_tails(S, T, n_jobs):
    """``tail_<window>`` (held-out impulse-model tail at each window centre) and ``<window>_tc``."""
    st = pd.read_parquet(cm.SITE_TRIALS, columns=["subject", "session", "trial", "region", "site", "pre"])
    st = st[st.region.isin(REGIONS) & np.isfinite(st.pre)].copy()
    sessions = sorted(set(st.session))
    mats = cm.session_events_all(sessions, n_jobs=n_jobs)
    st["group"] = st.site + "|" + st.session
    jobs = []
    for (reg, subj), gg in st.groupby(["region", "subject"]):
        gg = gg.sort_values(["session", "site", "trial"]).reset_index(drop=True)
        jobs.append((reg, subj, gg, cm.stack_rows(gg, mats)))
    with ProcessPoolExecutor(n_jobs) as ex:
        KER = {(r, s_): (k, fo) for r, s_, k, fo, _ in ex.map(rp.fit_kernels, jobs)}
    centres = rp.window_centres()
    tr_out = T.set_index(["ses_idx", "trial"]).outcome
    tail_jobs = []
    for ses in sorted(S.ses_idx.unique()):
        outcome = tr_out.loc[ses].reindex(cm.load_cache(ses)["trial"]).to_numpy(float)
        tail_jobs.append((ses, outcome, {f"{reg}:{w}": centres[reg][w] for reg in REGIONS for w in WINS}))
    with ProcessPoolExecutor(n_jobs) as ex:
        tev = dict(ex.map(rp.tail_events, tail_jobs, chunksize=4))
    out = []
    for (reg, subj), x in S.groupby(["region", "subject"]):
        ker, fold_of = KER[(reg, subj)]
        x = x.copy()
        for w in WINS:
            vals = np.full(len(x), np.nan)
            for ses, ix in x.groupby("ses_idx").indices.items():
                trial_s, Ls, Ln, C, P = tev[ses][f"{reg}:{w}"]
                pos = pd.Series(np.arange(len(trial_s)), index=trial_s).reindex(x.trial.to_numpy()[ix]).to_numpy()
                vals[ix] = cm.fir_block(Ls[pos], C[pos], cm.KNOTS_S, cm.LMAX_S) @ ker[fold_of[ses]]
            x[f"tail_{w}"] = vals
            x[f"{w}_tc"] = x[w] - vals
        out.append(x)
    return pd.concat(out, ignore_index=True)


def main(n_jobs=8):
    os.makedirs(OUT, exist_ok=True)
    counts = []

    def count(reg, step, x):
        counts.append(dict(region=reg, step=step, site_trials=len(x), sessions=x.ses_idx.nunique(),
                           mice=x.subject.nunique(), sites=x.site.nunique()))

    T = trial_times()
    S = pd.read_parquet(f"{cm.S4}/signals.parquet")
    S = S[S.region.isin(REGIONS)]
    st = pd.read_parquet(cm.SITE_TRIALS, columns=["region", "site", "pre"])
    sites = set(st[st.region.isin(REGIONS) & np.isfinite(st.pre)].site)
    steps = [("S-4 signal rows (trials x site)", lambda S: S),
             ("sites kept by M-12's site rule", lambda S: S[S.site.isin(sites)]),
             ("kept (responded, no auto water, not after it)", lambda S: S[S.kept.astype(bool)]),
             ("with a pre-cue level", lambda S: S[np.isfinite(S.baseline_precue)]),
             ("with an earlier earned reward in the session", lambda S: S[np.isfinite(S.s_lastR)])]
    for i, (name, f) in enumerate(steps):
        if i == 3:
            S = S.merge(T[["ses_idx", "trial", "s_lastR", "n_back", "auto_between", "Q_chosen"]],
                        on=["ses_idx", "trial"])
        S = f(S)
        for reg in REGIONS:
            count(reg, name, S[S.region == reg])
    S = add_tails(S, T, n_jobs)
    for reg in REGIONS:
        x = S[S.region == reg]
        count(reg, "  of these, auto water since the last earned reward (kept)", x[x.auto_between])
        count(reg, f"  of these, s_lastR > {BINS[-1]:g} s (in slopes, not in binned cells)", x[x.s_lastR > BINS[-1]])
        count(reg, "  of these, with Q_chosen (poor_model_fit sessions have none; Q models only)",
              x[np.isfinite(x.Q_chosen)])
        count(reg, "  current rewarded", x[x.rewarded.astype(bool)])
        count(reg, "  current unrewarded", x[~x.rewarded.astype(bool)])
    C = pd.DataFrame(counts)
    C.to_csv(f"{OUT}/counts.csv", index=False)
    pd.set_option("display.width", 250)
    print(C.to_string(index=False))

    S["cur"] = np.where(S.rewarded.astype(bool), "R", "U")
    S["group"] = S.site + "|" + S.ses_idx
    S["bin"] = pd.cut(S.s_lastR, BINS, labels=False, include_lowest=True)
    S["nb"] = np.minimum(S.n_back, NB_MAX).astype(int)
    S["pre"] = S.baseline_precue
    S["qt"] = S.groupby(["region", "subject", "cur"]).Q_chosen.transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=False) if x.notna().sum() > 30 else np.nan)
    S.to_parquet(f"{OUT}/rows.parquet")
    centre = np.sqrt(BINS[:-1] * BINS[1:])
    labels = [f"{a:g}-{b:g}" for a, b in zip(BINS[:-1], BINS[1:])]
    cols = ["pre", "Q_chosen"] + [w + sfx for w in WINS for sfx in ("", "_tc", "_bs")] + [f"tail_{w}" for w in WINS]

    # ---- trial counts per bin (unique trials, not site-trials) ----
    U = S.drop_duplicates(["ses_idx", "trial"])
    nt = U.groupby(["cur", "bin"]).size().unstack(0)
    nt.index = labels
    nt.to_csv(f"{OUT}/trials_per_bin.csv")
    print("\nunique trials per s_lastR bin\n", nt.to_string())
    nbt = pd.crosstab(U.nb, U.bin)
    nbt.columns = labels
    nbt.to_csv(f"{OUT}/trials_nback_by_bin.csv")
    print("\nunique trials, n_back (rows, 6 = 6+) x s_lastR bin\n", nbt.to_string())
    print("\nSpearman over unique trials: s_lastR x n_back",
          round(U[["s_lastR", "n_back"]].corr("spearman").iloc[0, 1], 3), "| s_lastR x Q_chosen",
          round(U[["s_lastR", "Q_chosen"]].corr("spearman").iloc[0, 1], 3))

    # ---- raw cells: mouse means, then over mice ----
    def cells(by):
        g = S.dropna(subset=["bin"] + [b for b in by if b == "qt"]).groupby(["region", "subject", "cur"] + by)
        m = g[cols].mean()
        m["n"] = g.size()
        m = m[m.n >= MIN_CELL].reset_index()
        a = m.groupby(["region", "cur"] + by)[cols].agg(["mean", sem])
        a.columns = [f"{c}_{s_}" for c, s_ in a.columns]
        a["mice"] = m.groupby(["region", "cur"] + by).subject.nunique()
        return m, a.reset_index()

    m_all, a_all = cells(["bin"])
    _, a_nb = cells(["nb", "bin"])
    _, a_q = cells(["qt", "bin"])
    m_all.to_csv(f"{OUT}/raw_cells_per_mouse.csv", index=False)
    a_all.to_csv(f"{OUT}/raw_cells_summary.csv", index=False)
    a_nb.to_csv(f"{OUT}/raw_cells_by_nback_summary.csv", index=False)
    a_q.to_csv(f"{OUT}/raw_cells_by_qtercile_summary.csv", index=False)

    # ---- slopes ----
    rows = []
    for (reg, subj, cur), d in S.groupby(["region", "subject", "cur"]):
        for col in cols:
            if col == "Q_chosen" or col.startswith("tail_"):
                continue
            for kind, v in slopes(d, col).items():
                rows.append(dict(region=reg, subject=subj, cur=cur, value=col, kind=kind, slope=v))
    SL = pd.DataFrame(rows)
    SL.to_csv(f"{OUT}/slopes_per_mouse.csv", index=False)
    summ = SL.groupby(["region", "cur", "value", "kind"]).slope.agg(
        mean="mean", mice=lambda x: x.notna().sum(), pos=lambda x: (x > 0).sum(), p=wil).reset_index()
    summ.to_csv(f"{OUT}/slopes_summary.csv", index=False)
    kinds = ["time", "time | n_back", "n_back | time", "time (Q rows)", "time | Q", "time | Q, n_back", "Q alone",
             "Q | time", "Q x time"]
    for reg in REGIONS:
        for w in ("data_A", "early_0_0.5", "late_0.5_2"):
            show = summ[(summ.region == reg) & summ.value.isin(["pre", w, w + "_tc", w + "_bs"])].copy()
            show["txt"] = [f"{r.mean:+.3f} ({int(r.pos)}/{int(r.mice)}, p {r.p:.2g})" for r in show.itertuples()]
            print(f"\n{REGIONS[reg]}, {w}: coefficient (mice positive, Wilcoxon p)")
            print(show.pivot(index=["cur", "value"], columns="kind", values="txt")[kinds].T.to_string())

    # ---- fig 1: counts ----
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    for cur in "RU":
        ax[0].hist(U[U.cur == cur].s_lastR, bins=np.geomspace(4.5, 400, 50), histtype="step", color=CUR[cur],
                   label=f"current {cur} (n={int((U.cur == cur).sum()):,})")
    ax[0].set(xscale="log", xlabel=XL, ylabel="trials")
    ax[0].legend(frameon=False)
    for e in BINS:
        ax[0].axvline(e, color="0.85", lw=0.5, zorder=0)
    frac = (nbt / nbt.sum(0)).T
    bottom = np.zeros(len(frac))
    shades6 = plt.cm.viridis(np.linspace(0, 0.9, NB_MAX))
    for k in range(1, NB_MAX + 1):
        ax[1].bar(range(len(frac)), frac[k], bottom=bottom, color=shades6[k - 1],
                  label=f"{k}{'+' if k == NB_MAX else ''}")
        bottom += frac[k].to_numpy()
    ax[1].set_xticks(range(len(frac)), frac.index, rotation=45, ha="right")
    ax[1].set(xlabel=XL, ylabel="share of trials")
    ax[1].legend(title="trials back", frameon=False, ncol=2, fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
    qm = a_all[a_all.region == "latNAcc"]
    for cur in "RU":
        x = qm[qm.cur == cur]
        ax[2].errorbar(centre[x.bin.astype(int)], x.Q_chosen_mean, x.Q_chosen_sem, color=CUR[cur], marker="o", ms=3,
                       lw=1, label=f"current {cur}")
    ax[2].set(xscale="log", xlabel=XL, ylabel="Q_chosen (trial-based agent)")
    ax[2].legend(frameon=False)
    fig.suptitle("Time since the last earned reward: trials, trials back, and the fitted agent's Q_chosen "
                 "(unique kept trials; Q: mean ± SEM over mice)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_counts.png", bbox_inches="tight")
    plt.close(fig)

    # ---- fig 2: response by time since reward, all trials ----
    for reg, w in (("latNAcc", "data_A"), ("latNAcc", "early_0_0.5"), ("latNAcc", "late_0.5_2"), ("PL", "data_A"),
                   ("PL", "early_0_0.5"), ("PL", "late_0.5_2")):
        fig, ax = plt.subplots(1, 5, figsize=(15, 2.9))
        a = a_all[a_all.region == reg]
        for j, (col, ttl) in enumerate([("pre", "pre-cue level (−1…0 s)"), (f"tail_{w}", "model tail at the window"),
                                        (w, f"response, raw ({w})"), (w + "_tc", "response − model tail"),
                                        (w + "_bs", "response − pre-cue level")]):
            for cur in "RU":
                x = a[a.cur == cur]
                ax[j].errorbar(centre[x.bin.astype(int)], x[col + "_mean"], x[col + "_sem"], color=CUR[cur],
                               marker="o", ms=3, lw=1, label=f"current {cur}")
            ax[j].set(xscale="log", xlabel=XL, title=ttl, ylabel="z")
        ax[1].set_ylim(ax[0].get_ylim())
        ax[0].legend(frameon=False)
        fig.suptitle(f"{REGIONS[reg]}: outcome response by time since the last earned reward "
                     f"(mean ± SEM over mice)", x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(f"{OUT}/fig2_{reg}_{w}.png", bbox_inches="tight")
        plt.close(fig)

    # ---- fig 3 / 4: tail-corrected response at fixed trials back, and at fixed Q_chosen tercile ----
    shades = plt.cm.viridis(np.linspace(0, 0.85, 4))
    fig, ax = plt.subplots(2, 4, figsize=(13, 5.2), sharex=True)
    for jj, (reg, w) in enumerate((("latNAcc", "data_A"), ("PL", "data_A"))):
        for i, cur in enumerate("RU"):
            a = a_nb[(a_nb.region == reg) & (a_nb.mice >= 5) & (a_nb.cur == cur)]
            for k in (1, 2, 3, 4):
                x = a[a.nb == k]
                ax[i, 2 * jj].errorbar(centre[x.bin.astype(int)], x[w + "_tc_mean"], x[w + "_tc_sem"],
                                       color=shades[k - 1], marker="o", ms=3, lw=1, label=f"{k} back")
            ax[i, 2 * jj].set(xscale="log", title=f"{REGIONS[reg]}, current {cur}: by trials back", ylabel="z")
            a = a_q[(a_q.region == reg) & (a_q.mice >= 5) & (a_q.cur == cur)]
            for k, lab in enumerate(("low", "mid", "high")):
                x = a[a.qt == k]
                ax[i, 2 * jj + 1].errorbar(centre[x.bin.astype(int)], x[w + "_tc_mean"], x[w + "_tc_sem"],
                                           color=plt.cm.plasma(0.1 + 0.37 * k), marker="o", ms=3, lw=1,
                                           label=f"{lab} Q_chosen")
            ax[i, 2 * jj + 1].set(xscale="log", title=f"{REGIONS[reg]}, current {cur}: by Q_chosen tercile")
    for a_ in ax[1]:
        a_.set_xlabel(XL)
    ax[0, 0].legend(frameon=False, title="last reward was", fontsize=6)
    ax[0, 1].legend(frameon=False, fontsize=6)
    fig.suptitle("Response − model tail (data_A window) at a fixed number of trials back and at a fixed Q_chosen "
                 "tercile (mean ± SEM over mice, cells with ≥ 5 mice)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_fixed_nback_and_q.png", bbox_inches="tight")
    plt.close(fig)

    # ---- fig 5: slopes per mouse ----
    show_k = ["time", "time | n_back", "time | Q", "time | Q, n_back"]
    fig, ax = plt.subplots(2, 4, figsize=(13, 5), sharey="row")
    for i, reg in enumerate(REGIONS):
        for j, (cur, val) in enumerate([("R", "data_A_tc"), ("U", "data_A_tc"), ("R", "data_A"), ("U", "data_A")]):
            x = SL[(SL.region == reg) & (SL.cur == cur) & (SL.value == val)]
            for k, kind in enumerate(show_k):
                v = x[x.kind == kind].slope.dropna().to_numpy()
                ax[i, j].plot(k + np.linspace(-0.15, 0.15, len(v)), v, "o", ms=3, color=CUR[cur], alpha=0.6)
                ax[i, j].plot([k - 0.25, k + 0.25], [v.mean()] * 2, color="k", lw=1.5)
            ax[i, j].axhline(0, color="0.6", lw=0.5)
            ax[i, j].set_xticks(range(len(show_k)), show_k, rotation=30, ha="right")
            ax[i, j].set_title(f"{reg} {cur}: {'response − model tail' if val.endswith('tc') else 'raw'}")
        ax[i, 0].set_ylabel("slope (z per log s)")
    fig.suptitle("Slope of the outcome response (data_A) on log time since the last earned reward, per mouse "
                 "(bar = mean; R rewarded, U unrewarded; latNAcc = DA, PL = NE)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_slopes.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
