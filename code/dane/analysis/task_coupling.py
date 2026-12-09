"""
Do the amplitude and timing of DA and NE responses co-vary from trial to trial, and how much of
that does behaviour account for? (M-7, the step after the ``fip_15`` port; Matt 2026-12-09.)

Builds on :mod:`analysis.task_responses` (same pair rule, S-4 table, window values minus the
pre-cue baseline, go-cue peak latency with the same threshold rules).

1. What the go-cue latency measures. Per signal (DA latNAcc, NE PL) and outcome: latency vs RT
   (go cue -> choice lick), the per-session OLS slope of latency on RT (trials with RT <
   ``SLOPE_MAX_RT``; ~1 = locked to the choice lick, ~0 = locked to the go cue), whether the
   maximum falls before or after the choice lick, and a second latency measured from the choice
   lick (peak in ``CHOICE_LAT_WIN`` after it, same rules).
2. Raw coupling. DA-NE Pearson r of the window values (``WINDOWS``) and Spearman rho of the two
   latencies, all trials and within outcome, per session -> animal mean -> Wilcoxon over animals.
3. Given behaviour. The same per-session coefficients as partial correlations (residuals of OLS
   on the covariates, on ranks for the latencies) for each covariate set in ``COV_SETS``: RT, the
   window's lick count, the window's bottom-camera ME (sessions with usable ME only), the three
   together, RPE (within outcome; = -Q_chosen there), and all four. Every partial is compared with
   the raw coefficient on the same trials.

Trials: S-4 ``kept`` trials of the pair sessions. A latency counts if its peak minus the pre-cue
baseline is >= ``MIN_PEAK_Z`` and not on the search window's first or last sample; the coupling
of a latency pair needs both signals to pass.
"""

import argparse
import os
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis import task_responses as tr
from shared import config as cfg
from shared import stats as st
from shared.selection import session_table_from_asset

__all__ = ["WINDOWS", "CHOICE_LAT_WIN", "SLOPE_MAX_RT", "COV_SETS", "load_pair_trials",
           "valid_latency", "latency_vs_rt", "coupling", "summarize", "main"]

#: outcome windows (S-4 names); the first is the headline
WINDOWS = ["rachel_0.33_1", "early_0_0.5", "late_0.5_2", "full_0_2"]
#: peak search after the choice lick, s (end excluded)
CHOICE_LAT_WIN = (0.0, 1.5)
#: per-session slope of latency on RT uses trials with RT below this, s
SLOPE_MAX_RT = 1.0
MIN_N = 11
SIGS = {"da": "DA latNAcc", "ne": "NE PL"}
LATS = {"cue": "latency from go cue", "choice": "latency from choice lick"}
#: lick count and ME window used as covariates of the latencies (the go-cue search window,
#: 0-1.5 s after the cue, is about -0.16 to 1.34 s from the choice lick)
LAT_COV_WINDOW = "full_0_2"
#: covariate sets (names of generic covariates; resolved per measure by :func:`_covariates`)
COV_SETS = {"rt": ["rt"], "licks": ["licks"], "me": ["me"], "behaviour": ["rt", "licks", "me"],
            "rpe": ["rpe"], "all": ["rt", "licks", "me", "rpe"],
            "outcome": ["outcome"], "outcome_behaviour": ["outcome", "rt", "licks", "me"]}
#: sets used only within outcome (RPE) or only across all trials (outcome as a covariate)
WITHIN_ONLY = ("rpe", "all")
TOTAL_ONLY = ("outcome", "outcome_behaviour")
#: a rewarded-trial DA go-cue peak less than this after the choice lick is counted in the
#: cue mode (the trough of the bimodal peak-minus-choice histogram), s
CUE_MODE_CUT = 0.15
SPLITS = ("total", "rewarded", "unrewarded")
OUT_COLOR = {"rewarded": "#E69F00", "unrewarded": "0.45"}


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def load_pair_trials(data_dir, table_dir=tr.TABLE_DIR, subjects=None, n_jobs=tr.N_JOBS, log=None):
    """One row per kept trial of every pair session: behaviour, DA/NE window values (``_bs``),
    bottom-camera ME window values (raw), go-cue and choice-lick peak latencies."""
    from shared import trial_table as s4
    log = [] if log is None else log
    table = pd.concat([session_table_from_asset(r) for r in tr._roots(data_dir)], ignore_index=True)
    kept_pairs, animals = tr.select_pairs(table, subjects, log=log)
    roles = {s: (cfg.fip_key(d), cfg.fip_key(n)) for s, d, n in
             zip(kept_pairs["ses_idx"], kept_pairs["da"], kept_pairs["ne"])}
    trials, signals = s4.load(table_dir)
    trials = trials.rename(columns={"ses_idx": "session"})
    signals = signals.rename(columns={"ses_idx": "session"})
    trials["subject"] = trials["subject"].astype(str)
    t = trials[trials["session"].isin(roles)]
    log.append(("pair sessions: S-4 trials", len(t), t["subject"].nunique()))
    t = t[t["kept"]].sort_values(["session", "trial"]).copy()
    log.append(("  kept (responded, no auto water, not the trial after it)", len(t), t["subject"].nunique()))

    rows = table[table["ses_idx"].isin(roles)][["ses_idx", "subject_id", "channel"]]
    grid = tr._load_grid(rows, data_dir, n_jobs)
    cue_lags = np.arange(tr.LATENCY_WIN[0], tr.LATENCY_WIN[1] - 1e-9, 1 / tr.FS)
    ch_lags = np.arange(CHOICE_LAT_WIN[0], CHOICE_LAT_WIN[1] - 1e-9, 1 / tr.FS)
    vcols = ["baseline_precue"] + [f"{w}_bs" for w in WINDOWS]
    me = signals[signals["signal"] == "ME_bottom"].set_index(["session", "trial"])[WINDOWS + ["baseline_precue"]]
    me.columns = [f"me_{c}" for c in WINDOWS] + ["me_pre"]
    per = []
    for ses, (da, ne) in sorted(roles.items()):
        g = t[t["session"] == ses].copy()
        rec = grid[ses]
        for sig, ch in (("da", da), ("ne", ne)):
            v = signals[(signals["session"] == ses) & (signals["signal"] == ch)].set_index("trial")[vcols]
            v.columns = [f"{sig}_pre"] + [f"{sig}_{w}" for w in WINDOWS]
            g = g.merge(v, left_on="trial", right_index=True, how="left")
            x = np.asarray(rec["z"][ch], float)
            for lat, times, lags in (("cue", g["go_cue"], cue_lags), ("choice", g["choice_time"], ch_lags)):
                C = s4.peri(x, rec["t0"], rec["fs"], times.to_numpy(), g["next_cue"].to_numpy(), lags)
                lt, pk, edge = tr.peak_latency(C, lags)
                g[f"{sig}_lat_{lat}"] = lt
                g[f"{sig}_ok_{lat}"] = np.isfinite(lt) & ~edge & (pk - g[f"{sig}_pre"].to_numpy() >= tr.MIN_PEAK_Z)
        per.append(g)
    out = pd.concat(per, ignore_index=True)
    out = out.merge(me, left_on=["session", "trial"], right_index=True, how="left")
    out["me_usable"] = out["me_bottom_ok"].fillna(False).astype(bool) & out[f"me_{WINDOWS[0]}"].notna()
    return out, animals


# --------------------------------------------------------------------------------------
# step 1: what the latency measures
# --------------------------------------------------------------------------------------
def _slope(x, y):
    if len(x) < MIN_N or np.ptp(x) == 0:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def latency_vs_rt(T):
    """Per session x signal x outcome: n trials with a latency, OLS slope of the go-cue latency
    on RT (RT < ``SLOPE_MAX_RT``), Spearman rho, share of the maximum before the choice lick,
    median latencies (from cue and from the choice lick)."""
    rows = []
    for (subj, ses), g in T.groupby(["subject", "session"]):
        for sig in SIGS:
            for out, m in (("rewarded", g["rewarded"]), ("unrewarded", ~g["rewarded"])):
                d = g[m & g[f"{sig}_ok_cue"]]
                s = d[d["rt"] < SLOPE_MAX_RT]
                dc = g[m & g[f"{sig}_ok_choice"]]
                rows.append(dict(
                    subject=subj, session=ses, sig=sig, outcome=out, n_trials=int(m.sum()),
                    n_cue=len(d), n_slope=len(s), n_choice=len(dc),
                    slope=_slope(s["rt"].to_numpy(), s[f"{sig}_lat_cue"].to_numpy()),
                    rho=(stats.spearmanr(s["rt"], s[f"{sig}_lat_cue"])[0] if len(s) >= MIN_N else np.nan),
                    before_choice=(d[f"{sig}_lat_cue"] < d["rt"]).mean() if len(d) else np.nan,
                    cue_mode=(d[f"{sig}_lat_cue"] - d["rt"] < CUE_MODE_CUT).mean() if len(d) else np.nan,
                    med_lat_cue=d[f"{sig}_lat_cue"].median(), med_rt=d["rt"].median(),
                    med_lat_from_choice=(d[f"{sig}_lat_cue"] - d["rt"]).median(),
                    med_lat_choice=dc[f"{sig}_lat_choice"].median()))
    return pd.DataFrame(rows)


def latency_vs_rt_animals(S):
    """Animal means of :func:`latency_vs_rt` columns per signal x outcome, with Wilcoxon of the
    slope against 0 and against 1."""
    cols = ["slope", "rho", "before_choice", "cue_mode", "med_lat_cue", "med_rt", "med_lat_from_choice", "med_lat_choice"]
    A = S.groupby(["sig", "outcome", "subject"])[cols].mean().reset_index()
    rows = []
    for (sig, out), g in A.groupby(["sig", "outcome"]):
        r = dict(sig=sig, outcome=out, n_animals=len(g), n_sessions=int(S[(S.sig == sig) & (S.outcome == out)]["slope"].notna().sum()))
        for c in cols:
            v = g[c].dropna()
            r[c] = v.mean()
            r[f"{c}_sem"] = v.std(ddof=1) / np.sqrt(len(v))
        v = g["slope"].dropna()
        r["slope_p_vs0"] = stats.wilcoxon(v).pvalue
        r["slope_p_vs1"] = stats.wilcoxon(v - 1).pvalue
        r["slope_animals_gt_0.5"] = f"{int((v > 0.5).sum())}/{len(v)}"
        rows.append(r)
    return A, pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# steps 2-3: raw and partial coupling
# --------------------------------------------------------------------------------------
def _measures():
    """(name, x column, y column, rank, lick column, ME column, validity columns)."""
    m = [(f"size_{w}", f"da_{w}", f"ne_{w}", False, f"licks_{w}", f"me_{w}", []) for w in WINDOWS]
    for lat in LATS:
        m.append((f"lat_{lat}", f"da_lat_{lat}", f"ne_lat_{lat}", True, f"licks_{LAT_COV_WINDOW}",
                  f"me_{LAT_COV_WINDOW}", [f"da_ok_{lat}", f"ne_ok_{lat}"]))
    return m


def _resid(y, X):
    X1 = np.column_stack([np.ones(len(y)), X]) if X.shape[1] else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return y - X1 @ beta


def _pcorr(d, a, b, covs, rank):
    """(raw r, partial r, n) on the complete rows of ``d``; ranks first if ``rank``."""
    cols = [a, b] + covs
    d = d[cols].dropna()
    if len(d) < MIN_N + len(covs):
        return np.nan, np.nan, len(d)
    if rank:
        d = d.rank()
    x, y = d[a].to_numpy(float), d[b].to_numpy(float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, len(d)
    raw = np.corrcoef(x, y)[0, 1]
    if not covs:
        return raw, raw, len(d)
    X = d[covs].to_numpy(float)
    rx, ry = _resid(x, X), _resid(y, X)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return raw, np.nan, len(d)
    return raw, float(np.corrcoef(rx, ry)[0, 1]), len(d)


def coupling(T):
    """Per session x measure x split x covariate set: raw and partial coefficient on the same
    trials (``none`` = raw on every valid trial)."""
    rows = []
    T = T.assign(rew=T["rewarded"].astype(float))
    for (subj, ses), g in T.groupby(["subject", "session"]):
        for name, a, b, rank, lick, me, ok in _measures():
            gv = g[g[ok].all(axis=1)] if ok else g
            for split, gg in zip(SPLITS, (gv, gv[gv["rewarded"]], gv[~gv["rewarded"]])):
                cov_of = {"rt": "rt", "licks": lick, "me": me, "rpe": "RPE_earned", "outcome": "rew"}
                sets = {"none": []} | {k: [cov_of[c] for c in v] for k, v in COV_SETS.items()}
                for cs, covs in sets.items():
                    if (cs in WITHIN_ONLY and split == "total") or (cs in TOTAL_ONLY and split != "total"):
                        continue      # RPE within outcome only; outcome across all trials only
                    d = gg[gg["me_usable"]] if me in covs else gg
                    raw, part, n = _pcorr(d, a, b, covs, rank)
                    rows.append(dict(subject=subj, session=ses, measure=name, split=split,
                                     covset=cs, raw=raw, partial=part, n=n))
    return pd.DataFrame(rows)


def summarize(C):
    """Animal means of raw and partial per measure x split x covariate set; Wilcoxon over
    animals; share remaining (partial / raw mean); animals with partial > 0."""
    A = C.dropna(subset=["partial"]).groupby(["measure", "split", "covset", "subject"])[
        ["raw", "partial", "n"]].agg({"raw": "mean", "partial": "mean", "n": "sum"}).reset_index()
    nses = C.dropna(subset=["partial"]).groupby(["measure", "split", "covset"])["session"].nunique()
    rows = []
    for key, g in A.groupby(["measure", "split", "covset"]):
        mr, pr, n = st.wilcoxon_animals(g["raw"])
        mp, pp, _ = st.wilcoxon_animals(g["partial"])
        diff = g["partial"] - g["raw"]
        pd_ = stats.wilcoxon(diff).pvalue if len(diff) > 1 and np.any(diff != 0) else np.nan
        rows.append(dict(measure=key[0], split=key[1], covset=key[2], n_animals=n,
                         n_sessions=int(nses[key]), n_trials=int(g["n"].sum()),
                         raw=mr, raw_p=pr, partial=mp, partial_p=pp,
                         remaining=mp / mr if mr else np.nan, p_change=pd_,
                         animals_partial_pos=f"{int((g['partial'] > 0).sum())}/{n}",
                         animals_raw_pos=f"{int((g['raw'] > 0).sum())}/{n}"))
    return A, pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def _ax(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig_latency_vs_rt(T, A_lat, path):
    """Rows DA, NE. Columns: 2-D histogram of go-cue latency vs RT (rewarded, unrewarded);
    per-animal slope by outcome; histograms of the latency from the choice lick (go-cue peak
    minus RT, and the choice-lick latency)."""
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.2), gridspec_kw=dict(width_ratios=[1, 1, 0.55, 1, 1]))
    rt_bins = np.arange(0, 1.0 + 1e-9, 0.05)
    lat_bins = np.arange(0, 1.5 + 1e-9, 0.05)
    for i, sig in enumerate(SIGS):
        for j, out in enumerate(("rewarded", "unrewarded")):
            ax = axes[i, j]
            d = T[(T["rewarded"] == (out == "rewarded")) & T[f"{sig}_ok_cue"]]
            h, _, _ = np.histogram2d(d["rt"], d[f"{sig}_lat_cue"], [rt_bins, lat_bins])
            h = h / np.maximum(h.sum(1, keepdims=True), 1)       # each RT column sums to 1
            ax.pcolormesh(rt_bins, lat_bins, h.T, cmap="Greys", vmin=0, vmax=np.nanpercentile(h, 99))
            ax.plot([0, 1], [0, 1], color="C3", lw=1, ls="--", label="latency = RT")
            mid = (rt_bins[:-1] + rt_bins[1:]) / 2
            med = d.groupby(pd.cut(d["rt"], rt_bins), observed=False)[f"{sig}_lat_cue"].median().to_numpy()
            nn = d.groupby(pd.cut(d["rt"], rt_bins), observed=False).size().to_numpy()
            ax.plot(mid[nn >= 50], med[nn >= 50], color=OUT_COLOR[out], lw=2, label="median (bins ≥ 50 trials)")
            ax.set(xlim=(0, 1), ylim=(0, 1.5), xlabel="RT, go cue → choice lick (s)",
                   ylabel="peak latency from go cue (s)",
                   title=f"{SIGS[sig]}, {out}\n{len(d)} trials, {d['subject'].nunique()} mice "
                         f"(column-normalised)")
            if i == 0 and j == 0:
                ax.legend(fontsize=7, loc="upper left", frameon=False)
            _ax(ax)
        ax = axes[i, 2]
        g = A_lat[A_lat["sig"] == sig]
        for k, out in enumerate(("rewarded", "unrewarded")):
            v = g[g["outcome"] == out]["slope"].to_numpy()
            ax.scatter(np.full(len(v), k) + np.linspace(-0.12, 0.12, len(v)), v, color=OUT_COLOR[out], s=18)
            ax.errorbar(k + 0.3, np.nanmean(v), np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum()),
                        fmt="o", color="k", ms=4)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axhline(1, color="C3", lw=0.8, ls="--")
        ax.set(xticks=[0, 1], xticklabels=["rew", "unrew"], xlim=(-0.5, 1.6),
               ylabel=f"slope of latency on RT (RT < {SLOPE_MAX_RT:g} s)", title="per mouse\n(mean of sessions)")
        _ax(ax)
        ax = axes[i, 3]
        b = np.arange(-1.0, 1.5 + 1e-9, 0.05)
        for out in ("rewarded", "unrewarded"):
            d = T[(T["rewarded"] == (out == "rewarded")) & T[f"{sig}_ok_cue"]]
            ax.hist(d[f"{sig}_lat_cue"] - d["rt"], b, density=True, histtype="step", color=OUT_COLOR[out],
                    lw=1.5, label=f"{out} ({(d[f'{sig}_lat_cue'] < d['rt']).mean():.0%} before lick)")
        ax.axvline(0, color="C3", lw=0.8, ls="--")
        ax.set(xlabel="go-cue peak time − choice lick (s)", ylabel="density",
               title=f"{SIGS[sig]}: go-cue peak − choice lick")
        ax.legend(fontsize=7, frameon=False)
        _ax(ax)
        ax = axes[i, 4]
        b = np.arange(0, 1.5 + 1e-9, 0.05)
        for out in ("rewarded", "unrewarded"):
            m = T["rewarded"] == (out == "rewarded")
            d = T[m & T[f"{sig}_ok_choice"]]
            ax.hist(d[f"{sig}_lat_choice"], b, density=True, histtype="step", color=OUT_COLOR[out], lw=1.5,
                    label=f"{out} ({len(d) / m.sum():.0%} of trials pass)")
        ax.set(xlabel=f"peak latency from choice lick (s; search {CHOICE_LAT_WIN[0]:g}–{CHOICE_LAT_WIN[1]:g})",
               ylabel="density", title=f"{SIGS[sig]}: latency from choice lick")
        ax.legend(fontsize=7, frameon=False)
        _ax(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


PANEL_MEASURES = [("size_rachel_0.33_1", "size r, Rachel 0.33–1 s"), ("lat_cue", "latency ρ, from go cue"),
                  ("lat_choice", "latency ρ, from choice lick")]
COV_LABEL = {"rt": "RT", "licks": "licks", "me": "ME", "behaviour": "RT+licks+ME", "rpe": "RPE",
             "all": "all four", "outcome": "outcome", "outcome_behaviour": "outcome+\nRT+licks+ME"}


def fig_partial(A, path, measures=PANEL_MEASURES):
    """Rows = measures, columns = splits; per covariate set a raw (open) and partial (filled)
    dot per mouse on the same trials, joined by a line; black = mean over mice."""
    fig, axes = plt.subplots(len(measures), 3, figsize=(16, 3.6 * len(measures)), squeeze=False)
    for i, (m, mlabel) in enumerate(measures):
        for j, split in enumerate(SPLITS):
            ax = axes[i, j]
            sets = [c for c in COV_SETS if not ((c in WITHIN_ONLY and split == "total")
                                               or (c in TOTAL_ONLY and split != "total"))]
            for k, cs in enumerate(sets):
                g = A[(A["measure"] == m) & (A["split"] == split) & (A["covset"] == cs)]
                x0, x1 = 3 * k, 3 * k + 1
                for _, r in g.iterrows():
                    ax.plot([x0, x1], [r["raw"], r["partial"]], color="0.75", lw=0.7)
                ax.scatter(np.full(len(g), x0), g["raw"], facecolors="none", edgecolors="0.4", s=14)
                ax.scatter(np.full(len(g), x1), g["partial"], color="0.4", s=14)
                ax.plot([x0, x1], [g["raw"].mean(), g["partial"].mean()], color="k", lw=2, marker="o", ms=4)
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_xticks([3 * k + 0.5 for k in range(len(sets))])
            ax.set_xticklabels([COV_LABEL[c] for c in sets], fontsize=8)
            ax.set(title=f"{mlabel}, {split}", ylabel="r (open: raw, filled: partial)" if j == 0 else "")
            _ax(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def count_table(T, log):
    """N at every filter of this analysis (sessions, mice, trials)."""
    rows = [dict(step=s, n=n, mice=a) for s, n, a in log]

    def add(step, d):
        rows.append(dict(step=step, n=len(d), mice=d["subject"].nunique(), sessions=d["session"].nunique()))
    add("kept trials, pair sessions", T)
    for out in ("rewarded", "unrewarded"):
        add(f"  {out}", T[T["rewarded"] == (out == "rewarded")])
    for sig in SIGS:
        for lat in LATS:
            add(f"  {sig} latency valid, from {lat}", T[T[f"{sig}_ok_{lat}"]])
        add(f"  {sig} go-cue latency valid and RT < {SLOPE_MAX_RT:g} s (slope fits)",
            T[T[f"{sig}_ok_cue"] & (T["rt"] < SLOPE_MAX_RT)])
    for lat in LATS:
        add(f"  both latencies valid, from {lat}", T[T[f"da_ok_{lat}"] & T[f"ne_ok_{lat}"]])
    add("  RT >= 0.5 s", T[T["rt"] >= 0.5])
    add(f"  RT >= {SLOPE_MAX_RT:g} s", T[T["rt"] >= SLOPE_MAX_RT])
    add("  bottom-camera ME usable", T[T["me_usable"]])
    add("  RPE_earned present", T[T["RPE_earned"].notna()])
    return pd.DataFrame(rows)


def main(data_dir, out_dir, table_dir=tr.TABLE_DIR, subjects=None, n_jobs=tr.N_JOBS, reuse=True):
    matplotlib.use("Agg")
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(out_dir, "pair_trials.parquet")
    log = []
    if reuse and os.path.exists(cache):
        T = pd.read_parquet(cache)
        log.append(("(pair trials read from cache)", len(T), T["subject"].nunique()))
    else:
        T, animals = load_pair_trials(data_dir, table_dir, subjects, n_jobs, log)
        T.to_parquet(cache)
        animals.to_csv(os.path.join(out_dir, "pair_rule.csv"))
    counts = count_table(T, log)
    counts.to_csv(os.path.join(out_dir, "counts.csv"), index=False)
    S = latency_vs_rt(T)
    A_lat, lat_sum = latency_vs_rt_animals(S)
    S.to_csv(os.path.join(out_dir, "latency_vs_rt_sessions.csv"), index=False)
    A_lat.to_csv(os.path.join(out_dir, "latency_vs_rt_animals.csv"), index=False)
    lat_sum.to_csv(os.path.join(out_dir, "latency_vs_rt_summary.csv"), index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C = coupling(T)
        A, summ = summarize(C)
    C.to_csv(os.path.join(out_dir, "coupling_sessions.csv"), index=False)
    A.to_csv(os.path.join(out_dir, "coupling_animals.csv"), index=False)
    summ.to_csv(os.path.join(out_dir, "coupling_summary.csv"), index=False)
    fig_latency_vs_rt(T, A_lat, os.path.join(out_dir, "latency_vs_rt.png"))
    fig_partial(A, os.path.join(out_dir, "coupling_raw_vs_partial.png"))
    fig_partial(A, os.path.join(out_dir, "coupling_raw_vs_partial_windows.png"),
                [(f"size_{w}", f"size r, {tr.WINDOW_LABEL[w]}") for w in WINDOWS[1:]])
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(counts.to_string(index=False))
        print(lat_sum.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"run time {time.time() - t0:.0f} s")
    return dict(T=T, counts=counts, lat_sessions=S, lat_animals=A_lat, lat_summary=lat_sum,
                coupling=C, animals=A, summary=summ)


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` as a module:
#
#     python -m analysis.task_coupling --data-dir /root/capsule/data/DANE_bilateral \
#         --out-dir /root/capsule/scratch/dane/m7/fip15/coupling
#     python -m analysis.task_coupling ... --subjects 800886 818585   # a subset of mice
#
# From Python:  from analysis import task_coupling as tc; res = tc.main(root, out_dir)
#
# Outputs in ``out_dir``: pair_trials.parquet (per-trial cache; --no-reuse rebuilds it),
# counts.csv, latency_vs_rt_{sessions,animals,summary}.csv, coupling_{sessions,animals,summary}.csv,
# latency_vs_rt.png, coupling_raw_vs_partial.png, coupling_raw_vs_partial_windows.png.
# The S-4 table is read, never written.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    p.add_argument("--data-dir", default="/root/capsule/data/DANE_bilateral")
    p.add_argument("--out-dir", default="/root/capsule/scratch/dane/m7/fip15/coupling")
    p.add_argument("--table-dir", default=tr.TABLE_DIR)
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--n-jobs", type=int, default=tr.N_JOBS)
    p.add_argument("--no-reuse", action="store_true")
    a = p.parse_args()
    main(a.data_dir, a.out_dir, a.table_dir, a.subjects, a.n_jobs, not a.no_reuse)
