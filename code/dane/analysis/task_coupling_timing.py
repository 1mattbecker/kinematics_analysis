"""
How much of the trial-by-trial DA-NE coupling is shared movement encoding? (M-7, step 2 of the
``fip_15`` coupling; Matt's decisions of 2026-12-10.)

Builds on :mod:`analysis.task_coupling` (same pair sessions, kept trials, window values minus the
pre-cue baseline, cached per-trial table ``pair_trials.parquet``).

1. Outcome timing, one response per measure (replaces the overall-maximum DA latency):

   - rewarded trials: DA's reward peak, the maximum in ``REWARD_PEAK_WIN`` after the choice lick
     (starts after the cue response's tail; see the bimodal histogram in step 1);
   - unrewarded trials: DA's dip, the minimum in ``DIP_WIN`` after the choice lick, counted if
     the minimum is at least ``DIP_MIN_DEPTH`` below the pre-cue baseline (sensitivity: the dip
     onset, first time after the cue response that DA falls to its pre-cue level, ``FALL_WIN``);
   - NE: the peak from the choice lick as before (``task_coupling.CHOICE_LAT_WIN``, peak - pre-cue
     >= 1), paired with DA's reward peak on rewarded and with DA's dip on unrewarded trials.

   Peaks and dips on the search window's first or last sample are dropped (edge rule).
2. Coupling within outcome: DA-NE Pearson r of the window values and Spearman rho of the outcome
   timings, per session -> mouse mean -> Wilcoxon over mice; raw and after removing slow drift
   (running median over the session's trials of that outcome, ``DETREND_WINDOW`` trials,
   :func:`shared.signal.running_median_detrend`; covariates detrended the same way).
3. Given movement: partial correlations with the window's bottom-camera ME level (floor_sd), the
   window's lick count, and both ("all movement"; pre-cue ME only as a footnote); the
   movement-shared fraction = 1 - partial / raw (mouse means, same trials), with a bootstrap over
   mice. Also RT, RPE (``poor_model_fit`` sessions dropped) and all movement + RPE.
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

from analysis import task_coupling as tc
from analysis import task_responses as tr
from shared import config as cfg
from shared import stats as st
from shared.selection import session_table_from_asset
from shared.signal import running_median_detrend

__all__ = ["PERI_LAGS", "REWARD_PEAK_WIN", "DIP_WIN", "DIP_MIN_DEPTH", "DETREND_WINDOW", "COV_SETS",
           "peri_choice", "outcome_timing", "poor_fit_flags", "coupling", "summarize", "shared_fraction", "main"]

#: lags of the peri-choice traces kept in the cache, s from the choice lick
PERI_LAGS = np.round(np.arange(-0.5, 2.0 - 1e-9, 1 / tr.FS), 4)
#: DA reward peak: maximum in this window after the choice lick, rewarded trials (end excluded)
REWARD_PEAK_WIN = (0.2, 1.0)
#: DA dip: minimum in this window after the choice lick, unrewarded trials (end excluded)
DIP_WIN = (0.2, 1.2)
#: a dip counts if its minimum is at least this far (z) below the pre-cue baseline (-1-0 s)
DIP_MIN_DEPTH = 0.5
#: dip onset (sensitivity): first lag in this window where DA is at or below its pre-cue level
FALL_WIN = (0.1, 1.5)
#: running-median window for the slow-drift control, trials of one outcome in one session
DETREND_WINDOW = 50
DETREND_WINDOW_ALT = 20
N_BOOT = 2000
SEED = 0
MIN_N = tc.MIN_N
WINDOWS = tc.WINDOWS
#: covariate sets (generic names, resolved per measure by :func:`_cov_columns`)
#: Matt 2026-12-10: the movement controls are the window ME level (a) and the window ME level +
#: the window's lick count, "all movement" (b). ``me_pre`` / ``me_both`` (pre-cue ME level) are a
#: footnote only, kept out of the figures and the answer table.
COV_SETS = {"me_win": ["me_win"], "licks": ["licks"], "movement": ["me_win", "licks"], "rt": ["rt"],
            "rpe": ["rpe"], "movement_rpe": ["me_win", "licks", "rpe"],
            "movement_rt_rpe": ["me_win", "licks", "rt", "rpe"],
            "me_pre": ["me_pre"], "me_both": ["me_win", "me_pre"]}
MAIN_SETS = ("me_win", "licks", "movement", "rt", "rpe", "movement_rpe", "movement_rt_rpe")
#: sets that need bottom-camera ME / RPE
ME_SETS = ("me_win", "movement", "movement_rpe", "movement_rt_rpe", "me_pre", "me_both")
RPE_SETS = ("rpe", "movement_rpe", "movement_rt_rpe")
#: lick count and ME window used as covariates of the timings
LAT_COV_WINDOW = "full_0_2"
OUTCOMES = ("rewarded", "unrewarded")
OUT_COLOR = tc.OUT_COLOR


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def peri_choice(T, data_dir, n_jobs=tr.N_JOBS):
    """Trials x ``PERI_LAGS`` of DA and NE (z-scored dF/F, stored-rows grid) around the choice lick,
    NaN from the next go cue on. Row order = ``T``'s."""
    from shared import trial_table as s4
    table = pd.concat([session_table_from_asset(r) for r in tr._roots(data_dir)], ignore_index=True)
    kept_pairs, _ = tr.select_pairs(table)
    roles = {s: (cfg.fip_key(d), cfg.fip_key(n)) for s, d, n in
             zip(kept_pairs["ses_idx"], kept_pairs["da"], kept_pairs["ne"])}
    rows = table[table["ses_idx"].isin(set(T["session"]))][["ses_idx", "subject_id", "channel"]]
    grid = tr._load_grid(rows, data_dir, n_jobs)
    out = {s: np.full((len(T), len(PERI_LAGS)), np.nan) for s in ("da", "ne")}
    for ses, idx in T.groupby("session").indices.items():
        rec, g = grid[ses], T.iloc[idx]
        for sig, ch in zip(("da", "ne"), roles[ses]):
            out[sig][idx] = s4.peri(np.asarray(rec["z"][ch], float), rec["t0"], rec["fs"],
                                    g["choice_time"].to_numpy(), g["next_cue"].to_numpy(), PERI_LAGS)
    return out


def _search(M, win, fn):
    """Time, value and edge flag of the max (``fn`` = argmax) or min of ``M`` in ``win`` (end
    excluded); rows with a non-finite sample in the window get NaN."""
    sel = (PERI_LAGS >= win[0] - 1e-9) & (PERI_LAGS < win[1] - 1e-9)
    lags, W = PERI_LAGS[sel], M[:, sel]
    ok = np.isfinite(W).all(1)
    k = np.full(len(W), -1)
    k[ok] = fn(W[ok], 1)
    t = np.where(ok, lags[np.clip(k, 0, None)], np.nan)
    v = np.where(ok, W[np.arange(len(W)), np.clip(k, 0, None)], np.nan)
    edge = ok & ((k == 0) | (k == len(lags) - 1))
    return t, v, edge


def outcome_timing(T, P):
    """Adds DA reward-peak and dip times and their validity to ``T`` (copies)."""
    T = T.copy()
    at_choice = P["da"][:, np.argmin(np.abs(PERI_LAGS))]
    t, v, edge = _search(P["da"], REWARD_PEAK_WIN, np.argmax)
    T["da_rew_peak_t"], T["da_rew_peak_v"] = t, v
    T["da_rew_peak_edge"] = edge
    T["da_ok_rew"] = T["rewarded"] & np.isfinite(t) & ~edge & (v - T["da_pre"].to_numpy() >= tr.MIN_PEAK_Z)
    t, v, edge = _search(P["da"], DIP_WIN, np.argmin)
    T["da_dip_t"], T["da_dip_v"], T["da_dip_edge"] = t, v, edge
    T["da_at_choice"] = at_choice
    T["da_dip_depth"] = at_choice - v
    T["da_dip_below_pre"] = v - T["da_pre"].to_numpy()
    T["da_ok_dip"] = (~T["rewarded"]) & np.isfinite(t) & ~edge & (T["da_dip_below_pre"] <= -DIP_MIN_DEPTH)
    # sensitivity: dip onset ("fall time"), first lag in FALL_WIN at or below the pre-cue level
    sel = (PERI_LAGS >= FALL_WIN[0] - 1e-9) & (PERI_LAGS < FALL_WIN[1] - 1e-9)
    below = P["da"][:, sel] <= T["da_pre"].to_numpy()[:, None]
    k = np.where(below.any(1), below.argmax(1), -1)
    T["da_fall_t"] = np.where(k >= 0, PERI_LAGS[sel][np.clip(k, 0, None)], np.nan)
    T["da_ok_fall"] = (~T["rewarded"]) & (k > 0)        # k == 0: already below at the window start
    # the outcome-timing pair: DA reward peak / dip with NE's peak from the choice lick
    T["da_lat_out"] = np.where(T["rewarded"], T["da_rew_peak_t"], T["da_dip_t"])
    T["da_ok_out"] = T["da_ok_rew"] | T["da_ok_dip"]
    T["ne_lat_out"] = T["ne_lat_choice"]
    T["ne_ok_out"] = T["ne_ok_choice"]
    return T


def poor_fit_flags(T, data_dir, log):
    """``poor_fit`` column (session flagged ``poor_model_fit``); n before / after in ``log``."""
    bad = tr.poor_fit_sessions(data_dir)
    T = T.assign(poor_fit=T["session"].isin(bad))
    for lab, d in (("RPE control: kept trials with RPE_earned", T[T["RPE_earned"].notna()]),
                   ("  of which in poor_model_fit sessions", T[T["poor_fit"]]),
                   ("  RPE control after dropping poor_model_fit", T[T["RPE_earned"].notna() & ~T["poor_fit"]])):
        log.append(dict(step=lab, trials=len(d), sessions=d["session"].nunique(), mice=d["subject"].nunique()))
    return T


# --------------------------------------------------------------------------------------
# coupling
# --------------------------------------------------------------------------------------
def _measures():
    """(name, x, y, rank, lick column, ME column, validity columns, outcomes)."""
    m = [(f"size_{w}", f"da_{w}", f"ne_{w}", False, f"licks_{w}", f"me_{w}", [], OUTCOMES) for w in WINDOWS]
    m.append(("lat_out", "da_lat_out", "ne_lat_out", True, f"licks_{LAT_COV_WINDOW}", f"me_{LAT_COV_WINDOW}",
              ["da_ok_out", "ne_ok_out"], OUTCOMES))
    m.append(("lat_fall", "da_fall_t", "ne_lat_choice", True, f"licks_{LAT_COV_WINDOW}", f"me_{LAT_COV_WINDOW}",
              ["da_ok_fall", "ne_ok_choice"], ("unrewarded",)))
    return m


def _pcorr(d, a, b, covs, rank, detrend):
    """(raw, partial, n) on the complete rows of ``d`` (trial order); ``detrend`` = running-median
    window (0: none) applied to every column first; then ranks if ``rank``."""
    cols = [a, b] + covs
    d = d[cols].dropna()
    if detrend and len(d):
        d = d.apply(lambda c: running_median_detrend(c.to_numpy(), detrend)).dropna()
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
    rx, ry = tc._resid(x, X), tc._resid(y, X)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return raw, np.nan, len(d)
    return raw, float(np.corrcoef(rx, ry)[0, 1]), len(d)


def coupling(T, detrends=(0, DETREND_WINDOW, DETREND_WINDOW_ALT)):
    """Per session x measure x outcome x covariate set x detrend window: raw and partial on the
    same trials (``none`` = the coefficient on every valid trial). The alternative detrend window
    is run for ``none`` and ``movement`` only."""
    rows = []
    T = T.sort_values(["session", "trial"])
    for (subj, ses), g in T.groupby(["subject", "session"]):
        for name, a, b, rank, lick, me, ok, outs in _measures():
            gv = g[g[ok].all(axis=1)] if ok else g
            cov_of = {"rt": "rt", "licks": lick, "me_win": me, "me_pre": "me_pre", "rpe": "RPE_earned"}
            sets = {"none": []} | {k: [cov_of[c] for c in v] for k, v in COV_SETS.items()}
            for out in outs:
                gg = gv[gv["rewarded"] == (out == "rewarded")]
                for cs, covs in sets.items():
                    d = gg
                    if cs in ME_SETS:
                        d = d[d["me_usable"]]
                    if cs in RPE_SETS:
                        d = d[~d["poor_fit"]]
                    for dt in detrends:
                        if dt == DETREND_WINDOW_ALT and cs not in ("none", "movement"):
                            continue
                        raw, part, n = _pcorr(d, a, b, covs, rank, dt)
                        rows.append(dict(subject=subj, session=ses, measure=name, split=out, covset=cs,
                                         detrend=dt, raw=raw, partial=part, n=n))
    return pd.DataFrame(rows)


KEYS = ["measure", "split", "covset", "detrend"]


def summarize(C):
    """Mouse means of raw and partial; Wilcoxon over mice; share remaining; mice > 0."""
    C = C.dropna(subset=["partial"])
    A = C.groupby(KEYS + ["subject"]).agg(raw=("raw", "mean"), partial=("partial", "mean"),
                                         n=("n", "sum"), n_sessions=("session", "nunique")).reset_index()
    rows = []
    for key, g in A.groupby(KEYS):
        mr, pr, n = st.wilcoxon_animals(g["raw"])
        mp, pp, _ = st.wilcoxon_animals(g["partial"])
        diff = g["partial"] - g["raw"]
        pc = stats.wilcoxon(diff).pvalue if len(diff) > 1 and np.any(diff != 0) else np.nan
        rows.append(dict(zip(KEYS, key), n_mice=n, n_sessions=int(g["n_sessions"].sum()),
                         n_trials=int(g["n"].sum()), raw=mr, raw_p=pr, partial=mp, partial_p=pp,
                         remaining=mp / mr if mr else np.nan, p_change=pc,
                         mice_raw_pos=f"{int((g['raw'] > 0).sum())}/{n}",
                         mice_partial_pos=f"{int((g['partial'] > 0).sum())}/{n}"))
    return A, pd.DataFrame(rows)


def shared_fraction(A, n_boot=N_BOOT, seed=SEED):
    """Fraction of the coupling the covariates remove, 1 - mean(partial) / mean(raw) over mice,
    with a 95 % bootstrap interval over mice (mice resampled with replacement)."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in A[A["covset"] != "none"].groupby(KEYS):
        r, p = g["raw"].to_numpy(), g["partial"].to_numpy()
        idx = rng.integers(0, len(g), (n_boot, len(g)))
        boot = 1 - p[idx].mean(1) / r[idx].mean(1)
        rows.append(dict(zip(KEYS, key), n_mice=len(g), raw=r.mean(), partial=p.mean(),
                         fraction=1 - p.mean() / r.mean(), ci_lo=np.percentile(boot, 2.5),
                         ci_hi=np.percentile(boot, 97.5)))
    return pd.DataFrame(rows)


def covariate_correlations(T):
    """Median over sessions of the within-outcome Pearson r between DA, NE, the window's ME level
    and lick count (bottom ME usable), per window: explains why ME alone and ME + licks differ."""
    rows = []
    for w in WINDOWS:
        cols = {f"da_{w}": "DA", f"ne_{w}": "NE", f"me_{w}": "ME", f"licks_{w}": "licks"}
        for out in OUTCOMES:
            d = T[(T["rewarded"] == (out == "rewarded")) & T["me_usable"]]
            R = [g[list(cols)].rename(columns=cols).corr().stack() for _, g in d.groupby("session") if len(g) >= MIN_N]
            med = pd.concat(R, axis=1).median(axis=1)
            for (a, b), v in med.items():
                if a < b:
                    rows.append(dict(window=w, split=out, pair=f"{a}–{b}", median_r=v, n_sessions=len(R)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def _ax(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _mouse_mean_trace(M, subj):
    return pd.DataFrame(M).groupby(np.asarray(subj)).mean().to_numpy()


def fig_timing(T, P, path):
    """Raw first: what the new timing measures pick up.
    Row 1 (DA): mouse-mean traces around the choice lick with the search windows; time of the
    maximum in 0-1.5 s (rewarded) with the reward-peak window; reward-peak time from the go cue vs
    RT; time of the minimum in 0-1.5 s (unrewarded) with the dip window; dip depth (min - pre-cue)
    on unrewarded vs rewarded trials with the threshold; dip time from the go cue vs RT.
    Row 2 (NE): traces; NE peak from the choice lick by outcome; NE peak from the go cue vs RT."""
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.4))
    L = PERI_LAGS
    rew = T["rewarded"].to_numpy()
    for i, sig in enumerate(("da", "ne")):
        ax = axes[i, 0]
        for out, m in (("rewarded", rew), ("unrewarded", ~rew)):
            mm = _mouse_mean_trace(P[sig][m], T["subject"][m])
            mu, se = mm.mean(0), mm.std(0, ddof=1) / np.sqrt(len(mm))
            ax.plot(L, mu, color=OUT_COLOR[out], label=f"{out} ({len(mm)} mice)")
            ax.fill_between(L, mu - se, mu + se, color=OUT_COLOR[out], alpha=0.25, lw=0)
        if sig == "da":
            ax.axvspan(*REWARD_PEAK_WIN, color=OUT_COLOR["rewarded"], alpha=0.12, label="reward-peak window")
            ax.axvspan(*DIP_WIN, ymax=0.15, color="0.3", alpha=0.2, label="dip window")
        else:
            ax.axvspan(*tc.CHOICE_LAT_WIN, ymax=0.08, color="0.3", alpha=0.2, label="NE peak window")
        ax.axvline(0, color="k", lw=0.6)
        ax.set(xlabel="time from choice lick (s)", ylabel="z (dF/F)", title=f"{tc.SIGS[sig]}: mean of mice ± SEM")
        ax.legend(fontsize=7, frameon=False)
        _ax(ax)
    # DA: max and min time over 0-1.5 s
    sel = (L >= 0) & (L < 1.5)
    ax = axes[0, 1]
    for out, m, fn, lab in (("rewarded", rew, np.argmax, "max, rewarded"), ("unrewarded", ~rew, np.argmin, "min, unrewarded")):
        W = P["da"][m][:, sel]
        ok = np.isfinite(W).all(1)
        ax.hist(L[sel][fn(W[ok], 1)], np.append(L[sel], 1.5) - 0.025, density=True, histtype="step",
                color=OUT_COLOR[out], lw=1.5, label=f"{lab} ({ok.sum()} trials)")
    ax.axvspan(*REWARD_PEAK_WIN, color=OUT_COLOR["rewarded"], alpha=0.12)
    ax.axvspan(*DIP_WIN, ymax=0.1, color="0.3", alpha=0.25)
    ax.set(xlabel="time of DA max / min in 0–1.5 s after choice lick (s)", ylabel="density",
           title="DA: where the extremum falls (search 0–1.5 s)")
    ax.legend(fontsize=7, frameon=False)
    _ax(ax)
    ax = axes[0, 2]
    b = np.arange(-3, 2.5, 0.1)
    for out, m in (("unrewarded", ~rew), ("rewarded", rew)):
        d = T[m & np.isfinite(T["da_dip_t"]) & ~T["da_dip_edge"]]
        ax.hist(d["da_dip_below_pre"].clip(-3, 2.4), b, density=True, histtype="step", color=OUT_COLOR[out], lw=1.5,
                label=f"{out}: {(d['da_dip_below_pre'] <= -DIP_MIN_DEPTH).mean():.0%} pass")
    ax.axvline(-DIP_MIN_DEPTH, color="C3", ls="--", lw=1, label=f"threshold −{DIP_MIN_DEPTH:g}")
    ax.set(xlabel=f"DA min in {DIP_WIN[0]:g}–{DIP_WIN[1]:g} s − pre-cue (z; non-edge minima)", ylabel="density",
           title="DA dip depth")
    ax.legend(fontsize=7, frameon=False)
    _ax(ax)
    # timing from the go cue vs RT: reward peak, dip (DA), NE peak from choice lick
    rt_bins = np.arange(0, 1.0 + 1e-9, 0.05)
    lat_bins = np.arange(0, 2.5 + 1e-9, 0.05)
    for ax, (lab, okc, tcol, out) in zip(
            [axes[0, 3], axes[1, 2], axes[1, 3]],
            [("DA reward peak + dip", None, None, None),
             ("NE peak (rewarded)", "ne_ok_choice", "ne_lat_choice", "rewarded"),
             ("NE peak (unrewarded)", "ne_ok_choice", "ne_lat_choice", "unrewarded")]):
        if okc is None:
            for col, okk, out2, c in (("da_rew_peak_t", "da_ok_rew", "rewarded", OUT_COLOR["rewarded"]),
                                      ("da_dip_t", "da_ok_dip", "unrewarded", "0.3")):
                d = T[T[okk]]
                y = d[col] + d["rt"]
                med = d.groupby(pd.cut(d["rt"], rt_bins), observed=False)[col].median().to_numpy() + (rt_bins[:-1] + rt_bins[1:]) / 2
                nn = d.groupby(pd.cut(d["rt"], rt_bins), observed=False).size().to_numpy()
                ax.scatter(d["rt"], y, s=1, alpha=0.03, color=c, rasterized=True)
                ax.plot(((rt_bins[:-1] + rt_bins[1:]) / 2)[nn >= 50], med[nn >= 50], color=c, lw=2,
                        label=f"{'reward peak' if out2 == 'rewarded' else 'dip'} ({len(d)} trials); median")
            ax.set(title="DA timing from the go cue vs RT")
        else:
            d = T[T[okc] & (T["rewarded"] == (out == "rewarded"))]
            h, _, _ = np.histogram2d(d["rt"], d[tcol] + d["rt"], [rt_bins, lat_bins])
            h = h / np.maximum(h.sum(1, keepdims=True), 1)
            ax.pcolormesh(rt_bins, lat_bins, h.T, cmap="Greys", vmin=0, vmax=np.nanpercentile(h, 99))
            med = d.groupby(pd.cut(d["rt"], rt_bins), observed=False)[tcol].median().to_numpy() + (rt_bins[:-1] + rt_bins[1:]) / 2
            nn = d.groupby(pd.cut(d["rt"], rt_bins), observed=False).size().to_numpy()
            ax.plot(((rt_bins[:-1] + rt_bins[1:]) / 2)[nn >= 50], med[nn >= 50], color=OUT_COLOR[out], lw=2, label="median")
            ax.set(title=f"{lab}: time from the go cue vs RT\n({len(d)} trials; column-normalised)")
        ax.plot([0, 1], [0, 1], color="C3", lw=1, ls="--", label="time = RT (choice lick)")
        ax.set(xlim=(0, 1), ylim=(0, 2.5), xlabel="RT, go cue → choice lick (s)", ylabel="time from go cue (s)")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        _ax(ax)
    ax = axes[1, 1]
    b = np.arange(0, 1.5 + 1e-9, 0.05)
    for out, m in (("rewarded", rew), ("unrewarded", ~rew)):
        d = T[m & T["ne_ok_choice"]]
        ax.hist(d["ne_lat_choice"], b, density=True, histtype="step", color=OUT_COLOR[out], lw=1.5,
                label=f"{out} ({len(d)} trials, {len(d) / m.sum():.0%} pass)")
    ax.set(xlabel="NE peak from choice lick (s)", ylabel="density", title="NE peak (unchanged rule)")
    ax.legend(fontsize=7, frameon=False)
    _ax(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


SET_LABEL = {"none": "raw", "me_win": "ME window", "licks": "licks", "movement": "all movement\n(ME + licks)",
             "rt": "RT", "rpe": "RPE", "movement_rpe": "movement\n+ RPE", "movement_rt_rpe": "movement\n+ RT + RPE",
             "me_pre": "pre-cue ME", "me_both": "ME window\n+ pre-cue"}
FIG_SETS = ("me_win", "licks", "movement", "rpe", "movement_rt_rpe")
FIG_MEASURES = [("size_rachel_0.33_1", "size r, Rachel 0.33–1 s"), ("size_late_0.5_2", "size r, late 0.5–2 s"),
                ("lat_out", "timing ρ (DA reward peak / dip, NE peak)")]


def fig_coupling(A, path, measures=FIG_MEASURES):
    """Rows = measures, columns = outcome x (raw, detrended). Per covariate set: coefficient
    on the same trials before (open) and after (filled) the partial, per mouse and mean."""
    fig, axes = plt.subplots(len(measures), 4, figsize=(20, 3.7 * len(measures)), squeeze=False)
    for i, (m, mlabel) in enumerate(measures):
        for j, (out, dt) in enumerate([(o, d) for o in OUTCOMES for d in (0, DETREND_WINDOW)]):
            ax = axes[i, j]
            for k, cs in enumerate(FIG_SETS):
                g = A[(A.measure == m) & (A.split == out) & (A.covset == cs) & (A.detrend == dt)]
                x0, x1 = 3 * k, 3 * k + 1
                for _, r in g.iterrows():
                    ax.plot([x0, x1], [r["raw"], r["partial"]], color="0.75", lw=0.7)
                ax.scatter(np.full(len(g), x0), g["raw"], facecolors="none", edgecolors="0.4", s=14)
                ax.scatter(np.full(len(g), x1), g["partial"], color=OUT_COLOR[out] if out == "rewarded" else "0.3", s=14)
                if len(g):
                    ax.plot([x0, x1], [g["raw"].mean(), g["partial"].mean()], color="k", lw=2, marker="o", ms=4)
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_xticks([3 * k + 0.5 for k in range(len(FIG_SETS))])
            ax.set_xticklabels([SET_LABEL[c] for c in FIG_SETS], fontsize=7)
            ax.set(title=f"{mlabel}\n{out}, {'raw' if dt == 0 else f'detrended ({dt}-trial running median)'}",
                   ylabel="r / ρ (open: before, filled: after)" if j == 0 else "")
            _ax(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_fraction(F, path):
    """Movement-shared fraction (1 - partial / raw) with 95 % bootstrap over mice, per measure x
    outcome, raw and detrended; ME window, licks and all movement."""
    meas = [(f"size_{w}", f"size {tr.WINDOW_LABEL[w.split('_')[0]]}") for w in WINDOWS] + \
           [("lat_out", "timing (reward peak / dip)")]
    sets = ("me_win", "licks", "movement")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    for ax, out in zip(axes, OUTCOMES):
        for k, cs in enumerate(sets):
            for d_i, dt in enumerate((0, DETREND_WINDOW)):
                xs, ys, lo, hi = [], [], [], []
                for mi, (m, _) in enumerate(meas):
                    if m == "lat_out" and out == "unrewarded":
                        continue      # no raw coupling to take a share of (see the summary)
                    g = F[(F.measure == m) & (F.split == out) & (F.covset == cs) & (F.detrend == dt)]
                    if not len(g):
                        continue
                    xs.append(mi + (k - 1) * 0.25 + (d_i - 0.5) * 0.1)
                    ys.append(g["fraction"].iloc[0]); lo.append(g["ci_lo"].iloc[0]); hi.append(g["ci_hi"].iloc[0])
                ys, lo, hi = map(np.array, (ys, lo, hi))
                ax.errorbar(xs, ys, [ys - lo, hi - ys], fmt="o" if dt == 0 else "s", color=f"C{k}",
                            mfc=f"C{k}" if dt == 0 else "white", ms=5, lw=1,
                            label=f"{SET_LABEL[cs].replace(chr(10), ' ')}, {'raw' if dt == 0 else 'detrended'}")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xticks(range(len(meas)))
        ax.set_xticklabels([l if not (m == "lat_out" and out == "unrewarded") else "timing (dip)\nno raw coupling:\nnot shown"
                            for m, l in meas], fontsize=8, rotation=15)
        ax.set(title=f"within {out}: share of the DA–NE coupling removed\n(1 − mean partial / mean raw; 95% bootstrap over mice)",
               ylabel="movement-shared fraction", ylim=(-0.6, 1.2))
        _ax(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, ncol=6, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def count_table(T, log):
    rows = list(log)

    def add(step, d):
        rows.append(dict(step=step, trials=len(d), sessions=d["session"].nunique(), mice=d["subject"].nunique()))
    for out in OUTCOMES:
        m = T["rewarded"] == (out == "rewarded")
        add(f"{out} kept trials", T[m])
        if out == "rewarded":
            add("  DA max in 0.2–1.0 s finite", T[m & np.isfinite(T["da_rew_peak_t"])])
            add("  ... not on the window edge", T[m & np.isfinite(T["da_rew_peak_t"]) & ~T["da_rew_peak_edge"]])
            add("  ... peak − pre-cue ≥ 1 (DA reward peak valid)", T[T["da_ok_rew"]])
        else:
            add(f"  DA min in {DIP_WIN[0]:g}–{DIP_WIN[1]:g} s finite", T[m & np.isfinite(T["da_dip_t"])])
            add("  ... not on the window edge", T[m & np.isfinite(T["da_dip_t"]) & ~T["da_dip_edge"]])
            add(f"  ... min − pre-cue ≤ −{DIP_MIN_DEPTH:g} (DA dip valid)", T[T["da_ok_dip"]])
            add("  DA dip onset (fall time) valid", T[T["da_ok_fall"]])
        add("  NE peak from choice lick valid", T[m & T["ne_ok_choice"]])
        add("  timing pair valid (DA and NE)", T[m & T["da_ok_out"] & T["ne_ok_out"]])
        add("  timing pair valid, bottom ME usable", T[m & T["da_ok_out"] & T["ne_ok_out"] & T["me_usable"]])
        add("  bottom ME usable (size, ME sets)", T[m & T["me_usable"]])
    return pd.DataFrame(rows)


COUPLING_DIR = "/root/capsule/scratch/dane/m7/fip15/coupling"
OUT_DIR = "/root/capsule/scratch/dane/m7/fip15/coupling2"


def main(data_dir, out_dir=OUT_DIR, coupling_dir=COUPLING_DIR, table_dir=tr.TABLE_DIR, n_jobs=tr.N_JOBS, reuse=True):
    matplotlib.use("Agg")
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    log = []
    cache = os.path.join(coupling_dir, "pair_trials.parquet")
    if reuse and os.path.exists(cache):
        T = pd.read_parquet(cache)
    else:
        T, _ = tc.load_pair_trials(data_dir, table_dir, n_jobs=n_jobs)
        os.makedirs(coupling_dir, exist_ok=True)
        T.to_parquet(cache)
    T = T.sort_values(["session", "trial"]).reset_index(drop=True)
    log.append(dict(step="kept trials of the pair sessions (task_coupling cache)", trials=len(T),
                    sessions=T["session"].nunique(), mice=T["subject"].nunique()))
    peri = os.path.join(out_dir, "peri_choice.npz")
    if reuse and os.path.exists(peri):
        z = np.load(peri)
        assert np.array_equal(z["session"], T["session"].to_numpy().astype(str)) and np.array_equal(z["trial"], T["trial"].to_numpy())
        P = {"da": z["da"], "ne": z["ne"]}
    else:
        P = peri_choice(T, data_dir, n_jobs)
        np.savez_compressed(peri, da=P["da"], ne=P["ne"], lags=PERI_LAGS,
                            session=T["session"].to_numpy().astype(str), trial=T["trial"].to_numpy())
    T = outcome_timing(T, P)
    T = poor_fit_flags(T, data_dir, log)
    counts = count_table(T, log)
    counts.to_csv(os.path.join(out_dir, "counts.csv"), index=False)
    T.drop(columns=[c for c in T.columns if T[c].dtype == object and c not in ("subject", "session")]).to_parquet(
        os.path.join(out_dir, "pair_trials_timing.parquet"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C = coupling(T)
        A, summ = summarize(C)
        F = shared_fraction(A)
    C.to_csv(os.path.join(out_dir, "coupling_sessions.csv"), index=False)
    A.to_csv(os.path.join(out_dir, "coupling_animals.csv"), index=False)
    summ.to_csv(os.path.join(out_dir, "coupling_summary.csv"), index=False)
    F.to_csv(os.path.join(out_dir, "shared_fraction.csv"), index=False)
    covariate_correlations(T).to_csv(os.path.join(out_dir, "covariate_correlations.csv"), index=False)
    fig_timing(T, P, os.path.join(out_dir, "timing_distributions.png"))
    fig_coupling(A, os.path.join(out_dir, "coupling_movement.png"))
    fig_coupling(A, os.path.join(out_dir, "coupling_movement_windows.png"),
                 [(f"size_{w}", f"size r, {tr.WINDOW_LABEL[w.split('_')[0]]}") for w in ("early_0_0.5", "full_0_2")])
    fig_fraction(F, os.path.join(out_dir, "movement_shared_fraction.png"))
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(counts.to_string(index=False))
    print(f"run time {time.time() - t0:.0f} s")
    return dict(T=T, P=P, counts=counts, coupling=C, animals=A, summary=summ, fraction=F)


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` as a module (cap BLAS threads, e.g. OMP_NUM_THREADS=2):
#
#     python -m analysis.task_coupling_timing --data-dir /root/capsule/data/DANE_bilateral \
#         --out-dir /root/capsule/scratch/dane/m7/fip15/coupling2
#
# From Python:  from analysis import task_coupling_timing as tt; res = tt.main(root)
#
# Reads ``task_coupling``'s per-trial cache (``--coupling-dir``/pair_trials.parquet; built if
# missing). Outputs in ``out_dir``: peri_choice.npz (DA/NE around the choice lick; --no-reuse
# rebuilds it), pair_trials_timing.parquet, counts.csv, coupling_{sessions,animals,summary}.csv,
# shared_fraction.csv, covariate_correlations.csv, timing_distributions.png, coupling_movement.png,
# coupling_movement_windows.png, movement_shared_fraction.png. The S-4 table is read, never written.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    p.add_argument("--data-dir", default="/root/capsule/data/DANE_bilateral")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--coupling-dir", default=COUPLING_DIR)
    p.add_argument("--table-dir", default=tr.TABLE_DIR)
    p.add_argument("--n-jobs", type=int, default=tr.N_JOBS)
    p.add_argument("--no-reuse", action="store_true")
    a = p.parse_args()
    main(a.data_dir, a.out_dir, a.coupling_dir, a.table_dir, a.n_jobs, not a.no_reuse)
