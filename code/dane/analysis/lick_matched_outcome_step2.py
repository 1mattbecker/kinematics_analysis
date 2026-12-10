"""
M-10 ``lick_matched_outcome``, step 2: does the RPE coding of DA, NE and ME after the outcome
survive when movement after the outcome (bottom-camera ME), and licks up to the next go cue, are
matched across RPE bins within outcome? And how do the slopes look with a pre-outcome baseline?

Builds on step 1 (:mod:`analysis.lick_matched_outcome`, imported as ``lmo``: selection helpers,
RPE bins, CEM weights, slope, survival). Differences from step 1:

- Sessions: only sessions with usable bottom-camera ME (every matching variant then runs on the
  same trials). Site rule per signal with ``need_me=True`` (only sessions with usable ME count
  for any site, FIP and ME alike; M-7's section-6 variant). Trials need the ME window values.
- Matching variants (coarsened exact matching per session x outcome, weights as in step 1):

  ``lick``      step 1: ``licks_0_2s`` (exact, top-coded 14) x ``bout_duration`` (0.25 s bins)
  ``lick3``     ``lick`` x licks after 2 s (``licks_to_next_cue - licks_0_2s``, bins
                :data:`AFTER2_EDGES`)
  ``me``        ME_bottom raw level 0-0.5 s x 0.5-2 s after the outcome, each cut into
                :data:`ME_Q` quantile bins within session x outcome
  ``lick3_me``  step 1's coarse lick scheme x licks after 2 s x ME (early, late) in
                :data:`ME_Q_BOTH` quantile bins (the finer version keeps too few rewarded trials)

- Responses with three baselines: ``bs`` (window minus the pre-cue baseline, S-4's standard),
  ``bo`` (window minus ``baseline_preoutcome``, -0.2-0 s from the outcome) and ``raw``.

Sections
--------
0. Selection (:func:`select_me`, :func:`trial_set_me`); N at every step.
1. Raw (:func:`raw_me`, :func:`me_vs_licks`): ME levels by RPE tercile within outcome
   (session -> mouse), Spearman of ME with RPE and with the lick measures per session x outcome.
2. Matching (:func:`variant_strata`, :func:`match_on`), survival per bin and mouse
   (``lmo.survival``), balance (:func:`balance`) before / after for licks, ME and RPE.
3. Slopes (:func:`response_terms`, :func:`summarise`): per site x session x outcome x window x
   baseline, the OLS slope on ``RPE_earned``, unmatched (all trials of the cell) and matched
   (weighted); session -> site -> mouse; Wilcoxon over mice. Weighting null
   (:func:`null_check`): matching on rows of the matching variables shuffled within the cell.

Run from ``code/dane``::

    python -m analysis.lick_matched_outcome_step2 [--table-dir DIR] [--out-dir DIR]
"""

import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis import lick_matched_outcome as lmo
from shared import config as cfg
from shared import stats as st
from shared import trial_table as s4
from shared.motion_energy import me_sessions
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

__all__ = ["select_me", "trial_set_me", "raw_me", "me_vs_licks", "variant_strata", "match_on",
           "balance", "response_terms", "summarise", "null_check", "run", "main"]

# --------------------------------------------------------------------------------------
# choices
# --------------------------------------------------------------------------------------
DATA_DIR = lmo.DATA_DIR
ME_ROOT = lmo.ME_ROOT
TABLE_DIR = lmo.TABLE_DIR
OUT_DIR = "/root/capsule/scratch/dane/m10/step2"
ME_TRACE = lmo.ME_TRACE
RPE_COL = lmo.RPE_COL
N_BINS = lmo.N_BINS
OUTCOMES = lmo.OUTCOMES
#: ME_bottom columns copied onto the trial rows (raw floor_sd levels; S-4 column -> name here)
ME_COLS = {"early_0_0.5": "me_early", "late_0.5_2": "me_late", "full_0_2": "me_full",
           "baseline_precue": "me_bl_precue", "baseline_preoutcome": "me_bl_preoutcome"}
#: bin edges for licks after 2 s (0, 1, 2, 3-4, 5-7, 8-12, >= 13)
AFTER2_EDGES = [1, 2, 3, 5, 8, 13]
#: quantile bins per ME window (within session x outcome): ME alone, and with the lick measures
ME_Q = 5
ME_Q_BOTH = 3
VARIANTS = ["lick", "lick3", "me", "lick3_me"]
VARIANT_LABEL = {"unmatched": "unmatched", "lick": "licks 0–2 s + bout (step 1)",
                 "lick3": "licks 0–2 s + bout + after 2 s", "me": "ME 0–0.5 × 0.5–2 s",
                 "lick3_me": "licks (coarse) + after 2 s + ME"}
VARIANT_COLOR = {"unmatched": "0.55", "lick": "#56B4E9", "lick3": "#0072B2", "me": "#CC79A7",
                 "lick3_me": "#000000"}
LICK_MEASURES = lmo.LICK_MEASURES + ["licks_after_2s"]
BAL_MEASURES = ["licks_0_2s", "bout_duration", "licks_to_next_cue", "bout_licks",
                "me_early", "me_late", "me_full", "me_bl_precue", "me_bl_preoutcome", RPE_COL]
#: response windows; ``pre_out`` is the pre-outcome level itself (-0.2-0 s from the outcome;
#: ``|bs`` = minus the pre-cue baseline), so that ``slope(w|bo) = slope(w|bs) - slope(pre_out|bs)``
WINDOWS = lmo.WINDOWS + ["pre_out"]
WINDOW_LABEL = dict(lmo.WINDOW_LABEL, pre_out="pre-outcome −0.2–0")
BASELINES = {"bs": "pre-cue baseline", "bo": "pre-outcome baseline", "raw": "no baseline"}
REGIONS = ["PL", "latNAcc", "ME"]
REGION_LABEL = lmo.REGION_LABEL
REGION_COLOR = lmo.REGION_COLOR
BIN_COLOR = lmo.BIN_COLOR
BIN_LABELS = lmo.BIN_LABELS
N_NULL = 2


# --------------------------------------------------------------------------------------
# 0. selection
# --------------------------------------------------------------------------------------
def select_me(table, me_root=ME_ROOT, log=None):
    """Site rule counting only sessions with usable bottom-camera ME, for FIP and ME sites
    alike. Returns ``(keep, sites)``; ``keep`` is the ``(ses_idx, signal)`` pairs."""
    log = [] if log is None else log
    me_ok = set(me_sessions(me_root, "BottomCamera"))
    log.append((f"== site rule, sessions with usable ME only (FIP sites and {ME_TRACE})", np.nan, np.nan))
    rmap = dict(cfg.REGION_MAP)
    rmap[ME_TRACE] = "ME"
    sites, _, chans = select_sites_with_me(
        table, me_ok, need_me=True, me_channel=ME_TRACE, region_map=rmap,
        channel_order=list(cfg.CHANNEL_ORDER) + [cfg.fip_key(ME_TRACE)],
        regions=list(cfg.REGION_ORDER) + ["ME"], log=log)
    keep = pd.DataFrame([(s, cfg.fip_key(c)) for s, cs in chans.items() for c in cs],
                        columns=["ses_idx", "signal"]).drop_duplicates()
    return keep, sites


def trial_set_me(trials, signals, keep, poor_fit, log=None):
    """Step 1's trial set (``lmo.trial_set``) on the sessions with a kept ME site, plus the
    ME_bottom raw window values (:data:`ME_COLS`) and ``licks_after_2s``; trials without the ME
    window values out; cells re-checked for ``lmo.MIN_CELL``; RPE terciles last."""
    log = [] if log is None else log
    me_ses = keep.loc[keep["signal"] == ME_TRACE, "ses_idx"].unique()
    t = lmo.trial_set(trials, me_ses, poor_fit, log)
    me = signals.loc[signals["signal"] == ME_TRACE, ["ses_idx", "trial"] + list(ME_COLS)].rename(columns=ME_COLS)
    t = t.merge(me, on=["ses_idx", "trial"], how="left")
    miss = t[["me_early", "me_late", "me_full"]].isna().any(axis=1)
    log.append((f"  - trials without ME window values ({t.loc[miss, 'ses_idx'].nunique()} sessions)",
                int(miss.sum()), t.loc[miss, "subject"].nunique()))
    t = t[~miss]
    lmo._log_n(log, "  with ME window values", t)
    n = t.groupby(["ses_idx", "rewarded"])["trial"].transform("size")
    small = n < lmo.MIN_CELL
    log.append((f"  - session x outcome cells with < {lmo.MIN_CELL} trials", int(small.sum()), np.nan))
    t = t[~small]
    t = t.assign(licks_after_2s=t["licks_to_next_cue"] - t["licks_0_2s"])
    for rew, g in t.groupby("rewarded"):
        lmo._log_n(log, f"    {OUTCOMES[rew]}", g)
    return lmo.add_rpe_bins(t.reset_index(drop=True))


# --------------------------------------------------------------------------------------
# 1. raw
# --------------------------------------------------------------------------------------
RAW_ME = ["me_bl_precue", "me_bl_preoutcome", "me_early", "me_late", "me_full"]


def _rho_table(t, xcols, ycols):
    """Spearman of each x with each y per session x outcome -> mouse mean -> Wilcoxon."""
    rows = []
    for (rew, subj, ses), g in t.groupby(["rewarded", "subject", "ses_idx"]):
        for x in xcols:
            for y in ycols:
                r = stats.spearmanr(g[x], g[y]).correlation if g[x].nunique() > 1 and g[y].nunique() > 1 else np.nan
                rows.append(dict(rewarded=rew, subject=subj, ses_idx=ses, x=x, y=y, rho=r))
    mouse = pd.DataFrame(rows).groupby(["rewarded", "x", "y", "subject"])["rho"].mean().reset_index()
    summ = []
    for (rew, x, y), g in mouse.groupby(["rewarded", "x", "y"]):
        m, p, n = st.wilcoxon_animals(g["rho"])
        summ.append(dict(outcome=OUTCOMES[rew], x=x, y=y, mean_rho=m, p=p, n_mice=n,
                         n_positive=int((g["rho"] > 0).sum())))
    return mouse, pd.DataFrame(summ)


def raw_me(t):
    """ME levels by RPE bin (session -> mouse means) and Spearman of ME with RPE."""
    ses = t.groupby(["rewarded", "subject", "ses_idx", "rpe_bin"])[RAW_ME].mean()
    mouse = ses.groupby(level=["rewarded", "subject", "rpe_bin"]).mean().reset_index()
    rho_mouse, rho_summ = _rho_table(t, [RPE_COL], RAW_ME)
    return mouse, rho_mouse, rho_summ


def me_vs_licks(t, max_count=14):
    """Spearman of post-outcome ME with the lick measures; mouse-mean ME by ``licks_0_2s``."""
    rho_mouse, rho_summ = _rho_table(t, ["licks_0_2s", "bout_duration", "licks_after_2s"],
                                     ["me_early", "me_late", "me_full"])
    c = t.assign(count=np.minimum(t["licks_0_2s"], max_count))
    ses = c.groupby(["rewarded", "subject", "ses_idx", "count"])[["me_early", "me_late", "me_full"]].mean()
    by_count = ses.groupby(level=["rewarded", "subject", "count"]).mean().reset_index()
    return rho_mouse, rho_summ, by_count


# --------------------------------------------------------------------------------------
# 2. matching
# --------------------------------------------------------------------------------------
def qbin(t, col, k):
    """Quantile bin 0..k-1 of ``col`` within session x outcome (by rank, ties by order)."""
    r = t.groupby(["ses_idx", "rewarded"])[col].rank(method="first", pct=True)
    return np.minimum(np.ceil(r * k) - 1, k - 1).astype(int).to_numpy()


def variant_strata(t):
    """Stratum label per trial for every matching variant (:data:`VARIANTS`)."""
    a2 = np.digitize(t["licks_after_2s"].to_numpy(), AFTER2_EDGES)
    lick_fine = lmo.strata(t, "fine")
    lick_coarse = lmo.strata(t, "coarse")
    me5 = qbin(t, "me_early", ME_Q) * 10 + qbin(t, "me_late", ME_Q)
    me3 = qbin(t, "me_early", ME_Q_BOTH) * 10 + qbin(t, "me_late", ME_Q_BOTH)
    return {"lick": lick_fine.astype(np.int64),
            "lick3": lick_fine.astype(np.int64) * 10 + a2,
            "me": me5.astype(np.int64),
            "lick3_me": (lick_coarse.astype(np.int64) * 10 + a2) * 100 + me3}


def match_on(t, stratum):
    """CEM per session x outcome on a given stratum label (step 1's ``lmo.match`` with the
    stratum supplied). Adds ``stratum``, ``matched``, ``w``, ``cell_ok``."""
    t = t.drop(columns=[c for c in ("stratum", "matched", "w", "cell_ok") if c in t]).copy()
    t["stratum"] = stratum
    key = ["ses_idx", "rewarded"]
    nb = t.groupby(key + ["stratum"])["rpe_bin"].nunique()
    good = nb[nb == N_BINS].reset_index()[key + ["stratum"]].assign(matched=True)
    t = t.merge(good, on=key + ["stratum"], how="left")
    t["matched"] = t["matched"].astype("boolean").fillna(False).astype(bool)
    m = t[t["matched"]]
    n_sb = m.groupby(key + ["stratum", "rpe_bin"])["trial"].transform("size")
    n_s = m.groupby(key + ["stratum"])["trial"].transform("size")
    n_b = m.groupby(key + ["rpe_bin"])["trial"].transform("size")
    n_c = m.groupby(key)["trial"].transform("size")
    t["w"] = 0.0
    t.loc[m.index, "w"] = (n_s / n_c) * n_b / n_sb
    cnt = m.groupby(key + ["rpe_bin"]).size().unstack(fill_value=0).reindex(columns=range(N_BINS), fill_value=0)
    ok = cnt.min(axis=1) >= lmo.MIN_MATCHED_PER_BIN
    t = t.merge(ok.rename("cell_ok").reset_index(), on=key, how="left")
    t["cell_ok"] = t["cell_ok"].astype("boolean").fillna(False).astype(bool)
    return t


def balance(t, measures=BAL_MEASURES):
    """High - low RPE bin difference per usable cell, before (all trials, unweighted) and after
    (matched, weighted), in cell SDs (RPE raw); session -> mouse means."""
    rows = []
    for (rew, subj, ses), g in t[t["cell_ok"]].groupby(["rewarded", "subject", "ses_idx"]):
        hi, lo = (g["rpe_bin"] == N_BINS - 1).to_numpy(), (g["rpe_bin"] == 0).to_numpy()
        w = g["w"].to_numpy()
        for m in measures:
            x = g[m].to_numpy(float)
            sd = 1.0 if m == RPE_COL else np.nanstd(x, ddof=1)
            if not sd > 0:
                continue
            before = (np.nanmean(x[hi]) - np.nanmean(x[lo])) / sd
            after = (lmo._wmean(x[hi], w[hi]) - lmo._wmean(x[lo], w[lo])) / sd
            rows.append(dict(rewarded=rew, subject=subj, ses_idx=ses, measure=m, before=before, after=after))
    d = pd.DataFrame(rows)
    mouse = d.groupby(["rewarded", "measure", "subject"])[["before", "after"]].mean().reset_index()
    return mouse


# --------------------------------------------------------------------------------------
# 3. slopes
# --------------------------------------------------------------------------------------
def signal_rows(signals, keep, windows=WINDOWS):
    """Per trial x kept signal: window values with each baseline (``<w>|bs``, ``<w>|bo``,
    ``<w>|raw``)."""
    sg = signals.merge(keep, on=["ses_idx", "signal"])
    out = sg[["ses_idx", "trial", "region", "site", "signal"]].copy()
    for w in windows:
        if w == "pre_out":
            out["pre_out|bs"] = (sg["baseline_preoutcome"] - sg["baseline_precue"]).to_numpy()
            out["pre_out|bo"] = np.nan
            out["pre_out|raw"] = sg["baseline_preoutcome"].to_numpy()
            continue
        out[f"{w}|bs"] = sg[f"{w}_bs"].to_numpy()
        out[f"{w}|bo"] = (sg[w] - sg["baseline_preoutcome"]).to_numpy()
        out[f"{w}|raw"] = sg[w].to_numpy()
    return out


def response_terms(t, sg, windows=WINDOWS, baselines=tuple(BASELINES)):
    """Per site x session x outcome x window x baseline: RPE slope unmatched (all trials of
    the cell) and matched (weights), on cells usable after matching."""
    d = t[t["cell_ok"]][["subject", "ses_idx", "trial", "rewarded", RPE_COL, "w"]].merge(sg, on=["ses_idx", "trial"])
    me = d["region"] == "ME"
    d.loc[me, "site"] = d.loc[me, "subject"].astype(str) + "|" + d.loc[me, "signal"]
    rows = []
    for (reg, site, subj, ses, rew), g in d.groupby(["region", "site", "subject", "ses_idx", "rewarded"]):
        x = g[RPE_COL].to_numpy(float)
        w = g["w"].to_numpy(float)
        for win in windows:
            for b in baselines:
                y = g[f"{win}|{b}"].to_numpy(float)
                f = np.isfinite(y)
                rows.append(dict(region=reg, site=site, subject=subj, ses_idx=ses, rewarded=rew,
                                 window=win, baseline=b, n_all=int(f.sum()), n_matched=int((f & (w > 0)).sum()),
                                 slope_unmatched=lmo._slope(x, y), slope_matched=lmo._slope(x, y, w)))
    return pd.DataFrame(rows), d


def summarise(sess):
    """session -> site -> mouse; Wilcoxon over mice of unmatched, matched and their difference."""
    s = sess.assign(slope_change=sess["slope_matched"] - sess["slope_unmatched"])
    cols = ["slope_unmatched", "slope_matched", "slope_change"]
    keys = ["region", "rewarded", "window", "baseline"]
    site = s.groupby(keys + ["subject", "site"])[cols].mean()
    mouse = site.groupby(level=keys + ["subject"]).mean().reset_index()
    nses = s.groupby(keys)["ses_idx"].nunique()
    nsite = s.groupby(keys)["site"].nunique()
    rows = []
    for k, g in mouse.groupby(keys):
        for c in cols:
            m, p, n = st.wilcoxon_animals(g[c])
            v = g[c].to_numpy(float)
            v = v[np.isfinite(v)]
            rows.append(dict(zip(keys, k), term=c, mean=m, sem=st.mean_sem(v)[1] if len(v) > 1 else np.nan,
                             p=p, n_mice=n, n_positive=int((v > 0).sum()), n_sites=int(nsite[k]),
                             n_sessions=int(nses[k])))
    out = pd.DataFrame(rows)
    out["outcome"] = out["rewarded"].map(OUTCOMES)
    return mouse, out


def null_check(t, sg, variant, n_perm=N_NULL, seed=0):
    """Weighting null: the matching variables (licks and ME, as rows) shuffled within session x
    outcome, then the same matching; returns the stacked mouse-level summaries."""
    rng = np.random.default_rng(seed)
    cols = ["licks_0_2s", "bout_duration", "licks_to_next_cue", "licks_after_2s", "me_early", "me_late"]
    out = []
    for k in range(n_perm):
        p = t.copy()
        for _, idx in p.groupby(["ses_idx", "rewarded"]).groups.items():
            idx = np.asarray(idx)
            p.loc[idx, cols] = p.loc[rng.permutation(idx), cols].to_numpy()
        m = match_on(p, variant_strata(p)[variant])
        sess, _ = response_terms(m, sg, baselines=("bs",))
        out.append(summarise(sess)[1].assign(perm=k, variant=variant))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig_raw_me(mouse, rho_summ, out):
    """ME levels by RPE tercile within outcome, per mouse."""
    cols = RAW_ME
    lab = {"me_bl_precue": "pre-cue −1–0 s", "me_bl_preoutcome": "pre-outcome −0.2–0 s",
           "me_early": "0–0.5 s", "me_late": "0.5–2 s", "me_full": "0–2 s"}
    fig, axes = plt.subplots(2, len(cols), figsize=(3.0 * len(cols), 6.4))
    for i, rew in enumerate((False, True)):
        g = mouse[mouse["rewarded"] == rew]
        for j, c in enumerate(cols):
            ax = axes[i, j]
            p = g.pivot(index="subject", columns="rpe_bin", values=c)
            for _, row in p.iterrows():
                ax.plot(range(N_BINS), row.to_numpy(), "-o", color="0.7", ms=2.5, lw=0.7)
            ax.plot(range(N_BINS), p.mean().to_numpy(), "-o", color=REGION_COLOR["ME"], lw=2)
            r = rho_summ[(rho_summ["outcome"] == OUTCOMES[rew]) & (rho_summ["y"] == c)].iloc[0]
            ax.set_title(f"{OUTCOMES[rew]}: ME {lab[c]}\nρ(RPE) {r.mean_rho:+.3f}, "
                         f"{r.n_positive}/{r.n_mice} > 0, p {r.p:.2g}", fontsize=8)
            ax.set_xticks(range(N_BINS), [f"RPE {b}" for b in BIN_LABELS], fontsize=7)
            _style(ax)
        axes[i, 0].set_ylabel("ME bottom (floor_sd), mouse mean")
    fig.suptitle("Raw bottom-camera ME by RPE tercile within outcome (grey: mice; colour: mean); "
                 "ρ = Spearman per session, mouse mean, Wilcoxon", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_me_licks(by_count, rho_summ, out):
    """ME vs lick count per mouse, and Spearman ρ of ME with each lick measure."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, rew in enumerate((False, True)):
        ax = axes[i]
        g = by_count[by_count["rewarded"] == rew]
        p = g.pivot(index="subject", columns="count", values="me_full")
        for _, row in p.iterrows():
            ax.plot(p.columns, row.to_numpy(), color="0.7", lw=0.7)
        ax.plot(p.columns, p.mean().to_numpy(), "-o", color=REGION_COLOR["ME"], ms=3, lw=2)
        ax.set_xlabel("licks 0–2 s after outcome (top-coded 14)")
        ax.set_ylabel("ME 0–2 s (floor_sd), mouse mean")
        ax.set_title(f"{OUTCOMES[rew]} (n={len(p)} mice)", fontsize=9)
        _style(ax)
    ax = axes[2]
    xs = ["licks_0_2s", "bout_duration", "licks_after_2s"]
    ys = ["me_early", "me_late", "me_full"]
    k = 0
    ticks = []
    for x in xs:
        for y in ys:
            for j, rew in enumerate((False, True)):
                r = rho_summ[(rho_summ["outcome"] == OUTCOMES[rew]) & (rho_summ["x"] == x) & (rho_summ["y"] == y)].iloc[0]
                ax.bar(k + (j - 0.5) * 0.4, r.mean_rho, 0.38, color="#E69F00" if rew else "0.55",
                       label=OUTCOMES[rew] if k == 0 else None)
            ticks.append(f"{x.replace('_', ' ')}\n× {y[3:]}")
            k += 1
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(k), ticks, fontsize=6, rotation=60)
    ax.set_ylabel("Spearman ρ (session → mouse mean)")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    fig.suptitle("Post-outcome ME and licking", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_balance(bal, surv, out):
    """Balance per variant (columns) and outcome (rows) + kept fraction per bin."""
    ms = [m for m in BAL_MEASURES]
    short = {"licks_0_2s": "licks\n0–2", "bout_duration": "bout\ndur", "licks_to_next_cue": "licks\nto cue",
             "bout_licks": "bout\nlicks", "me_early": "ME\n0–0.5", "me_late": "ME\n0.5–2", "me_full": "ME\n0–2",
             "me_bl_precue": "ME\npre-cue", "me_bl_preoutcome": "ME\npre-out", RPE_COL: "RPE\n(raw)"}
    fig, axes = plt.subplots(2, len(VARIANTS) + 1, figsize=(4.0 * (len(VARIANTS) + 1), 7.5))
    for i, rew in enumerate((False, True)):
        for j, v in enumerate(VARIANTS):
            ax = axes[i, j]
            g = bal[(bal["variant"] == v) & (bal["rewarded"] == rew)]
            for k, m in enumerate(ms):
                h = g[g["measure"] == m]
                ax.scatter(np.full(len(h), k - 0.15), h["before"], color="0.6", s=7)
                ax.scatter(np.full(len(h), k + 0.15), h["after"], color=VARIANT_COLOR[v], s=7)
                ax.plot([k - 0.3, k], [h["before"].mean()] * 2, color="0.3", lw=1.5)
                ax.plot([k, k + 0.3], [h["after"].mean()] * 2, color="k", lw=1.5)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_ylim(-0.9, 0.9)
            ax.text(len(ms) - 1, 0.82, "RPE off scale" if g.loc[g.measure == RPE_COL, "before"].max() > 0.9 else "",
                    ha="right", fontsize=6)
            ax.set_xticks(range(len(ms)), [short[m] for m in ms], fontsize=6)
            ax.set_title(f"{OUTCOMES[rew]}: {VARIANT_LABEL[v]}", fontsize=8)
            _style(ax)
        axes[i, 0].set_ylabel("high − low RPE bin (cell SDs)\ngrey before, colour after")
        ax = axes[i, -1]
        x = np.arange(N_BINS)
        for k, v in enumerate(VARIANTS):
            s = surv[(surv["variant"] == v) & (surv["rewarded"] == rew)].groupby("rpe_bin")[["before", "matched_cell_ok"]].sum()
            ax.bar(x + (k - 1.5) * 0.2, (s["matched_cell_ok"] / s["before"]).to_numpy(), 0.19,
                   color=VARIANT_COLOR[v], label=VARIANT_LABEL[v])
        ax.set_xticks(x, [f"RPE {b}" for b in BIN_LABELS])
        ax.set_ylim(0, 1.45)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel("fraction of trials kept")
        ax.set_title(f"{OUTCOMES[rew]}: trials kept", fontsize=8)
        _style(ax)
    axes[0, -1].legend(frameon=False, fontsize=6, loc="upper left")
    fig.suptitle("Balance (mouse means; bars = mean over mice) and survival per matching variant; "
                 "RPE row is the raw RPE contrast (≈0.5–0.6, clipped)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_slopes(summ, baseline, out):
    """Forest plot: RPE slope (mouse mean ± SEM) per window, unmatched and every variant."""
    keys = ["unmatched"] + VARIANTS
    fig, axes = plt.subplots(len(REGIONS), 2, figsize=(11, 3.1 * len(REGIONS)))
    for i, reg in enumerate(REGIONS):
        for j, rew in enumerate((False, True)):
            ax = axes[i, j]
            for k, v in enumerate(keys):
                vv = "me" if v == "unmatched" else v
                term = "slope_unmatched" if v == "unmatched" else "slope_matched"
                g = summ[(summ["variant"] == vv) & (summ["region"] == reg) & (summ["rewarded"] == rew)
                         & (summ["baseline"] == baseline) & (summ["term"] == term)].set_index("window").reindex(WINDOWS)
                x = np.arange(len(WINDOWS)) + (k - 2) * 0.14
                sig = g["p"].to_numpy() < 0.05
                ax.errorbar(x, g["mean"], g["sem"], fmt="none", ecolor=VARIANT_COLOR[v], lw=1)
                ax.scatter(x[sig], g["mean"].to_numpy()[sig], color=VARIANT_COLOR[v], s=18, zorder=3,
                           label=VARIANT_LABEL[v] if (i == 0 and j == 0) else None)
                ax.scatter(x[~sig], g["mean"].to_numpy()[~sig], facecolor="white", edgecolor=VARIANT_COLOR[v],
                           s=18, zorder=3)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(range(len(WINDOWS)), [WINDOW_LABEL[w] for w in WINDOWS], fontsize=7)
            n = summ[(summ["region"] == reg) & (summ["rewarded"] == rew) & (summ["variant"] == "me")]["n_mice"].max()
            ax.set_title(f"{REGION_LABEL[reg]}, {OUTCOMES[rew]} (n={n} mice)", fontsize=9)
            ax.set_ylabel("RPE slope (z / RPE)")
            _style(ax)
    axes[0, 0].legend(frameon=False, fontsize=6, loc="best")
    fig.suptitle(f"RPE slope within outcome, {BASELINES[baseline]}: mouse mean ± SEM; "
                 "filled = Wilcoxon p < 0.05 over mice", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# run / main
# --------------------------------------------------------------------------------------
def run(data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR, log=None, n_null=N_NULL):
    log = [] if log is None else log
    table = session_table_from_asset(data_dir)
    keep, sites = select_me(table, me_root, log=log)
    poor = lmo.poor_fit_sessions(data_dir, log)
    trials, signals = s4.load(table_dir)
    log.append(("== matching set (sessions with usable ME and a kept ME site)", np.nan, np.nan))
    t = trial_set_me(trials, signals, keep, poor, log)
    res = dict(keep=keep, sites=sites, trials=t, log=log)
    res["raw_me_mouse"], res["raw_me_rho_mouse"], res["raw_me_rho"] = raw_me(t)
    res["me_lick_rho_mouse"], res["me_lick_rho"], res["me_by_count"] = me_vs_licks(t)
    sg = signal_rows(signals, keep)
    lmo._log_n(log, "signal rows of the kept (session, signal) pairs",
               sg.merge(t[["ses_idx", "subject"]].drop_duplicates(), on="ses_idx"))
    strata = variant_strata(t)
    surv, cells, bal, sess, summ, mouse = [], [], [], [], [], []
    for v in VARIANTS:
        m = match_on(t, strata[v])
        s_, c_ = lmo.survival(m)
        surv.append(s_.assign(variant=v))
        cells.append(c_.assign(variant=v))
        bal.append(balance(m).assign(variant=v))
        se, d = response_terms(m, sg)
        lmo._log_n(log, f"[{v}] trial x signal rows in usable cells", d, "site")
        sess.append(se.assign(variant=v))
        mo, su = summarise(se)
        mouse.append(mo.assign(variant=v))
        summ.append(su.assign(variant=v))
    res.update(survival=pd.concat(surv), cells=pd.concat(cells), balance=pd.concat(bal),
               sessions=pd.concat(sess), mouse=pd.concat(mouse), summary=pd.concat(summ))
    if n_null:
        res["null"] = pd.concat([null_check(t, sg, v, n_null) for v in ("me", "lick3_me")])
    return res


def main(data_dir=DATA_DIR, me_root=ME_ROOT, out_dir=OUT_DIR, table_dir=TABLE_DIR, n_null=N_NULL):
    os.makedirs(out_dir, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = run(data_dir, me_root, table_dir, n_null=n_null)
    lmo.print_log(res["log"])
    pd.DataFrame(res["log"], columns=["step", "N", "animals"]).to_csv(f"{out_dir}/log.csv", index=False)
    for k in ("raw_me_mouse", "raw_me_rho", "me_lick_rho", "me_by_count", "survival", "cells", "balance",
              "mouse", "summary", "sites"):
        res[k].to_csv(f"{out_dir}/{k}.csv", index=False)
    res["sessions"].to_parquet(f"{out_dir}/sessions.parquet")
    if "null" in res:
        res["null"].to_csv(f"{out_dir}/null_shuffled_summary.csv", index=False)
    with open(f"{out_dir}/settings.txt", "w") as f:
        f.write(f"table_dir={table_dir}\nvariants={VARIANTS}\nAFTER2_EDGES={AFTER2_EDGES}\n"
                f"ME_Q={ME_Q}\nME_Q_BOTH={ME_Q_BOTH}\n")
    fig_raw_me(res["raw_me_mouse"], res["raw_me_rho"], f"{out_dir}/m10s2_a_raw_me_by_rpe.png")
    fig_me_licks(res["me_by_count"], res["me_lick_rho"], f"{out_dir}/m10s2_a2_me_vs_licks.png")
    fig_balance(res["balance"], res["survival"], f"{out_dir}/m10s2_b_balance_survival.png")
    for b in ("bs", "bo"):
        fig_slopes(res["summary"], b, f"{out_dir}/m10s2_c_rpe_slope_{b}.png")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--me-root", default=ME_ROOT)
    ap.add_argument("--table-dir", default=TABLE_DIR, help="S-4 trial table (e.g. trial_table_v2)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--n-null", type=int, default=N_NULL)
    a = ap.parse_args()
    main(a.data_dir, a.me_root, a.out_dir, a.table_dir, a.n_null)
