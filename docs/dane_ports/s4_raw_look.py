"""S-4, step 1: raw look before the per-trial table.

Raw average DA / NE / ME around the outcome (rewarded vs unrewarded, per animal) and raw
lick measures per trial by outcome. No model, no baseline subtraction in the main figure.

Selection: M-3's site rule on DANE_bilateral, counting only sessions with usable bottom-camera
ME (``analysis.task_regression.select_sites``). Trials: responded (``animal_response < 2``),
minus auto-water trials (``extra_reward``) and the trial after one. Traces and lick measures
are cut at the next go cue. Averaging: trials -> session -> site -> animal (within region);
ME: session -> animal.

Run from ``code/dane``:  python ../../docs/dane_ports/s4_raw_look.py OUT_DIR [N_JOBS]
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from shared import config as cfg
from shared import fip_sessions as fsn
from shared.motion_energy import me_sessions
from shared.selection import session_table_from_asset
from analysis.task_regression import select_sites  # exploration script only; modules don't do this

warnings.filterwarnings("ignore")
DATA = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/s4/raw"
N_JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
FS = 20.0
LAGS = np.arange(-2.0, 4.0 + 1e-9, 1 / FS)      # s from the outcome
BOUT_GAP_S = 0.7                                 # lick bouts split at gaps > 0.7 s (bu.lick_bouts)
TRIAL_COLS = list(fsn.TRIAL_COLS) + ["choice_time_in_session", "extra_reward", "Q_chosen", "Q_sum",
                                     "RPE_earned"]
# candidate outcome windows (s from the outcome; outcome = choice within 1 ms here)
WINDOWS = {"early 0–0.5": (0.0, 0.5), "late 0.5–2": (0.5, 2.0), "full 0–2": (0.0, 2.0),
           "Rachel 0.33–1 (fip_15)": (0.33, 1.0), "Rachel 0.33–1.5 (asset column)": (0.33, 1.5)}
REGION_ORDER = ["PL", "latNAcc", "medNAcc"]
SIG_LABEL = {"PL": "NE (PL LC axons)", "latNAcc": "DA (lateral NAc)", "medNAcc": "DA (medial NAc)"}
COND_COLOR = {"rewarded": "#E69F00", "unrewarded": "#7f7f7f"}
os.makedirs(OUT, exist_ok=True)


def trial_filter(tr):
    """Responded, minus auto water and the trial after; returns (kept table, counts)."""
    tr = tr.reset_index(drop=True)
    resp = (tr["animal_response"] < 2).to_numpy()
    auto = tr["extra_reward"].fillna(0).astype(float).to_numpy() > 0
    after = np.r_[False, auto[:-1]]
    keep = resp & ~auto & ~after
    n = dict(trials=len(tr), responded=int(resp.sum()), auto_water=int((resp & auto).sum()),
             after_auto=int((resp & ~auto & after).sum()), kept=int(keep.sum()))
    out = tr[keep].copy()
    out["next_cue"] = np.r_[tr["goCue_start_time_in_session"].to_numpy()[1:], np.inf][keep]
    out["rewarded"] = out["earned_reward"].astype(float) > 0
    return out, n


def peri(x, t0, fs, times, stops):
    """Trials x lags of ``x`` around ``times``; NaN after each trial's stop (next go cue)."""
    idx = np.round((times[:, None] + LAGS[None, :] - t0) * fs).astype(int)
    ok = (idx >= 0) & (idx < len(x))
    out = np.full(idx.shape, np.nan)
    out[ok] = x[idx[ok]]
    out[(times[:, None] + LAGS[None, :]) >= stops[:, None]] = np.nan
    return out


def lick_measures(tr, licks, lick_side):
    """One row per kept trial: RT and the basic lick parameters, each cut at the next go cue."""
    rows = []
    for _, t in tr.iterrows():
        cue, ch, stop = t["goCue_start_time_in_session"], t["choice_time_in_session"], t["next_cue"]
        in_trial = (licks >= cue) & (licks < stop)
        lk, sd = licks[in_trial], lick_side[in_trial]
        post = lk[lk >= ch - 1e-6]
        # first bout: from the choice lick, gaps <= BOUT_GAP_S
        if len(post):
            gaps = np.diff(post)
            end = np.argmax(gaps > BOUT_GAP_S) if (gaps > BOUT_GAP_S).any() else len(gaps)
            bout = post[:end + 1]
            bout_sides = sd[lk >= ch - 1e-6][:end + 1]
        else:
            bout, bout_sides = post, np.array([])
        n_b = len(bout)
        dur = bout[-1] - bout[0] if n_b > 1 else 0.0
        ili = np.diff(bout)
        rows.append(dict(
            trial=t["trial"], rewarded=t["rewarded"],
            rt=ch - cue,
            licks_cue_to_choice=int(((lk >= cue) & (lk < ch - 1e-6)).sum()),
            licks_0_2s=int(((post >= ch) & (post < ch + 2.0)).sum()),
            licks_to_next_cue=len(post),
            bout_licks=n_b, bout_duration=dur,
            bout_rate=(n_b - 1) / dur if dur > 0 else np.nan,
            bout_median_ili=np.median(ili) if len(ili) else np.nan,
            bout_frac_first_spout=np.mean(bout_sides == bout_sides[0]) if n_b else np.nan,
            last_lick_after_choice=(post[-1] - ch) if len(post) else np.nan,
            time_to_next_cue=stop - ch,
        ))
    return pd.DataFrame(rows)


def one_session(args):
    rec, chans = args
    tr, n = trial_filter(rec["trials"])
    out_t = tr["reward_outcome_time_in_session"].to_numpy(float)
    stops = tr["next_cue"].to_numpy(float)
    traces = []
    sigs = {ch: rec["z"][ch] for ch in chans}
    sigs["ME"] = rec["me"]
    for name, x in sigs.items():
        m = peri(np.asarray(x, float), rec["t0"], rec["fs"], out_t, stops)
        for cond in ("rewarded", "unrewarded"):
            sel = tr["rewarded"].to_numpy() == (cond == "rewarded")
            traces.append(dict(ses_idx=rec["ses_idx"], subject=rec["subject_id"], signal=name,
                               cond=cond, n=int(sel.sum()),
                               trace=np.nanmean(m[sel], axis=0) if sel.any() else np.full(len(LAGS), np.nan)))
    le = rec["lick_events"].sort_values("timestamps")
    lm = lick_measures(tr, le["timestamps"].to_numpy(), le["event"].to_numpy())
    lm.insert(0, "subject", rec["subject_id"])
    lm.insert(1, "ses_idx", rec["ses_idx"])
    return traces, lm, dict(ses_idx=rec["ses_idx"], subject=rec["subject_id"], **n)


def main():
    log = []
    table = session_table_from_asset(DATA)
    me_ok = me_sessions(ME_ROOT, "BottomCamera")
    sites, load_rows, chans = select_sites(table, me_ok, log=log)
    recs = fsn.load_sessions(load_rows, [DATA], fs=FS, window="stored", me_root=ME_ROOT,
                             camera="BottomCamera", me_norm="floor_sd", onset_fs=None,
                             trial_cols=TRIAL_COLS, verbose=False)
    log.append(("sessions read", len(recs), len({r["subject_id"] for r in recs})))
    recs = [r for r in recs if r["me_status"] == "ok"]
    log.append(("with ME (used)", len(recs), len({r["subject_id"] for r in recs})))
    with ProcessPoolExecutor(N_JOBS) as ex:
        res = list(ex.map(one_session, [(r, chans[r["ses_idx"]]) for r in recs]))
    traces = pd.DataFrame([t for r in res for t in r[0]])
    licks = pd.concat([r[1] for r in res], ignore_index=True)
    ntab = pd.DataFrame([r[2] for r in res])
    tot = ntab[["trials", "responded", "auto_water", "after_auto", "kept"]].sum()
    log += [("trials in used sessions", int(tot.trials), ntab.subject.nunique()),
            ("  responded", int(tot.responded), np.nan),
            ("  dropped: auto water", int(tot.auto_water), np.nan),
            ("  dropped: trial after auto water", int(tot.after_auto), np.nan),
            ("trials kept", int(tot.kept), np.nan),
            ("  rewarded / unrewarded", f"{int(licks.rewarded.sum())} / {int((~licks.rewarded).sum())}", np.nan)]
    log = pd.DataFrame(log, columns=["step", "N", "animals"])
    log.to_csv(f"{OUT}/counts.csv", index=False)
    print(log.to_string(index=False))
    licks.to_csv(f"{OUT}/lick_measures_trials.csv", index=False)
    traces["region"] = traces["signal"].map(lambda s: "ME" if s == "ME" else cfg.region_of(s))
    traces["site"] = [s if s == "ME" else cfg.site_id(a, s) for a, s in zip(traces.subject, traces.signal)]
    pd.to_pickle(traces, f"{OUT}/traces_sessions.pkl")
    fig_responses(traces)
    fig_licks(licks)


def animal_traces(traces, region, cond):
    """animals x lags: session -> site -> animal means."""
    g = traces[(traces.region == region) & (traces.cond == cond)]
    site = g.groupby(["subject", "site"])["trace"].apply(lambda s: np.nanmean(np.stack(s), 0))
    an = site.groupby(level=0).apply(lambda s: np.nanmean(np.stack(s), 0))
    return np.stack(an.values), list(an.index)


def fig_responses(traces):
    regions = [r for r in REGION_ORDER if (traces.region == r).any()] + ["ME"]
    fig, axes = plt.subplots(len(regions), 2, figsize=(13, 3.1 * len(regions)), squeeze=False)
    summary = []
    for i, reg in enumerate(regions):
        ax, axd = axes[i]
        arrs = {}
        for cond in ("rewarded", "unrewarded"):
            a, subj = animal_traces(traces, reg, cond)
            arrs[cond] = a
            for row in a:
                ax.plot(LAGS, row, color=COND_COLOR[cond], lw=0.5, alpha=0.35)
            m, se = np.nanmean(a, 0), np.nanstd(a, 0, ddof=1) / np.sqrt(len(a))
            ax.plot(LAGS, m, color=COND_COLOR[cond], lw=2, label=f"{cond}")
            ax.fill_between(LAGS, m - se, m + se, color=COND_COLOR[cond], alpha=0.2, lw=0)
        d = arrs["rewarded"] - arrs["unrewarded"]
        for row in d:
            axd.plot(LAGS, row, color="k", lw=0.5, alpha=0.3)
        md, sed = np.nanmean(d, 0), np.nanstd(d, 0, ddof=1) / np.sqrt(len(d))
        axd.plot(LAGS, md, color="k", lw=2)
        axd.fill_between(LAGS, md - sed, md + sed, color="k", alpha=0.15, lw=0)
        # where the animal-mean difference peaks, and how wide
        post = LAGS >= 0
        k = np.nanargmax(np.abs(md[post]))
        summary.append(dict(signal=reg, n_animals=len(d), peak_diff_time_s=LAGS[post][k], peak_diff=md[post][k]))
        n_an = len(arrs["rewarded"])
        lab = SIG_LABEL.get(reg, "ME, bottom camera (SD above p1)")
        ax.set_title(f"{lab}: {n_an} mice", loc="left", fontsize=10)
        axd.set_title(f"rewarded − unrewarded (thin: mice)", loc="left", fontsize=10)
        for a_ in (ax, axd):
            a_.axvline(0, color="k", lw=0.6)
            a_.axhline(0, color="0.6", lw=0.6, ls=":")
            a_.spines[["top", "right"]].set_visible(False)
        ytop = axd.get_ylim()[1]
        for j, (wname, (lo, hi)) in enumerate(WINDOWS.items()):
            y = ytop * (1 - 0.07 * (j + 1))
            axd.plot([lo, hi], [y, y], lw=3, color=plt.cm.tab10(j), solid_capstyle="butt",
                     label=wname if i == 0 else None)
        ax.set_ylabel("z" if reg != "ME" else "ME (SD above p1)")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    axes[0, 1].legend(fontsize=7, loc="lower right", title="candidate windows", title_fontsize=7)
    for a_ in axes[-1]:
        a_.set_xlabel("time from outcome (s)")
    fig.suptitle("Raw responses around the outcome (z-scored over the session; no baseline subtraction; "
                 "cut at the next go cue)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/responses.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(summary).to_csv(f"{OUT}/response_peaks.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


LICK_COLS = {"rt": "RT: choice − go cue (s)", "licks_cue_to_choice": "licks go cue → choice",
             "licks_0_2s": "licks 0–2 s after choice", "licks_to_next_cue": "licks choice → next cue",
             "bout_licks": "first bout: licks", "bout_duration": "first bout: duration (s)",
             "bout_rate": "first bout: rate (Hz)", "bout_median_ili": "first bout: median ILI (s)",
             "bout_frac_first_spout": "first bout: fraction on first spout",
             "last_lick_after_choice": "last lick after choice (s)", "time_to_next_cue": "choice → next go cue (s)"}


def fig_licks(lm):
    cols = list(LICK_COLS)
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    rows = []
    for ax, c in zip(axes.flat, cols):
        a = lm.groupby(["subject", "rewarded"])[c].median().unstack()
        for subj, r in a.iterrows():
            ax.plot([0, 1], [r.get(True), r.get(False)], color="0.7", lw=0.8)
        ax.scatter(np.zeros(len(a)), a[True], color=COND_COLOR["rewarded"], s=18, zorder=3)
        ax.scatter(np.ones(len(a)), a[False], color=COND_COLOR["unrewarded"], s=18, zorder=3)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["rewarded", "unrewarded"]); ax.set_xlim(-0.4, 1.4)
        ax.set_title(LICK_COLS[c], fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        pooled = lm.groupby("rewarded")[c]
        rows.append(dict(measure=c, rewarded_median=pooled.median()[True], unrewarded_median=pooled.median()[False],
                         mice_rew_gt_unrew=f"{int((a[True] > a[False]).sum())}/{len(a)}",
                         nan_frac=lm[c].isna().mean()))
    axes.flat[-1].axis("off")
    fig.suptitle(f"Lick measures per trial by outcome: median per mouse ({lm.subject.nunique()} mice, "
                 f"{len(lm)} trials; cut at the next go cue)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/lick_measures.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # pooled distributions
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, c in zip(axes.flat, cols):
        v = lm[c].dropna()
        hi = np.nanpercentile(v, 99)
        lo = min(0, np.nanpercentile(v, 1))
        bins = np.linspace(lo, hi, 40) if v.nunique() > 20 else np.arange(v.min() - 0.5, min(v.max(), hi) + 1.5)
        for cond, sel in (("rewarded", lm.rewarded), ("unrewarded", ~lm.rewarded)):
            ax.hist(lm.loc[sel, c].dropna(), bins=bins, density=True, histtype="step", lw=1.5,
                    color=COND_COLOR[cond], label=cond)
        ax.set_title(LICK_COLS[c], fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle("Lick measures, pooled trial distributions (density; 1–99th percentile range)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/lick_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(f"{OUT}/lick_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
