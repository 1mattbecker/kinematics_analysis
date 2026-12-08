"""M-12 streaks, step 1 (raw): pre-cue level by the number of consecutive rewards / non-rewards before the trial.

Rachel and Kenta's tonic-value figure: the pre-cue baseline (mean z over the 1 s before the go cue) against
``num_reward_past`` of the previous trial (``rachel_analysis_utils.analysis_utils.enrich_df_trials``, Dockerfile
pin ``864550d``): the run length of consecutive same-outcome trials ending at that trial, + for rewarded
(``earned_reward + extra_reward``), - for not (no-response trials count as not rewarded). Plotted from -6 to +6.
Here: their streak definition, called on the asset's ``df_trials``, joined to M-12's per-trial pre-cue level
(``site_trials.parquet``, -1..0 s from the go cue, z over the stored grid).

Also a version that ends a streak at a no-response trial (``streak_resp``: NaN when the previous trial got no
response), because the impulse-response model treats a skipped trial as no outcome.

Trials: all trials with a pre-cue level (``all``) and M-12's included trials (``include``).
Outputs ``scratch/dane/m12/streaks/``: ``streak_means_per_mouse.csv``, ``streak_site_session_rho.csv``,
``counts.csv``, ``fig1_streaks_raw.png``.
Run:  python docs/dane_ports/m12_streaks.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from rachel_analysis_utils.analysis_utils import enrich_df_trials  # noqa: E402

DATA = "/root/capsule/data/DANE_bilateral"
SITE_TRIALS = "/root/capsule/scratch/dane/m12/precue_state/site_trials.parquet"
OUT = "/root/capsule/scratch/dane/m12/streaks"
REGIONS = {"latNAcc": "DA (lateral NAc)", "PL": "NE (PL)", "medNAcc": "DA (medial NAc)"}
COL = {"latNAcc": "#D55E00", "PL": "#0072B2", "medNAcc": "#E69F00"}
MAXK = 6
MIN_N = 5          # trials a mouse needs at a streak value to count there
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def streaks(ses):
    subj = ses.split("_")[0]
    t = pd.read_parquet(f"{DATA}/{subj}/{ses}/df_trials.parquet")
    t = enrich_df_trials(t.sort_values("trial").reset_index(drop=True))
    out = pd.DataFrame(dict(session=ses, trial=t.trial.to_numpy()))
    out["streak"] = t.num_reward_past.shift(1).to_numpy()          # Rachel's pairing (shift by one)
    resp = (t.animal_response < 2).to_numpy()
    rew = (t.earned_reward.astype(float) + t.extra_reward.astype(float)).to_numpy() > 0
    # streak that ends at a no-response trial: count consecutive same-outcome responded trials
    k = np.full(len(t), np.nan)
    run = 0
    for i in range(len(t)):
        if not resp[i]:
            run = 0
            k[i] = np.nan
            continue
        if run != 0 and np.sign(run) == (1 if rew[i] else -1):
            run += np.sign(run)
        else:
            run = 1 if rew[i] else -1
        k[i] = run
    out["streak_resp"] = np.r_[np.nan, k[:-1]]
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_parquet(SITE_TRIALS, columns=["subject", "session", "trial", "region", "site", "pre", "include"])
    d = d[d.region.isin(REGIONS)]
    st = pd.concat([streaks(s) for s in sorted(d.session.unique())])
    d = d.merge(st, on=["session", "trial"], how="left")
    counts = []
    for reg in REGIONS:
        x = d[d.region == reg]
        for sub, m in [("all", np.isfinite(x.pre)), ("include", x.include & np.isfinite(x.pre))]:
            y = x[m]
            counts.append(dict(region=reg, trials=sub, site_trials=len(y), with_streak=int(y.streak.notna().sum()),
                               in_range=int(y.streak.abs().le(MAXK).sum()), site_sessions=(y.site + y.session).nunique(),
                               mice=y.subject.nunique()))
    counts = pd.DataFrame(counts)
    counts.to_csv(f"{OUT}/counts.csv", index=False)
    print(counts.to_string(index=False))

    rows, rho = [], []
    for sub in ("all", "include"):
        for col in ("streak", "streak_resp"):
            x = d[np.isfinite(d.pre) & d[col].abs().le(MAXK) & (d.include if sub == "include" else True)]
            m = x.groupby(["region", "subject", col]).pre.agg(["mean", "size"]).reset_index()
            m = m[m["size"] >= MIN_N].rename(columns={col: "k"})
            m["trials"], m["streak_def"] = sub, col
            rows.append(m)
            for (reg, site, ses), g in x.groupby(["region", "site", "session"]):
                if g[col].nunique() >= 4 and len(g) >= 50:
                    r, p = spearmanr(g[col], g.pre)
                    rho.append(dict(region=reg, site=site, session=ses, trials=sub, streak_def=col, rho=r, p=p,
                                    n=len(g), subject=g.subject.iloc[0]))
    M = pd.concat(rows)
    R = pd.DataFrame(rho)
    M.to_csv(f"{OUT}/streak_means_per_mouse.csv", index=False)
    R.to_csv(f"{OUT}/streak_site_session_rho.csv", index=False)
    rs = (R.groupby(["region", "trials", "streak_def"])
          .agg(site_sessions=("rho", "size"), median_rho=("rho", "median"),
               sig_pos=("p", lambda p: int(((p < 0.05) & (R.loc[p.index, "rho"] > 0)).sum())),
               sig_neg=("p", lambda p: int(((p < 0.05) & (R.loc[p.index, "rho"] < 0)).sum()))).reset_index())
    mouse_rho = R.groupby(["region", "trials", "streak_def", "subject"]).rho.mean().reset_index()
    rs = rs.merge(mouse_rho.groupby(["region", "trials", "streak_def"]).rho
                  .agg(mouse_mean_rho="mean", mice="size", mice_pos=lambda v: int((v > 0).sum()),
                       p_mice=lambda v: wilcoxon(v).pvalue if len(v) > 1 else np.nan).reset_index())
    rs.to_csv(f"{OUT}/streak_rho_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(rs.round(3).to_string(index=False))

    # figure: rows = region, cols = (all, Rachel's streak), (include, Rachel's), (all, streak ends at no-response),
    # then distribution of site-session rho
    combos = [("all", "streak"), ("include", "streak"), ("all", "streak_resp")]
    titles = ["Rachel's streak, all trials", "Rachel's streak, M-12 included trials",
              "streak ends at a no-response trial, all trials"]
    fig, ax = plt.subplots(len(REGIONS), 4, figsize=(14, 3.2 * len(REGIONS)))
    for i, reg in enumerate(REGIONS):
        for j, (sub, col) in enumerate(combos):
            a = ax[i, j]
            m = M[(M.region == reg) & (M.trials == sub) & (M.streak_def == col)]
            for _, g in m.groupby("subject"):
                g = g.sort_values("k")
                a.plot(g.k, g["mean"], color="0.8", lw=0.6)
            s = m.groupby("k")["mean"].agg(["mean", "sem", "size"]).reset_index()
            a.errorbar(s.k, s["mean"], s["sem"], color=COL[reg], marker="o", capsize=2, lw=1.5)
            a.axvline(0, color="k", lw=0.4)
            a.set_xticks(range(-MAXK, MAXK + 1))
            a.set_title(f"{REGIONS[reg]}: {titles[j]}", fontsize=7)
            a.set_xlabel("streak before the trial (− unrewarded, + rewarded)")
            if j == 0:
                a.set_ylabel("pre-cue level, z (−1–0 s)")
        a = ax[i, 3]
        r = R[(R.region == reg) & (R.trials == "all") & (R.streak_def == "streak")]
        a.hist(r.rho, bins=np.linspace(-0.6, 0.6, 31), color=COL[reg])
        sig = r[(r.p < 0.05)]
        a.set_title(f"{REGIONS[reg]}: Spearman ρ(streak, pre) per site-session\n"
                    f"{len(r)} site-sessions; p<0.05: {int((sig.rho > 0).sum())} +, {int((sig.rho < 0).sum())} −",
                    fontsize=7)
        a.axvline(0, color="k", lw=0.4)
    fig.suptitle(f"Pre-cue level by consecutive outcomes before the trial (mice grey, mean ± SEM over mice; "
                 f"a mouse counts at a streak value with ≥ {MIN_N} trials)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_streaks_raw.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
