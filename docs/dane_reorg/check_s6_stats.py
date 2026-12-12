"""Stage 6 checker: (1) independent refit of the section 5 pre-cue slopes and the identity
(change in RPE slope = - sum gain x covariate slope), (2) how collinear RPE is with the lags + elapsed set and with
the tail, per signal, (3) the number of parameters in the seconds-vs-trials comparisons.

Run from code/dane:  python ../../docs/dane_reorg/check_s6_stats.py [FOLDER_WITH_precue_state_TABLES]
Reads s5_rows.parquet and s5_slope_fits.csv (a run's output); writes /root/capsule/scratch/dane/reorg_check/s6_stats_*.csv
"""
import os
import sys
import numpy as np
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/reorg/precue_state"
OUT = "/root/capsule/scratch/dane/reorg_check"
d = pd.read_parquet(f"{SRC}/s5_rows.parquet")
fits = pd.read_csv(f"{SRC}/s5_slope_fits.csv")
d = d[d.s5_ok].copy()
lags = [f"R{k}" for k in range(1, 7)]
el = ["log_s_resp", "log_s_lastR"]
sets = {"none": [], "tail": ["tail_cue"], "lags + elapsed": lags + el, "tail + lags + elapsed": ["tail_cue"] + lags + el}


def design(g, covs):
    r = g["rewarded"].astype(float).to_numpy()
    x = g["RPE_earned"].to_numpy(float)
    cols = [np.ones(len(g)), r, x * r, x * (1 - r), g["trial_frac"].to_numpy(float)] + [g[c].to_numpy(float) for c in covs]
    return np.column_stack(cols)


# ---- (1) independent refit and identity on a sample of site-sessions
rng = np.random.default_rng(0)
rows = []
for reg in ("latNAcc", "PL", "ME"):
    keys = d[d.region == reg].groupby(["site", "ses_idx"]).size().reset_index()
    pick = keys.sample(12, random_state=1)
    for site, ses in zip(pick.site, pick.ses_idx):
        g = d[(d.region == reg) & (d.site == site) & (d.ses_idx == ses)]
        y = g["pre"].to_numpy(float)
        res = dict(region=reg, site=site, ses=ses, n=len(g))
        b0 = np.linalg.lstsq(design(g, []), y, rcond=None)[0]
        for name, covs in list(sets.items())[1:]:
            X = design(g, covs)
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            f = fits[(fits.site == site) & (fits.ses_idx == ses) & (fits.nuisance == "trial_frac") & (fits.covset == name)]
            res[f"{name}: stored rpe_unrew"] = f["rpe_unrew"].iloc[0] if len(f) else np.nan
            res[f"{name}: refit rpe_unrew"] = b[3]
            # identity: b0[3] - b[3] = sum_c b_c * (slope of covariate c on the unrewarded-RPE column, same design as the base model)
            Xb = design(g, [])
            aux = np.linalg.lstsq(Xb, X[:, 5:], rcond=None)[0][3]     # slope of each covariate on rpe_unrew
            res[f"{name}: identity resid"] = (b0[3] - b[3]) - (b[5:] @ aux)
        f0 = fits[(fits.site == site) & (fits.ses_idx == ses) & (fits.nuisance == "trial_frac") & (fits.covset == "none")]
        res["none: stored rpe_unrew"] = f0["rpe_unrew"].iloc[0] if len(f0) else np.nan
        res["none: refit rpe_unrew"] = b0[3]
        rows.append(res)
R = pd.DataFrame(rows)
sc = [c for c in R if "refit" in c]
print("max |refit - stored| rpe_unrew:", max(np.nanmax(np.abs(R[c] - R[c.replace('refit', 'stored')])) for c in sc))
print("max |identity resid|:", R[[c for c in R if "identity" in c]].abs().max().max())
R.to_csv(f"{OUT}/s6_stats_refit.csv", index=False)

# ---- (2) collinearity of RPE with the covariate sets (unrewarded rows, within site x session, with trial_frac)
col = []
for (reg, subj, site, ses), g in d[d.rewarded == 0].groupby(["region", "subject", "site", "ses_idx"]):
    if len(g) < 30 or g.RPE_earned.std() < 0.05:
        continue
    x = g["RPE_earned"].to_numpy(float)
    out = dict(region=reg, subject=subj, site=site, ses=ses, n=len(g))
    for name, covs in sets.items():
        if not covs:
            continue
        Z = np.column_stack([np.ones(len(g)), g["trial_frac"].to_numpy(float)] + [g[c].to_numpy(float) for c in covs])
        beta = np.linalg.lstsq(Z, x, rcond=None)[0]
        out[name] = 1 - np.sum((x - Z @ beta) ** 2) / np.sum((x - x.mean()) ** 2)
    out["trial_frac only"] = 1 - np.sum((x - np.column_stack([np.ones(len(g)), g.trial_frac]) @ np.linalg.lstsq(
        np.column_stack([np.ones(len(g)), g.trial_frac]), x, rcond=None)[0]) ** 2) / np.sum((x - x.mean()) ** 2)
    col.append(out)
C = pd.DataFrame(col)
cols = ["trial_frac only", "tail", "lags + elapsed", "tail + lags + elapsed"]
site_m = C.groupby(["region", "subject", "site"])[cols].mean()
mouse = site_m.groupby(["region", "subject"]).mean()
print("R2 of unrewarded RPE on each covariate set (+ trial_frac), mouse mean over mice [median of mice]:")
print(pd.concat([mouse.groupby("region").mean().round(3), mouse.groupby("region").median().round(3).add_suffix(" (median)"),
                 mouse.groupby("region").size().rename("mice")], axis=1).to_string())
C.to_csv(f"{OUT}/s6_stats_collinearity.csv", index=False)

# ---- (3) parameter counts, seconds vs trials
sys.path.insert(0, os.getcwd())
from analysis import precue_state as ps  # noqa: E402
print("FIR knots seconds:", len(ps.KNOTS), "x 3 types =", 3 * len(ps.KNOTS), "; trials:", len(ps.KNOTS_N), "x 3 =", 3 * len(ps.KNOTS_N))
print("exp: 3 amplitudes + 1 tau (+ trend) in both")
