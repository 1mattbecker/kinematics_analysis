"""M-8 step 2 check: definition a against the co-authors' code available in this capsule.

1. The pre-cue baseline (mean data_z, -1 to 0 s before the go cue) computed here from df_fip equals the
   asset's own ``data_z_<channel>_baseline`` column (written by Rachel's pipeline) on every trial.
2. Rachel's ``rachel_analysis_utils.analysis_utils.regression_choice_time_vs_reward`` (lags 0-6 of
   ``earned_reward``, OLS, no intercept) on our definition-a response gives the same coefficients as the
   module's ``model="no_intercept"`` fits, per site x session.

Stefano's ``bayer_glimcher`` (branch ``stefano-rpe-figures`` of da-ne-paper-figures) is not reachable
from this capsule, so his per-mouse kernels are not reproduced here.

Run from code/dane:  python ../../docs/dane_ports/m8_defa_check.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import reward_history_movement as m8  # noqa: E402
from shared.motion_energy import me_sessions  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

OUT = "/root/capsule/scratch/dane/m8"
defa = pd.read_parquet(os.path.join(OUT, "defa_windows.parquet"))
ok = defa["asset_pre"].notna() & defa["pre"].notna()
diff = (defa.loc[ok, "pre"] - defa.loc[ok, "asset_pre"]).abs()
print(f"1. baseline: {ok.sum()} trial x channel rows with the asset column "
      f"({defa.loc[ok, 'ses_idx'].nunique()} sessions, {defa.loc[ok, 'signal'].nunique()} channels); "
      f"max |diff| {diff.max():.2e}; rows without the asset column: {(~defa['asset_pre'].notna()).sum()}")
only_ours = defa["pre"].notna() & defa["asset_pre"].isna()
print(f"   pre-cue baseline present here but not in the asset: {only_ours.sum()} rows")

from rachel_analysis_utils.analysis_utils import regression_choice_time_vs_reward  # noqa: E402

trials, signals, _ = m8.load_s4()
table = session_table_from_asset(m8.DATA_DIR)
me_ok = set(me_sessions(m8.ME_ROOT, "BottomCamera"))
keep, _ = m8.select(table, me_ok, need_me=False)
d = m8.frame(trials, signals, defa, keep, [], "check")
mine = pd.read_csv(os.path.join(OUT, "k_all.csv"))
mine = mine[mine["model"] == "no_intercept"].set_index(["site", "ses_idx", "y"])
rows = []
for (site, ses), g in d.groupby(["site", "ses_idx"]):
    # Rachel's function builds lags by shifting within the frame it is given, so give it the session's
    # full trial sequence with the response only on the kept trials (others NaN, dropped by her dropna).
    t = trials[trials["ses_idx"] == ses][["trial", "rewarded"]].copy()
    t["earned_reward"] = t["rewarded"].astype(float)
    for y in m8.DEFA_WINDOWS:
        t2 = t.merge(g[["trial", y]], on="trial", how="left").sort_values("trial")
        if t2[y].notna().sum() < m8.MIN_TRIALS or (site, ses, y) not in mine.index:
            continue
        r = regression_choice_time_vs_reward(t2.reset_index(drop=True), y, "earned_reward", m8.N_LAGS)
        theirs = r["coef"]["coef"].to_numpy()
        ours = mine.loc[(site, ses, y), m8.LAG_COLS].to_numpy(float)
        rows.append(dict(site=site, ses_idx=ses, y=y, n_theirs=int(r["model"].nobs),
                         n_ours=int(mine.loc[(site, ses, y), "n"]),
                         max_abs_diff=float(np.max(np.abs(theirs - ours)))))
c = pd.DataFrame(rows)
c.to_csv(os.path.join(OUT, "defa_check_rachel_regression.csv"), index=False)
print(f"2. Rachel's regression vs ours: {len(c)} site x session x window fits; "
      f"n equal in {(c['n_theirs'] == c['n_ours']).sum()}; max |coef diff| {c['max_abs_diff'].max():.2e}")
