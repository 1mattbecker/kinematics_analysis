"""M-7 step 3b: the S-4 table before (``trial_table``) and after (``trial_table_v2``) the
refractory filter (40 ms, both spouts, choice licks kept) and the per-window lick counts.

Prints and writes to OUT: licks removed overall and per mouse; every lick measure before / after
on kept trials (mean, median, 99th pct, max, trials changed); per-window lick counts; checks that
the non-lick columns and the signals table are unchanged.

Run from ``code/dane``:  python ../../docs/dane_ports/m7_step3b_table_compare.py [OUT_DIR]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from shared import trial_table as tt  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/m7/step3b"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220)

v1, s1 = tt.load(tt.TABLE_DIR_V1)
v2, s2 = tt.load(tt.TABLE_DIR_V2)
lk = pd.read_csv(f"{tt.TABLE_DIR_V2}/licks.csv")

# 1. licks removed
tot = pd.DataFrame([dict(subject="all", sessions=len(lk), licks=lk.licks.sum(), removed=lk.removed.sum())])
pm = lk.groupby("subject").agg(sessions=("ses_idx", "size"), licks=("licks", "sum"),
                               removed=("removed", "sum")).reset_index()
rem = pd.concat([tot, pm], ignore_index=True)
rem["removed_pct"] = 100 * rem.removed / rem.licks
rem.to_csv(f"{OUT}/licks_removed.csv", index=False)
print(rem.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print("sessions with no lick removed:", int((lk.removed == 0).sum()), "of", len(lk))

# choice licks the filter would have removed without the keep rule; removed licks by pair type
n_forced, by_kind = 0, {"same spout": 0, "switch": 0}
for subj, ses in zip(lk.subject, lk.ses_idx):
    e = pd.read_parquet(f"{tt.DATA_DIR}/{subj}/{ses}/df_events.parquet", columns=["timestamps", "event"])
    e = e[e.event.isin(["left_lick_time", "right_lick_time"])].sort_values("timestamps", kind="stable")
    t = e.timestamps.to_numpy(float)
    ch = v2.loc[v2.ses_idx == ses, "choice_time"].to_numpy()
    keep = tt.choice_licks(t, ch)
    m_keep, m_free = tt.refractory_mask(t, tt.REFRACTORY_V2_S, keep), tt.refractory_mask(t, tt.REFRACTORY_V2_S)
    n_forced += int((m_keep & ~m_free & keep).sum())
    side = e.event.to_numpy()
    # each removed lick against the last kept lick before it
    kept_idx = np.flatnonzero(m_keep)
    for i in np.flatnonzero(~m_keep):
        j = kept_idx[np.searchsorted(kept_idx, i) - 1]
        by_kind["same spout" if side[i] == side[j] else "switch"] += 1
print("choice licks kept by the keep rule (would be removed otherwise):", n_forced)
print("removed licks by the spout of the kept lick before them:", by_kind)
pd.Series(dict(choice_licks_protected=n_forced, **{f"removed_{k}": v for k, v in by_kind.items()})).to_csv(
    f"{OUT}/licks_removed_kind.csv")

# 2. unchanged columns / signals
key = ["ses_idx", "trial"]
assert (v1[key].to_numpy() == v2[key].to_numpy()).all()
same = [c for c in v1.columns if c not in tt.LICK_MEASURES]
pd.testing.assert_frame_equal(v1[same], v2[same])
pd.testing.assert_frame_equal(s1, s2)
print("non-lick trial columns and signals.parquet identical")

# 3. lick measures before / after, kept trials
k = v1.kept.to_numpy()
rows = []
for m in tt.LICK_MEASURES:
    a, b = v1.loc[k, m].astype(float), v2.loc[k, m].astype(float)
    fa, fb = a.replace([np.inf, -np.inf], np.nan), b.replace([np.inf, -np.inf], np.nan)
    rows.append(dict(measure=m, n_before=int(fa.notna().sum()), n_after=int(fb.notna().sum()),
                     mean_before=fa.mean(), mean_after=fb.mean(),
                     median_before=fa.median(), median_after=fb.median(),
                     p99_before=fa.quantile(.99), p99_after=fb.quantile(.99),
                     max_before=fa.max(), max_after=fb.max(),
                     trials_changed=int(((a != b) & ~(a.isna() & b.isna())).sum()),
                     pct_changed=100 * ((a != b) & ~(a.isna() & b.isna())).mean()))
cmp_ = pd.DataFrame(rows)
cmp_.to_csv(f"{OUT}/lick_measures_before_after.csv", index=False)
print(f"kept trials: {int(k.sum())}")
print(cmp_.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

# bout rate > 15 licks/s (physically implausible) before / after
for name, d in (("before", v1), ("after", v2)):
    r = d.loc[k, "bout_rate"]
    print(f"bout_rate > 15/s {name}: {int((r > 15).sum())} kept trials; max {r.max():.4g}")

# choice lick kept although within 40 ms of the previous lick
print("bout_median_ili < 40 ms after:", int((v2.loc[k, "bout_median_ili"] < 0.04).sum()))

# 4. per-window lick counts (kept trials)
wcols = [c for c in v2.columns if c.startswith("licks_") and c not in tt.LICK_MEASURES]
w = v2.loc[k, ["rewarded"] + wcols]
desc = w.groupby("rewarded")[wcols].agg(["mean", "median"]).T.unstack()
desc.to_csv(f"{OUT}/window_lick_counts.csv")
print(desc.to_string(float_format=lambda v: f"{v:.3g}"))
chk = (v2.loc[k, "licks_full_0_2"] == v2.loc[k, "licks_0_2s"]).mean()
print(f"licks_full_0_2 == licks_0_2s on {100 * chk:.3f}% of kept trials")
print("corr of window counts with licks_0_2s (kept, within outcome):")
print(w.join(v2.loc[k, "licks_0_2s"]).groupby("rewarded").corr()["licks_0_2s"].unstack().T
      .to_string(float_format=lambda v: f"{v:.2f}"))
