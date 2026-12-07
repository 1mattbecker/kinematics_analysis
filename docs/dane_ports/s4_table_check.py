"""S-4 check: the built trial table (shared/trial_table.py) against steps 1 and 2.

1. Counts and lick measures per trial against step 1 (``s4_raw_look.py``,
   ``lick_measures_trials.csv``) on the same 258 sessions.
2. Raw early / late / full window values against step 2 (``s4_lick_rpe_check.py``,
   ``trial_windows_licks.parquet``), per trial x signal (step 2's ``ME`` = ``ME_bottom``).
3. Sanity: our ``rachel_0.33_1.5`` against the asset's ``avg_data_z_norm_<ch>_0.33_1.5_choice``
   (another normalisation, so r, not equality), per site-session.
4. Choice coding: the side of the choice lick against ``choice``.

Run from ``code/dane``:  python ../../docs/dane_ports/s4_table_check.py [TABLE_DIR]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from shared import trial_table as tt  # noqa: E402

TABLE = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/s4/trial_table"
RAW = "/root/capsule/scratch/dane/s4/raw"
LR = "/root/capsule/scratch/dane/s4/lick_rpe"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s4_table_check.csv")
rows = []

trials, signals = tt.load(TABLE)

# 1. step 1
s1 = pd.read_csv(f"{RAW}/lick_measures_trials.csv")
ses = set(s1.ses_idx)
t = trials[trials.ses_idx.isin(ses)]
c1 = pd.read_csv(f"{RAW}/counts.csv").set_index("step")["N"]
for name, new, old in [
    ("sessions", t.ses_idx.nunique(), len(ses)),
    ("trials", len(t), int(c1["trials in used sessions"])),
    ("responded", int(t.responded.sum()), int(c1["  responded"])),
    ("auto water", int(t.auto_water.sum()), int(c1["  dropped: auto water"])),
    ("after auto water", int(t.after_auto_water.sum()), int(c1["  dropped: trial after auto water"])),
    ("kept", int(t.kept.sum()), int(c1["trials kept"])),
]:
    rows.append(dict(check="1 counts", item=name, table=new, step=old, equal=new == old))
m = s1.merge(t[t.kept], on=["ses_idx", "trial"], suffixes=("_s1", ""))
rows.append(dict(check="1 lick measures", item="kept trials matched", table=len(m), step=len(s1),
                 equal=len(m) == len(s1)))
for c in ["rt", "licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration", "bout_rate",
          "bout_median_ili", "last_lick_after_choice", "time_to_next_cue"]:
    a, b = m[c].to_numpy(float), m[f"{c}_s1"].to_numpy(float)
    both = np.isfinite(a) & np.isfinite(b)
    rows.append(dict(check="1 lick measures", item=c, table=np.nanmax(np.abs(a[both] - b[both])),
                     step=int((np.isfinite(a) != np.isfinite(b)).sum()),
                     equal=np.allclose(a[both], b[both]) and (np.isfinite(a) == np.isfinite(b)).all()))

# 2. step 2
s2 = pd.read_parquet(f"{LR}/trial_windows_licks.parquet")
s2["signal"] = s2["signal"].replace({"ME": "ME_bottom"})
wins = {"early 0–0.5": "early_0_0.5", "late 0.5–2": "late_0.5_2", "full 0–2": "full_0_2"}
m2 = s2.merge(signals, on=["ses_idx", "trial", "signal"], suffixes=("_s2", ""))
rows.append(dict(check="2 windows", item="trial x signal rows matched", table=len(m2), step=len(s2),
                 equal=len(m2) == len(s2)))
for old, new in wins.items():
    a, b = m2[new].to_numpy(float), m2[old].to_numpy(float)
    both = np.isfinite(a) & np.isfinite(b)
    rows.append(dict(check="2 windows", item=new, table=np.max(np.abs(a[both] - b[both])),
                     step=int((np.isfinite(a) != np.isfinite(b)).sum()),
                     equal=np.allclose(a[both], b[both], atol=1e-5) and (np.isfinite(a) == np.isfinite(b)).all()))

# 3. Rachel's asset column
rs = []
for (ses_idx, subj), g in signals[signals.region != "ME"].groupby(["ses_idx", "subject"]):
    path = f"{tt.DATA_DIR}/{subj}/{ses_idx}/df_trials.parquet"
    tr = pd.read_parquet(path)
    for sig, gs in g.groupby("signal"):
        col = f"avg_data_z_norm_{sig}_0.33_1.5_choice"
        if col not in tr:
            continue
        x = gs.merge(tr[["trial", col]], on="trial")
        x = x[x.kept & x[col].notna() & x["rachel_0.33_1.5_bs"].notna()]
        if len(x) > 20:
            rs.append(dict(ses_idx=ses_idx, signal=sig, n=len(x),
                           r_bs=np.corrcoef(x["rachel_0.33_1.5_bs"], x[col])[0, 1],
                           r_raw=np.corrcoef(x["rachel_0.33_1.5"], x[col])[0, 1]))
rs = pd.DataFrame(rs)
for c in ("r_bs", "r_raw"):
    rows.append(dict(check="3 vs asset 0.33-1.5 column", item=f"median {c} over {len(rs)} site-sessions",
                     table=rs[c].median(), step=rs[c].quantile(0.05), equal=np.nan))

# 4. choice coding: side of the first lick at or after the choice time
first_side = []
for (subj, ses_idx), g in trials[trials.responded].groupby(["subject", "ses_idx"]):
    ev = pd.read_parquet(f"{tt.DATA_DIR}/{subj}/{ses_idx}/df_events.parquet", columns=["timestamps", "event"])
    ev = ev[ev.event.isin(["left_lick_time", "right_lick_time"])].sort_values("timestamps")
    k = np.searchsorted(ev.timestamps.to_numpy(), g.choice_time.to_numpy() - 1e-6)
    ok = k < len(ev)
    side = np.where(ok, ev.event.to_numpy()[np.minimum(k, len(ev) - 1)], None)
    first_side.append(pd.DataFrame(dict(choice=g.choice.to_numpy(), side=side)))
fs_ = pd.concat(first_side)
agree = ((fs_.choice == 0) & (fs_.side == "left_lick_time")) | ((fs_.choice == 1) & (fs_.side == "right_lick_time"))
rows.append(dict(check="4 choice coding", item="choice 0 = left, 1 = right: share of responded trials",
                 table=agree.mean(), step=len(fs_), equal=agree.mean() > 0.99))

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
