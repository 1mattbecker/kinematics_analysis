"""Check 7 (F4): gap groups by time since the last earned reward, recomputed from the S-4 trial table and per-trial traces.

Gap = go cue of the trial - outcome time of the most recent EARLIER earned reward (``rewarded`` of ``trial_flags``; auto
water is not a reward) in the same session; groups (4.5, 8.5], (8.5, 21], (21, 44], (44, 600] s (4.5 included). DA trials
of the stage 6 covariate rows (s5_ok). Unit: site x session x gap cell (>= 30 trials) -> site -> mouse; mean of mice. The
dip is the mean of the raw trace in 0.7-1.2 s after the outcome (cut at the next go cue); the level before is -0.2-0 s."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code", "dane"))
from check_stage4_supp_lib import *  # noqa
from shared import trial_table as s4

s5, Z, D, P, n_all = load()
mn, mx, dip, anyf = measures(Z)
s5["dip"] = dip
trials, _ = s4.load(s4.TABLE_DIR)
T = trials[["ses_idx", "trial", "go_cue", "outcome", "rewarded"]].sort_values(["ses_idx", "trial"]).reset_index(drop=True)
rew = T.rewarded.to_numpy(bool)
T["tw"] = np.where(rew, T.outcome, np.nan)
last = T.groupby("ses_idx")["tw"].transform(lambda x: x.shift(1).ffill())
T["gap_s"] = T.go_cue - last
x = s5[(s5.region == "latNAcc")].merge(T[["ses_idx", "trial", "gap_s"]], on=["ses_idx", "trial"], how="left", validate="m:1")
print("DA rows (s5_ok):", len(x), "; with an earlier earned reward:", int(x.gap_s.notna().sum()), "; gap <= 600 s:", int((x.gap_s <= 600).sum()),
      "; no gap or > 600 s (dropped):", int((~(x.gap_s <= 600)).sum()))
print("  stored s_lastR (stage 6) agrees with mine on rows with both: max |diff| =",
      float(np.nanmax(np.abs(x.gap_s - x.s_lastR))) if x.s_lastR.notna().any() else "n/a")
edges = [4.5, 8.5, 21, 44, 600]
x["gap"] = pd.cut(x.gap_s, edges, labels=False, include_lowest=True)
x = x[x.gap.notna()].copy()
print("rows in a gap group:", len(x), "| below 4.5 s:", int((x.gap_s < 4.5).sum()))
rows = []
for (rew_, gap), g in x.groupby(["rewarded", "gap"]):
    rows.append(dict(outcome="rewarded" if rew_ else "unrewarded", gap=int(gap), rows=len(g), sessions=g.ses_idx.nunique(), mice=g.subject.nunique()))
print(pd.DataFrame(rows).to_string(index=False))
cell = x.groupby(["rewarded", "subject", "site", "ses_idx", "gap"]).agg(n=("dip", "size"), dip=("dip", "mean"), before=("preout", "mean"), tail=("tail_win", "mean")).reset_index()
MINCELL = int(os.environ.get("MINCELL", 30))
cell = cell[cell.n >= MINCELL]
mouse = cell.groupby(["rewarded", "subject", "site", "gap"])[["dip", "before", "tail"]].mean().groupby(["rewarded", "subject", "gap"]).mean().reset_index()
tab = mouse.groupby(["rewarded", "gap"])[["dip", "before", "tail"]].mean().unstack("gap")
print("\nmean of mice by gap group (cells >= 30 trials)")
print(tab.round(3).to_string())
print("mice per group:", mouse.groupby(["rewarded", "gap"]).subject.nunique().to_dict())
for rw_, lab in ((False, "unrewarded"), (True, "rewarded")):
    mm = mouse[mouse.rewarded == rw_].pivot(index="subject", columns="gap", values=["dip", "before", "tail"])
    for v in ("dip", "before"):
        dlt = (mm[(v, 3)] - mm[(v, 0)]).dropna()
        print(f"{lab} {v}: longest - shortest {dlt.mean():+.3f} ({int((dlt > 0).sum())}/{len(dlt)} > 0, p {wil(dlt):.2g}); mice used {len(dlt)}")
    dlt = ((mm[("dip", 3)] - mm[("tail", 3)]) - (mm[("dip", 0)] - mm[("tail", 0)])).dropna()
    print(f"{lab} dip minus tail: longest - shortest {dlt.mean():+.3f} ({int((dlt > 0).sum())}/{len(dlt)} > 0, p {wil(dlt):.2g})")
mouse.to_csv(OUT + "/c7_gap_mouse.csv", index=False)
