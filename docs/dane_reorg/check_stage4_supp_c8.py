"""Check 8: the RPE grouping rule and the listed changed numbers, recomputed from s5_rows with my own cut.

Outcome first: unrewarded groups 0-2 and rewarded 3-5 are thirds of RPE within the outcome (unrewarded RPE in [-1, 0],
rewarded in [0, 1]). Legacy: Rachel's RPE-binned3 edges np.arange(-1, 1, 1/3) + 1.001 on RPE alone, right-closed.
7c: DA rewarded, group 5 minus 3, pre-cue level and held-out tail at the cue, session -> site -> mouse, cells >= 5
trials, rows with a finite tail_cue (the supp's rule). 6c's lick contrast is checked in direction only, with the
trial lick count 0-2 s after the outcome for NE sites (the panel uses the lick-rate trace)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

d = pd.read_parquet(S5, columns=["ses_idx", "trial", "region", "site", "subject", "rewarded", "RPE_earned", "pre", "tail_cue",
                                 "licks_0_2s", "choice_time", "go_cue"])
d = d[d.region.isin(["latNAcc", "PL"])].copy()
d["subject"] = d.subject.astype(str)
print("rows DA+NE:", len(d))
r = d.RPE_earned.to_numpy(float)
rew = d.rewarded.to_numpy(bool)
print("unrewarded RPE range", np.nanmin(r[~rew]), np.nanmax(r[~rew]), "| rewarded", np.nanmin(r[rew]), np.nanmax(r[rew]))
third = np.array([0, 1 / 3, 2 / 3, 1.0])
un = pd.cut(r, third - 1, right=True, labels=False, include_lowest=True)
rw = pd.cut(r, third, right=True, labels=False, include_lowest=True)
d["g_new"] = np.where(rew, rw + 3, un)
d["g_old"] = pd.cut(r, np.r_[np.arange(-1, 0.99, 1 / 3), 1.001], right=True, labels=False)
print("edges of the legacy cut:", np.round(np.r_[np.arange(-1, 0.99, 1 / 3), 1.001], 12))
print("legacy edge at 0 exactly:", np.r_[np.arange(-1, 0.99, 1 / 3), 1.001][3])
mv = d[(d.g_new != d.g_old) & d.g_new.notna()]
print("rows whose group differs:", len(mv), "of", int(d.g_new.notna().sum()), "| by region", mv.region.value_counts().to_dict(),
      "| outcome of the moved rows: unrewarded share", round(float((~mv.rewarded).mean()), 3), "| RPE of moved: min/max", mv.RPE_earned.min(), mv.RPE_earned.max())
print("moved rows: new group", mv.g_new.value_counts().to_dict(), "old group", mv.g_old.value_counts(dropna=False).to_dict())
print("unrewarded rows with RPE == -1 (dropped by the legacy cut):", int((d.RPE_earned == -1).sum()), " rows with RPE == 0 exactly:", int((d.RPE_earned == 0).sum()))
da = d[d.region == "latNAcc"]
print("DA rows moved:", len(mv[mv.region == "latNAcc"]), "(builder: 1,565 DA site-trials)")


def contrast(x, col, grp, hi, lo, minn=5, tailfilter=True, val="pre"):
    x = x.dropna(subset=[grp]).copy()
    n = x.groupby(["site", "ses_idx", grp]).trial.transform("size")
    x = x[n >= minn]
    if tailfilter:
        x = x[np.isfinite(x.tail_cue)]
    c = x.groupby(["subject", "site", "ses_idx", grp])[val].mean().groupby(["subject", "site", grp]).mean().groupby(["subject", grp]).mean().unstack(grp)
    dlt = (c[hi] - c[lo]).dropna()
    return dlt.mean(), int((dlt > 0).sum()), len(dlt), wil(dlt)


for reg, lab in (("latNAcc", "DA"), ("PL", "NE")):
    x = d[d.region == reg]
    for val in ("pre", "tail_cue"):
        for grp, nm in (("g_new", "outcome_first"), ("g_old", "legacy")):
            m, k, n, p = contrast(x, val, grp, 5, 3, val=val)
            m2, k2, n2, p2 = contrast(x, val, grp, 2, 0, val=val)
            print(f"7c {lab} {val:8s} {nm:14s} rewarded 5-3 {m:+.3f} ({k}/{n}, p {p:.3g}); unrewarded 2-0 {m2:+.3f} ({k2}/{n2}, p {p2:.3g})")
# 6c direction: lick count 0-2 s after the outcome, NE sites, group 5 - 3
x = d[d.region == "PL"]
for grp, nm in (("g_new", "outcome_first"), ("g_old", "legacy")):
    m, k, n, p = contrast(x, "licks_0_2s", grp, 5, 3, tailfilter=False, val="licks_0_2s")
    print(f"6c-like (licks 0-2 s, NE sites) {nm}: rewarded 5-3 {m:+.3f} ({k}/{n}, p {p:.3g})")
