"""The omission-floor tables of ``analysis/outcome_coding_supp.py`` (section ``omission_floor``, added 2026-12-16 after
the independent check) against the check's own numbers (``check_stage4_supp_*.csv`` in this folder, made by
``check_stage4_supp_c1.py`` ... ``_c7.py`` from their own re-implementation).

Usage: ``python docs/dane_reorg/equiv_stage4_check.py [<out_dir of the supp run>]`` (default
``scratch/dane/r_stage4_supp``). Writes ``equiv_stage4_check.csv`` next to this file: one row per compared quantity
group, with n values compared and the largest absolute difference.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/r_stage4_supp"
SUPP = os.path.join(NEW, "outcome_coding", "supp")
CHK = "/root/capsule/scratch/dane/r_check_stage4_supp"
rows = []


def add(name, a, b, note=""):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isfinite(a) & np.isfinite(b)
    rows.append(dict(comparison=name, n=len(a), n_finite_both=int(both.sum()),
                     nan_pattern_equal=bool((np.isfinite(a) == np.isfinite(b)).all()),
                     max_abs_diff=float(np.max(np.abs(a[both] - b[both]))) if both.any() else np.nan, note=note))


def t(name):
    return pd.read_csv(os.path.join(SUPP, name + ".csv"))


def c(name):
    return pd.read_csv(os.path.join(HERE, f"check_stage4_supp_{name}.csv"))


# c1: the slope three ways (DA)
c1 = c("c1_slopes")
c1["measure"] = c1["measure"].replace({"dip0.7-1.2": "dip_mean", "mean0-2": "mean_0_2"})
m = t("floor_method_tests")
m = m[(m.signal == "DA") & (m.against == 0)]
for letter, meth in (("a", "bins_trial_pooled"), ("b", "bins_session_site_mouse"), ("c", "trial_level")):
    x = c1.merge(m[m.method == meth], on=["outcome", "measure"], how="left", validate="1:1")
    add(f"c1 {meth}: mean slope", x[f"{letter}_mean"], x["mean"])
    add(f"c1 {meth}: mice above 0", x[f"{letter}_pos"], x["mice_above"])
    add(f"c1 {meth}: p vs 0", x[f"{letter}_p0"], x["p"])
    m1 = t("floor_method_tests")
    m1 = m1[(m1.signal == "DA") & (m1.against == 1) & (m1.method == meth)]
    x1 = c1.merge(m1, on=["outcome", "measure"], how="left", validate="1:1")
    add(f"c1 {meth}: p vs 1", x1[f"{letter}_p1"], x1["p"])

# c2: simulation
c2 = c("c2_sim")
s = t("floor_sim")
s["key"] = s["trace"].str.split(":").str[0].replace({"real unrewarded": "REAL unrewarded",
                                                        "real rewarded (no dip)": "REAL rewarded (no dip)"})
c2["key"] = c2["label"].str.split(":").str[0]
c2["measure"] = c2["measure"].replace({"dip": "dip_mean"})
x = c2.merge(s, on=["key", "measure"], how="left", validate="1:1")
for a_, b_ in (("bins_mean_x", "bins_mean_y"), ("trial_mean_x", "trial_mean_y"), ("bins_pos", "bins_mice_above_0"),
               ("trial_pos", "trial_mice_above_0"), ("bins_p0", "bins_p_vs_0"), ("trial_p0", "trial_p_vs_0")):
    add(f"c2 simulation: {b_.replace('_y', '')}", x[a_], x[b_])

# c3: percentile of the minimum per mouse x tail quintile
c3 = c("c3_pct_per_mouse").melt(id_vars="subject", var_name="bin", value_name="pct")
c3["bin"] = c3["bin"].astype(float)
p = t("floor_pct_bins")
x = c3.merge(p.rename(columns={"mouse": "subject"}), on=["subject", "bin"], how="left", validate="1:1")
add("c3 percentile of the minimum, per mouse x tail quintile", x["pct"], x["pct_min"],
    note="the check pools session -> mouse, the section session -> site -> mouse; per-trial percentiles agree to 0.0014 points")
x = pd.read_pickle(os.path.join(CHK, "c3_pct.pkl"))
f = pd.read_parquet(os.path.join(SUPP, "floor_trials.parquet")) if os.path.exists(os.path.join(SUPP, "floor_trials.parquet")) else None
if f is not None and "pct_min" in f:
    # the check's pickle has no trial column; compare the sorted values per site x session
    fu = f[(f["region"] == "latNAcc") & ~f["rewarded"].astype(bool)]
    ka = x.sort_values(["ses_idx", "site", "pct_min"])["pct_min"].to_numpy()
    kb = fu.sort_values(["ses_idx", "site", "pct_min"])["pct_min"].to_numpy()
    if len(ka) == len(kb):
        add("c3 percentile of the minimum, per trial (sorted within site x session)", ka, kb)
b = p.groupby("bin")["pct_min"].mean()
add("c3 percentile, mean of mice per quintile (doc: 8.1 / 7.5 / 7.4 / 8.3 / 11.0)", c3.groupby("bin")["pct"].mean(), b,
    note="session -> mouse vs session -> site -> mouse")

# c4b: gain table
c4 = c("c4b_fixed_k")
c4 = c4[c4["region"].isin(["latNAcc", "PL", "ME"])]
c4["signal"] = c4["region"].map({"latNAcc": "DA", "PL": "NE", "ME": "ME"})
c4["start"] = np.where(c4["term"].str.startswith("tail_win"), "tail", "precue")
tt = c4["term"].str.replace("tail_win_", "").str.replace("pre_", "")
c4["term2"] = np.where(tt.str.startswith("k"), "k=" + tt.str[1:].astype(str).str.replace(r"\.0$", "", regex=True),
                       tt.map({"cov_rpe": "covariate", "cov_slope": "fitted gain"}))
g = t("floor_gain")
x = c4.merge(g, left_on=["signal", "outcome", "start", "term2"], right_on=["signal", "outcome", "start", "term"],
             how="left", validate="1:1")
add("c4b gain table: mean", x["mean_x"], x["mean_y"])
add("c4b gain table: mice above", x["mice_above_x"], x["mice_above_y"])
add("c4b gain table: p (k and covariate rows)", x.loc[x.term2 != "fitted gain", "p_x"],
    x.loc[x.term2 != "fitted gain", "p_y"])

# c5: RPE dependence of the dip
c5 = c("c5_rpe_dependence")
c5["signal"] = c5["region"].map({"latNAcc": "DA", "PL": "NE"})
c5["form"] = c5["form"].replace({"+tail": "+ tail", "+pre-cue": "+ pre-cue level"})
c5["measure"] = c5["measure"].replace({"dip": "dip_mean", "below0": "dur_below0", "depth": "drop"})
r = t("floor_rpe")
x = c5.merge(r, on=["signal", "outcome", "form", "measure"], how="left", validate="1:1")
add("c5 RPE slope of the dip measures", x["slope_on_RPE"], x["slope_on_rpe"])
add("c5 mice above 0", x["mice_pos"], x["mice_above"])
add("c5 p", x["p_x"], x["p_y"])

# c7: time since reward per site x session x group cell
c7 = pd.read_csv(os.path.join(CHK, "c7_gap_mouse.csv"))
c7["cur"] = np.where(c7["rewarded"], "R", "U")
gc = t("gap_cells")
gc = gc[(gc.signal == "DA") & (gc.cell_min_trials == 0)]
x = c7.merge(gc.rename(columns={"subject": "subject"}), on=["cur", "subject", "gap"], how="left", validate="1:1")
note = ("the stored c7_gap_mouse.csv was written with MINCELL=0 (no cell rule); compared with cell_min_trials 0. "
        "With 30 the section gives the check's printed -0.554 / -0.608 / -0.622 / -0.541")
add("c7 gap (no cell rule): dip window mean per mouse", x["dip"], x["dip_mean"], note)
add("c7 gap (no cell rule): level before per mouse", x["before_x"], x["before_y"], note)

out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "equiv_stage4_check.csv"), index=False)
print(out.to_string(index=False))
