"""Check 9: spot-check the numbers of sections 9 and 10 against the tables."""
import numpy as np
import pandas as pd

B = "/root/capsule/scratch/dane/r_reverse_model/encoding_model"
kw = pd.read_csv(f"{B}/kernel_window.csv")
ks = pd.read_csv(f"{B}/kernel_window_sets.csv")
kc = pd.read_csv(f"{B}/kernel_window_contrasts.csv")
rv = pd.read_csv(f"{B}/reverse_summary.csv")
rw = pd.read_csv(f"{B}/reverse_window.csv")
rn = pd.read_csv(f"{B}/reverse_null_sessions.csv")
rsess = pd.read_csv(f"{B}/reverse_sessions.csv")
kwsess = pd.read_csv(f"{B}/kernel_window_sessions.csv")
rows = []


def add(label, doc, tab, tol=0.0006):
    rows.append(dict(item=label, document=doc, table=round(float(tab), 4), ok=bool(abs(doc - tab) <= tol)))


def K(fit, test, region, measure):
    r = kw[(kw.fit == fit) & (kw.test == test) & (kw.region == region) & (kw.measure == measure)].iloc[0]
    return r


for (fit, test, reg, meas, doc, sem) in [
        ("between", "between", "PL", "r2", 0.342, 0.034), ("between", "in_trial", "PL", "r2", 0.395, 0.041),
        ("between", "in_trial", "PL", "r2_offset_free", 0.407, 0.040), ("in_trial_move", "between", "PL", "r2", 0.316, 0.037),
        ("in_trial_move", "between", "PL", "r2_offset_free", 0.332, 0.034), ("in_trial_move_events", "between", "PL", "r2", 0.150, 0.100),
        ("in_trial_move_events", "between", "PL", "r2_offset_free", 0.332, 0.034), ("in_trial_move", "in_trial", "PL", "r2", 0.444, 0.041),
        ("in_trial_move_events", "in_trial", "PL", "r2", 0.458, 0.042), ("between", "between", "latNAcc", "r2", 0.109, 0.010),
        ("between", "in_trial", "latNAcc", "r2", 0.139, 0.022), ("between", "in_trial", "latNAcc", "r2_offset_free", 0.189, 0.020),
        ("in_trial_move", "between", "latNAcc", "r2", -0.263, 0.053), ("in_trial_move", "between", "latNAcc", "r2_offset_free", -0.194, 0.047),
        ("in_trial_move_events", "between", "latNAcc", "r2", -0.283, 0.075),
        ("in_trial_move_events", "between", "latNAcc", "r2_offset_free", 0.036, 0.012),
        ("in_trial_move", "in_trial", "latNAcc", "r2", 0.443, 0.016), ("in_trial_move_events", "in_trial", "latNAcc", "r2", 0.556, 0.025),
        ("between", "in_trial", "latNAcc", "offset", 0.25, None)]:
    r = K(fit, test, reg, meas)
    add(f"sec9 {reg} {fit}->{test} {meas} mean", doc, r["mean"], 0.0006 if meas != "offset" else 0.006)
    if sem is not None:
        add(f"sec9 {reg} {fit}->{test} {meas} sem", sem, r["sem"])
for fit, test, reg, meas, doc in [("in_trial_move_events", "in_trial", "PL", "r2_events_only", 0.241),
                                  ("in_trial_move_events", "in_trial", "PL", "r2_move_added_last", 0.217),
                                  ("in_trial_move_events", "in_trial", "latNAcc", "r2_events_only", 0.504),
                                  ("in_trial_move_events", "in_trial", "latNAcc", "r2_move_added_last", 0.053)]:
    add(f"sec9 {reg} {meas}", doc, K(fit, test, reg, meas)["mean"])
# mice > 0
for fit, test, reg, meas, doc in [("in_trial_move", "between", "latNAcc", "r2_offset_free", 1), ("in_trial_move_events", "between", "latNAcc", "r2_offset_free", 11),
                                  ("in_trial_move_events", "between", "PL", "r2", 7), ("between", "in_trial", "latNAcc", "r2", 13)]:
    add(f"sec9 mice>0 {reg} {fit}->{test} {meas}", doc, K(fit, test, reg, meas)["n_positive"], 0.0)
# sample table
add("sec9 total samples", 22712175, ks[["between_s", "in_trial_s", "neither_s", "invalid_s"]].sum().sum() * 20, 40)
add("sec9 between samples", 13495805, ks.between_s.sum() * 20, 40)
add("sec9 in-trial samples", 9192118, ks.in_trial_s.sum() * 20, 40)
add("sec9 invalid samples", 24252, ks.invalid_s.sum() * 20, 40)
add("sec9 neither(s) is 0 in tables", 0, ks.neither_s.sum(), 0)
add("sec9 task samples", 7459882, ks.in_task_s.sum() * 20, 40)
add("sec9 precue samples", 1246440, ks.in_precue_s.sum() * 20, 40)
add("sec9 noresponse samples", 485796, ks.in_noresponse_s.sum() * 20, 40)
add("sec9 sessions", 258, len(ks), 0)
add("sec9 between per session h (mean)", 43.6 * 0 + 187.5, ks.between_s.sum() / 3600, 0.06)
# sec 10 pair table
def R(unit, region, measure):
    return rv[(rv.unit == unit) & (rv.region == region) & (rv.target == "ME") & (rv.measure == measure)].iloc[0]
for meas, doc, sem in [("R2cv: base E+L", 0.432, 0.032), ("R2cv: DA alone", 0.132, 0.017), ("R2cv: NE alone", 0.449, 0.033),
                       ("R2cv: DA added to E+L", 0.011, 0.003), ("R2cv: NE added to E+L", 0.187, 0.019),
                       ("R2cv: DA added last", 0.007, 0.001), ("R2cv: NE added last", 0.183, 0.019),
                       ("R2cv: DA+NE added to E+L", 0.194, 0.018), ("R2cv: full E+L+DA+NE", 0.625, 0.025)]:
    r = R("pair", "DA+NE", meas)
    add(f"sec10 pair {meas} mean", doc, r["mean"], 0.0006)
    add(f"sec10 pair {meas} sem", sem, r["sem"], 0.0006)
for meas, doc in [("R2in: DA alone", 0.145), ("R2in: NE alone", 0.459), ("R2in: DA added last", 0.009), ("R2in: NE added last", 0.181)]:
    add(f"sec10 pair {meas}", doc, R("pair", "DA+NE", meas)["mean"])
# site rule
for reg, meas, doc in [("latNAcc", "R2cv: base E+L", 0.390), ("PL", "R2cv: base E+L", 0.426), ("latNAcc", "R2cv: DA alone", 0.120),
                       ("PL", "R2cv: NE alone", 0.448), ("latNAcc", "R2cv: DA added to E+L", 0.013), ("PL", "R2cv: NE added to E+L", 0.188)]:
    add(f"sec10 site {reg} {meas}", doc, R("site", reg, meas)["mean"])
# per session medians and ranges (figure caption)
p = rsess[(rsess.unit == "pair") & (rsess.target == "ME")]
for c, doc in [("R2cv: base E+L", 0.48), ("R2cv: DA alone", 0.12), ("R2cv: NE alone", 0.43), ("R2cv: full E+L+DA+NE", 0.62)]:
    add(f"sec10 per-session median {c}", doc, p[c].median(), 0.006)
add("sec10 pair sessions", 106, len(p), 0)
add("sec10 pair mice", 10, p.subject.nunique(), 0)
add("sec10 base min", 0.19, p["R2cv: base E+L"].min(), 0.006)
add("sec10 base max", 0.61, p["R2cv: base E+L"].max(), 0.006)
add("sec10 full min", 0.42, p["R2cv: full E+L+DA+NE"].min(), 0.006)
add("sec10 full max", 0.76, p["R2cv: full E+L+DA+NE"].max(), 0.006)
for meas, doc in [("DA added last", 100), ("NE added last", 106)]:
    add(f"sec10 beyond every shift {meas}", doc, rn[(rn.unit == "pair") & (rn.measure == meas)].sessions_beyond_every_shift.iloc[0], 0)
# other targets
for tgt, d_last, n_last, base in (("sqrt(ME)", 0.0065, 0.191, 0.429), ("log(1+ME)", 0.0069, 0.189, 0.441)):
    g = rv[(rv.unit == "pair") & (rv.target == tgt)].set_index("measure")["mean"]
    add(f"sec10 {tgt} DA last", d_last, g["R2cv: DA added last"], 0.0006)
    add(f"sec10 {tgt} NE last", n_last, g["R2cv: NE added last"], 0.0006)
    add(f"sec10 {tgt} base", base, g["R2cv: base E+L"], 0.0006)
# 2x2 reverse
def W(target, fit, test, meas):
    return rw[(rw.target == "ME") & (rw.fit == fit) & (rw.test == test) & (rw.measure == meas)].iloc[0]
for fit, test, meas, doc in [("between", "between", "DA increment", 0.027), ("between", "in_trial", "DA increment (offset-free)", -0.018),
                             ("between", "between", "NE increment", 0.274), ("between", "in_trial", "NE increment (offset-free)", 0.334),
                             ("in_trial_move", "between", "DA increment (offset-free)", -0.007), ("in_trial_move", "in_trial", "DA increment", 0.022),
                             ("in_trial_move", "between", "NE increment (offset-free)", 0.288), ("in_trial_move", "in_trial", "NE increment", 0.207),
                             ("in_trial_move_events", "between", "DA increment (offset-free)", 0.012), ("in_trial_move_events", "in_trial", "DA increment", 0.005),
                             ("in_trial_move_events", "between", "NE increment (offset-free)", 0.301), ("in_trial_move_events", "in_trial", "NE increment", 0.148)]:
    add(f"sec10 2x2 {fit}->{test} {meas}", doc, W("ME", fit, test, meas)["mean"])
out = pd.DataFrame(rows)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
print(out.to_string(index=False))
print("n checked", len(out), "mismatches", int((~out.ok).sum()))
out.to_csv("/root/capsule/scratch/dane/r_check_reverse/check9_numbers.csv", index=False)
# raw cells quoted
print(rw[(rw.target == "ME") & (rw.measure.isin(["base", "+DA", "+NE"])) & (rw["test"] != rw["fit"].map({"between": "between"}))].head(0))
