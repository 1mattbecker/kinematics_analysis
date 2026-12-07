"""M-7 check: analysis.rpe_coding against fip_16's own code on the 3ch mice.

A = fip_16's code cells, executed from the notebook file itself with the flat modules
    (fip_utils, signal_utils, stats_utils) on DANE_3channels_curated, fip_16's grid (5 s before
    the first go cue to 10 s after the last) and the ME table. Three edits, all to inputs and
    output, none to the analysis: the asset root (the 3ch asset only, not fu.fip_asset_roots,
    which picks DANE_bilateral when it is attached), no pairs cache and no figure saving, and
    section 7's display rounding (round(m, 3), round(p, 4)) removed so numbers compare
    unrounded. Plot cells are not run (they compute nothing that later cells use).
B = analysis.rpe_coding: select_pairs + load (window (5, 10)) + run.

Every per-trial, per-session and per-mouse table, the traces, the summaries and the section 7
numbers are compared. Writes ``m7_rpe_coding_check.csv`` (quantity, n values, max |diff|,
NaN mismatches, verdict) next to this script.

Run from anywhere:  /opt/conda/bin/python docs/dane_ports/m7_rpe_coding_check.py
"""
import json
import os
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "..", "code")
ROOT3 = "/root/capsule/data/DANE_3channels_curated"
DATA = "/root/capsule/data"
ME_ROOT = f"{DATA}/fip_motion_energy_aligned"
OUT = os.path.join(HERE, "m7_rpe_coding_check.csv")
t_start = time.time()

# ── A: the notebook's cells ──────────────────────────────────────────────────
sys.path.insert(0, CODE)
nb = json.load(open(os.path.join(CODE, "fip_16_rpe_coding.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"]]
RUN = [2, 3, 5, 6, 8, 10, 11, 14, 17, 20, 23, 26, 29, 32]   # code cells that compute
EDITS = {
    3: [("DATA_ROOT = fu.DATA_ROOT", f"DATA_ROOT = {DATA!r}"),
        ('PAIRS_CACHE = os.path.join(fu.CACHE_ROOT, "fip", "pairs.pkl")', "PAIRS_CACHE = None"),
        ("SAVE_FIG = True", "SAVE_FIG = False")],
    5: [("asset_roots = fu.fip_asset_roots(DATA_ROOT)", f"asset_roots = {{'3ch': {ROOT3!r}}}")],
    32: [("mean=round(m, 3), p=round(p, 4)", "mean=m, p=p"),
         ('pd.DataFrame(S).set_index(["section", "measure"])',
          'numbers_nb = pd.DataFrame(S).set_index(["section", "measure"])')],
}
ns = {}
cwd = os.getcwd()
os.chdir(CODE)
for i in RUN:
    src = cells[i]
    assert nb["cells"][i]["cell_type"] == "code", i
    for a, b in EDITS.get(i, []):
        assert a in src, (i, a)
        src = src.replace(a, b)
    exec(compile(src, f"fip_16 cell {i}", "exec"), ns)
os.chdir(cwd)
A = ns
print(f"A: {len(A['pairs'])} pairs, {len(A['me_pairs'])} with ME ({time.time() - t_start:.0f} s)",
      flush=True)

# ── B: the module ────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(CODE, "dane"))
from analysis import rpe_coding as rpc  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

log = []
kept_b, _ = rpc.select_pairs(session_table_from_asset(ROOT3), log=log)
recs, roles = rpc.load(kept_b, ROOT3, ME_ROOT, rpc.NOTEBOOK_WINDOW, log=log, verbose=False)
B = rpc.run(recs, roles, log=log)
print(f"B: {B['n_sessions']} sessions, {B['n_me_sessions']} with ME ({time.time() - t_start:.0f} s)",
      flush=True)

# ── session names: the flat code's carry the folder name; map to the dane ses_idx ──
b_sessions = [r["ses_idx"] for r in recs]
name = {}
for p in A["pairs"]:
    hits = [b for b in b_sessions if b in str(p["session"])]
    assert len(hits) == 1, (p["session"], hits)
    name[p["session"]] = hits[0]


def rename(df):
    df = df.copy()
    if "session" in df.columns:
        df["session"] = df["session"].map(lambda s: name.get(s, s))
    if isinstance(df.index, pd.MultiIndex) and "session" in df.index.names:
        df.index = df.index.set_levels(
            df.index.levels[df.index.names.index("session")].map(lambda s: name.get(s, s)),
            level="session")
    return df


out = []


def add(q, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (q, a.shape, b.shape)
    d = np.abs(a - b)
    out.append(dict(quantity=q, n_values=a.size,
                    max_abs_diff=float(np.nanmax(d)) if np.isfinite(d).any() else 0.0,
                    nan_mismatch=int(np.sum(np.isnan(a) != np.isnan(b)))))


def add_table(q, ta, tb, keys, cols):
    """Compare two tables on ``keys`` (rows must be the same set)."""
    ta, tb = rename(ta).reset_index(), rename(tb).reset_index()
    assert len(ta) == len(tb), (q, len(ta), len(tb))
    m = ta.merge(tb, on=keys, suffixes=("_a", "_b"), how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), (q, m["_merge"].value_counts())
    for c in cols:
        add(f"{q}: {c}", m[f"{c}_a"], m[f"{c}_b"])


# section 0
ta, tb = rename(A["trials"]), B["trials"]
assert (ta["session"].to_numpy() == tb["session"].to_numpy()).all()
add_table("s0 trials (all)", ta.assign(i=np.arange(len(ta))), tb.assign(i=np.arange(len(tb))),
          ["session", "i"], ["da_pre", "ne_pre", "da_early", "da_late", "da_full", "ne_early",
                             "ne_late", "ne_full", "da_lat", "ne_lat", "da_peak", "ne_peak",
                             "trial_frac", "rewarded", "responded"])
add("s0 response trials (n)", len(A["resp"]), len(B["resp"]))
add_table("s0 response trials", A["resp"], B["resp"], ["session", "trial"],
          ["rpe_x_rew", "rpe_x_unrew", "da_full", "ne_full"])
fa = sorted(name[s] for s in A["flat_rpe"])
fb = sorted(B["rpe_sd"].index[B["rpe_sd"]["flat"]])
add(f"s0 flat-RPE sessions equal ({fa})", 0, float(fa != fb))

# section 1
for k in sorted(A["peth"], key=str):
    add(f"s1 trace {k}", np.stack(A["peth"][k]), B["outcome_traces"][k][1])
add("s1 trace keys equal", 0, float(set(A["peth"]) != set(B["outcome_traces"])))
add_table("s1 RPE terms per session", A["rpe_terms"], B["rpe_sessions"],
          ["subject", "session", "sig", "window"],
          ["intercept", "reward", "rpe_rew", "rpe_unrew", "response_time", "trial_frac", "n"])
add_table("s1 RPE terms per mouse", A["rpe_animal"], B["rpe_animals"], ["subject", "sig", "window"],
          ["intercept", "reward", "rpe_rew", "rpe_unrew"])
add_table("s1 summary", A["rpe_summary"], B["rpe_summary"], ["signal", "window", "term"],
          ["mean", "p", "n_animals", "n_positive"])

# section 2
for k in sorted(A["tr_coef"]):
    add(f"s2 coefficient trace {k}", A["tr_coef"][k], B["tc_coef"][k])
trs = A["tr_summary"].copy()
trs["n_positive"] = trs["n_positive"].str.split("/").str[0].astype(int)
add_table("s2 summary", trs, B["tc_summary"], ["signal", "term", "part", "baseline"],
          ["mean", "p", "n_positive"])

# section 3
add_table("s3 coefficients per session (wide)",
          A["coef"].set_axis([f"{t}_{s}" for t, s in A["coef"].columns], axis=1),
          B["coef"].set_axis([f"{t}_{s}" for t, s in B["coef"].columns], axis=1),
          ["subject", "session", "window"], [f"{t}_{s}" for t in rpc.TERMS for s in ("da", "ne")])
add_table("s3 trial-level r per mouse", A["tuning_trial_animal"], B["tuning_trial_animals"],
          ["subject"], list(rpc.RESP_WINS))
add_table("s3 summary", A["tuning_summary"], B["tuning_summary"], ["window", "level", "term"],
          ["r", "p", "n"])

# section 4
cols4 = [c for c in A["resp_corr"] if c not in ("subject", "session")]
add_table("s4 r per session", A["resp_corr"], B["coupling_sessions"], ["subject", "session"], cols4)
add_table("s4 r per mouse", A["resp_corr_animal"], B["coupling_animals"], ["subject"], cols4)
# cell 20's summary is displayed, not assigned; rebuild it from its animal means
s4 = []
for c in A["resp_corr_animal"]:
    m, p, n = A["st"].wilcoxon_animals(A["resp_corr_animal"][c])
    kind, w = c.rsplit("_", 1)
    s4.append(dict(window=w, correlation=kind, mean_r=m, p=p, n=n))
add_table("s4 summary", pd.DataFrame(s4), B["coupling_summary"], ["window", "correlation"],
          ["mean_r", "p", "n"])
cols4b = [c for c in A["ctrl_corr"] if "|" in c]
add_table("s4b r per session", A["ctrl_corr"], B["controls_sessions"], ["subject", "session"], cols4b)
add_table("s4b r per mouse", A["ctrl_corr_animal"], B["controls_animals"], ["subject"], cols4b)
add_table("s4b summary", A["ctrl_summary"], B["controls_summary"], ["window", "model"],
          ["mean_r", "p", "n_positive", "change_vs_outcome_rpe", "p_change"])

# section 5
add_table("s5 per session", A["bl_sess"], B["baseline_sessions"], ["subject", "session"], rpc.BL_COLS)
add_table("s5 per mouse", A["bl_animal"], B["baseline_animals"], ["subject"], rpc.BL_COLS)
add_table("s5 baseline by Q_sum quintile per mouse", A["q_curve"], B["baseline_by_value"],
          ["subject", "q_bin"], ["da_pre", "ne_pre"])

# section 6
cols6 = [c for c in A["me_rpe_sess"] if c not in ("subject", "session")]
add_table("s6 per session", A["me_rpe_sess"], B["me_sessions"], ["subject", "session"], cols6)
cols6a = list(A["me_rpe_animal"].columns)
add_table("s6 per mouse", A["me_rpe_animal"], B["me_animals"], ["subject"], cols6a)
for o in A["out_traces"]:
    add(f"s6 ME trace {o} per mouse", A["animal_traces"](A["out_traces"][o]), B["me_traces"][o][1])

# section 7
na = A["numbers_nb"].reset_index()
nb_ = B["numbers"].reset_index()
add("s7 numbers: rows equal", 0, float(na[["section", "measure"]].values.tolist()
                                        != nb_[["section", "measure"]].values.tolist()))
add("s7 numbers: mean", na["mean"], nb_["mean"])
add("s7 numbers: p", na["p"], nb_["p"])
add("s7 numbers: animals positive equal", 0,
    float((na["animals_positive"] != nb_["animals_positive"]).any()))
add(f"example session (A {A['ex']['session']} / B {B['example']})", 0,
    float(name[A["ex"]["session"]] != B["example"]))

res = pd.DataFrame(out)
res["verdict"] = np.where((res["max_abs_diff"] < 1e-9) & (res["nan_mismatch"] == 0), "Match",
                          "Differs")
res.to_csv(OUT, index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)
print(res.to_string(index=False))
print(f"{(res.verdict == 'Match').sum()} / {len(res)} match; largest diff "
      f"{res['max_abs_diff'].max():.2e}; saved {OUT}; {time.time() - t_start:.0f} s")
