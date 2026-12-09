"""M-7 fip_15 check: analysis.task_responses against fip_15's own code (Rachel's functions) on
the 3ch mice.

A = fip_15's code cells, executed from the notebook file itself (flat ``fip_utils`` /
    ``stats_utils`` / ``plot_utils``; Rachel's ``dummy_nwb.load``,
    ``trial_metrics.get_average_signal_window``, ``alignment.event_triggered_response`` and the
    stored ``Qch-binned3``) on DANE_3channels_curated. Edits only to inputs and output: the asset
    root (the 3ch asset only; ``fu.fip_asset_roots`` would pick DANE_bilateral), the trial cache
    (a temporary file, so the notebook's own cache is neither read nor written), no figure saving,
    and section 4's display rounding removed. Plot cells are not run (they compute nothing later
    cells use).
B = analysis.task_responses with ``source="notebook"``: select_pairs + load_notebook + run (our
    own ``etr`` in place of Rachel's alignment functions, our ``qch_bin`` in place of the stored
    column).

Every reported quantity is compared: per-trial measures, the exclusions, every trace, every
per-session and per-animal table, the per-animal summaries and section 4's numbers. Also: B's
``qch_bin`` against the stored ``Qch-binned3`` and B's Rachel window against the column her
pipeline stored. Traces are float32 in both (fip_15 stores them so), so they match to float32
precision (tolerance 1e-5); everything else to 1e-9. Writes ``m7_fip15_check.csv`` next to this.

Run:  /opt/conda/bin/python docs/dane_ports/m7_fip15_check.py
"""
import json
import os
import sys
import tempfile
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
OUT = os.path.join(HERE, "m7_fip15_check.csv")
t_start = time.time()

# ── A: the notebook's cells ──────────────────────────────────────────────────
sys.path.insert(0, CODE)
nb = json.load(open(os.path.join(CODE, "fip_15_task_responses.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"]]
RUN = [2, 3, 5, 6, 8, 9, 11, 13, 14, 18]
tmp_cache = os.path.join(tempfile.mkdtemp(), "trial_tables.pkl")
EDITS = {
    3: [('TRIAL_CACHE = os.path.join(fu.CACHE_ROOT, "fip", "trial_tables.pkl")',
         f"TRIAL_CACHE = {tmp_cache!r}"), ("SAVE_FIG = True", "SAVE_FIG = False")],
    5: [("asset_roots = fu.fip_asset_roots(DATA_ROOT)", f"asset_roots = {{'3ch': {ROOT3!r}}}")],
    18: [("mean=round(m, 3), p=round(pv, 4)", "mean=m, p=pv"),
         ('pd.DataFrame(S).set_index(["section", "measure"])',
          'numbers_nb = pd.DataFrame(S).set_index(["section", "measure"])')],
}
A = {}
cwd = os.getcwd()
os.chdir(CODE)
# FIP15_A_PICKLE: reuse a pickle of cells 2-18's results (for iterating; the reported run is clean)
if os.environ.get("FIP15_A_PICKLE"):
    import pickle
    A.update(pickle.load(open(os.environ["FIP15_A_PICKLE"], "rb")))
    RUN = [2, 6]
for i in RUN:
    src = cells[i]
    assert nb["cells"][i]["cell_type"] == "code", i
    for a, b in EDITS.get(i, []):
        assert a in src, (i, a)
        src = src.replace(a, b)
    exec(compile(src, f"fip_15 cell {i}", "exec"), A)
os.chdir(cwd)
print(f"A: {len(A['kept'])} sessions ({time.time() - t_start:.0f} s)", flush=True)

# ── B: the module ────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(CODE, "dane"))
from analysis import task_responses as tr  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

log = []
kept_b, _ = tr.select_pairs(session_table_from_asset(ROOT3), log=log)
trials_b, items_b = tr.load_notebook(kept_b, ROOT3, log)
B = tr.run((trials_b, items_b), "notebook", log=log)
print(f"B: {trials_b['session'].nunique()} sessions ({time.time() - t_start:.0f} s)", flush=True)

# session names: the flat code's carry the folder name; map to the dane ses_idx
b_sessions = sorted(trials_b["session"].unique())
name = {}
for s in A["kept"]["session"]:
    hits = [b for b in b_sessions if b in str(s)]
    assert len(hits) == 1, (s, hits)
    name[s] = hits[0]


def rename(df):
    df = df.copy()
    if "session" in df.columns:
        df["session"] = df["session"].map(lambda s: name.get(s, s))
    return df


out = []


def add(q, a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (q, a.shape, b.shape)
    d = np.abs(a - b)
    out.append(dict(quantity=q, n_values=a.size,
                    max_abs_diff=float(np.nanmax(d)) if np.isfinite(d).any() else 0.0,
                    nan_mismatch=int(np.sum(np.isnan(a) != np.isnan(b))), tolerance=tol))


def add_table(q, ta, tb, keys, cols, tol=1e-9):
    ta, tb = rename(ta).reset_index(), rename(tb).reset_index()
    assert len(ta) == len(tb), (q, len(ta), len(tb))
    m = ta.merge(tb, on=keys, suffixes=("_a", "_b"), how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), (q, m["_merge"].value_counts())
    for c in cols:
        add(f"{q}: {c}", m[f"{c}_a"], m[f"{c}_b"], tol)


# section 0: selection, every trial's measures, exclusions
add("s0 sessions per mouse equal", 0, float(
    A["kept"].groupby("subject").size().to_dict()
    != {k: v for k, v in trials_b.groupby("subject")["session"].nunique().items()}))
ta = rename(A["trials"])
cols0 = [f"{s}_{w}" for s in ("da", "ne") for w in tr.NB_WINDOWS] + \
    [f"{s}_{c}" for s in ("da", "ne") for c in ("lat", "peak", "edge")] + ["rewarded", "RPE_earned"]
tb = trials_b.copy()
for c in [c for c in cols0 if c.endswith("_edge")]:
    ta[c] = ta[c].astype(float)
    tb[c] = tb[c].astype(float)
add("s0 responded trials without extra water (n)", len(A["trials"]), len(trials_b))
add_table("s0 trials", ta, tb, ["session", "trial"], cols0)
add(f"s0 flat-RPE sessions equal ({sorted(name[s] for s in A['FLAT_RPE'])})", 0,
    float(sorted(name[s] for s in A["FLAT_RPE"]) != sorted(
        s for s, why in B["rpe_excluded"].items() if why.startswith("flat"))))
add("s0 trials before the first reward (n)", int(A["trials"]["before_first_reward"].sum()),
    int(B["trials"]["before_first_reward"].sum()))
add_table("s0 before_first_reward", ta.assign(b=A["trials"]["before_first_reward"].astype(float)),
          B["trials"].assign(b=B["trials"]["before_first_reward"].astype(float)), ["session", "trial"], ["b"])
qm = ta[["session", "trial", "qbin"]].merge(tb[["session", "trial", "qbin"]], on=["session", "trial"])
qm = qm.fillna("NA")
add(f"s0 qbin: our cut of Q_chosen vs the stored Qch-binned3, mismatches of {len(qm)}", 0,
    float((qm["qbin_x"].astype(str) != qm["qbin_y"].astype(str)).sum()))
for sig in ("da", "ne"):
    d = trials_b[[f"{sig}_rachel", f"{sig}_stored"]].dropna()
    add(f"s0 B's Rachel window vs the stored avg_data_z_norm column, {sig} ({len(d)} trials)",
        d[f"{sig}_rachel"], d[f"{sig}_stored"])

# section 1: traces
for name_, da, db in (("by outcome", A["by_outcome"], B["outcome_traces"]),
                      ("by RPE group", A["by_rpe"], B["rpe_traces"])):
    add(f"s1 {name_}: keys equal", 0, float(set(da) != set(db)))
    for k in sorted(da, key=str):
        add(f"s1 {name_} {k}", np.stack(da[k]), db[k][1], 1e-5)
add("s1 trace time axis", A["PSTH_TIME"], B["lags"])

# section 2
size_cols = [c for c in A["size_sess"] if c not in ("subject", "session")]
add_table("s2 size r per session", A["size_sess"], B["size_sessions"], ["subject", "session"], size_cols)
add_table("s2 size r per mouse", A["size_corr"], B["size_animals"], ["subject"],
          [c for c in A["size_corr"]])
fa = A["lat_all"].groupby("rewarded")["both_ok"].mean().rename(index={True: "rewarded", False: "unrewarded"})
add("s2 latency: share of trials with both latencies (rewarded, unrewarded)",
    fa[["rewarded", "unrewarded"]], B["latency_both_ok"][["rewarded", "unrewarded"]])
add_table("s2 latency trials", A["lat_all"].assign(ok=A["lat_all"]["both_ok"].astype(float)),
          B["latency_trials"].assign(ok=B["latency_trials"]["both_ok"].astype(float)),
          ["session", "trial"], ["ok"])
lat_cols = [c for c in A["lat_sess"] if c not in ("subject", "session")]
add_table("s2 latency per session", A["lat_sess"], B["latency_sessions"], ["subject", "session"], lat_cols)
add_table("s2 latency per mouse", A["lat_corr"], B["latency_animals"], ["subject"], list(A["lat_corr"]))

# per-animal tables and their header lines (fip_15's show_per_animal)
for label, src, col, p in tr._measures(list(tr.NB_WINDOWS)):
    df = A["size_sess"] if src == "size" else A["lat_sess"]
    pa = A["per_animal"](df, col, p).reset_index()
    pb = B["per_animal"][B["per_animal"]["measure"] == label].drop(columns="measure")
    add_table(f"s2 per-animal table: {label}", pa, pb, ["subject"], [c for c in pa if c != "subject"])
    ma = A["st"].wilcoxon_animals(df.groupby("subject")[col].mean())
    dfb = B["size_sessions"] if src == "size" else B["latency_sessions"]
    mb = tr.st.wilcoxon_animals(dfb.groupby("subject")[col].mean())
    add(f"s2 header (mean, p, n): {label}", ma, mb)

# section 4
na = A["numbers_nb"].reset_index()
nbm = B["numbers"]
add("s4 numbers: row count", len(na), len(nbm))
add("s4 numbers: mean", na["mean"], nbm["mean"])
add("s4 numbers: p", na["p"], nbm["p"])
add("s4 numbers: animals positive equal", 0, float((na["animals_positive"].to_numpy()
                                                     != nbm["animals_positive"].to_numpy()).any()))
add("s4 numbers: sessions p < 0.05 equal", 0, float((na["sessions_p_lt_05"].to_numpy()
                                                      != nbm["sessions_p_lt_05"].to_numpy()).any()))

res = pd.DataFrame(out)
res["verdict"] = np.where((res["max_abs_diff"] <= res["tolerance"]) & (res["nan_mismatch"] == 0),
                          "Match", "Differs")
res.to_csv(OUT, index=False)
pd.set_option("display.width", 230)
pd.set_option("display.max_colwidth", 100)
print(res.to_string(index=False))
f32 = res["tolerance"] > 1e-9
print(f"{(res.verdict == 'Match').sum()} / {len(res)} match; largest diff "
      f"{res.loc[~f32, 'max_abs_diff'].max():.2e} (float64 quantities), "
      f"{res.loc[f32, 'max_abs_diff'].max():.2e} (float32 traces); saved {OUT}; "
      f"{time.time() - t_start:.0f} s")
