"""Equivalence of stage 4's new supporting sections (I-3, I-4) with the WIP scripts, paper panels and port scripts
they replace; and a check that stage 4's existing outputs did not change.

New side: ``analysis.outcome_coding_supp`` written by ``main`` to ``<NEW>/outcome_coding/supp/`` (default
``scratch/dane/r_stage4_supp/outcome_coding/supp``), with the ``legacy_rpe_cut`` grouping in ``supp_legacy_groups``,
the m12l3 replication in ``m12l3_equiv/`` and the stage 4 rerun in ``stage4_rerun/outcome_coding``.

Old side (read only):
- ``fig/wip_2026_12_14/rpe_rachel_psth.py`` -> ``scratch/dane/rpe_rachel/`` (traces.csv, precue.csv, counts.csv)
- ``fig/wip_2026_12_14/rpe_psth.py`` -> ``scratch/dane/rpe_psth/`` (rpe_psth_traces.csv, rpe_psth_counts.csv)
- ``fig/paper_2026_12/panel_{6c,6d,7c,floor}.py`` -> ``scratch/dane/paper_panels/<panel>/``
- ``docs/dane_ports/m12l3_reward_time_traces.py`` -> ``scratch/dane/m12/leftovers3/response_by_reward_time/``
  ``traces_per_mouse.pkl``
- stage 4 (``outcome_coding``, ``outcome_coding_supp``) -> ``scratch/dane/reorg/outcome_coding/`` (and ``supp/``)

Writes ``docs/dane_reorg/equiv_stage4_wip.csv``: one row per compared table and column, rows on each side, rows
present on one side only, largest absolute difference.

Run:  /opt/conda/bin/python docs/dane_reorg/equiv_stage4_wip.py [NEW]
"""
import os
import sys

import numpy as np
import pandas as pd

W = "/root/capsule/scratch/dane"
NEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(W, "r_stage4_supp")
SUPP = os.path.join(NEW, "outcome_coding", "supp")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "equiv_stage4_wip.csv")
rows = []


def read(p):
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)


def norm(x, keys):
    x = x.copy()
    for k in keys:
        if k in ("lag_s", "time_s") and k in x:
            x[k] = np.round(x[k].astype(float), 3)
        elif k in x and (x[k].dtype == object or k in ("subject", "mouse", "site")):
            x[k] = x[k].astype(str)
    return x


def compare(name, old, new, keys, cols=None, old_label="", new_label="", note=""):
    old, new = norm(old, keys), norm(new, keys)
    cols = cols or [c for c in old.columns if c not in keys and c in new.columns
                    and pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c])]
    m = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    for c in cols:
        a, b = m[f"{c}_old"].to_numpy(float), m[f"{c}_new"].to_numpy(float)
        both = (m["_merge"] == "both").to_numpy()
        d = np.abs(a[both] - b[both])
        nan_mismatch = int((np.isnan(a[both]) != np.isnan(b[both])).sum())
        rows.append(dict(comparison=name, column=c, old=old_label, new=new_label, rows_old=len(old), rows_new=len(new),
                         only_old=int((m["_merge"] == "left_only").sum()), only_new=int((m["_merge"] == "right_only").sum()),
                         nan_mismatch=nan_mismatch, max_abs_diff=float(np.nanmax(d)) if np.isfinite(d).any() else np.nan,
                         note=note))


# ---- I-3.1 Rachel's recipe (site traces, as the WIP) ----
compare("rachel_psth: site traces", read(f"{W}/rpe_rachel/traces.csv"), read(f"{SUPP}/rachel_traces_site.parquet"),
        ["region", "bin", "kind", "subject", "site", "lag_s"], ["value"], "rpe_rachel/traces.csv",
        "rachel_traces_site")
compare("rachel_psth: pre-cue level by group", read(f"{W}/rpe_rachel/precue.csv"),
        read(f"{SUPP}/rachel_precue_site.csv"), ["region", "bin", "subject", "site"], ["pre"],
        "rpe_rachel/precue.csv", "rachel_precue_site")
compare("rachel_psth: counts", read(f"{W}/rpe_rachel/counts.csv"), read(f"{SUPP}/rachel_bin_counts.csv"),
        ["region", "bin"], ["trials", "sessions", "sites"], "rpe_rachel/counts.csv", "rachel_bin_counts")
# ---- I-3.2 PSTHs by RPE third ----
compare("rpe_thirds: mouse traces", read(f"{W}/rpe_psth/rpe_psth_traces.csv"), read(f"{SUPP}/thirds_traces.parquet"),
        ["region", "rewarded", "rpe_bin", "kind", "align", "subject", "lag_s"], ["value", "frac"],
        "rpe_psth/rpe_psth_traces.csv", "thirds_traces")
compare("rpe_thirds: counts", read(f"{W}/rpe_psth/rpe_psth_counts.csv"), read(f"{SUPP}/thirds_counts.csv"),
        ["region", "rewarded", "rpe_bin", "kind", "align"], ["trials"], "rpe_psth_counts.csv", "thirds_counts")
# ---- I-3.4 panels: the supp tables against the panel outputs, and the rewritten panel scripts' outputs ----
PK = {"fig6c": {"traces": ["measure", "rpe_bin", "mouse", "time_s"], "bins": ["mouse", "rpe_bin"],
                "summary": ["measure", "rpe_bin", "outcome", "mouse"], "tests": ["trace_measure", "outcome"]},
      "fig6d": {"traces": ["outcome", "bin", "rpe_bin", "trace", "mouse", "time_s"],
                "bins": ["outcome", "bin", "rpe_bin", "mouse"], "summary": ["outcome", "bin", "trace", "mouse"],
                "tests": ["outcome", "trace"]},
      "fig7c": {"summary": ["signal", "rpe_bin", "mouse"], "tests": ["signal", "outcome", "measure"]}}
for p, tabs in PK.items():
    for t, keys in tabs.items():
        ext = "parquet" if t == "traces" else "csv"
        old = read(f"{W}/paper_panels/{p}/{t}.{ext}")
        compare(f"rpe_panels: {p} {t} (supp table)", old, read(f"{SUPP}/p{p[3:]}_{t}.{ext}"), keys, None,
                f"paper_panels/{p}/{t}.{ext}", f"p{p[3:]}_{t}")
        newp = f"{NEW}/paper_panels/{p}/{t}.{ext}"
        if os.path.exists(newp):
            compare(f"rpe_panels: {p} {t} (rewritten panel script)", old, read(newp), keys, None,
                    f"paper_panels/{p}/{t}.{ext}", newp.replace(W + "/", ""))
# ---- I-4 omission floor: panel_floor's tail quintiles (DA minimum; ME 0-2 s mean) and slopes ----
of = read(f"{W}/paper_panels/floor/summary_tail_quintiles.csv")
fb = read(f"{SUPP}/floor_bins.csv")
fb = fb[(fb["start"] == "tail") & (fb["outcome"] == "unrewarded") & fb["signal"].isin(["DA", "ME"])].copy()
fb["response"] = np.where(fb["signal"] == "DA", fb["minimum"], fb["mean_0_2"])
fb["response_minus_before"] = np.where(fb["signal"] == "DA", fb["drop"], fb["change"])
compare("omission_floor: tail quintiles (panel_floor)", of, fb.rename(columns={"bin": "tail_bin"}),
        ["signal", "tail_bin", "mouse"], ["tail", "before", "response", "response_minus_before", "Q_chosen", "trials",
                                         "sessions", "sites"], "paper_panels/floor/summary_tail_quintiles.csv",
        "floor_bins (start tail, unrewarded)")
os_ = read(f"{W}/paper_panels/floor/slopes.csv")
os_ = os_[os_["x"] == "tail"].copy()
ns = read(f"{SUPP}/floor_slopes.csv")
ns = ns[(ns["start"] == "tail") & (ns["outcome"] == "unrewarded") & ns["signal"].isin(["DA", "ME"])].copy()
ren = {"DA": {"minimum": "response", "drop": "response_minus_before", "before": "before"},
       "ME": {"mean_0_2": "response", "change": "response_minus_before", "before": "before"}}
ns["y"] = [ren[s_].get(m) for s_, m in zip(ns["signal"], ns["measure"])]
compare("omission_floor: per-mouse slopes on the tail (panel_floor)", os_, ns.dropna(subset=["y"]),
        ["signal", "mouse", "y"], ["slope"], "paper_panels/floor/slopes.csv", "floor_slopes (start tail)")
oq = read(f"{W}/paper_panels/floor/summary_tail_by_q.csv")
nq = read(f"{SUPP}/floor_tail_by_q.csv")
nq = nq[(nq["outcome"] == "unrewarded") & nq["signal"].isin(["DA", "ME"])].copy()
nq["response"] = np.where(nq["signal"] == "DA", nq["minimum"], nq["mean_0_2"])
nq["response_minus_before"] = np.where(nq["signal"] == "DA", nq["drop"], nq["change"])
compare("omission_floor: tail tercile x Q tercile (panel_floor)", oq, nq, ["signal", "tail_bin", "q_bin", "mouse"],
        ["tail", "before", "response", "response_minus_before", "Q_chosen", "trials"],
        "paper_panels/floor/summary_tail_by_q.csv", "floor_tail_by_q (unrewarded)")
# ---- I-4 time since reward: m12l3 traces reproduced on m12l3's own rows ----
mp = f"{NEW}/m12l3_equiv/gap_traces_m12l3_rows.parquet"
if os.path.exists(mp):
    old = pd.read_pickle(f"{W}/m12/leftovers3/response_by_reward_time/traces_per_mouse.pkl")
    lags = old["lags"]
    o = pd.concat([pd.DataFrame(dict(region=r.region, kind=r.kind, cur=r.cur, gap=int(r.gap), subject=str(r.subject),
                                     lag_s=lags, value=r.trace, trials=r.trials)) for r in old["all"].itertuples()],
                  ignore_index=True)
    compare("gap view: m12l3 traces on m12l3's rows (pooled)", o, read(mp),
            ["region", "kind", "cur", "gap", "subject", "lag_s"], ["value", "trials"],
            "m12l3 traces_per_mouse.pkl (all)", "gap_tables(pooling='pooled') on m12l3 rows.parquet")
# ---- stage 4's existing outputs unchanged (rerun after moving the trial set to shared/) ----
S4OLD, S4NEW = f"{W}/reorg/outcome_coding", f"{NEW}/stage4_rerun/outcome_coding"
if os.path.isdir(S4NEW):
    for f in sorted(os.listdir(S4OLD)):
        if not f.endswith(".csv") or not os.path.exists(os.path.join(S4NEW, f)):
            continue
        a, b = read(os.path.join(S4OLD, f)), read(os.path.join(S4NEW, f))
        num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
        same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
        d = max((np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))) if len(a) else 0.0) for c in num) \
            if same_shape and num else np.nan
        txt = [c for c in a.columns if c not in num]
        txt_same = bool(same_shape and all((a[c].astype(str) == b[c].astype(str)).all() for c in txt))
        rows.append(dict(comparison="stage 4 rerun: unchanged", column=f, old="reorg/outcome_coding",
                         new="stage4_rerun/outcome_coding", rows_old=len(a), rows_new=len(b), only_old=0, only_new=0,
                         nan_mismatch=0, max_abs_diff=d, note="" if txt_same else "text columns or shape differ"))
SUPP_OLD, SUPP_NEW = f"{W}/reorg/outcome_coding/supp", SUPP
for f in ("counts.csv", "headline.csv", "summary.csv", "tests.csv", "rho_summary.csv", "mouse.csv"):
    if os.path.exists(os.path.join(SUPP_NEW, f)):
        a, b = read(os.path.join(SUPP_OLD, f)), read(os.path.join(SUPP_NEW, f))
        num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
        d = max(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))) for c in num) \
            if a.shape == b.shape else np.nan
        rows.append(dict(comparison="stage 4 supp decoding rerun: unchanged", column=f, old="reorg/outcome_coding/supp",
                         new="r_stage4_supp/outcome_coding/supp", rows_old=len(a), rows_new=len(b), only_old=0,
                         only_new=0, nan_mismatch=0, max_abs_diff=d, note=""))
# ---- deliberate change: Rachel's groups outcome first (fe60110, the default) vs the RPE-only cut (LEGACY) ----
LEG = os.path.join(NEW, "outcome_coding", "supp_legacy_groups")
if os.path.isdir(LEG):
    for t, keys in (("rachel_bin_counts.csv", ["region", "bin"]), ("rachel_offset.csv", ["region", "outcome", "window"]),
                    ("rachel_precue_mouse.csv", ["region", "bin", "subject"]),
                    ("p6c_tests.csv", ["trace_measure", "outcome"]), ("p6d_tests.csv", ["outcome", "trace"]),
                    ("p7c_tests.csv", ["signal", "outcome", "measure"])):
        compare(f"DELIBERATE rpe_grouping: {t[:-4]}", read(os.path.join(LEG, t)), read(os.path.join(SUPP, t)), keys,
                None, "legacy_rpe_cut (before fe60110)", "outcome_first (default)",
                "deliberate: unrewarded Q_chosen = 0 trials move from group 3 to group 2")
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(R.drop(columns=["old", "new"]).to_string(index=False))
