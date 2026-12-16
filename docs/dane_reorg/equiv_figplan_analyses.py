"""Equivalence for I-9 (branch ``remote/dane-r-figplan-analyses``): the figure-plan analyses moved into the stages.

Writes ``docs/dane_reorg/equiv_figplan_analyses.csv``, one row per compared table:
``group, new, reference, shape_new, shape_ref, max_abs_diff, nan_mismatch, other_mismatch, kind, note``.

Groups
    ``moved``        each new stage table against the table the old panel script wrote (old code, run on the capsule
                     2026-12-17 into ``r_figplan/panels_capsule/``): switch (stage 4 ``switch_*``, stage 6
                     ``t8_switch_precue_summary``), laterality (stage 6 ``t9_*``), panel 4b (stage 6 ``t5_p4b_*``).
    ``panel``        each output of the rewritten panel scripts (reading stored tables, ``r_figplan/panels_new/``)
                     against the old panel's output.
    ``pre-existing`` every table already in ``reorg/outcome_coding/supp/`` and ``reorg/precue_state/supp_tail/``
                     against this branch's rerun (``r_figplan/stages/``), cell by cell with NaN patterns; the tables
                     with lick-rate rows (``p6c_*``, ``t5_*``) compared on the rows without the lick rate, the lick
                     rows listed under ``deliberate``.
    ``deliberate``   the numbers that change with the unsmoothed lick rate, old (0.5 s running mean) and new.
    ``fix round``    the switch section (stage 4) and T8 / T9 (stage 6) rerun after the check into
                     ``r_figplan/fix_round/``: every table they wrote before identical to the earlier I-9 run; the
                     tables the fix round added listed as ``new``.
    ``shared``       ``shared.switch.trial_outcomes`` against ``analysis/precue_state.py``'s function before the move
                     (from git), on every session record.

Run from the repository root:  /opt/conda/bin/python docs/dane_reorg/equiv_figplan_analyses.py
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code", "dane"))
SCR = "/root/capsule/scratch/dane"
OLD = os.path.join(SCR, "r_figplan/panels_capsule")          # old panel scripts, capsule tables
NEWP = os.path.join(SCR, "r_figplan/panels_new")              # rewritten panel scripts
S4N = os.path.join(SCR, "r_figplan/stages/outcome_coding/supp")
S6N = os.path.join(SCR, "r_figplan/stages/precue_state/supp_tail")
S4O = os.path.join(SCR, "reorg/outcome_coding/supp")
S6O = os.path.join(SCR, "reorg/precue_state/supp_tail")
OUT = os.path.join(ROOT, "docs/dane_reorg/equiv_figplan_analyses.csv")
S4F = os.path.join(SCR, "r_figplan/fix_round/outcome_coding/supp")      # fix round (switch section only)
S6F = os.path.join(SCR, "r_figplan/fix_round/precue_state/supp_tail")   # fix round (T8 and T9 only)
#: tables the fix round added (copied into r_figplan/stages/ after this comparison)
FIX_NEW = {"switch_check_counts.csv", "switch_check_fits.parquet", "switch_check_summary.csv",
           "switch_history_fits.parquet", "switch_history_raw.csv", "switch_history_summary.csv", "switch_licks.csv",
           "switch_matched.parquet", "switch_matched_summary.csv", "switch_next_pooled_mouse.csv",
           "switch_next_pooled_summary.csv", "t8_me_checks.csv", "t8_me_counts.csv",
           "t8_switch_precue_me_fits.parquet", "t8_switch_precue_me_summary.csv", "t9_spout_mouse.csv",
           "t9_spout_summary.csv"}
#: written by any partial run (counts of the sections run only)
FIX_SKIP = {"tail_counts.csv"}
LICK_TABLES = {"p6c_traces", "p6c_summary", "p6c_tests", "t5_traces", "t5_bins", "t5_survivor"}


def read(p):
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)


def find(folder, name):
    for ext in (".parquet", ".csv"):
        if os.path.exists(os.path.join(folder, name + ext)):
            return os.path.join(folder, name + ext)
    raise FileNotFoundError(os.path.join(folder, name))


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Largest absolute difference over numeric cells (array cells element-wise), cells whose NaN status differs, and
    other cells that differ (text, booleans, inf); tables must have the same shape and columns."""
    r = dict(shape_new=str(a.shape), shape_ref=str(b.shape))
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return dict(r, max_abs_diff=np.nan, nan_mismatch=np.nan, other_mismatch=np.nan,
                    note=f"columns differ: {sorted(set(a.columns) ^ set(b.columns))}")
    mx, nanm, oth = 0.0, 0, 0
    for c in a.columns:
        x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
        first = x.dropna().iloc[0] if x.notna().any() else None
        if isinstance(first, np.ndarray):
            for u, v in zip(x, y):
                u, v = np.asarray(u, float), np.asarray(v, float)
                nanm += int((np.isnan(u) != np.isnan(v)).sum())
                ok = np.isfinite(u) & np.isfinite(v)
                if ok.any():
                    mx = max(mx, float(np.abs(u[ok] - v[ok]).max()))
            continue
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            u, v = x.to_numpy(float), y.to_numpy(float)
            nanm += int((np.isnan(u) != np.isnan(v)).sum())
            oth += int((np.isinf(u) != np.isinf(v)).sum())
            ok = np.isfinite(u) & np.isfinite(v)
            if ok.any():
                mx = max(mx, float(np.abs(u[ok] - v[ok]).max()))
        else:
            nanm += int((x.isna() != y.isna()).sum())
            both = x.notna() & y.notna()
            oth += int((x[both].astype(str) != y[both].astype(str)).sum())
    return dict(r, max_abs_diff=mx, nan_mismatch=nanm, other_mismatch=oth, note="")


def kind_of(r):
    if not np.isfinite(r["max_abs_diff"]):
        return "differs"
    return "identical" if r["max_abs_diff"] == 0 and r["nan_mismatch"] == 0 and r["other_mismatch"] == 0 else \
        ("same to 1e-10" if r["max_abs_diff"] <= 1e-10 and r["nan_mismatch"] == 0 and r["other_mismatch"] == 0
         else "differs")


ROWS = []


def add(group, new, ref, a, b, note="", kind=None):
    r = compare(a, b)
    r.update(group=group, new=new, reference=ref)
    r["note"] = (r["note"] + "; " if r["note"] else "") + note
    r["kind"] = kind or kind_of(r)
    ROWS.append(r)


def lick_free(name, x):
    if name.startswith("p6c_") and "trace_measure" in x:
        return x[x["trace_measure"] != "lick rate"].reset_index(drop=True)
    if name.startswith("p6c_") and "measure" in x:
        return x[x["measure"] != "lick rate"].reset_index(drop=True)
    if name.startswith("t5_") and "var" in x:
        return x[x["var"] != "lick"].reset_index(drop=True)
    return x


def main():
    # ---- moved: new stage tables against the old panels' outputs ----
    moved = [("switch/outcome_fits.parquet", S4N, "switch_outcome_fits"),
             ("switch/outcome_summary.csv", S4N, "switch_outcome_summary"),
             ("switch/next_mouse.csv", S4N, "switch_next_mouse"),
             ("switch/next_summary.csv", S4N, "switch_next_summary"),
             ("switch/traces.parquet", S4N, "switch_traces"),
             ("switch/raw.csv", S4N, "switch_trace_raw"),
             ("switch/precue_summary.csv", S6N, "t8_switch_precue_summary"),
             ("laterality/agreement.csv", S6N, "t9_agreement"), ("laterality/site.csv", S6N, "t9_site"),
             ("laterality/traces.parquet", S6N, "t9_traces"), ("laterality/tests.csv", S6N, "t9_tests"),
             ("laterality/counts.csv", S6N, "t9_counts"),
             ("fig4b/traces.parquet", S6N, "t5_p4b_traces"),
             ("fig4b/trials_at_time.parquet", S6N, "t5_p4b_trials_at_time"),
             ("fig4b/summary.csv", S6N, "t5_p4b_summary"), ("fig4b/tests.csv", S6N, "t5_p4b_tests"),
             ("fig4b/counts.csv", S6N, "t5_p4b_counts")]
    for ref, folder, name in moved:
        add("moved", f"{os.path.relpath(folder, SCR)}/{name}", f"old panel: {ref}", read(find(folder, name)),
            read(os.path.join(OLD, ref)))
    c = read(find(S4N, "switch_counts"))
    c6 = read(find(S6N, "t8_counts"))
    add("moved", "stage 4 switch_counts (first 6 rows)", "old panel: switch/counts.csv", c.iloc[:6].reset_index(drop=True),
        read(os.path.join(OLD, "switch/counts.csv")), note="the extra row counts the control sets' rows")
    add("moved", "stage 6 t8_counts (first 6 rows)", "old panel: switch/counts.csv", c6.iloc[:6].reset_index(drop=True),
        read(os.path.join(OLD, "switch/counts.csv")), note="T8 builds the same rows as stage 4's switch section")
    # ---- panel: rewritten panel scripts against the old ones ----
    for sub in ("switch", "laterality", "fig4b"):
        for f in sorted(os.listdir(os.path.join(OLD, sub))):
            if f.endswith((".csv", ".parquet")) and os.path.exists(os.path.join(NEWP, sub, f)):
                add("panel", f"new panel: {sub}/{f}", f"old panel: {sub}/{f}", read(os.path.join(NEWP, sub, f)),
                    read(os.path.join(OLD, sub, f)))
    # ---- pre-existing stage tables ----
    for folder_o, folder_n, label in ((S4O, S4N, "stage 4 supp"), (S6O, S6N, "stage 6 supp_tail")):
        for f in sorted(os.listdir(folder_o)):
            if not f.endswith((".csv", ".parquet")):
                continue
            name = f.rsplit(".", 1)[0]
            a, b = read(os.path.join(folder_n, f)), read(os.path.join(folder_o, f))
            if name in LICK_TABLES:
                add("pre-existing", f"{label}: {f} (rows without the lick rate)", f"reorg: {f}", lick_free(name, a),
                    lick_free(name, b))
            else:
                add("pre-existing", f"{label}: {f}", f"reorg: {f}", a, b)
    # ---- deliberate: the lick-rate numbers, old (0.5 s running mean) against new (per 50 ms bin) ----
    t_old, t_new = read(os.path.join(S4O, "p6c_tests.csv")), read(os.path.join(S4N, "p6c_tests.csv"))
    for (_, o), (_, n) in zip(t_old.iterrows(), t_new.iterrows()):
        if o["trace_measure"] != "lick rate":
            continue
        ROWS.append(dict(group="deliberate", new=f"p6c_tests: lick rate {n['outcome']}, {n['contrast']}",
                         reference=f"old {o['mean']:.4f} ({int(o['mice_positive'])}/{int(o['mice'])}, p {o['p_wilcoxon']:.3g})",
                         max_abs_diff=abs(n["mean"] - o["mean"]), nan_mismatch=0, other_mismatch=0,
                         kind="deliberate",
                         note=f"new {n['mean']:.4f} ({int(n['mice_positive'])}/{int(n['mice'])}, p {n['p_wilcoxon']:.3g}); "
                              "lick rate per 50 ms bin, no 0.5 s running mean"))
    b_old, b_new = read(os.path.join(S6O, "t5_bins.csv")), read(os.path.join(S6N, "t5_bins.csv"))
    for (_, o), (_, n) in zip(b_old[b_old["var"] == "lick"].iterrows(), b_new[b_new["var"] == "lick"].iterrows()):
        ROWS.append(dict(group="deliberate", new=f"t5_bins: lick {n['bin']}",
                         reference=f"old rew {o['rewarded']:.3f} unrew {o['unrewarded']:.3f} diff {o['rew_minus_unrew']:.3f}",
                         max_abs_diff=abs(n["rew_minus_unrew"] - o["rew_minus_unrew"]), nan_mismatch=0,
                         other_mismatch=0, kind="deliberate",
                         note=f"new rew {n['rewarded']:.3f} unrew {n['unrewarded']:.3f} diff {n['rew_minus_unrew']:.3f} "
                              f"({int(n['mice_pos'])}/{int(n['mice'])})"))
    s_old, s_new = read(os.path.join(S6O, "t5_survivor.csv")), read(os.path.join(S6N, "t5_survivor.csv"))
    for (_, o), (_, n) in zip(s_old[s_old["var"] == "lick"].iterrows(), s_new[s_new["var"] == "lick"].iterrows()):
        ROWS.append(dict(group="deliberate", new=f"t5_survivor: lick {'rewarded' if n['rewarded'] else 'unrewarded'} "
                                                 f"{n['window']}",
                         reference=f"old all {o['all_trials']:.3f} long {o['long_iti_trials']:.3f} "
                                   f"({int(o['mice_higher'])}/{int(o['mice'])}, p {o['p']:.3g})",
                         max_abs_diff=abs(n["long_minus_all"] - o["long_minus_all"]), nan_mismatch=0, other_mismatch=0,
                         kind="deliberate",
                         note=f"new all {n['all_trials']:.3f} long {n['long_iti_trials']:.3f} "
                              f"({int(n['mice_higher'])}/{int(n['mice'])}, p {n['p']:.3g})"))
    for name in ("p6c_traces", "t5_traces"):
        f = os.path.basename(find(S4O if name.startswith("p6c") else S6O, name))
        a = read(os.path.join(S4N if name.startswith("p6c") else S6N, f))
        b = read(os.path.join(S4O if name.startswith("p6c") else S6O, f))
        col = "measure" if name.startswith("p6c") else "var"
        lick = "lick rate" if name.startswith("p6c") else "lick"
        r = compare(a[a[col] == lick].reset_index(drop=True), b[b[col] == lick].reset_index(drop=True))
        r.update(group="deliberate", new=f"{name}: lick rows", reference=f"reorg: {f}", kind="deliberate",
                 note="lick rate per 50 ms bin against the 0.5 s running mean")
        ROWS.append(r)
    old4b = "/root/capsule/scratch/dane/paper_panels/fig4b/tests.csv"
    if os.path.exists(old4b):
        o, n = read(old4b), read(find(S6N, "t5_p4b_tests"))
        for (_, x), (_, y) in zip(o[o["signal"] == "lick rate"].iterrows(), n[n["signal"] == "lick rate"].iterrows()):
            ROWS.append(dict(group="deliberate", new=f"t5_p4b_tests (panel 4b): lick rate {y['window']}",
                             reference=f"paper_panels/fig4b 2026-12-14 (0.5 s running mean): {x['mean']:.4f}",
                             max_abs_diff=abs(y["mean"] - x["mean"]), nan_mismatch=0, other_mismatch=0,
                             kind="deliberate", note=f"new {y['mean']:.4f} ({int(y['mice_positive'])}/{int(y['mice'])})"))
    # ---- fix round (2026-12-17, after the check): the switch / T8 / T9 sections rerun with the added checks into
    # r_figplan/fix_round/; every table they wrote before must be unchanged, the new tables are listed ----
    for folder_f, folder_n, label in ((S4F, S4N, "stage 4 supp"), (S6F, S6N, "stage 6 supp_tail")):
        for f in sorted(os.listdir(folder_f)):
            if not f.endswith((".csv", ".parquet")) or f in FIX_SKIP:
                continue
            name = f.rsplit(".", 1)[0]
            a = read(os.path.join(folder_f, f))
            if f in FIX_NEW:
                ROWS.append(dict(group="fix round", new=f"{label}: {f}", reference="(new table)",
                                 shape_new=str(a.shape), shape_ref="", max_abs_diff=np.nan, nan_mismatch=np.nan,
                                 other_mismatch=np.nan, kind="new", note="added after the check"))
            else:
                add("fix round", f"{label}: {f} (fix-round run)", f"I-9 run before the fix round: {f}", a,
                    read(os.path.join(folder_n, f)))
    # ---- shared: trial_outcomes moved ----
    src = subprocess.run(["git", "show", "6cf5a8a:code/dane/analysis/precue_state.py"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    a0, b0 = src.index("def _flag(series):"), src.index("def engaged_through(")
    ns = dict(np=np, pd=pd)
    exec(src[a0:b0], ns)
    from shared import switch as swr
    with open(os.path.join(SCR, "m9/cache/records.pkl"), "rb") as fh:
        recs = pickle.load(fh)
    old = pd.concat([ns["trial_outcomes"](r["trials"]).assign(ses=r["ses_idx"]) for r in recs])
    new = pd.concat([swr.trial_outcomes(r["trials"]).assign(ses=r["ses_idx"]) for r in recs])
    add("shared", "shared.switch.trial_outcomes (all 258 records)", "precue_state.trial_outcomes at 6cf5a8a",
        new.reset_index(), old.reset_index())
    T = pd.DataFrame(ROWS)[["group", "new", "reference", "shape_new", "shape_ref", "max_abs_diff", "nan_mismatch",
                            "other_mismatch", "kind", "note"]]
    T.to_csv(OUT, index=False)
    print(T.groupby(["group", "kind"]).size().to_string())
    print(T[(T["kind"] == "differs")].to_string())


if __name__ == "__main__":
    main()
