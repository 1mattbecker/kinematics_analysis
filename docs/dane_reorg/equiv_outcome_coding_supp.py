"""Equivalence of ``analysis.outcome_coding_supp`` (stage 4, supporting) with M-11 ``analysis.rpe_decoding``.

The old module runs live in this script (``rpe_decoding.select`` and ``rpe_decoding.main``, written to
``OLD_DIR``), the new one with ``LEGACY`` on the same S-4 table. Every output table of the old module
is compared with the new table it maps to; one row per comparison in
``docs/dane_reorg/equiv_outcome_coding_supp.csv``: what, n rows, max abs difference, pass at 1e-10
(rows present in only one table fail; NaN against NaN is equal; string columns must match exactly).

Old -> new (new tables filtered to ``convention == "change"``):
  log (counts.csv)                   counts (sessions, mice, trials; per-mouse rewarded trials)
  select() -> wide                   trials (``<sig>_<k>`` -> ``<sig>_change_<k>``)
  bins, rho, rho_summary             bins, rho, rho_summary
  scores (score, score_fold)         scores, me_trace ME_bottom (pooled_r2, block_r)
  animals / summary / tests          mouse / summary / tests, score_type pooled_r2
  animals_fold / summary_fold / ..   the same, score_type block_r
  secondary (scores per trace)       scores, me_trace = the trace / "ME_bottom (on <trace> sessions)"
  secondary_me.csv                   summary and tests of those me_trace labels

Then the old-default vs new-default table of the headline numbers
(``docs/dane_reorg/equiv_outcome_coding_supp_defaults.csv``): for each target, the score of ME, DA,
NE, DA+NE and the full model and the three unique parts, under M-11 (old module, change features)
and under the new default (stage 4 trial set; post, change, pre, post_pre), both scores.

Run from ``code/dane``::

    python ../../docs/dane_reorg/equiv_outcome_coding_supp.py
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import outcome_coding_supp as ocs          # noqa: E402
from analysis import rpe_decoding as rd                  # noqa: E402
from shared import trial_table as s4                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(HERE, "equiv_outcome_coding_supp.csv")
DEF_CSV = os.path.join(HERE, "equiv_outcome_coding_supp_defaults.csv")
OLD_DIR = "/root/capsule/scratch/dane/reorg/equiv_outcome_supp_live"
TOL = 1e-10
ROWS = []
SCORE = {"score": "pooled_r2", "score_fold": "block_r"}


def _diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.where(both_nan, 0.0, np.abs(a - b))
    d = np.where(np.isnan(d), np.inf, d)
    return float(d.max()) if d.size else 0.0


def record(what, n, diff, note=""):
    ok = bool(diff <= TOL)
    ROWS.append(dict(what=what, n_rows=int(n), max_abs_diff=diff, pass_1e10=ok, note=note))
    print(f"{'PASS' if ok else 'FAIL'}  {what}: n={n}, max |diff|={diff:.3g} {note}", flush=True)


def compare_frames(what, old, new, keys, cols, str_cols=(), note=""):
    old = old[list(keys) + list(cols) + list(str_cols)].copy()
    new = new[list(keys) + list(cols) + list(str_cols)].copy()
    for k in keys:
        old[k] = old[k].astype(str)
        new[k] = new[k].astype(str)
    m = old.merge(new, on=list(keys), how="outer", suffixes=("_old", "_new"), indicator=True)
    only = (m["_merge"] != "both").sum()
    both = m[m["_merge"] == "both"]
    d = max([_diff(both[f"{c}_old"], both[f"{c}_new"]) for c in cols] + [0.0])
    for c in str_cols:
        if not (both[f"{c}_old"].astype(str) == both[f"{c}_new"].astype(str)).all():
            d = np.inf
            note = (note + f" {c} differs").strip()
    if only:
        d = np.inf
        note = (note + f" {only} rows in one table only (old only {(m['_merge'] == 'left_only').sum()}, "
                f"new only {(m['_merge'] == 'right_only').sum()})").strip()
    record(what, len(both), d, note)
    return m


def main():
    t0 = time.time()
    trials, signals = s4.load(s4.TABLE_DIR)
    # ---- old, live
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wide_old, _, _ = rd.select(trials, signals, ocs.DATA_DIR)
        res = rd.main(s4.TABLE_DIR, ocs.DATA_DIR, os.path.dirname(OLD_DIR), os.path.basename(OLD_DIR), verbose=False)
    t_old = time.time() - t0
    print(f"old module: {t_old:.0f} s", flush=True)
    # ---- new, LEGACY
    t1 = time.time()
    T = ocs.run(ocs.LEGACY, n_jobs=4, verbose=False)
    t_new = time.time() - t1
    print(f"new LEGACY: {t_new:.0f} s", flush=True)
    ch = lambda df: df[df["convention"] == "change"] if "convention" in df else df  # noqa: E731

    # counts
    log = res["log"].copy()
    per_mouse = log["trials"].astype(str).str.contains(r"\(")
    log["rewarded"] = np.where(per_mouse, log["trials"].astype(str).str.extract(r"\((\d+)\)")[0].astype(float), np.nan)
    log["trials"] = np.where(per_mouse, log["trials"].astype(str).str.split(" ").str[0], log["trials"]).astype(float)
    cn = T["counts"][~T["counts"]["step"].str.contains("decoding")].copy()
    cn.loc[~cn["step"].str.contains("sessions / trials"), "rewarded"] = np.nan
    compare_frames("counts vs rpe_decoding.select log (counts.csv)", log, cn, ["step"],
                   ["sessions", "mice", "trials", "rewarded"])
    # trials
    ren = {f"{n}_{k}": f"{n}_change_{k}" for n in ("DA", "NE", "ME", "ME_side", "ME_whiskerpad") for k in ("early", "late")}
    compare_frames("trials (analysed rows, change features) vs rpe_decoding.select wide", wide_old.rename(columns=ren),
                   T["trials"], ["ses_idx", "trial"], ["RPE_earned", "Q_chosen"] + list(ren.values()),
                   str_cols=["subject", "rewarded"])
    # raw
    compare_frames("bins vs rpe_decoding.raw_tables bins", res["bins"], ch(T["bins"]),
                   ["subject", "ses_idx", "trace", "window", "rewarded", "bin"], ["rpe", "value"])
    compare_frames("rho vs rpe_decoding rho.csv", res["rho"], ch(T["rho"]),
                   ["subject", "ses_idx", "trace", "window", "rewarded"], ["n", "rho"])
    compare_frames("rho_summary vs rpe_decoding rho_summary.csv", res["rho_summary"], ch(T["rho_summary"]),
                   ["trace", "window", "outcome"], ["sessions", "mice", "mean_rho", "mice_pos", "p"])
    # scores
    sc = ch(T["scores"])
    compare_frames("scores (ME_bottom) vs rpe_decoding scores.csv", res["scores"].rename(columns=SCORE),
                   sc[sc["me_trace"] == "ME_bottom"], ["subject", "ses_idx", "target", "feature_set"],
                   ["n_trials", "pooled_r2", "block_r"])
    for suffix, st_ in (("", "pooled_r2"), ("_fold", "block_r")):
        sel = lambda df: ch(df)[(ch(df)["me_trace"] == "ME_bottom") & (ch(df)["score_type"] == st_)]  # noqa: E731
        compare_frames(f"mouse ({st_}) vs rpe_decoding animals{suffix}.csv", res[f"animals{suffix}"], sel(T["mouse"]),
                       ["subject", "target", "feature_set"], ["score", "sessions", "frac_full"])
        compare_frames(f"summary ({st_}) vs rpe_decoding summary{suffix}.csv", res[f"summary{suffix}"],
                       sel(T["summary"]), ["target", "feature_set"],
                       ["mice", "sessions", "mean_score", "sem", "mice_pos", "p_vs_0", "frac_full_of_means",
                        "frac_full_median"])
        compare_frames(f"tests ({st_}) vs rpe_decoding tests{suffix}.csv", res[f"tests{suffix}"], sel(T["tests"]),
                       ["target", "contrast"], ["mice", "mean_diff", "mice_pos", "p"], str_cols=["per_mouse"])
    # secondary traces
    old_sec = pd.concat([x for pair in res["secondary"].values() for x in pair], ignore_index=True)
    compare_frames("scores (secondary ME and bottom on their sessions) vs rpe_decoding secondary scores",
                   old_sec.rename(columns=SCORE), sc[sc["me_trace"] != "ME_bottom"],
                   ["me_trace", "subject", "ses_idx", "target", "feature_set"], ["n_trials", "pooled_r2", "block_r"])
    st = res["secondary_table"].copy()
    st["score_type"] = st["score_type"].map(SCORE)
    is_test = st["mean_diff"].notna() if "mean_diff" in st else pd.Series(False, index=st.index)
    sm, te = ch(T["summary"]), ch(T["tests"])
    compare_frames("summary (secondary ME) vs rpe_decoding secondary_me.csv (summary rows)", st[~is_test],
                   sm[sm["me_trace"] != "ME_bottom"], ["me_trace", "score_type", "target", "feature_set"],
                   ["mice", "sessions", "mean_score", "sem", "mice_pos", "p_vs_0", "frac_full_of_means",
                    "frac_full_median"])
    compare_frames("tests (secondary ME) vs rpe_decoding secondary_me.csv (contrast rows)",
                   st[is_test].rename(columns={"feature_set": "contrast"}), te[te["me_trace"] != "ME_bottom"],
                   ["me_trace", "score_type", "target", "contrast"], ["mice", "mean_diff", "mice_pos", "p"],
                   str_cols=["per_mouse"])
    out = pd.DataFrame(ROWS)
    out["note"] = out["note"].fillna("")
    out.loc[len(out)] = dict(what=f"(run time: old module {t_old:.0f} s, new LEGACY {t_new:.0f} s, 4 workers)",
                             n_rows=0, max_abs_diff=0.0, pass_1e10=True, note="")
    out.to_csv(OUT_CSV, index=False)
    print(f"{int(out['pass_1e10'].iloc[:-1].sum())} / {len(out) - 1} pass")

    # ---- old vs new default headline numbers
    t2 = time.time()
    D = ocs.run(ocs.Settings(), sections=["decoding"], n_jobs=4, verbose=False)
    print(f"new default (decoding): {time.time() - t2:.0f} s", flush=True)
    rows = []
    quantities = ["ME", "DA", "NE", "DA+NE", "DA+NE+ME"] + list(ocs.UNIQUE.values())
    for st_, suffix in (("block_r", "_fold"), ("pooled_r2", "")):
        osumm, otest = res[f"summary{suffix}"], res[f"tests{suffix}"]
        for t in ocs.TARGETS:
            for q in quantities:
                r = dict(score_type=st_, target=t, quantity=q)
                if q in ocs.FEATURE_SETS:
                    o = osumm[(osumm.target == t) & (osumm.feature_set == q)].iloc[0]
                    r.update(old=o["mean_score"], old_pos=f"{int(o['mice_pos'])}/{int(o['mice'])}", old_p=o["p_vs_0"])
                else:
                    o = otest[(otest.target == t) & (otest.contrast == q)].iloc[0]
                    r.update(old=o["mean_diff"], old_pos=f"{int(o['mice_pos'])}/{int(o['mice'])}", old_p=o["p"])
                for conv in ocs.Settings().conventions:
                    if q in ocs.FEATURE_SETS:
                        x = D["summary"]
                        n = x[(x.score_type == st_) & (x.convention == conv) & (x.me_trace == "ME_bottom")
                              & (x.target == t) & (x.feature_set == q)].iloc[0]
                        v, p = n["mean_score"], n["p_vs_0"]
                    else:
                        x = D["tests"]
                        n = x[(x.score_type == st_) & (x.convention == conv) & (x.me_trace == "ME_bottom")
                              & (x.target == t) & (x.contrast == q)].iloc[0]
                        v, p = n["mean_diff"], n["p"]
                    r.update({f"new_{conv}": v, f"new_{conv}_pos": f"{int(n['mice_pos'])}/{int(n['mice'])}",
                              f"new_{conv}_p": p})
                rows.append(r)
    pd.DataFrame(rows).to_csv(DEF_CSV, index=False)
    print(f"wrote {OUT_CSV} and {DEF_CSV} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
