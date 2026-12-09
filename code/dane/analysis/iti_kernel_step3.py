"""
M-9 ``iti_kernel_prediction``, step 3: the default kernel (Matt, 2026-12-09). ME and lick-rate
kernels fit together on the ITI only, ITI licks kept.

Question: is NE's / DA's RPE coding explained by movement, using a movement -> signal mapping learned
without any task or outcome period?

Builds on step 2 (:mod:`analysis.iti_kernel_step2`: records cache, masks, raised-cosine basis, window
operator, M-7 trial set, fixed-kernel shifted-ME null).

Fit samples: the ITI span of step 1 (outcome + 3 s, go cue + 3 s without a response, to the next go
cue - 0.5 s), every lag of the cosine basis on the grid, **no lick exclusion**.

Variants (``STEP3_KERNELS``)
----------------------------
``cos_bottom_lick_iti``   default: bottom-camera ME (``floor_sd``) and lick rate, 12 raised cosines
                          each, fit together on the ITI span.
``cos_bottom_iti``        control: bottom ME alone on the same samples (how much is the lick kernel,
                          how much the added lick-period samples).
``cos_side_lick_iti``     check: side camera whole frame + lick rate, sessions with both cameras;
                          compared with the default on the same rows (``@side_set``).

Lick rate: licks/s in 50 ms bins, both spouts, S-4 v2's rule (40 ms refractory, the choice lick
always kept; the rule is copied into step 2's ``lick_rate`` because S-4 v2's ``shared`` is not on this
branch).

Null: each site x session's own kernels applied to ME and licks circularly shifted together
(``N_SHIFTS`` offsets per session, the same offsets as step 2), RPE terms of that prediction.

Run from ``code/dane``::

    python -m analysis.iti_kernel_step3 --out-dir /root/capsule/scratch/dane/m9/step3 --n-jobs 8

Outputs (``out_dir``): ``iti_licks_sessions.csv``, ``iti_licks_mice.csv``, ``fits_sessions.csv``,
``kernels.pkl``, ``terms_sessions.csv``, ``rpe_summary.csv``, ``rpe_mice.csv``, ``fit_summary.csv``,
``fit_mice.csv``, ``null_fixed_summary.csv``, ``null_fixed_mice.csv``, ``compare.csv``, ``counts.csv``.
"""

import argparse
import multiprocessing as mp
import os
import time
import warnings

import numpy as np
import pandas as pd

from analysis import iti_kernel_prediction as ik
from analysis import iti_kernel_step2 as k2
from shared import config as cfg
from shared import trial_table as s4
from shared.motion_energy import me_sessions
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

FS = ik.FS
OUT_DIR = "/root/capsule/scratch/dane/m9/step3"
STEP2_DIR = k2.OUT_DIR
N_SHIFTS = k2.N_SHIFTS
#: lick bouts split at gaps > this, s (S-4's BOUT_GAP_S)
BOUT_GAP_S = s4.BOUT_GAP_S
STEP3_KERNELS = {
    "cos_bottom_lick_iti": ("bottom", "cos", "iti_span", True),
    "cos_bottom_iti": ("bottom", "cos", "iti_span", False),
    "cos_side_lick_iti": ("side", "cos", "iti_span", True),
}
SIDE_VARS = ["cos_bottom_lick_iti", "cos_side_lick_iti"]
#: step-2 variants carried into the comparison table
STEP2_COMPARE = ["raw_bottom", "cos_bottom", "cos_bottom_lick_nonout"]


# --------------------------------------------------------------------------------------
# 1. raw: licking in the ITI
# --------------------------------------------------------------------------------------
def iti_lick_job(i):
    """Per session: ITI minutes with and without the lick exclusion, licks, bouts and lick bins in
    the ITI span (cosine-valid samples, the step-3 fit set)."""
    rec = k2.RECS[i]
    fl, masks = k2._masks(rec)
    span, free = masks["cos"]["iti_span"], masks["cos"]["iti"]
    rate, n_raw, n_kept = k2.lick_rate(rec)
    has_lick = rate > 0
    # kept licks (S-4 v2 rule) and their bouts
    t = np.sort(np.asarray(rec["licks"], float))
    forced = k2.choice_licks(t, fl["choice_time"].to_numpy())
    keep = np.zeros(len(t), bool)
    last = -np.inf
    for j, x in enumerate(t):
        if forced[j] or x - last >= k2.LICK_REFRACTORY_S:
            keep[j] = True
            last = x
    t = t[keep]
    idx = np.floor((t - rec["t0"]) * FS + 0.5).astype(int)
    on = (idx >= 0) & (idx < rec["n"])
    in_span = np.zeros(len(t), bool)
    in_span[on] = span[idx[on]]
    start = np.r_[True, np.diff(t) > BOUT_GAP_S] if len(t) else np.zeros(0, bool)
    bout_id = np.cumsum(start) - 1
    bout_starts_in_span = int((start & in_span).sum())
    bout_len = np.bincount(bout_id[in_span], minlength=int(start.sum())) if len(t) else np.zeros(0)
    span_n, free_n = int(span.sum()), int(free.sum())
    return dict(subject=rec["subject"], session=rec["ses_idx"],
                iti_span_min=span_n / FS / 60, iti_lickfree_min=free_n / FS / 60,
                excluded_min=(span_n - free_n) / FS / 60,
                licks_session=int(keep.sum()), licks_iti=int(in_span.sum()),
                bouts_start_iti=bout_starts_in_span,
                licks_per_iti_bout=float(bout_len[bout_len > 0].mean()) if (bout_len > 0).any() else np.nan,
                bins_iti=span_n, bins_iti_with_lick=int((span & has_lick).sum()))


def lick_tables(res):
    ses = pd.DataFrame(res)
    g = ses.groupby("subject")
    mouse = g.agg(sessions=("session", "size"), iti_span_min=("iti_span_min", "sum"),
                  iti_lickfree_min=("iti_lickfree_min", "sum"), excluded_min=("excluded_min", "sum"),
                  licks_session=("licks_session", "sum"), licks_iti=("licks_iti", "sum"),
                  bouts_start_iti=("bouts_start_iti", "sum"), bins_iti=("bins_iti", "sum"),
                  bins_iti_with_lick=("bins_iti_with_lick", "sum"))
    mouse["licks_per_iti_min"] = mouse["licks_iti"] / mouse["iti_span_min"]
    mouse["bouts_per_iti_min"] = mouse["bouts_start_iti"] / mouse["iti_span_min"]
    mouse["licks_per_bout"] = mouse["licks_iti"] / mouse["bouts_start_iti"]
    mouse["frac_bins_with_lick"] = mouse["bins_iti_with_lick"] / mouse["bins_iti"]
    mouse["frac_iti_licks_of_session"] = mouse["licks_iti"] / mouse["licks_session"]
    mouse["frac_span_excluded"] = mouse["excluded_min"] / mouse["iti_span_min"]
    return ses, mouse


# --------------------------------------------------------------------------------------
# comparison with steps 1-2
# --------------------------------------------------------------------------------------
def compare_table(rpe3, null3, fit3, step2_dir=STEP2_DIR):
    """One long table: RPE terms (raw, residual, prediction) per variant with the fixed-kernel
    null of the change, and the transfer metrics, for step 1/2's variants and step 3's."""
    rpe2 = pd.read_csv(f"{step2_dir}/rpe_summary.csv")
    null2 = pd.read_csv(f"{step2_dir}/null_fixed_summary.csv")
    fit2 = pd.read_csv(f"{step2_dir}/fit_summary.csv")
    rpe = pd.concat([rpe2[rpe2.variant.isin(STEP2_COMPARE)], rpe3], ignore_index=True)
    nul = pd.concat([null2[null2.variant.isin(STEP2_COMPARE)], null3], ignore_index=True)
    fit = pd.concat([fit2[fit2.variant.isin(STEP2_COMPARE)], fit3], ignore_index=True)
    rows = []
    for (v, reg, w), g in rpe.groupby(["variant", "region", "window"]):
        for t in ik.TERMS:
            r = {}
            for kind in ("raw", "resid", "pred"):
                x = g[g.measure == f"{t}|{kind}"]
                if len(x):
                    x = x.iloc[0]
                    r.update({f"{kind}_mean": x["mean"], f"{kind}_p": x["p"],
                              f"{kind}_npos": x["n_positive"], "n_mice": x["n_mice"]})
            n = nul[(nul.variant == v) & (nul.region == reg) & (nul.window == w) & (nul.term == t)]
            if len(n):
                n = n.iloc[0]
                r.update(null_p2_5=n.null_p2_5, null_p97_5=n.null_p97_5, null_p=n.p_two_sided,
                         mice_above_null95=n.mice_above_null95, mice_below_null5=n.mice_below_null5)
            rows.append(dict(variant=v, region=reg, window=w, term=t, **r))
    comp = pd.DataFrame(rows)
    fw = fit.pivot_table(index=["variant", "region"], columns="measure", values="mean").reset_index()
    return comp, fw


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main(data_dir=ik.DATA_DIR, out_dir=OUT_DIR, n_jobs=8, n_shifts=N_SHIFTS):
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    k2.KERNELS.update(STEP3_KERNELS)
    k2.LICK_KEEP_CHOICE = True
    variants = list(STEP3_KERNELS)
    log = []
    sites, recs, log = ik.load(data_dir, ik.ME_ROOT, k2.CACHE, n_jobs, log)
    table = session_table_from_asset(data_dir)
    both = set(me_sessions(ik.ME_ROOT, "BottomCamera")) & set(me_sessions(ik.ME_ROOT, k2.SIDE))
    slog = []
    _, _, side_chans = select_sites_with_me(table, both, need_me=True, regions=ik.REGIONS, log=slog)
    log += [("side check: " + s, n, a) for s, n, a in slog]
    k2.SIDE_OK = set(side_chans)
    k2.PROJ, resp, signals = k2.projections(recs, data_dir, log)
    k2.RECS = recs
    ctx = mp.get_context("fork")

    # 1. raw ITI licking
    with ctx.Pool(n_jobs) as pool:
        lick_res = pool.map(iti_lick_job, range(len(recs)), chunksize=4)
    lick_ses, lick_mouse = lick_tables(lick_res)
    log.append(("ITI span (cosine-valid), min", round(lick_ses.iti_span_min.sum(), 1),
                lick_ses.subject.nunique()))
    log.append(("  lick-free ITI (steps 1-2), min", round(lick_ses.iti_lickfree_min.sum(), 1),
                lick_ses.subject.nunique()))
    log.append(("  added back by keeping ITI licks, min", round(lick_ses.excluded_min.sum(), 1),
                lick_ses.subject.nunique()))
    log.append(("licks after S-4 v2 rule (session / in ITI span)",
                f"{lick_ses.licks_session.sum()} / {lick_ses.licks_iti.sum()}", np.nan))

    # 2. fits (no refit null) and the fixed-kernel null
    with ctx.Pool(n_jobs) as pool:
        res = pool.map(k2.session_job, [(i, variants, 0) for i in range(len(recs))], chunksize=1)
    fits = pd.DataFrame([r for x in res for r in x["fits"]])
    kernels = pd.DataFrame([r for x in res for r in x["kernels"]])
    terms = pd.DataFrame([r for x in res for r in x["terms"]])
    counts = pd.DataFrame([r for x in res for r in x["counts"]])
    k2.KERN = {(r.variant, r.session, r.channel): (np.asarray(r.lag), np.asarray(r.me),
                                                    None if r.lick is None else np.asarray(r.lick))
               for r in kernels.itertuples()}
    with ctx.Pool(n_jobs) as pool:
        nres = pool.map(k2.fixed_kernel_job, [(i, variants, n_shifts) for i in range(len(recs))],
                        chunksize=1)
    nul = pd.DataFrame([r for x in nres for r in x])

    # side set: identical site x session rows for bottom and side
    side_keys = {(s, cfg.site_id(s.split("_")[0], c)) for s, cs in side_chans.items() for c in cs}

    def side_rows(df):
        return df[[(s, si) in side_keys for s, si in zip(df["session"], df["site"])]]

    ext_t, ext_f, ext_n = [terms], [fits], [nul]
    for v in SIDE_VARS:
        ext_t.append(side_rows(terms[terms.variant == v]).assign(variant=v + "@side_set"))
        ext_f.append(side_rows(fits[fits.variant == v]).assign(variant=v + "@side_set"))
        ext_n.append(side_rows(nul[nul.variant == v]).assign(variant=v + "@side_set"))
    terms_all = pd.concat(ext_t, ignore_index=True)
    fits_all = pd.concat(ext_f, ignore_index=True)
    nul_all = pd.concat(ext_n, ignore_index=True)
    # side variant on its own covers only side-set sessions; keep only its @side_set rows in tables
    terms_all = terms_all[terms_all.variant != "cos_side_lick_iti"]
    fits_all = fits_all[fits_all.variant != "cos_side_lick_iti"]
    nul_all = nul_all[nul_all.variant != "cos_side_lick_iti"]

    rpe_summ, rpe_mouse = k2.rpe_summary(terms_all)
    nsum, nmice = k2.null_summary(nul_all, terms_all)
    fcols = ["r2_fit_in", "r2_fit_cv", "r2_iti_in", "r2_transfer", "r2_transfer_shape",
             "offset_outcome", "r2_outcome_cv", "fit_s"]
    _, fmouse = ik.site_mouse(fits_all, fcols, ("variant", "region"))
    fsumm = ik.summarise(fmouse, fcols, ("variant", "region"))
    comp, fitw = compare_table(rpe_summ, nsum, fsumm)

    for v in sorted(fits_all.variant.unique()):
        f = fits_all[fits_all.variant == v]
        t = terms_all[(terms_all.variant == v) & (terms_all.kind == "raw")]
        log.append((f"{v}: site x session fits", len(f), f["subject"].nunique()))
        log.append((f"  {v}: sessions / sites", f"{f['session'].nunique()} / {f['site'].nunique()}",
                    f["subject"].nunique()))
        log.append((f"  {v}: RPE site x sessions", t.groupby(["site", "session"]).ngroups,
                    t["subject"].nunique()))
        for reg in ("PL", "latNAcc", "medNAcc"):
            fr = f[f.region == reg]
            log.append((f"  {v}: {reg} site x sessions / sites", f"{len(fr)} / {fr.site.nunique()}",
                        fr.subject.nunique()))
    for v in variants:
        c = counts[counts.variant == v]
        log.append((f"{v}: fit minutes (median per session {c['fit_min'].median():.1f})",
                    round(c["fit_min"].sum(), 1), c["subject"].nunique()))
    log.append((f"run time {time.time() - t_start:.0f} s", np.nan, np.nan))

    lick_ses.to_csv(f"{out_dir}/iti_licks_sessions.csv", index=False)
    lick_mouse.to_csv(f"{out_dir}/iti_licks_mice.csv")
    fits_all.to_csv(f"{out_dir}/fits_sessions.csv", index=False)
    pd.to_pickle(kernels, f"{out_dir}/kernels.pkl")
    terms_all.to_csv(f"{out_dir}/terms_sessions.csv", index=False)
    rpe_summ.to_csv(f"{out_dir}/rpe_summary.csv", index=False)
    rpe_mouse.to_csv(f"{out_dir}/rpe_mice.csv")
    nsum.to_csv(f"{out_dir}/null_fixed_summary.csv", index=False)
    nmice.to_csv(f"{out_dir}/null_fixed_mice.csv", index=False)
    fsumm.to_csv(f"{out_dir}/fit_summary.csv", index=False)
    fmouse.to_csv(f"{out_dir}/fit_mice.csv")
    counts.to_csv(f"{out_dir}/fit_counts_sessions.csv", index=False)
    comp.to_csv(f"{out_dir}/compare.csv", index=False)
    fitw.to_csv(f"{out_dir}/compare_fit.csv", index=False)
    logdf = pd.DataFrame(log, columns=["step", "N", "animals"])
    logdf.to_csv(f"{out_dir}/counts.csv", index=False)
    print(logdf.to_string(index=False))
    return dict(fits=fits_all, terms=terms_all, null_summary=nsum, rpe_summary=rpe_summ,
                fit_summary=fsumm, compare=comp, licks=lick_mouse, log=log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="M-9 step 3")
    p.add_argument("--data-dir", default=ik.DATA_DIR)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--n-shifts", type=int, default=N_SHIFTS)
    a = p.parse_args()
    main(a.data_dir, a.out_dir, a.n_jobs, a.n_shifts)
