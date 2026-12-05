"""M-6 check: analysis.residual_coupling against fip_13's own code (sections 1, 4, 5) on the 3ch mice.

A = the notebook's cells, run with the flat modules (fip_utils, signal_utils, stats_utils) on
    DANE_3channels_curated (fip_13's 3ch input), its grid and its one generator (seed 0):
    section 1's loop (fits and the 10 ME shifts per session, which consume the generator),
    then section 4's and section 5's cells as written.
B = analysis.residual_coupling: select_pairs + load (window (5, 10)) + run (6 jobs).

Every per-session and per-mouse number of sections 4 and 5 is compared (r under each
residualization, each band raw and residual, the band nulls draw by draw, whole-signal r, the
cross-correlation curves and their peak lag per mouse, the grand-mean null percentiles), then
the per-mouse values the notebook printed (residual xcorr peak lag). Writes
``m6_residual_coupling_check.csv`` (quantity, n values, max |diff|) next to this script.

Run from anywhere:  /opt/conda/bin/python docs/dane_ports/m6_residual_coupling_check.py
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "..", "code")
ROOT3 = "/root/capsule/data/DANE_3channels_curated"
DATA = "/root/capsule/data"
ME_ROOT = f"{DATA}/fip_motion_energy_aligned"
OUT = os.path.join(HERE, "m6_residual_coupling_check.csv")

sys.path.insert(0, CODE)
import fip_utils as fu  # noqa: E402
import signal_utils as su  # noqa: E402
import stats_utils as st  # noqa: E402
sys.path.insert(0, os.path.join(CODE, "dane"))
from analysis import residual_coupling as rc  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

t_start = time.time()

# ── A: the notebook ──────────────────────────────────────────────────────────
FS = 20.0
KERNEL_S = (-1.0, 4.0)
ME_LAGS_S = (-1.0, 2.0)
N_SHIFT_R2 = 10
MIN_SHIFT_S = 60.0
BANDS = [(1 / 600, 1 / 120), (1 / 120, 1 / 30), (1 / 30, 1 / 8), (1 / 8, 0.5), (0.5, 2.0)]
N_NULL = 200
MIN_SHIFT_BAND_S = 120.0
MAXLAG_S = 3.0
rng = np.random.default_rng(0)

inv = fu.inventory_pairs({"3ch": ROOT3})
kept, side_table = fu.choose_side(inv, 3)
all_pairs = fu.load_pairs(kept, fs=FS, verbose=False)
pairs = fu.add_motion_energy(all_pairs, kept, "BottomCamera", DATA, onset_fs=None, me_norm="floor_sd")
SUBJECTS = sorted({p["subject"] for p in pairs})
print(f"A: {len(kept)} pairs kept, {len(all_pairs)} loaded, {len(pairs)} with bottom ME, "
      f"{len(SUBJECTS)} animals", flush=True)

# section 1 (as in the notebook; the null fits are run too, they consume nothing but the draws)
resid, model_fits, shifts_A = {}, [], []
for p in pairs:
    z = p["z"]
    me_cols = fu.lagged_columns(z["me"], FS, ME_LAGS_S)
    task = fu.task_residuals(p, KERNEL_S)
    me_only = fu.task_residuals(p, KERNEL_S, extra=me_cols, task=False)
    both = fu.task_residuals(p, KERNEL_S, extra=me_cols)
    n = len(z["me"])
    draws = rng.integers(int(MIN_SHIFT_S * FS), n - int(MIN_SHIFT_S * FS), N_SHIFT_R2)
    shifts_A.append(draws)
    for shift in draws:
        fu.task_residuals(p, KERNEL_S, extra=fu.lagged_columns(np.roll(z["me"], shift), FS, ME_LAGS_S))
    resid[p["session"]] = dict(task=task, me_only=me_only, both=both)
    model_fits.append(dict(ne_both_r2=both["ne_r2"], ne_task_r2=task["ne_r2"]))
print(f"A: section 1 done ({time.time() - t_start:.0f} s)", flush=True)

# section 4 (cell 15)
rows = []
for p in pairs:
    f = resid[p["session"]]
    rows.append(dict(
        subject=p["subject"], session=p["session"],
        raw=np.corrcoef(p["z"]["da"], p["z"]["ne"])[0, 1],
        minus_me=np.corrcoef(f["me_only"]["da_res"], f["me_only"]["ne_res"])[0, 1],
        minus_task=np.corrcoef(f["task"]["da_res"], f["task"]["ne_res"])[0, 1],
        minus_task_me=np.corrcoef(f["both"]["da_res"], f["both"]["ne_res"])[0, 1]))
coup_sess = pd.DataFrame(rows)
coup_animal = st.animal_means(coup_sess, ["raw", "minus_me", "minus_task", "minus_task_me"],
                              by_session=False)
coup_animal["task_me_minus_task"] = coup_animal["minus_task_me"] - coup_animal["minus_task"]
coup_animal["me_minus_raw"] = coup_animal["minus_me"] - coup_animal["raw"]

# section 5 (cell 17)
band_rows = []
for p in pairs:
    r = resid[p["session"]]["task"]
    r_raw, n_raw = su.band_corr_with_null(r["da"], r["ne"], FS, BANDS, MIN_SHIFT_BAND_S, N_NULL, rng)
    r_res, n_res = su.band_corr_with_null(r["da_res"], r["ne_res"], FS, BANDS, MIN_SHIFT_BAND_S, N_NULL, rng)
    band_rows.append(dict(subject=p["subject"], session=p["session"], r_raw=r_raw, null_raw=n_raw,
                          r_res=r_res, null_res=n_res,
                          r_all_raw=np.corrcoef(r["da"], r["ne"])[0, 1],
                          r_all_res=np.corrcoef(r["da_res"], r["ne_res"])[0, 1],
                          r_all_fit=np.corrcoef(r["da_fit"], r["ne_fit"])[0, 1],
                          r2_da=r["da_r2"], r2_ne=r["ne_r2"]))
band_df = pd.DataFrame(band_rows)
band_raw, band_res = (st.group_means(band_df[c], band_df["subject"])[1] for c in ("r_raw", "r_res"))
null_raw, null_res = (st.group_means(band_df[c], band_df["subject"])[1] for c in ("null_raw", "null_res"))
gm_null_raw, gm_null_res = null_raw.mean(0), null_res.mean(0)
whole = st.animal_means(band_df, ["r_all_raw", "r_all_res", "r_all_fit", "r2_da", "r2_ne"], by_session=False)
xc_rows = []
for p in pairs:
    r = resid[p["session"]]["task"]
    xl, xc_res = su.norm_xcorr(r["ne_res"], r["da_res"], FS, maxlag=MAXLAG_S)
    xl, xc_raw = su.norm_xcorr(r["ne"], r["da"], FS, maxlag=MAXLAG_S)
    xc_rows.append(dict(subject=p["subject"], xc_res=xc_res, xc_raw=xc_raw))
xc_df = pd.DataFrame(xc_rows)
_, xc_res_animal = st.group_means(xc_df["xc_res"], xc_df["subject"])
_, xc_raw_animal = st.group_means(xc_df["xc_raw"], xc_df["subject"])
lag_res_A = pd.Series(xl[np.argmax(np.abs(xc_res_animal), 1)], index=SUBJECTS)
d_r2 = np.array([m["ne_both_r2"] - m["ne_task_r2"] for m in model_fits])
ex_A = pairs[int(np.argmin(np.abs(d_r2 - np.median(d_r2))))]["session"]
print(f"A: sections 4-5 done ({time.time() - t_start:.0f} s)", flush=True)

# ── B: the module ────────────────────────────────────────────────────────────
log = []
table = session_table_from_asset(ROOT3)
kept_b, _ = rc.select_pairs(table, log=log)
recs, roles = rc.load(kept_b, ROOT3, ME_ROOT, rc.NOTEBOOK_WINDOW, log=log, verbose=True)
B = rc.run(recs, roles, seed=0, n_jobs=6)
shifts_B = rc.draw_shifts([r['n'] for r in recs], 0)[0]
print(f"B: done ({time.time() - t_start:.0f} s)", flush=True)

# ── compare ──────────────────────────────────────────────────────────────────
sess_A = [p["session"] for p in pairs]
sess_B = B["sessions"]["session"].tolist()
# flat session names carry the asset's folder name; match on the dane ses_idx inside them
order = [next(i for i, s in enumerate(sess_A) if b in str(s)) for b in sess_B]
assert order == list(range(len(sess_A))), "session order differs: the generator would not match"
sb = B["sessions"]
out = []


def add(q, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    out.append(dict(quantity=q, n_values=a.size, max_abs_diff=float(np.nanmax(np.abs(a - b))),
                    nan_mismatch=int(np.sum(np.isnan(a) != np.isnan(b)))))


for c in rc.RESIDUALIZATIONS:
    add(f"s4 session r {c}", coup_sess[c], sb[c])
    add(f"s4 mouse r {c}", coup_animal[c], B["animals"][c])
add("s4 mouse (− task − ME) − (− task)", coup_animal["task_me_minus_task"], B["animals"]["task_me_minus_task"])
add("s4 mouse (− ME) − raw", coup_animal["me_minus_raw"], B["animals"]["me_minus_raw"])
add("s5 session band r raw", np.stack(band_df["r_raw"]), sb[[f"r_raw[{b}]" for b in rc.BAND_NAMES]])
add("s5 session band r task-residual", np.stack(band_df["r_res"]), sb[[f"r_res[{b}]" for b in rc.BAND_NAMES]])
add("s5 mouse band r raw", band_raw, B["band_raw"])
add("s5 mouse band r task-residual", band_res, B["band_res"])
add("s5 session band null raw medians", np.median(np.stack(band_df["null_raw"]), 2),
    sb[[f"null_raw_median[{b}]" for b in rc.BAND_NAMES]])
add("s5 session band null residual medians", np.median(np.stack(band_df["null_res"]), 2),
    sb[[f"null_res_median[{b}]" for b in rc.BAND_NAMES]])
add("s5 grand-mean null raw (every draw)", gm_null_raw, B["gm_null_raw"])
add("s5 grand-mean null residual (every draw)", gm_null_res, B["gm_null_res"])
for kind, gm in (("raw", gm_null_raw), ("residual", gm_null_res)):
    add(f"s5 null 2.5/97.5 % {kind}", np.percentile(gm, [2.5, 97.5], axis=1).T,
        B["bands"][[f"{kind}_null_2.5", f"{kind}_null_97.5"]])
    add(f"s5 Wilcoxon p {kind}",
        [st.wilcoxon_animals((band_raw if kind == "raw" else band_res)[:, k])[1] for k in range(5)],
        B["bands"][f"{kind}_p"])
for a, b in (("r_all_raw", "r_all_raw"), ("r_all_res", "r_all_res"), ("r_all_fit", "r_all_fit"),
             ("r2_da", "da_r2_task"), ("r2_ne", "ne_r2_task")):
    add(f"s5 session {a}", band_df[a], sb[b])
    add(f"s5 mouse {a}", whole[a], B["animals"][b])
add("s5 mouse xcorr curve raw", xc_raw_animal, B["xc_raw_animal"])
add("s5 mouse xcorr curve task-residual", xc_res_animal, B["xc_res_animal"])
add("s5 mouse residual xcorr peak lag (s)", lag_res_A, B["animals"]["xc_res_peak_lag"])
add("ME shifts (fip_13 s1 draws; used by the new s6 null)", np.concatenate(shifts_A),
    np.concatenate(shifts_B))
res = pd.DataFrame(out)
res["verdict"] = np.where((res["max_abs_diff"] < 1e-9) & (res["nan_mismatch"] == 0), "Match", "Differs")

# saved notebook output (fip_13 cell 17): residual xcorr peak lag per animal, s
SAVED_LAG = {"800886": -0.45, "818585": -0.1, "818586": -0.25}
saved = [dict(quantity=f"saved nb: residual xcorr peak lag {s}", n_values=1,
              max_abs_diff=abs(SAVED_LAG[s] - B["animals"].loc[s, "xc_res_peak_lag"]), nan_mismatch=0)
         for s in SAVED_LAG]
saved = pd.DataFrame(saved)
saved["verdict"] = np.where(saved["max_abs_diff"] < 0.005, "Match", "Differs")
res = pd.concat([res, saved], ignore_index=True)
res = pd.concat([res, pd.DataFrame([dict(quantity=f"example session (A {ex_A} / B {B['example']['session']})",
                                          n_values=1, max_abs_diff=float(ex_A.find(B['example']['session']) < 0),
                                          nan_mismatch=0,
                                          verdict="Match" if B["example"]["session"] in ex_A else "Differs")])],
                ignore_index=True)
res.to_csv(OUT, index=False)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
print("per mouse (B):")
print(B["animals"][list(rc.RESIDUALIZATIONS) + ["task_me_minus_task", "xc_res_peak_lag"]].round(4).to_string())
print(f"saved {OUT}; {time.time() - t_start:.0f} s")
