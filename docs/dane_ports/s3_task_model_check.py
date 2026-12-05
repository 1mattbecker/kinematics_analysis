"""S-3 check: shared/task_model.py against fip_13's flat code on one session.

A. flat: fip_utils loading (inventory_pairs, choose_side, load_pairs, add_motion_energy) + fip_utils
   task functions, exactly as fip_13 cell 8 (task, ME only, task + ME; R² for DA and NE).
B. dane: shared selection / fip_sessions loading (notebook window (5, 10)) + shared.task_model.
C. code only: flat fip_utils functions on B's pair, against B. Isolates code from loading.
"""
import sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SES = sys.argv[1] if len(sys.argv) > 1 else "800886_2025-09-03"
ROOT3 = "/root/capsule/data/DANE_3channels_curated"
DATA = "/root/capsule/data"
FS, KERNEL_S, ME_LAGS_S = 20.0, (-1.0, 4.0), (-1.0, 2.0)

sys.path.insert(0, "/root/capsule/code")
import fip_utils as fu

# ── A: flat path ──
inv = fu.inventory_pairs({"3ch": ROOT3})
kept_f, _ = fu.choose_side(inv, 3)
kept_f1 = kept_f[kept_f["session"].astype(str).str.contains(SES)]
pairs = fu.load_pairs(kept_f1, fs=FS, verbose=False)
pairs = fu.add_motion_energy(pairs, kept_f1, "BottomCamera", DATA, onset_fs=None, me_norm="floor_sd")
pf = pairs[0]


def fit3(mod, p, me):
    me_cols = mod.lagged_columns(me, FS, ME_LAGS_S)
    return {"task": mod.task_residuals(p, KERNEL_S),
            "me": mod.task_residuals(p, KERNEL_S, extra=me_cols, task=False),
            "task_me": mod.task_residuals(p, KERNEL_S, extra=me_cols)}


A = fit3(fu, pf, pf["z"]["me"])

# ── B: dane path ──
sys.path.insert(0, "/root/capsule/code/dane")
from shared import selection, fip_sessions as fsn, task_model as tm
from shared.pairs import pair_filter

table = selection.session_table_from_asset(ROOT3)
kept, _ = pair_filter(table, 3)
kept1 = kept[kept["ses_idx"] == SES]
sel = pd.concat([kept1[["ses_idx", "subject_id"]].assign(channel=kept1[c]) for c in ("da", "ne")])
rec = fsn.load_sessions(sel, [ROOT3], fs=FS, window=(5.0, 10.0), me_root=f"{DATA}/fip_motion_energy_aligned",
                        me_norm="floor_sd", onset_fs=None, verbose=False,
                        trial_cols=list(fsn.TRIAL_COLS) + ["Q_sum", "RPE_earned"])[0]
pb = tm.as_pair(rec, {"da": kept1["da"].iloc[0], "ne": kept1["ne"].iloc[0]})
B = fit3(tm, pb, pb["me"])
C = fit3(fu, pb, pb["me"])

# ── compare ──
print(f"session {SES}: flat pair {pf['session']} side {pf.get('side')}; dane DA={kept1['da'].iloc[0]} NE={kept1['ne'].iloc[0]}")
print(f"grid: flat n={len(pf['da'])} t0={pf['t0']:.4f}; dane n={len(pb['da'])} t0={pb['t0']:.4f}")
print(f"trials: flat {len(pf['trials'])}, dane {len(pb['trials'])}; licks: flat {len(pf['licks'])}, dane {len(pb['licks'])}")
rows = []
for m in ("task", "me", "task_me"):
    for s in ("da", "ne"):
        k = f"{s}_r2"
        rows.append(dict(model=m, signal=s, A_flat=A[m][k], B_dane=B[m][k], C_flat_code_on_B=C[m][k],
                         max_beta_diff_B_vs_C=np.max(np.abs(B[m][f"{s}_beta"] - C[m][f"{s}_beta"])),
                         max_beta_diff_A_vs_B=(np.max(np.abs(A[m][f"{s}_beta"] - B[m][f"{s}_beta"]))
                                               if len(A[m][f"{s}_beta"]) == len(B[m][f"{s}_beta"]) else np.nan)))
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.6g}"))
for s in ("da", "ne"):
    print(f"{s}: input traces max |z_flat - z_dane| = {np.nanmax(np.abs(A['task'][s] - B['task'][s])):.3g}" if len(pf['da']) == len(pb['da']) else f"{s}: grids differ in length")
print(f"ME: max |me_flat - me_dane| = {np.nanmax(np.abs(np.asarray(pf['z']['me']) - np.asarray(pb['me']))):.3g}" if len(pf['da']) == len(pb['da']) else "ME grids differ")
