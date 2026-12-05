"""S-3 check on all sessions of the 3ch mice: shared/task_model.py against fip_utils.

A = flat fip_utils loading + fip_utils functions (fip_13 / fip_14 as run).
B = code/dane loading (window (5, 10), Q_sum + RPE_earned in trial_cols) + shared.task_model.
C = fip_utils functions on B's pair (code only).
Per session: input equality (flat z-scored traces vs the dane pair; trial columns both carry); every event block's design (incl. Q_sum- and RPE-weighted, and RPE
shuffled with the same seed); fip_13's three fits (-1..2 s ME lags); fip_14's three task models with
and without ME (-1..4 s lags).
"""
import sys, warnings, time
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT3 = "/root/capsule/data/DANE_3channels_curated"
DATA = "/root/capsule/data"
FS, KERNEL_S = 20.0, (-1.0, 4.0)
OUT = sys.argv[1]

sys.path.insert(0, "/root/capsule/code")
import fip_utils as fu
sys.path.insert(0, "/root/capsule/code/dane")
from shared import selection, fip_sessions as fsn, task_model as tm
from shared.pairs import pair_filter

EVENTS_BASE = ["go cue", "rewarded outcome", "unrewarded outcome"]
VALUE_EVENTS = ["rewarded outcome × RPE", "unrewarded outcome × RPE"]
MODELS14 = {"events": EVENTS_BASE, "events + licks": EVENTS_BASE + ["lick"],
            "events + RPE": EVENTS_BASE + VALUE_EVENTS}

t_start = time.time()
# ── A: flat ──
inv = fu.inventory_pairs({"3ch": ROOT3})
kept_f, _ = fu.choose_side(inv, 3)
pairs_all = fu.load_pairs(kept_f, fs=FS, verbose=False)
pairs = fu.add_motion_energy(pairs_all, kept_f, "BottomCamera", DATA, onset_fs=None, me_norm="floor_sd")
print(f"flat: {len(kept_f)} pairs kept, {len(pairs_all)} loaded, {len(pairs)} with bottom ME", flush=True)

# ── B: dane ──
table = selection.session_table_from_asset(ROOT3)
kept, _ = pair_filter(table, 3)
sel = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")])
recs = fsn.load_sessions(sel, [ROOT3], fs=FS, window=(5.0, 10.0), me_root=f"{DATA}/fip_motion_energy_aligned",
                         me_norm="floor_sd", onset_fs=None, verbose=False,
                         trial_cols=list(fsn.TRIAL_COLS) + ["Q_sum", "RPE_earned"])
roles = kept.set_index("ses_idx")[["da", "ne"]]
pb_by = {r["ses_idx"]: tm.as_pair(r, roles.loc[r["ses_idx"]].to_dict()) for r in recs}
print(f"dane: {len(kept)} pairs kept, {len(recs)} records, "
      f"{sum(p['me'] is not None for p in pb_by.values())} with bottom ME", flush=True)


def sparse_diff(a, b):
    if a.shape != b.shape:
        return np.inf
    d = (a - b)
    return 0.0 if d.nnz == 0 else float(np.max(np.abs(d.data)))


rows = []
for pf in pairs:
    ses = next((k for k in pb_by if k in str(pf["session"])), None)
    r = dict(session=ses or pf["session"], subject=pf["subject"])
    if ses is None or pb_by[ses]["me"] is None:
        r["status"] = "no dane match"; rows.append(r); continue
    pb = pb_by[ses]
    same_len = len(pf["da"]) == len(pb["da"])
    r.update(n_flat=len(pf["da"]), n_dane=len(pb["da"]), t0_diff=abs(pf["t0"] - pb["t0"]),
             trial_cols_compared=len(set(pf["trials"].columns) & set(pb["trials"].columns)),
             trials_equal=all(np.allclose(pd.to_numeric(pf["trials"][c], errors="coerce").to_numpy(float),
                                          pd.to_numeric(pb["trials"][c], errors="coerce").to_numpy(float), equal_nan=True)
                              for c in set(pf["trials"].columns) & set(pb["trials"].columns)),
             licks_equal=np.array_equal(np.asarray(pf["licks"]), np.asarray(pb["licks"])))
    if not same_len:
        r["status"] = "grid differs"; rows.append(r); continue
    r["input_max_diff"] = max(float(np.nanmax(np.abs(np.asarray(pf["z"][s], float) - np.asarray(pb[s], float)))) for s in ("da", "ne"))
    r["me_max_diff"] = float(np.nanmax(np.abs(np.asarray(pf["z"]["me"]) - np.asarray(pb["me"]))))
    # design blocks: every event, plain and weighted
    for ev in fu.TASK_EVENTS:
        r[f"design|{ev}"] = sparse_diff(fu.event_design(pf, KERNEL_S, fu.task_events(pf, [ev])),
                                        tm.event_design(pb, KERNEL_S, tm.task_events(pb, [ev])))
    # shuffled trial values, same seed: flat functions on flat pair vs dane functions on dane pair
    r["design|RPE shuffled"] = sparse_diff(
        fu.event_design(pf, KERNEL_S, fu.task_events(pf, VALUE_EVENTS, rng=np.random.default_rng(0))),
        tm.event_design(pb, KERNEL_S, tm.task_events(pb, VALUE_EVENTS, rng=np.random.default_rng(0))))
    # fits
    fits = {}
    for lab, lags in (("fip13", (-1.0, 2.0)), ("fip14", (-1.0, 4.0))):
        meA, meB = fu.lagged_columns(pf["z"]["me"], FS, lags), tm.lagged_columns(pb["me"], FS, lags)
        if lab == "fip13":
            specs = {"task": dict(), "me": dict(extra="ME", task=False), "task_me": dict(extra="ME")}
        else:
            specs = {}
            for m, evs in MODELS14.items():
                specs[m] = dict(events=evs)
                specs[m + " + ME"] = dict(events=evs, extra="ME")
        for name, kw in specs.items():
            kwA, kwB = dict(kw), dict(kw)
            if "extra" in kw:
                kwA["extra"], kwB["extra"] = meA, meB
            if "events" in kw:
                kwA["events"] = fu.task_events(pf, kw["events"]); kwB["events"] = tm.task_events(pb, kw["events"])
            A = fu.task_residuals(pf, KERNEL_S, **kwA)
            B = tm.task_residuals(pb, KERNEL_S, **kwB)
            for s in ("da", "ne"):
                r[f"{lab}|{name}|{s}|r2_A"] = A[f"{s}_r2"]
                r[f"{lab}|{name}|{s}|r2_B"] = B[f"{s}_r2"]
                r[f"{lab}|{name}|{s}|beta_diff"] = float(np.max(np.abs(A[f"{s}_beta"] - B[f"{s}_beta"])))
    r["status"] = "compared"
    rows.append(r)
    print(f"{ses}: done ({time.time() - t_start:.0f} s)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print("saved", OUT)
