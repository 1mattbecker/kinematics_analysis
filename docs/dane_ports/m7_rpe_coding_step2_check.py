"""M-7 step 2 check: the table path (S-4) against the step-1 path on the pair sessions.

On DANE_bilateral's pair sessions (pair rule, 127 sessions), with fip_16's windows (early 0-0.5,
late 0.5-2, full 0-2 s; pre-cue baseline -1-0 s):

A = step 1: ``rpc.select_pairs`` + ``rpc.load`` (stored-rows grid, DA and NE channels only) +
    ``rpc.trial_table`` + ``rpc.response_trials`` (poor_model_fit sessions dropped).
B = step 2: ``rpc.load_table`` + ``rpc.site_trials`` on the same (session, DA, NE) +
    ``rpc.pair_wide``.
C = step 1's ``trial_measures`` on records read with every recorded channel of the session (as
    the S-4 table read them), to separate the grid from the window conventions.

Compared: (1) df_trials ``response_time`` against the table's ``rt`` on every responded trial
of all 296 sessions; (2) the response-trial sets of A and B, each difference given a reason;
(3) per-trial values on the trials both keep: pre-cue baselines, the three windows,
``response_time`` / ``rt`` and ``trial_frac``, A vs B and C vs B.

Writes ``m7_rpe_coding_step2_check.csv`` next to this script.
Run:  /opt/conda/bin/python docs/dane_ports/m7_rpe_coding_step2_check.py
"""
import glob
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code", "dane"))
from analysis import rpe_coding as rpc  # noqa: E402
from shared import config as cfg  # noqa: E402
from shared import task_model as tm  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

ROOT = "/root/capsule/data/DANE_bilateral"
OUT = os.path.join(HERE, "m7_rpe_coding_step2_check.csv")
WIN = {"early": "early_0_0.5", "late": "late_0.5_2", "full": "full_0_2"}
t0 = time.time()
rows = []


def add(q, n, diff, note=""):
    rows.append(dict(quantity=q, n=n, max_abs_diff=diff, note=note))
    print(f"{q:70s} n={n:<8} max|diff|={diff:.3g} {note}", flush=True)


# ── 1. response_time vs rt ────────────────────────────────────────────────────
trials, signals, _ = rpc.load_table(rpc.TABLE_DIR)
rt_rows = []
for f in sorted(glob.glob(f"{ROOT}/*/*/df_trials.parquet")):
    d = pd.read_parquet(f, columns=["trial", "response_time"])
    d["ses_idx"] = os.path.basename(os.path.dirname(f))
    rt_rows.append(d)
rt = pd.concat(rt_rows).merge(trials[["ses_idx", "trial", "responded", "rt"]], on=["ses_idx", "trial"])
r = rt[rt.responded]
add("response_time (df_trials) vs rt (table), responded trials, all sessions", len(r),
    float(np.nanmax(np.abs(r.response_time - r.rt))),
    f"NaN mismatches {int((r.response_time.isna() != r.rt.isna()).sum())}; "
    f"{r.ses_idx.nunique()} sessions")

# ── 2. A: step 1 ──────────────────────────────────────────────────────────────
table = session_table_from_asset(ROOT)
kept, _ = rpc.select_pairs(table)
poor = rpc.poor_fit_sessions(ROOT, None)
recs, roles = rpc.load(kept, ROOT, None, rpc.Z_WINDOW, verbose=False)
pairs = rpc.make_pairs(recs, roles)
A_all = rpc.trial_table(pairs)
A, _ = rpc.response_trials(A_all, poor_fit=poor)
print(f"A: {len(A)} response trials, {A.session.nunique()} sessions ({time.time() - t0:.0f} s)", flush=True)

# ── B: table ──────────────────────────────────────────────────────────────────
roles_k = {s: {"da": cfg.fip_key(r["da"]), "ne": cfg.fip_key(r["ne"])} for s, r in roles.items()}
keep = pd.DataFrame([(s, r[k]) for s, r in roles_k.items() for k in ("da", "ne")],
                    columns=["ses_idx", "signal"])
Bl, Bk = rpc.site_trials(trials, signals, keep, poor_fit=poor)
B = rpc.pair_wide(Bl, roles_k)
print(f"B: {len(B)} response trials, {B.session.nunique()} sessions", flush=True)

# ── trial sets ────────────────────────────────────────────────────────────────
ka = set(zip(A.session, A.trial))
kb = set(zip(B.session, B.trial))
only_a = pd.DataFrame(sorted(ka - kb), columns=["ses_idx", "trial"]).merge(trials, on=["ses_idx", "trial"])
only_b = pd.DataFrame(sorted(kb - ka), columns=["ses_idx", "trial"]).merge(trials, on=["ses_idx", "trial"])
add("response trials A (step 1) / B (table) / both", len(ka), 0.0,
    f"A {len(ka)}, B {len(kb)}, both {len(ka & kb)}")
reason = np.where(only_a.after_auto_water, "trial after auto water",
                  np.where(only_a.trial == 0, "first trial", "other"))
for why, k in pd.Series(reason).value_counts().items():
    add(f"  only in step 1: {why}", int(k), 0.0)
first_b = only_a[reason == "other"]
if len(first_b):
    print(first_b[["ses_idx", "trial", "go_cue", "outcome", "next_cue"]].head(20).to_string())
for why, k in pd.Series(np.where(only_b.trial == 0, "first trial", "other")).value_counts().items():
    add(f"  only in the table: {why}", int(k), 0.0)

# ── 3. per-trial values ───────────────────────────────────────────────────────
A2 = A.rename(columns={**{f"{s}_{w}": f"{s}_{WIN[w]}" for s in ("da", "ne") for w in WIN}})
m = A2.merge(B, on=["session", "trial"], suffixes=("_A", "_B"))


def compare(m, tag, cols):
    for a, b in cols:
        d = np.abs(m[a] - m[b]).to_numpy(float)
        ok = np.isfinite(d)
        big = d[ok] > 1e-6
        first = (m.loc[ok, "trial"] == 0).to_numpy()
        add(f"{tag}: {a} vs {b}", int(ok.sum()), float(np.nanmax(d)) if ok.any() else np.nan,
            f"> 1e-6 on {int(big.sum())} trials ({int((big & first).sum())} first trials); "
            f"median {np.nanmedian(d):.2g}")


cols = [("da_pre_A", "da_pre_B"), ("ne_pre_A", "ne_pre_B")]
cols += [(f"{s}_{WIN[w]}_A", f"{s}_{WIN[w]}_B") for s in ("da", "ne") for w in WIN]
cols += [("response_time", "rt"), ("trial_frac_A", "trial_frac_B")]
compare(m, "A vs B", cols)

# ── C: step 1's measures on every recorded channel (the table's grid) ─────────
load_rows = table[table.ses_idx.isin(roles)][["ses_idx", "subject_id", "channel"]]
grid = rpc.load_grid(load_rows, ROOT, 5)
C = pd.concat([tm.trial_measures(tm.as_pair(grid[s], roles_k[s]), rpc.RESP_WINS, rpc.BASELINE_WIN,
                                 rpc.LATENCY_WIN) for s in sorted(roles) if s in grid],
              ignore_index=True)
C = C.rename(columns={**{f"{s}_{w}": f"{s}_{WIN[w]}" for s in ("da", "ne") for w in WIN}})
mc = C.merge(B, on=["session", "trial"], suffixes=("_A", "_B"))
compare(mc, "C (all channels) vs B", cols[:-2])
z_diff = []
for s, rec in grid.items():
    a_rec = next(r for r in recs if r["ses_idx"] == s)
    if a_rec["n"] != rec["n"]:
        z_diff.append(s)
add("sessions whose grid differs when every channel is read", len(roles), float(len(z_diff)),
    f"{len(z_diff)} sessions: {', '.join(z_diff[:6])}{' ...' if len(z_diff) > 6 else ''}")

pd.DataFrame(rows).to_csv(OUT, index=False)
print(f"saved {OUT} ({time.time() - t0:.0f} s)")
