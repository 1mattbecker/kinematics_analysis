"""M-3 check: analysis/task_regression.py against fip_14 (cells 7-8) and fip_13 (§1, cell 8) run
with the flat code on the same input, the 3 mice of DANE_3channels_curated.

A = the notebooks' code verbatim: fu.inventory_pairs / choose_side / load_pairs / add_motion_energy
    (3ch asset, ME table fa56230e), then fip_14's loop (rng = default_rng(0)) and fip_13's §1 loop
    (its own rng = default_rng(0)).
B = the module: select_pairs + load (window (5, 10)) + run, seed 0.

Writes <out>/check_sessions.csv (every per-session value, A and B), <out>/check_summary.csv (max |diff|
per quantity) and prints the summary.

Run from anywhere:  python docs/dane_ports/m3_task_regression_check.py /root/capsule/scratch/dane/task_regression/check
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
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "dane"))
import fip_utils as fu  # noqa: E402
import stats_utils as fst  # noqa: E402
from analysis import task_regression as trg  # noqa: E402
from shared import config as cfg  # noqa: E402
from shared.motion_energy import me_sessions  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

ROOT3 = "/root/capsule/data/DANE_3channels_curated"
DATA = "/root/capsule/data"
ME_ROOT = f"{DATA}/fip_motion_energy_aligned"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/task_regression/check"
os.makedirs(OUT, exist_ok=True)
t_start = time.time()

# ══ A: the notebooks' code ════════════════════════════════════════════════════════════
FS = 20.0
KERNEL_S = (-1.0, 4.0)
ME_LAGS_S = (-1.0, 4.0)
ME_LAGS_SHORT_S = (-1.0, 2.0)
RIDGE = 1e-3
N_SHIFT_R2 = 10
MIN_SHIFT_S = 60.0
N_PERM_Q = 10
SIG = ("da", "ne")
EVENTS_BASE = ["go cue", "rewarded outcome", "unrewarded outcome"]
VALUE_EVENTS = ["rewarded outcome × RPE", "unrewarded outcome × RPE"]
MODELS = {"events": EVENTS_BASE, "events + licks": EVENTS_BASE + ["lick"],
          "events + RPE": EVENTS_BASE + VALUE_EVENTS}
ALL_EVENTS = [e for e in fu.TASK_EVENTS if any(e in evs for evs in MODELS.values())]

inv = fu.inventory_pairs({"3ch": ROOT3})
kept, side_table = fu.choose_side(inv, 3)
all_pairs = fu.load_pairs(kept, fs=FS, verbose=False)
pairs = fu.add_motion_energy(all_pairs, kept, "BottomCamera", DATA, onset_fs=None, me_norm="floor_sd")
print(f"A: {len(kept)} pairs kept, {len(all_pairs)} loaded, {len(pairs)} with bottom ME", flush=True)

# fip_14 cell 7
N_K = int(round(KERNEL_S[1] * FS)) - int(round(KERNEL_S[0] * FS))
ME_T = np.arange(int(round(ME_LAGS_S[0] * FS)), int(round(ME_LAGS_S[1] * FS)) + 1) / FS
N_EV = len(ALL_EVENTS)
I_INTERCEPT = N_EV * N_K
ME_COLS = I_INTERCEPT + 1 + np.arange(len(ME_T))
ME_SHORT_COLS = ME_COLS[(ME_T >= ME_LAGS_SHORT_S[0] - 1e-9) & (ME_T <= ME_LAGS_SHORT_S[1] + 1e-9)]


def task_cols(events):
    return np.r_[np.concatenate([np.arange(ALL_EVENTS.index(e) * N_K, (ALL_EVENTS.index(e) + 1) * N_K)
                                 for e in events]), I_INTERCEPT]


def design(p, value_rng=None):
    return fu.event_design(p, KERNEL_S, fu.task_events(p, ALL_EVENTS, rng=value_rng))


def normal_eqs(S, M, ys):
    StM = np.asarray(S.T @ M)
    G = np.block([[(S.T @ S).toarray(), StM], [StM.T, M.T @ M]])
    b = {s: np.r_[S.T @ y, M.T @ y] for s, y in ys.items()}
    return G, b


def solve(G, b, y, cols):
    Gs = G[np.ix_(cols, cols)]
    beta = np.linalg.solve(Gs + RIDGE * np.eye(len(cols)), b[cols])
    rss = y @ y - 2 * beta @ b[cols] + beta @ Gs @ beta
    tss = y @ y - len(y) * y.mean() ** 2
    return beta, 1.0 - rss / tss


def all_r2(G, b, ys, with_short=True):
    out = {}
    for s, y in ys.items():
        for m, evs in MODELS.items():
            tc = task_cols(evs)
            out[(s, m, "task")] = solve(G, b[s], y, tc)[1]
            out[(s, m, "me")] = solve(G, b[s], y, np.r_[tc, ME_COLS])[1]
            if with_short:
                out[(s, m, "me_short")] = solve(G, b[s], y, np.r_[tc, ME_SHORT_COLS])[1]
        out[(s, "ME only", "me")] = solve(G, b[s], y, np.r_[I_INTERCEPT, ME_COLS])[1]
        out[(s, "ME only", "me_short")] = solve(G, b[s], y, np.r_[I_INTERCEPT, ME_SHORT_COLS])[1]
    return out


# fip_14 cell 8 (verbatim but for the progress print)
rng = np.random.default_rng(0)
r2_rows, beta_rows = [], []
for i, p in enumerate(pairs):
    ys = {s: p["z"][s].astype(float) for s in SIG}
    n = len(ys["da"])
    S = design(p)
    M = fu.lagged_columns(p["z"]["me"], FS, ME_LAGS_S)
    G, b = normal_eqs(S, M, ys)
    obs = all_r2(G, b, ys)
    me_null = []
    for shift in rng.integers(int(MIN_SHIFT_S * FS), n - int(MIN_SHIFT_S * FS), N_SHIFT_R2):
        Gn, bn = normal_eqs(S, fu.lagged_columns(np.roll(p["z"]["me"], shift), FS, ME_LAGS_S), ys)
        me_null.append(all_r2(Gn, bn, ys))
    q_null = []
    for _ in range(N_PERM_Q):
        Gn, bn = normal_eqs(design(p, value_rng=rng), M, ys)
        q_null.append(all_r2(Gn, bn, ys, with_short=False))
    r = dict(subject=p["subject"], session=p["session"])
    for s in SIG:
        for m in MODELS:
            r[f"{s}|{m}"] = obs[(s, m, "task")]
            r[f"{s}|{m} + ME"] = obs[(s, m, "me")]
            for span, key in (("", "me"), (" short", "me_short")):
                add = obs[(s, m, key)] - obs[(s, m, "task")]
                null = np.median([d[(s, m, key)] - d[(s, m, "task")] for d in me_null])
                r[f"{s}|ME added to {m}{span}"] = add
                r[f"{s}|ME added to {m}{span} null"] = null
                r[f"{s}|ME added to {m}{span} vs null"] = add - null
        r[f"{s}|ME only"] = obs[(s, "ME only", "me")]
        r[f"{s}|ME only short"] = obs[(s, "ME only", "me_short")]
        r[f"{s}|licks added"] = obs[(s, "events + licks", "task")] - obs[(s, "events", "task")]
        r[f"{s}|licks added with ME"] = obs[(s, "events + licks", "me")] - obs[(s, "events", "me")]
        for key, lab in (("task", ""), ("me", " with ME")):
            add = obs[(s, "events + RPE", key)] - obs[(s, "events", key)]
            null = np.median([d[(s, "events + RPE", key)] - d[(s, "events", key)] for d in q_null])
            r[f"{s}|RPE added{lab}"] = add
            r[f"{s}|RPE added{lab} null"] = null
            r[f"{s}|RPE added{lab} vs null"] = add - null
    r2_rows.append(r)
    br = dict(subject=p["subject"], session=p["session"])
    for s in SIG:
        for m, evs in MODELS.items():
            tc = task_cols(evs)
            br[(s, m, "task")] = solve(G, b[s], ys[s], tc)[0]
            br[(s, m, "me")] = solve(G, b[s], ys[s], np.r_[tc, ME_COLS])[0]
    beta_rows.append(br)
r2_sess14 = pd.DataFrame(r2_rows)
r2_animal14 = fst.animal_means(r2_sess14, [c for c in r2_sess14 if c not in ("subject", "session")],
                               by_session=False)
print(f"A: fip_14 loop done ({time.time() - t_start:.0f} s)", flush=True)

# fip_13 cell 8 (§1), its own generator
rng13 = np.random.default_rng(0)
ME_LAGS_13 = (-1.0, 2.0)
r2_rows13, model_fits13 = [], []
for p in pairs:
    z = p["z"]
    me_cols = fu.lagged_columns(z["me"], FS, ME_LAGS_13)
    task = fu.task_residuals(p, KERNEL_S)
    me_only = fu.task_residuals(p, KERNEL_S, extra=me_cols, task=False)
    both = fu.task_residuals(p, KERNEL_S, extra=me_cols)
    null = {"da": [], "ne": []}
    n = len(z["me"])
    for shift in rng13.integers(int(MIN_SHIFT_S * FS), n - int(MIN_SHIFT_S * FS), N_SHIFT_R2):
        f = fu.task_residuals(p, KERNEL_S, extra=fu.lagged_columns(np.roll(z["me"], shift), FS, ME_LAGS_13))
        for s in ("da", "ne"):
            null[s].append(f[f"{s}_r2"] - task[f"{s}_r2"])
    r = dict(subject=p["subject"], session=p["session"])
    for s in ("da", "ne"):
        r.update({f"{s}_task": task[f"{s}_r2"], f"{s}_me": me_only[f"{s}_r2"],
                  f"{s}_task_me": both[f"{s}_r2"],
                  f"{s}_me_added": both[f"{s}_r2"] - task[f"{s}_r2"],
                  f"{s}_me_added_null": np.median(null[s])})
        r[f"{s}_me_added_vs_null"] = r[f"{s}_me_added"] - r[f"{s}_me_added_null"]
    r2_rows13.append(r)
    model_fits13.append(dict(subject=p["subject"], session=p["session"],
                             **{f"{s}_{m}_{q}": f[f"{s}_{q}"] for s in ("da", "ne")
                                for m, f in (("task", task), ("both", both)) for q in ("beta", "r2")}))
r2_sess13 = pd.DataFrame(r2_rows13)
r2_animal13 = fst.animal_means(r2_sess13, [c for c in r2_sess13 if c not in ("subject", "session")],
                               by_session=False)
print(f"A: fip_13 §1 loop done ({time.time() - t_start:.0f} s)", flush=True)

# ══ B: the module ═════════════════════════════════════════════════════════════════════
log = []
table = session_table_from_asset(ROOT3)
sites, load_rows, chans = trg.select_pairs(table, me_sessions(ME_ROOT, trg.CAMERA), log=log)
recs = trg.load(load_rows, ROOT3, ME_ROOT, trg.NOTEBOOK_WINDOW, log=log, verbose=False)
res = trg.run(recs, chans, sites, seed=0, n_jobs=1, verbose=False)
trg.print_log(log)
print(f"B: module done ({time.time() - t_start:.0f} s)", flush=True)

# ══ compare ═══════════════════════════════════════════════════════════════════════════
REG = {"da": "latNAcc", "ne": "PL"}
sessB = res["sessions"]
ses_A = [next(s for s in sessB["session"].unique() if s in str(p["session"])) for p in pairs]
order_B = [m["session"] for m in res["meta"]]
summary = []


def add(quantity, n, diff, note=""):
    summary.append(dict(quantity=quantity, n=n, max_abs_diff=diff,
                        result="Match" if diff <= 1e-9 else "Differs", note=note))


add("session order (fip_14 loop vs module draw order)", len(ses_A),
    0.0 if ses_A == order_B else np.inf)

rows = []
for s in SIG:
    B = sessB[sessB["region"] == REG[s]].set_index("session")
    for c in trg.MEASURES:
        col = f"{s}|{c}"
        if col not in r2_sess14:
            continue
        a = r2_sess14[col].to_numpy(float)
        bv = B.loc[ses_A, c].to_numpy(float)
        rows.append(pd.DataFrame(dict(session=ses_A, signal=s, measure=c, A=a, B=bv)))
cmp = pd.concat(rows, ignore_index=True)
cmp["diff"] = (cmp["A"] - cmp["B"]).abs()
for kind, sel in (("R² (models, ± ME, ME only)", ~cmp.measure.str.contains("added")),
                  ("ME increment", cmp.measure.str.startswith("ME added") & ~cmp.measure.str.contains("null")),
                  ("ME increment, shifted-ME null", cmp.measure.str.startswith("ME added") & cmp.measure.str.endswith(" null")),
                  ("ME increment vs null", cmp.measure.str.startswith("ME added") & cmp.measure.str.endswith("vs null")),
                  ("licks increment", cmp.measure.str.startswith("licks")),
                  ("RPE increment", cmp.measure.str.startswith("RPE") & ~cmp.measure.str.contains("null")),
                  ("RPE increment, shuffled null", cmp.measure.str.startswith("RPE") & cmp.measure.str.endswith(" null")),
                  ("RPE increment vs null", cmp.measure.str.startswith("RPE") & cmp.measure.str.endswith("vs null"))):
    g = cmp[sel]
    add(f"fip_14 per session: {kind}", len(g), float(g["diff"].max()))

# per mouse (animal means)
animB = res["animal"]
d_animal = []
for s in SIG:
    for c in trg.MEASURES:
        col = f"{s}|{c}"
        if col in r2_animal14:
            a = r2_animal14[col]
            bv = animB.xs(REG[s], level="region")[c].reindex(a.index)
            d_animal.append(float((a - bv).abs().max()))
add("fip_14 per mouse: every measure", len(d_animal) * len(r2_animal14), max(d_animal))

# betas
db = []
for br, ses in zip(beta_rows, ses_A):
    k = order_B.index(ses)
    betasB = res["fits"][k][1]
    for s in SIG:
        chB = next(ch for ch in betasB if cfg.region_of(ch) == REG[s])
        for m in MODELS:
            for f in ("task", "me"):
                db.append(float(np.max(np.abs(br[(s, m, f)] - betasB[chB][(m, f)]))))
add("fip_14 per session: coefficients (3 models x task / + ME, both signals)", len(db), max(db))

# fip_13 §1
MAP13 = {"task": "events + licks", "me": "ME only short", "task_me": "events + licks + ME short",
         "me_added": "ME added to events + licks short", "me_added_null": "ME added to events + licks short null",
         "me_added_vs_null": "ME added to events + licks short vs null"}
rows13 = []
for s in SIG:
    B = sessB[sessB["region"] == REG[s]].set_index("session")
    for k13, kB in MAP13.items():
        rows13.append(pd.DataFrame(dict(session=ses_A, signal=s, measure=f"fip13:{k13}",
                                        A=r2_sess13[f"{s}_{k13}"].to_numpy(float),
                                        B=B.loc[ses_A, kB].to_numpy(float))))
cmp13 = pd.concat(rows13, ignore_index=True)
cmp13["diff"] = (cmp13["A"] - cmp13["B"]).abs()
for k13 in MAP13:
    g = cmp13[cmp13.measure == f"fip13:{k13}"]
    note = "different draws: fip_13 ran its own 10 shifts (own generator)" if "null" in k13 else ""
    add(f"fip_13 §1 per session: {k13} (= {MAP13[k13]})", len(g), float(g["diff"].max()), note)
d13 = []
for s in SIG:
    for k13, kB in MAP13.items():
        if "null" in k13:
            continue
        a = r2_animal13[f"{s}_{k13}"]
        bv = animB.xs(REG[s], level="region")[kB].reindex(a.index)
        d13.append(float((a - bv).abs().max()))
add("fip_13 §1 per mouse: task, ME, task + ME, ME added", len(d13) * len(r2_animal13), max(d13))
for s in SIG:
    for k13 in ("me_added_null", "me_added_vs_null"):
        a = r2_animal13[f"{s}_{k13}"]
        bv = animB.xs(REG[s], level="region")[MAP13[k13]].reindex(a.index)
        add(f"fip_13 §1 per mouse: {s} {k13}", len(a), float((a - bv).abs().max()),
            "different draws (see above); A = " + ", ".join(f"{v:.6f}" for v in a)
            + "; B = " + ", ".join(f"{v:.6f}" for v in bv))

# fip_13 §3 kernels: task and task + ME (-1...2 s) coefficients
db13 = []
for mf, ses in zip(model_fits13, ses_A):
    k = order_B.index(ses)
    betasB = res["fits"][k][1]
    for s in SIG:
        chB = next(ch for ch in betasB if cfg.region_of(ch) == REG[s])
        db13.append(float(np.max(np.abs(mf[f"{s}_task_beta"] - betasB[chB][("events + licks", "task")]))))
        db13.append(float(np.max(np.abs(mf[f"{s}_both_beta"] - betasB[chB][("events + licks", "me_short")]))))
add("fip_13 §1/§3 per session: coefficients (task, task + ME −1…2 s)", len(db13), max(db13))

# animal-mean kernels (fip_13 §3 / fip_14 §4, §6 averaging)
dk = []
for s in SIG:
    for m, evs in MODELS.items():
        for f in ("task", "me"):
            for j, e in enumerate(evs + ["ME"]):
                if e == "ME" and f == "task":
                    continue
                ks = []
                for br in beta_rows:
                    beta = br[(s, m, f)]
                    ks.append(beta[len(evs) * N_K + 1:] if e == "ME" else beta[j * N_K:(j + 1) * N_K])
                subjA, A = fst.group_means(ks, [br["subject"] for br in beta_rows])
                kB = res["kernels"][(REG[s], m, f, e)]
                dk.append(float(np.max(np.abs(A - kB["animal_mean"]))))
add("fip_14 per mouse: animal-mean kernels (every model, regressor, fit)", len(dk), max(dk))

summ = pd.DataFrame(summary)
cmp_all = pd.concat([cmp, cmp13], ignore_index=True)
cmp_all.to_csv(os.path.join(OUT, "check_sessions.csv"), index=False)
summ.to_csv(os.path.join(OUT, "check_summary.csv"), index=False)
r2_animal14.to_csv(os.path.join(OUT, "notebook_code_fip14_animals.csv"))
r2_animal13.to_csv(os.path.join(OUT, "notebook_code_fip13_animals.csv"))
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 200)
print(summ.to_string(index=False))
print(f"done ({time.time() - t_start:.0f} s)")
