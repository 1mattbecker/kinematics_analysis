"""M-12 check: analysis.precue_state against fip_19's own code on the 3ch mice.

A = fip_19_readiness's cells, run with the flat modules (fip_utils, signal_utils, stats_utils,
    readiness_vigor) on DANE_3channels_curated (the notebook's 3ch input; Matt's decision
    2026-12-05), its grid (5 s before the first go cue to 10 s after the last) and its one
    generator (seed 0), in the notebook's order: §4's shift nulls, §4's plot jitter (cell 12),
    §6's shift nulls. Plots are not drawn; their draws are taken.
B = analysis.precue_state: select_pairs + load (NOTEBOOK_WINDOW) + run (joint, seed 0).

Compared: the inclusion counts; every per-trial column (outcomes, RT, ME latency, pre-cue and
cue measures, inclusion, reward history); §3's numbers and per-animal r; §4's per-session r, p,
n and the summary; §5's τ profile, best τ, TAU, per-session mediation paths and the summary;
§6's cue traces (animal means), per-session r, p, n, the summary and the RT ~ pre + cue
response table. Writes ``m12_precue_state_check.csv`` (quantity, n values, max |diff|,
verdict) next to this script.

Run from anywhere:  /opt/conda/bin/python docs/dane_ports/m12_precue_state_check.py
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "..", "code")
ROOT3 = "/root/capsule/data/DANE_3channels_curated"
DATA = "/root/capsule/data"
ME_ROOT = f"{DATA}/fip_motion_energy_aligned"
OUT = os.path.join(HERE, "m12_precue_state_check.csv")

sys.path.insert(0, CODE)
import fip_utils as fu  # noqa: E402
import readiness_vigor as rv  # noqa: E402
import signal_utils as su  # noqa: E402
import stats_utils as st  # noqa: E402
sys.path.insert(0, os.path.join(CODE, "dane"))
from analysis import precue_state as pcs  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

t_start = time.time()

# ── A: the notebook (cells 3-20) ─────────────────────────────────────────────
FS = 20.0
CAMERA = "BottomCamera"
ONSET_FS = 100.0
MIN_SESSIONS_PER_ANIMAL = 3
RT_FLOOR_S = rv.RT_FLOOR_S
ENGAGE_WINDOW, ENGAGE_MIN_RATE = rv.ENGAGE_WINDOW, rv.ENGAGE_MIN_RATE
ME_LAT_MAX_S = 1.0
MIN_TRIALS = 50
BASELINE_WIN = (-1.0, 0.0)
LATENCY_WIN = (0.0, 1.5)
CUE_WIN = (0.0, 0.3)
SLOW_RT_S = 0.3
DETREND_WIN = 50
N_SHIFT, MIN_SHIFT = 500, 20
TAUS = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]
SIG = ("da", "ne")
rng = np.random.default_rng(0)
zs = lambda x: (np.asarray(x, float) - np.mean(x)) / np.std(x)  # noqa: E731

# cell 5
inv = fu.inventory_pairs({"3ch": ROOT3})
kept, side_table = fu.choose_side(inv, MIN_SESSIONS_PER_ANIMAL)
pairs = fu.load_pairs(kept, fs=FS, verbose=False)
me_pairs = fu.add_motion_energy(pairs, kept, CAMERA, DATA, onset_fs=ONSET_FS)
me_onsets = {p["session"]: np.sort(np.asarray(p["me_onsets"])) for p in me_pairs}
path_of = dict(zip(kept["session"], kept["path"]))
print(f"A: {len(pairs)} sessions, {len(me_onsets)} with ME onsets", flush=True)


# cell 7
def session_trials(p):
    raw = pd.read_parquet(os.path.join(path_of[p["session"]], "df_trials.parquet"))
    raw["reward_before_choice"] = ((raw["reward_time_in_session"] < raw["choice_time_in_session"])
                                   & ~raw["extra_reward"].astype(bool))
    assert raw["trial"].is_monotonic_increasing and (raw["trial"].to_numpy() == p["trials"]["trial"].to_numpy()).all()
    out = rv.trial_outcomes(raw).reset_index()
    meas = fu.trial_measures(p, {}, BASELINE_WIN, LATENCY_WIN)
    for sig in SIG:
        z = su.zscore(p[sig])
        out[f"{sig}_pre"] = meas[f"{sig}_pre"].to_numpy()
        out[f"{sig}_peak"] = meas[f"{sig}_peak"].to_numpy()
        out[f"{sig}_lat"] = meas[f"{sig}_lat"].to_numpy()
        out[f"{sig}_cue"] = (su.window_mean_grid(z, p["t0"], FS, out["go_cue_time"].to_numpy(), *CUE_WIN)
                             - out[f"{sig}_pre"].to_numpy())
    out["rt"] = np.where(out["responded"], raw["response_time"].to_numpy(float), np.nan)
    out["log_rt"] = np.log(out["rt"].where(out["rt"] > 0))
    cue = out["go_cue_time"].to_numpy()
    if p["session"] in me_onsets:
        on = me_onsets[p["session"]]
        i = np.searchsorted(on, cue, side="right")
        nxt = np.where(i < len(on), on[np.minimum(i, len(on) - 1)] - cue, np.nan)
        out["me_lat"] = np.where(nxt <= ME_LAT_MAX_S, nxt, np.nan)
        out["me_before"] = (np.searchsorted(on, cue, side="left")
                            - np.searchsorted(on, cue + BASELINE_WIN[0], side="left")) > 0
    else:
        out["me_lat"], out["me_before"] = np.nan, False
    out["log_me_lat"] = np.log(out["me_lat"])
    lk = p["licks"]
    out["lick_before"] = (np.searchsorted(lk, cue, side="left")
                          - np.searchsorted(lk, cue + BASELINE_WIN[0], side="left")) > 0
    last = rv.engaged_through(out["responded"].to_numpy(), ENGAGE_WINDOW, ENGAGE_MIN_RATE)
    out["engaged"] = np.arange(len(out)) <= last
    out["subject"], out["session"] = p["subject"], p["session"]
    out["has_me"] = p["session"] in me_onsets
    return out


table = pd.concat([session_trials(p) for p in pairs], ignore_index=True)
steps = [("all trials", np.ones(len(table), bool)),
         ("responded", table["responded"].to_numpy()),
         ("outcome usable", ~table["outcome_unusable"].to_numpy()),
         ("previous outcome usable", ~table["after_unusable"].to_numpy()),
         ("engaged", table["engaged"].to_numpy()),
         (f"RT ≥ {RT_FLOOR_S * 1e3:.0f} ms", (table["rt"] >= RT_FLOOR_S).to_numpy()),
         ("pre-cue DA and NE", table[["da_pre", "ne_pre"]].notna().all(axis=1).to_numpy())]
keep = np.ones(len(table), bool)
rows = []
for name, m in steps:
    keep &= m
    rows.append({"step": name, "trials": int(keep.sum()), "sessions": table.loc[keep, "session"].nunique()})
table["include"] = keep
n_ok = table[table["include"]].groupby("session").size()
table.loc[~table["session"].isin(n_ok.index[n_ok >= MIN_TRIALS]), "include"] = False
rows.append({"step": f"session ≥ {MIN_TRIALS} trials", "trials": int(table["include"].sum()),
             "sessions": table.loc[table["include"], "session"].nunique()})
counts_A = pd.DataFrame(rows)
inc = table[table["include"]]

# cell 9 (numbers only)
me_inc = inc[inc["has_me"]]
r_lat = []
for (subject, session), g in me_inc.groupby(["subject", "session"]):
    d = g[["log_rt", "log_me_lat"]].dropna()
    if len(d) >= MIN_TRIALS:
        r_lat.append({"subject": subject, "r": stats.spearmanr(d["log_rt"], d["log_me_lat"])[0],
                      "lead": float(np.nanmedian(g["rt"] - g["me_lat"]))})
r_lat = pd.DataFrame(r_lat).groupby("subject").mean()
readiness_A = {
    "lick RT median (s)": inc["rt"].median(), "lick RT q25 (s)": inc["rt"].quantile(.25),
    "lick RT q75 (s)": inc["rt"].quantile(.75),
    f"fraction RT > {SLOW_RT_S} s": (inc["rt"] > SLOW_RT_S).mean(),
    "rewarded fraction": inc["rewarded"].mean(),
    f"fraction with ME onset within {ME_LAT_MAX_S} s (ME sessions)": me_inc["me_lat"].notna().mean(),
    "fraction with ME onset −1–0 s (ME sessions)": me_inc["me_before"].astype(bool).mean(),
    "log RT × log ME latency r, animal mean": r_lat["r"].mean(),
    "ME onset after first lick, median over animals (s)": -r_lat["lead"].median(),
}


# cell 11
def coupling(df, x, y, label):
    rows = []
    for (subject, session), g in df.sort_values("trial").groupby(["subject", "session"]):
        d = g[[x, y]].dropna()
        if len(d) < MIN_TRIALS:
            continue
        a = su.running_median_detrend(d[x], DETREND_WIN)
        b = su.running_median_detrend(d[y], DETREND_WIN)
        ok = np.isfinite(a) & np.isfinite(b)
        r, p, _ = su.rank_corr_shift_null(a[ok], b[ok], N_SHIFT, MIN_SHIFT, rng)
        rows.append({"subject": subject, "session": session, "set": label, "x": x, "y": y,
                     "r": r, "p": p, "n": int(ok.sum())})
    return rows


SETS = {"all trials": inc, "no ME onset −1–0 s": inc[inc["has_me"] & ~inc["me_before"].astype(bool)]}
READY = {"log_rt": "log lick RT", "log_me_lat": "log ME-onset latency"}
rows = []
for label, df in SETS.items():
    for sig in SIG:
        for y in READY:
            rows += coupling(df, f"{sig}_pre", y, label)
pre_rt = pd.DataFrame(rows)


def summarize(res, keys):
    out = []
    for key, g in res.groupby(keys):
        sig_ = g["p"] < 0.05
        animal = g.groupby("subject")["r"].mean()
        m, p, n = st.wilcoxon_animals(animal)
        out.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)),
                        sessions=len(g), coupled=int(sig_.sum()),
                        coupled_pos=int((sig_ & (g['r'] > 0)).sum()),
                        coupled_neg=int((sig_ & (g['r'] < 0)).sum()),
                        p_binom=stats.binomtest(int(sig_.sum()), len(g), 0.05).pvalue,
                        animal_mean_r=m, animals_positive=int((animal > 0).sum()), animals=n,
                        p_animals=p))
    return pd.DataFrame(out)


pre_rt_summary = summarize(pre_rt, ["x", "y", "set"])

# cell 12: the strip plot's jitter draws
for label, _ in SETS.items():
    for sig in SIG:
        for y in READY:
            g = pre_rt[(pre_rt["set"] == label) & (pre_rt["x"] == f"{sig}_pre") & (pre_rt["y"] == y)]
            animal = g.groupby("subject")["r"].mean()
            rng.uniform(-0.12, 0.12, len(animal))

# cell 14
hist = {tau: rv.reward_history(table, tau) for tau in TAUS}


def r2_with(y, X):
    X = np.column_stack([np.ones(len(y)), *X])
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - resid.var() / y.var()


rows = []
for (subject, session), g in table.groupby(["subject", "session"]):
    ok = g["include"]
    for tau in TAUS:
        h = hist[tau].loc[g.index]
        use = ok & h.notna()
        if use.sum() < MIN_TRIALS:
            continue
        rows.append({"subject": subject, "session": session, "tau": tau,
                     "r2": r2_with(zs(g.loc[use, "log_rt"]), [zs(h[use]), zs(g.loc[use, "trial"])])})
tau_profile = pd.DataFrame(rows).groupby(["subject", "tau"])["r2"].mean().reset_index()
best_tau = tau_profile.loc[tau_profile.groupby("subject")["r2"].idxmax()].set_index("subject")
TAU = min(TAUS, key=lambda t: abs(np.log(t) - np.log(best_tau["tau"].median())))
table["reward_history"] = hist[TAU]
table["prev_rewarded"] = table.groupby("session")["rewarded"].shift(1).astype(float)
inc = table[table["include"]]

# cell 15
rows = []
for (subject, session), g in inc.sort_values("trial").groupby(["subject", "session"]):
    for reward in ("reward_history", "prev_rewarded"):
        for sig in SIG:
            d = g[[reward, f"{sig}_pre", "log_rt"]].dropna()
            if len(d) < MIN_TRIALS:
                continue
            pre = su.running_median_detrend(d[f"{sig}_pre"], DETREND_WIN)
            rt = su.running_median_detrend(d["log_rt"], DETREND_WIN)
            rw = d[reward].to_numpy(float)
            ok = np.isfinite(pre) & np.isfinite(rt)
            pre, rt, rw = zs(pre[ok]), zs(rt[ok]), zs(rw[ok])
            one = np.ones(len(rt))
            total = np.linalg.lstsq(np.column_stack([one, rw]), rt, rcond=None)[0][1]
            a = np.linalg.lstsq(np.column_stack([one, rw]), pre, rcond=None)[0][1]
            direct, b = np.linalg.lstsq(np.column_stack([one, rw, pre]), rt, rcond=None)[0][1:]
            rows.append({"subject": subject, "session": session, "reward": reward, "sig": sig,
                         "total": total, "a": a, "b": b, "direct": direct, "indirect": a * b})
mediation = pd.DataFrame(rows)
med_animal = mediation.groupby(["reward", "sig", "subject"])[["total", "a", "b", "direct", "indirect"]].mean()
rows = []
for (reward, sig), g in med_animal.groupby(level=["reward", "sig"]):
    row = {"reward": reward, "signal": sig}
    for col in ("total", "a", "b", "indirect"):
        m, p, n = st.wilcoxon_animals(g[col])
        row[col], row[f"p {col}"] = m, p
        row[f"{col} < 0"] = (g[col] < 0).sum()
    row["indirect / total"] = g["indirect"].mean() / g["total"].mean()
    rows.append(row)
mediation_summary = pd.DataFrame(rows)

# cell 18 (traces only)
lags = np.arange(-1.0, 1.5 + 1e-9, 1 / FS)
cue_tr_A = {}
for sig in SIG:
    for lo, hi in ((SLOW_RT_S, 0.45), (0.45, 1.0)):
        traces = []
        for p in pairs:
            g = inc[(inc["session"] == p["session"]) & inc["rt"].between(lo, hi)]
            if len(g) < 5:
                continue
            z = su.zscore(p[sig])
            seg = su.peri_event_grid(z, p["t0"], FS, g["go_cue_time"].to_numpy(), lags)
            traces.append((p["subject"], np.nanmean(seg - g[f"{sig}_pre"].to_numpy()[:, None], 0)))
        subj, tr = zip(*traces)
        cue_tr_A[(sig, f"{lo:g}–{hi:g} s")] = st.group_means(tr, subj)

# cell 19
CUE_SETS = {"all trials": inc, f"RT > {SLOW_RT_S} s": inc[inc["rt"] > SLOW_RT_S]}
rows = []
for label, df in CUE_SETS.items():
    for sig in SIG:
        for x in (f"{sig}_cue", f"{sig}_peak", f"{sig}_lat"):
            rows += coupling(df, x, "log_rt", label)
cue_rt = pd.DataFrame(rows)
cue_rt_summary = summarize(cue_rt, ["x", "set"])

# cell 20
rows = []
for label, df in CUE_SETS.items():
    for (subject, session), g in df.sort_values("trial").groupby(["subject", "session"]):
        for sig in SIG:
            d = g[[f"{sig}_pre", f"{sig}_cue", "log_rt"]].dropna()
            if len(d) < MIN_TRIALS:
                continue
            pre, cue, rt = (su.running_median_detrend(d[c], DETREND_WIN) for c in d.columns)
            ok = np.isfinite(pre) & np.isfinite(cue) & np.isfinite(rt)
            pre, cue, rt = zs(pre[ok]), zs(cue[ok]), zs(rt[ok])
            b_pre, b_cue = np.linalg.lstsq(np.column_stack([np.ones(len(rt)), pre, cue]), rt, rcond=None)[0][1:]
            rows.append({"subject": subject, "set": label, "sig": sig,
                         "pre × cue response": stats.spearmanr(pre, cue)[0],
                         "RT ~ pre (b)": b_pre, "RT ~ cue response (b)": b_cue})
tonic_phasic = pd.DataFrame(rows).groupby(["set", "sig", "subject"]).mean()
rows = []
for (label, sig), g in tonic_phasic.groupby(level=["set", "sig"]):
    for col in g.columns:
        m, p, n = st.wilcoxon_animals(g[col])
        rows.append({"set": label, "signal": sig, "measure": col, "animal mean": m,
                     "positive": (g[col] > 0).sum(), "p": p})
tonic_phasic_summary = pd.DataFrame(rows)
print(f"A: done ({time.time() - t_start:.0f} s)", flush=True)

# ── B: the module ────────────────────────────────────────────────────────────
log = []
stab = session_table_from_asset(ROOT3)
sites_b, load_rows, chans = pcs.select_pairs(stab, log=log)
recs = pcs.load(load_rows, ROOT3, ME_ROOT, pcs.NOTEBOOK_WINDOW, n_jobs=1, log=log, verbose=True)
B = pcs.run(recs, chans, joint=True, seed=0, verbose=True)
print(f"B: done ({time.time() - t_start:.0f} s)", flush=True)

# ── compare ──────────────────────────────────────────────────────────────────
out = []
REG = {"da": "latNAcc", "ne": "PL"}


def add(q, a, b, tol=1e-9):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    if a.shape != b.shape:
        out.append(dict(quantity=q, n_values=f"{a.size} vs {b.size}", max_abs_diff=np.inf,
                        nan_mismatch=-1))
        return
    both = np.isfinite(a) & np.isfinite(b)
    d = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
    out.append(dict(quantity=q, n_values=a.size, max_abs_diff=d,
                    nan_mismatch=int(np.sum(np.isfinite(a) != np.isfinite(b)))))


assert [p["session"] for p in pairs] == [r["ses_idx"] for r in recs], "session order differs"
cA = counts_A.set_index("step")
cB = B["counts"].set_index("step")
for step in cA.index:
    add(f"§2 counts: {step} (trials, sessions)", cA.loc[step, ["trials", "sessions"]],
        cB.loc[step, ["trials", "sessions"]])

tA = table.sort_values(["session", "trial"]).reset_index(drop=True)
tB = B["trials"].sort_values(["session", "trial"]).reset_index(drop=True)
assert (tA["session"].to_numpy() == tB["session"].to_numpy()).all()
for c in ("trial", "go_cue_time", "responded", "rewarded", "extra_reward", "reward_before_choice",
          "outcome_unusable", "after_unusable", "rt", "log_rt", "me_lat", "log_me_lat",
          "me_before", "lick_before", "engaged", "has_me", "include", "reward_history",
          "prev_rewarded"):
    add(f"§2 per trial: {c}", tA[c].astype(float), tB[c].astype(float))
sB = B["site_trials"]
for sig in SIG:
    g = sB[sB["region"] == REG[sig]].sort_values(["session", "trial"]).reset_index(drop=True)
    for c in ("pre", "peak", "lat", "cue"):
        add(f"§2 per trial: {sig}_{c}", tA[f"{sig}_{c}"], g[c])
    add(f"§2 per trial: include ({sig} site)", tA["include"].astype(float), g["include"].astype(float))

rB = B["readiness"]["value"]
for k, v in readiness_A.items():
    add(f"§3 {k}", v, rB[k])
add("§3 per animal r (log RT × log ME latency)", r_lat["r"], B["readiness_animals"]["r"])
add("§3 per animal median RT − ME latency", r_lat["lead"], B["readiness_animals"]["lead"])


def keyed(df, keys, vals):
    return df.set_index(keys)[vals].sort_index()


pB = B["pre_rt"].assign(x=lambda d: d["region"].map({"latNAcc": "da", "PL": "ne"}) + "_pre")
for c in ("r", "p", "n"):
    a, b = keyed(pre_rt, ["set", "x", "y", "session"], c), keyed(pB, ["set", "x", "y", "session"], c)
    assert a.index.equals(b.index)
    add(f"§4 per session {c}", a, b)
psB = B["pre_rt_summary"].assign(x=lambda d: d["signal"] + "_pre")
for c in ("sessions", "coupled", "coupled_pos", "coupled_neg", "p_binom", "animal_mean_r",
          "animals_positive", "p_animals"):
    add(f"§4 summary {c}", keyed(pre_rt_summary, ["x", "y", "set"], c), keyed(psB, ["x", "y", "set"], c))

add("§5 τ profile R² (subject x τ)", keyed(tau_profile, ["subject", "tau"], "r2"),
    keyed(B["tau_profile"], ["subject", "tau"], "r2"))
add("§5 best τ per animal", best_tau["tau"], B["best_tau"]["tau"])
add("§5 TAU", TAU, B["TAU"])
mB = B["mediation"].assign(sig=lambda d: d["region"].map({"latNAcc": "da", "PL": "ne"}))
for c in ("total", "a", "b", "direct", "indirect"):
    add(f"§5 mediation per session {c}", keyed(mediation, ["reward", "sig", "session"], c),
        keyed(mB, ["reward", "sig", "session"], c))
msB = B["mediation_summary"]
for c in ("total", "p total", "total < 0", "a", "p a", "a < 0", "b", "p b", "b < 0",
          "indirect", "p indirect", "indirect < 0", "indirect / total"):
    add(f"§5 mediation summary {c}", keyed(mediation_summary, ["reward", "signal"], c),
        keyed(msB, ["reward", "signal"], c))

ctB = B["cue_traces"]
for (sig, rt_bin), (subjects, animal) in cue_tr_A.items():
    g = ctB[(ctB["region"] == REG[sig]) & (ctB["rt_bin"] == rt_bin)]
    arr = g.pivot(index="subject", columns="lag", values="value").loc[subjects].to_numpy()
    add(f"§6 cue trace animal means {sig} RT {rt_bin}", animal, arr)
cB_ = B["cue_rt"].assign(x=lambda d: d["region"].map({"latNAcc": "da", "PL": "ne"}) + "_" + d["x"])
for c in ("r", "p", "n"):
    add(f"§6 per session {c}", keyed(cue_rt, ["set", "x", "session"], c),
        keyed(cB_, ["set", "x", "session"], c))
csB = B["cue_rt_summary"].assign(x=lambda d: d["signal"] + "_" + d["x"])
for c in ("sessions", "coupled", "coupled_pos", "coupled_neg", "p_binom", "animal_mean_r",
          "animals_positive", "p_animals"):
    add(f"§6 summary {c}", keyed(cue_rt_summary, ["x", "set"], c), keyed(csB, ["x", "set"], c))
tpB = B["tonic_phasic_animals"].reset_index()
tpB["sig"] = tpB["region"].map({"latNAcc": "da", "PL": "ne"})
tpB = tpB.set_index(["set", "sig", "subject"]).sort_index()
for c in tonic_phasic.columns:
    add(f"§6 RT ~ pre + cue response, per animal: {c}", tonic_phasic.sort_index()[c], tpB[c])
tsB = B["tonic_phasic_summary"]
for c in ("animal mean", "positive", "p"):
    add(f"§6 RT ~ pre + cue response summary {c}",
        keyed(tonic_phasic_summary, ["set", "signal", "measure"], c),
        keyed(tsB, ["set", "signal", "measure"], c))

res = pd.DataFrame(out)
res["verdict"] = np.where((res["max_abs_diff"] < 1e-9) & (res["nan_mismatch"] == 0), "Match", "Differs")
res.to_csv(OUT, index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 300)
print(res.to_string(index=False))
print(f"{(res['verdict'] == 'Match').sum()} / {len(res)} match; saved {OUT}; {time.time() - t_start:.0f} s")
print(B["numbers"].to_string())
print(B["control_coupling_summary"].to_string())
print(B["control_mediation_summary"].to_string())
print(B["covariate_relations_summary"].to_string())
