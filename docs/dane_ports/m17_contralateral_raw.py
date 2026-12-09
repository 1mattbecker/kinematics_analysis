"""M-17 step 1, raw look: DA from the opposite NAc against NE and ME.

Exploration script (not the module). Run from ``code/dane``::

    cd code/dane && python ../../docs/dane_ports/m17_contralateral_raw.py

1. Inventory of ``DANE_bilateral``: per mouse, sessions with latNAcc DA on both sides, the NE
   (PL LC-axon) side(s), and a usable bottom camera; n at every filter.
2. On the sessions with DA on both sides and at least one NE fiber, one *unit* per
   (session, NE side): ``da_same`` = latNAcc on the NE fiber's side, ``da_opp`` = latNAcc on the
   other side. M-4's measures (``analysis.signal_correlation.pair_measures``: zero-lag r, peak r
   and lag within +-3 s, coherence 0.02-2 Hz, each against 200 circular shifts >= 60 s) for
   NE x DA_same, NE x DA_opp, DA_same x ME, DA_opp x ME, NE x ME, and DA_R x DA_L (once per
   session). Units -> session mean -> animal mean; same - opposite per animal.
3. Task-residual zero-lag r (``shared.task_model.task_residuals``, M-6's kernels, no ME) for the
   same pairs.

Writes tables and figures to ``/root/capsule/scratch/dane/m17/``.
"""

import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "code", "dane")))

from analysis import signal_correlation as sc  # noqa: E402  (exploration only)
from shared import fip_sessions as fsn  # noqa: E402
from shared import task_model as tm  # noqa: E402
from shared.motion_energy import me_sessions  # noqa: E402
from shared.pairs import pair_filter  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

DATA = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
OUT = "/root/capsule/scratch/dane/m17"
N_JOBS = 4
KERNEL_S = (-1.0, 4.0)  # M-6's task kernels
SEED = 0
DA = "latNAcc({})-DA"
NE = "PL({})-LCAxonCa"
OTHER = {"L": "R", "R": "L"}
os.makedirs(OUT, exist_ok=True)

#: pairs per unit: (name, a, b); + lag = a later than b
UNIT_PAIRS = [("ne_da_same", "ne", "da_same"), ("ne_da_opp", "ne", "da_opp"),
              ("da_same_me", "da_same", "me"), ("da_opp_me", "da_opp", "me"),
              ("ne_me", "ne", "me")]
SESSION_PAIRS = [("daR_daL", "da_R", "da_L")]
MEAS = ["r0", "peak_r", "peak_lag", "peak_r_effect", "p_xc", "coh_band", "coh_effect", "p_coh"]


# ----------------------------------------------------------------------------------------
# 1. inventory
# ----------------------------------------------------------------------------------------
def inventory():
    t = session_table_from_asset(DATA)
    me_ok = set(me_sessions(ME_ROOT, "BottomCamera"))
    w = pd.crosstab([t["subject_id"].astype(str), t["ses_idx"]], t["channel"]).astype(bool)
    for c in [DA.format("L"), DA.format("R"), NE.format("L"), NE.format("R"), "medNAcc(R)-DA"]:
        if c not in w:
            w[c] = False
    w["both_da"] = w[DA.format("L")] & w[DA.format("R")]
    w["any_ne"] = w[NE.format("L")] | w[NE.format("R")]
    w["me"] = [s in me_ok for s in w.index.get_level_values(1)]
    w["use"] = w["both_da"] & w["any_ne"]
    per = pd.DataFrame({
        "sessions": w.groupby(level=0).size(),
        "DA_L": w[DA.format("L")].groupby(level=0).sum(),
        "DA_R": w[DA.format("R")].groupby(level=0).sum(),
        "medNAcc_R": w["medNAcc(R)-DA"].groupby(level=0).sum(),
        "DA_both": w["both_da"].groupby(level=0).sum(),
        "NE_L": w[NE.format("L")].groupby(level=0).sum(),
        "NE_R": w[NE.format("R")].groupby(level=0).sum(),
        "bottom_ME": w["me"].groupby(level=0).sum(),
        "DA_both+NE": w["use"].groupby(level=0).sum(),
        "  of which NE_L": (w["use"] & w[NE.format("L")]).groupby(level=0).sum(),
        "  of which NE_R": (w["use"] & w[NE.format("R")]).groupby(level=0).sum(),
        "  of which NE both": (w["use"] & w[NE.format("L")] & w[NE.format("R")]).groupby(level=0).sum(),
        "DA_both+NE+ME": (w["use"] & w["me"]).groupby(level=0).sum(),
    }).astype(int)
    per.index.name = "mouse"
    log = [
        ("session table", len(w), w.index.get_level_values(0).nunique()),
        ("latNAcc DA on both sides", int(w["both_da"].sum()),
         w[w["both_da"]].index.get_level_values(0).nunique()),
        ("... and >= 1 PL NE fiber", int(w["use"].sum()),
         w[w["use"]].index.get_level_values(0).nunique()),
        ("... units (session x NE side)", int((w["use"] & w[NE.format("L")]).sum()
                                               + (w["use"] & w[NE.format("R")]).sum()),
         w[w["use"]].index.get_level_values(0).nunique()),
        ("... with usable bottom-camera ME", int((w["use"] & w["me"]).sum()),
         w[w["use"] & w["me"]].index.get_level_values(0).nunique()),
    ]
    log = pd.DataFrame(log, columns=["step", "sessions", "mice"])
    use = w[w["use"]].reset_index()[["subject_id", "ses_idx"]]
    return t, per, log, use, w


# ----------------------------------------------------------------------------------------
# 2. per-session measures
# ----------------------------------------------------------------------------------------
def _one_session(rec, seed):
    rng = np.random.default_rng(seed)
    z = rec["z"]
    sig = {"da_L": z[DA.format("L")], "da_R": z[DA.format("R")]}
    ne_sides = [s for s in ("L", "R") if NE.format(s) in z]
    rows, res_rows = [], []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        # session-level DA_R x DA_L
        for name, a, b in SESSION_PAIRS:
            row, _ = sc.pair_measures(sig[a], sig[b], rng)
            rows.append(dict(ne_side="-", pair=name, **row))
        for s in ne_sides:
            u = dict(ne=z[NE.format(s)], da_same=sig[f"da_{s}"], da_opp=sig[f"da_{OTHER[s]}"])
            if rec["me"] is not None:
                u["me"] = rec["me"]
            for name, a, b in UNIT_PAIRS:
                if a in u and b in u:
                    row, _ = sc.pair_measures(u[a], u[b], rng)
                    rows.append(dict(ne_side=s, pair=name, **row))
            # task residuals (no ME): DA_same, DA_opp, NE
            base = dict(t0=rec["t0"], fs=rec["fs"], trials=rec["trials"], licks=rec["licks"])
            rs = tm.task_residuals(dict(base, da=u["da_same"], ne=u["ne"]), KERNEL_S)
            ro = tm.task_residuals(dict(base, da=u["da_opp"], ne=u["ne"]), KERNEL_S)
            res_rows.append(dict(
                ne_side=s,
                res_r0_ne_da_same=np.corrcoef(rs["ne_res"], rs["da_res"])[0, 1],
                res_r0_ne_da_opp=np.corrcoef(ro["ne_res"], ro["da_res"])[0, 1],
                res_r0_da_same_da_opp=np.corrcoef(rs["da_res"], ro["da_res"])[0, 1],
                r2_da_same=rs["da_r2"], r2_da_opp=ro["da_r2"], r2_ne=rs["ne_r2"]))
    for r in rows + res_rows:
        r.update(subject=rec["subject_id"], session=rec["ses_idx"])
    return rows, res_rows


def compute(t, use):
    sel = t[t["ses_idx"].isin(use["ses_idx"])
            & t["channel"].isin([DA.format("L"), DA.format("R"), NE.format("L"), NE.format("R")])]
    recs = fsn.load_sessions(sel, [DATA], fs=sc.FS, window=sc.Z_WINDOW, me_root=ME_ROOT,
                             camera=sc.CAMERA, me_norm=sc.ME_NORM, onset_fs=None, verbose=False)
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=N_JOBS)(delayed(_one_session)(r, [SEED, i]) for i, r in enumerate(recs))
    sess = pd.DataFrame([r for o in out for r in o[0]])
    res = pd.DataFrame([r for o in out for r in o[1]])
    me_status = pd.Series({r["ses_idx"]: r["me_status"] for r in recs})
    return recs, sess, res, me_status


# ----------------------------------------------------------------------------------------
# 3. summaries
# ----------------------------------------------------------------------------------------
def units_table(sess, res):
    """One row per unit (session x NE side), wide by pair and measure."""
    s = sess.pivot_table(index=["subject", "session", "ne_side"], columns="pair", values=MEAS)
    s.columns = [f"{m}|{p}" for m, p in s.columns]
    s = s.reset_index()
    # the session-level DA_R x DA_L row has ne_side '-': spread it onto the session
    dd = s[s["ne_side"] == "-"].drop(columns="ne_side").dropna(axis=1, how="all")
    u = s[s["ne_side"] != "-"].dropna(axis=1, how="all").merge(dd, on=["subject", "session"])
    u = u.merge(res, on=["subject", "session", "ne_side"])
    num = [c for c in u.columns if c not in ("subject", "session", "ne_side")]
    for p in ("ne_da", "da_me"):  # |peak r| for the same-vs-opposite comparison
        for side in ("same", "opp"):
            name = f"ne_da_{side}" if p == "ne_da" else f"da_{side}_me"
            u[f"abs_peak_r|{name}"] = u[f"peak_r|{name}"].abs()
            u[f"sig_xc|{name}"] = (u[f"p_xc|{name}"] < 0.05).astype(float).where(
                u[f"p_xc|{name}"].notna())
    return u


def animal_table(u):
    """Units -> session mean -> animal mean."""
    num = [c for c in u.columns if c not in ("subject", "session", "ne_side", "pair_side")]
    per_session = u.groupby(["subject", "session"])[num].mean().reset_index()
    per_animal = per_session.groupby("subject")[num].mean()
    per_animal["n_sessions"] = per_session.groupby("subject").size()
    per_animal["n_sessions_me"] = per_session.groupby("subject")["r0|da_same_me"].count()
    return per_session, per_animal


COMPARE = [
    ("DA×NE zero-lag r", "r0|ne_da_same", "r0|ne_da_opp"),
    ("DA×NE peak r (signed)", "peak_r|ne_da_same", "peak_r|ne_da_opp"),
    ("DA×NE |peak r|", "abs_peak_r|ne_da_same", "abs_peak_r|ne_da_opp"),
    ("DA×NE peak lag (s, + NE later)", "peak_lag|ne_da_same", "peak_lag|ne_da_opp"),
    ("DA×NE |peak r| − null", "peak_r_effect|ne_da_same", "peak_r_effect|ne_da_opp"),
    ("DA×NE coherence 0.02–2 Hz − null", "coh_effect|ne_da_same", "coh_effect|ne_da_opp"),
    ("DA×NE task-residual r0", "res_r0_ne_da_same", "res_r0_ne_da_opp"),
    ("DA×ME zero-lag r", "r0|da_same_me", "r0|da_opp_me"),
    ("DA×ME peak r (signed)", "peak_r|da_same_me", "peak_r|da_opp_me"),
    ("DA×ME |peak r|", "abs_peak_r|da_same_me", "abs_peak_r|da_opp_me"),
    ("DA×ME peak lag (s, + DA later)", "peak_lag|da_same_me", "peak_lag|da_opp_me"),
    ("DA×ME |peak r| − null", "peak_r_effect|da_same_me", "peak_r_effect|da_opp_me"),
    ("DA×ME coherence 0.02–2 Hz − null", "coh_effect|da_same_me", "coh_effect|da_opp_me"),
    ("task R² of DA", "r2_da_same", "r2_da_opp"),
]


def compare_table(per_animal, per_session):
    rows = []
    for label, a, b in COMPARE:
        pa = per_animal[[a, b]].dropna()
        d = pa[a] - pa[b]
        ps = per_session[["subject", a, b]].dropna()
        ds = ps[a] - ps[b]
        p = stats.wilcoxon(d).pvalue if len(d) >= 2 and (d != 0).any() else np.nan
        rows.append({"measure": label, "same (mean of mice)": pa[a].mean(),
                     "opposite": pa[b].mean(), "same − opp": d.mean(),
                     "mice same > opp": f"{int((d > 0).sum())}/{len(d)}",
                     "Wilcoxon p (mice)": p,
                     "sessions same > opp": f"{int((ds > 0).sum())}/{len(ds)}",
                     "ratio opp/same": pa[b].mean() / pa[a].mean()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# 4. figures
# ----------------------------------------------------------------------------------------
HUES = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]


def plot_paired(per_animal, per_session, path):
    panels = [c for c in COMPARE if not c[0].startswith("task R²")]
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.8 * nrow))
    mice = list(per_animal.index)
    for ax, (label, a, b) in zip(axes.flat, panels):
        for k, m in enumerate(mice):
            c = HUES[k % len(HUES)]
            ps = per_session[per_session["subject"] == m][[a, b]].dropna()
            jit = (np.random.default_rng(k).random(len(ps)) - 0.5) * 0.12
            ax.plot(np.c_[np.zeros(len(ps)) + jit, np.ones(len(ps)) + jit].T, ps.to_numpy().T,
                    color=c, lw=0.4, alpha=0.35)
            if np.isfinite(per_animal.loc[m, [a, b]]).all():
                ax.plot([0, 1], per_animal.loc[m, [a, b]], "-o", color=c, lw=1.8, ms=6,
                        label=f"{m} (n={len(ps)})", zorder=3)
        ax.set_xticks([0, 1], ["same", "opposite"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(label, fontsize=9)
        ax.axhline(0, color="0.7", lw=0.6, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6, frameon=False, loc="best")
    fig.suptitle("DA from the NAc on the NE fiber's side (same) vs the other NAc (opposite); "
                 "thick = mouse mean, thin = sessions", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_da_lr(per_session, per_animal, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    mice = list(per_animal.index)
    cols = [("r0|daR_daL", "DA_R × DA_L zero-lag r"),
            ("res_r0_da_same_da_opp", "DA_R × DA_L task-residual r0"),
            ("peak_lag|daR_daL", "DA_R × DA_L peak lag (s, + R later)")]
    for ax, (c, lab) in zip(axes, cols):
        for k, m in enumerate(mice):
            v = per_session.loc[per_session["subject"] == m, c].dropna()
            ax.scatter(np.full(len(v), k) + (np.random.default_rng(k).random(len(v)) - .5) * .3,
                       v, s=10, color=HUES[k], alpha=.6)
            ax.plot([k - .3, k + .3], [v.mean()] * 2, color="k", lw=2)
        ax.set_xticks(range(len(mice)), mice, rotation=40, fontsize=7)
        ax.set_title(lab, fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_example(rec, ne_side, path, win_s=180.0, zoom_s=20.0):
    s, o = ne_side, OTHER[ne_side]
    tr = {f"DA same (latNAcc {s})": rec["z"][DA.format(s)],
          f"DA opposite (latNAcc {o})": rec["z"][DA.format(o)],
          f"NE (PL {s})": rec["z"][NE.format(s)]}
    if rec["me"] is not None:
        tr["ME (bottom, SD above p1)"] = rec["me"]
    colors = ["#D55E00", "#E69F00", "#0072B2", "0.25"]
    t = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    mid = t[len(t) // 2]
    cues = rec["trials"]["goCue_start_time_in_session"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5))
    for ax, (lo, hi) in zip(axes, [(mid, mid + win_s), (mid + 60, mid + 60 + zoom_s)]):
        m = (t >= lo) & (t < hi)
        for k, (lab, y) in enumerate(tr.items()):
            ax.plot(t[m], y[m] - 5 * k, color=colors[k], lw=0.7, label=lab)
        for c in cues[(cues >= lo) & (cues < hi)]:
            ax.axvline(c, color="0.75", lw=0.5, zorder=0)
        ax.set_yticks([])
        ax.set_xlabel("session time (s); grey lines = go cues")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    axes[0].set_title(f"{rec['ses_idx']}: z-scored traces, offset by 5 (top {win_s:.0f} s, "
                      f"bottom {zoom_s:.0f} s)", fontsize=9, pad=24)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    t, per, log, use, w = inventory()
    print(per.to_string())
    print(log.to_string(index=False))
    per.to_csv(f"{OUT}/inventory_per_mouse.csv")
    log.to_csv(f"{OUT}/inventory_log.csv", index=False)

    f_sess, f_res = f"{OUT}/pair_measures_sessions.csv", f"{OUT}/task_residual_sessions.csv"
    if "--recompute" in sys.argv or not (os.path.exists(f_sess) and os.path.exists(f_res)):
        recs, sess, res, me_status = compute(t, use)
        print("records read:", len(recs), "ME status:",
              me_status.str.split(":").str[0].value_counts().to_dict())
        sess.to_csv(f_sess, index=False)
        res.to_csv(f_res, index=False)
    sess = pd.read_csv(f_sess, dtype={"subject": str})
    res = pd.read_csv(f_res, dtype={"subject": str})
    u = units_table(sess, res)

    # primary units: the NE fiber on the pair rule's side (shared.pairs.pair_filter), so
    # "same" is the DA that M-4 pairs with NE; the other NE fiber's units are a check
    _, animals = pair_filter(t)
    side_used = animals["side_used"].astype(str)
    u["pair_side"] = u["subject"].map(side_used)
    prim = u[u["ne_side"] == u["pair_side"]].copy()
    other = u[u["ne_side"] != u["pair_side"]].copy()
    print("units:", len(u), "primary (NE on pair-rule side):", len(prim), "sessions",
          prim["session"].nunique(), "mice", prim["subject"].nunique(),
          "| other NE side:", len(other), "in", other["subject"].unique().tolist())
    print("pair-rule side per mouse:", side_used[prim["subject"].unique()].to_dict())

    per_session, per_animal = animal_table(prim)
    per_session.to_csv(f"{OUT}/per_session.csv", index=False)
    per_animal.to_csv(f"{OUT}/per_animal.csv")
    cmp_ = compare_table(per_animal, per_session)
    cmp_.to_csv(f"{OUT}/same_vs_opposite.csv", index=False)
    print(cmp_.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    show = ["n_sessions", "n_sessions_me", "r0|ne_da_same", "r0|ne_da_opp", "r0|da_same_me",
            "r0|da_opp_me", "r0|ne_me", "r0|daR_daL", "res_r0_ne_da_same", "res_r0_ne_da_opp",
            "res_r0_da_same_da_opp", "peak_lag|ne_da_same", "peak_lag|ne_da_opp",
            "peak_lag|da_same_me", "peak_lag|da_opp_me", "peak_lag|daR_daL",
            "coh_effect|ne_da_same", "coh_effect|ne_da_opp",
            "sig_xc|ne_da_same", "sig_xc|ne_da_opp", "sig_xc|da_same_me", "sig_xc|da_opp_me",
            "r2_da_same", "r2_da_opp", "r2_ne"]
    print(per_animal[show].round(3).T.to_string())
    per_animal[show].to_csv(f"{OUT}/per_animal_main.csv")
    # sessions with NE on both sides: unit-level table (within-session swap of same/opposite)
    both = u[u["session"].isin(other["session"])]
    cols = ["subject", "session", "ne_side", "r0|ne_da_same", "r0|ne_da_opp",
            "res_r0_ne_da_same", "res_r0_ne_da_opp", "peak_lag|ne_da_same", "peak_lag|ne_da_opp"]
    print(both[cols].round(3).to_string(index=False))
    both[cols].to_csv(f"{OUT}/ne_both_sides_units.csv", index=False)

    plot_paired(per_animal, per_session, f"{OUT}/m17_same_vs_opposite.png")
    plot_da_lr(per_session, per_animal, f"{OUT}/m17_da_left_right.png")
    plot_swap(both, f"{OUT}/m17_ne_both_sides.png")
    # example: session whose DA_same x NE r0 is closest to the median, with ME
    cand = per_session.dropna(subset=["r0|da_same_me"])
    ex = cand.iloc[(cand["r0|ne_da_same"] - cand["r0|ne_da_same"].median()).abs().argmin()]
    sel = t[(t["ses_idx"] == ex["session"])
            & t["channel"].isin([DA.format("L"), DA.format("R"), NE.format(side_used[ex["subject"]])])]
    rec = fsn.load_sessions(sel, [DATA], fs=sc.FS, window=sc.Z_WINDOW, me_root=ME_ROOT,
                            camera=sc.CAMERA, me_norm=sc.ME_NORM, onset_fs=None, verbose=False)[0]
    plot_example(rec, side_used[ex["subject"]], f"{OUT}/m17_example_{ex['session']}.png")
    print("example session:", ex["session"])
    # 816212: the mouse that differs; is it one session or all?
    print(per_session[per_session["subject"] == "816212"][
        ["session", "r0|ne_da_same", "r0|ne_da_opp", "r0|da_same_me", "r0|da_opp_me",
         "r0|daR_daL", "r2_da_same", "r2_da_opp"]].round(3).to_string(index=False))


def plot_swap(both, path):
    """Units in sessions with NE on both sides: DA_L and DA_R against each NE fiber."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.0), sharey=True)
    for ax, side in zip(axes, ("L", "R")):
        d = both[both["ne_side"] == side]
        dl = d["r0|ne_da_same"] if side == "L" else d["r0|ne_da_opp"]
        dr = d["r0|ne_da_opp"] if side == "L" else d["r0|ne_da_same"]
        for k, (a, b, m) in enumerate(zip(dl, dr, d["subject"])):
            ax.plot([0, 1], [a, b], "-o", color="#0072B2" if m == "815334" else "#E69F00", ms=4)
        ax.set_xticks([0, 1], ["DA_L", "DA_R"])
        ax.set_title(f"NE fiber PL({side}): zero-lag r", fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("r with NE")
    fig.suptitle("Sessions with NE on both sides (blue 815334, orange 809487)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
