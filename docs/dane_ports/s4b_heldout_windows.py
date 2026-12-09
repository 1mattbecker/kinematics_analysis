"""S-4b: method-A windows, how stable they are on split halves, and how much of their effect is
circular (method B, chosen on the other half).

Run from ``code/dane``:  ``PYTHONPATH=. python ../../docs/dane_ports/s4b_heldout_windows.py [step]``
(``step`` = ``1`` raw look and split stability, ``3`` held-out check; default both). Needs the
per-trial trace cache (``python -m shared.heldout_windows``). Reads the S-4 cache read-only;
writes to ``scratch/dane/s4b/``.
"""
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared import trial_table as s4, heldout_windows as hw
from shared import style as sty

OUT = hw.S4B_DIR
FIG = f"{OUT}/fig"
N_SPLITS = 20                      # seeded random splits per split unit (+ the alternate split)
GROUPS = ["latNAcc", "medNAcc", "PL", "ME_bottom", "ME_side", "ME_whiskerpad"]
LABEL = {"latNAcc": "DA latNAcc", "medNAcc": "DA medNAcc", "PL": "NE PL", "ME_bottom": "ME bottom",
         "ME_side": "ME side", "ME_whiskerpad": "ME whisker pad"}
ME_COLOR = "#CC79A7"
COLOR = {"latNAcc": sty.region_color["latNAcc"], "medNAcc": "#56B4E9", "PL": sty.region_color["PL"],
         "ME_bottom": ME_COLOR, "ME_side": ME_COLOR, "ME_whiskerpad": ME_COLOR}
SPLITS = [("session", None)] + [("session", s) for s in range(N_SPLITS)] + \
         [("trial", None)] + [("trial", s) for s in range(N_SPLITS)]


def split_name(unit, seed):
    return f"{unit}_{'alt' if seed is None else f's{seed:02d}'}"


def load():
    trials, signals = s4.load(hw.S4_DIR)
    keys, M = hw.load_trial_traces(OUT)
    return trials, signals, keys, M


# --------------------------------------------------------------------------------------
# step 1
# --------------------------------------------------------------------------------------
def counts(trials, meta):
    """n used to choose the windows: kept trials of every site in the table (S-4's rule)."""
    rows = [("sessions in the table", trials.ses_idx.nunique(), trials.subject.nunique(), np.nan, len(trials))]
    k = trials[trials.kept]
    rows.append(("kept trials (responded, no auto water, not after auto water)", k.ses_idx.nunique(),
                 k.subject.nunique(), np.nan, len(k)))
    mk = meta[meta.kept.fillna(False).astype(bool)]
    for g in GROUPS:
        d = mk[mk.signal.map(hw.group_of) == g]
        rows.append((f"  {LABEL[g]}: kept trial x site rows", d.ses_idx.nunique(), d.subject.nunique(),
                     d.groupby(["subject", "site"]).ngroups, len(d)))
    return pd.DataFrame(rows, columns=["step", "sessions", "mice", "sites", "rows"])


def plot_raw(tr_all, winA):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for ax, g in zip(axes.ravel(), GROUPS):
        key = "signal" if g.startswith("ME_") else "region"
        sub = tr_all[(tr_all.region == "ME") == g.startswith("ME_")]
        d = s4.animal_difference(sub, g, key)
        for row in d:
            ax.plot(s4.LAGS, row, color="0.6", lw=0.7)
        md = np.nanmean(d, 0)
        ax.plot(s4.LAGS, md, color=COLOR[g], lw=2.2, label=f"mean of {len(d)} mice")
        w = winA[winA.group == g].iloc[0]
        ax.axvspan(w.start_s, w.end_s, color=COLOR[g], alpha=0.15, lw=0)
        ax.axhline(w.peak_diff / 2, color="k", ls=":", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_title(f"{LABEL[g]}: A = {w.start_s:.2f}-{w.end_s:.2f} s (peak {w.peak_s:.2f})", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("s from outcome (choice lick)")
    for ax in axes[:, 0]:
        ax.set_ylabel("rewarded - unrewarded\n(z, ME: SD above floor)")
    fig.suptitle("Method A: per-mouse rewarded - unrewarded traces (grey), animal mean, half-peak (dotted), "
                 "window (shaded)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{FIG}/s4b_1_methodA_traces.png", dpi=130)
    plt.close(fig)


def run_splits(trials, signals, keys, M):
    """Windows on each half and cross-fitted values for every split in ``SPLITS``."""
    wins, vals = [], {}
    for unit, seed in SPLITS:
        t0 = time.time()
        sp = hw.split_halves(trials, unit, seed)
        w, v = hw.heldout_windows(keys, M, trials, signals, sp)
        name = split_name(unit, seed)
        wins.append(w.assign(split=name, unit=unit, seed=-1 if seed is None else seed))
        vals[name] = v[hw.B_WINDOW].to_numpy(np.float32)
        vals[f"{name}_bs"] = v[f"{hw.B_WINDOW}_bs"].to_numpy(np.float32)
        vals[f"{name}_half"] = v["half"].to_numpy(np.int8)
        print(f"  {name}: {time.time() - t0:.0f} s", flush=True)
    wins = pd.concat(wins, ignore_index=True)
    vals = pd.concat([v[["ses_idx", "trial", "signal"]], pd.DataFrame(vals)], axis=1)
    return wins, vals


def stability_table(wins, winA):
    rows = []
    for g in GROUPS:
        a = winA[winA.group == g].iloc[0]
        r = dict(group=LABEL[g], A=f"{a.start_s:.2f}-{a.end_s:.2f}")
        for unit in hw.SPLIT_UNITS:
            alt = wins[(wins.group == g) & (wins.split == f"{unit}_alt")].sort_values("half")
            r[f"{unit} alt (half 0 | half 1)"] = " | ".join(f"{x.start_s:.2f}-{x.end_s:.2f}" for x in alt.itertuples())
            rnd = wins[(wins.group == g) & (wins.unit == unit) & (wins.seed >= 0)]
            q = lambda c: np.percentile(rnd[c], [50, 0, 100])
            s, e = q("start_s"), q("end_s")
            r[f"{unit} random: start med [min, max]"] = f"{s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}]"
            r[f"{unit} random: end med [min, max]"] = f"{e[0]:.2f} [{e[1]:.2f}, {e[2]:.2f}]"
            r[f"{unit} random: SD start / end"] = f"{rnd.start_s.std():.2f} / {rnd.end_s.std():.2f}"
        rows.append(r)
    return pd.DataFrame(rows)


def plot_stability(wins, winA):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for ax, g in zip(axes.ravel(), GROUPS):
        a = winA[winA.group == g].iloc[0]
        y = 0
        ticks, tlab = [], []
        for unit, col in (("session", "#0072B2"), ("trial", "#D55E00")):
            w = wins[(wins.group == g) & (wins.unit == unit)].sort_values(["seed", "half"])
            y0 = y
            for x in w.itertuples():
                ax.plot([x.start_s, x.end_s], [y, y], color=col, lw=1.4 if x.seed < 0 else 0.9,
                        alpha=1 if x.seed < 0 else 0.7)
                ax.plot(x.peak_s, y, "|", color="k", ms=3)
                y += 1
            ticks.append((y0 + y - 1) / 2)
            tlab.append(f"by {unit}\n({len(w)} halves)")
            y += 3
        ax.axvspan(a.start_s, a.end_s, color="0.85", lw=0, zorder=0)
        ax.axvline(a.peak_s, color="k", ls=":", lw=0.8)
        ax.set_yticks(ticks, tlab, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{LABEL[g]} (A shaded: {a.start_s:.2f}-{a.end_s:.2f})", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("s from outcome")
    fig.suptitle("Window chosen on each half (top line of each block: alternate split; then 20 seeded "
                 "splits x 2 halves); tick = peak", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{FIG}/s4b_2_split_windows.png", dpi=130)
    plt.close(fig)


def step1():
    os.makedirs(FIG, exist_ok=True)
    trials, signals, keys, M = load()
    meta = hw._meta(keys, trials)
    winA = s4.load_windows(hw.S4_DIR)
    winA = winA[winA.window == "data_A"]
    n = counts(trials, meta)
    n.to_csv(f"{OUT}/counts_choose.csv", index=False)
    print(n.to_string(index=False))
    tr_all = pd.read_pickle(f"{hw.S4_DIR}/traces.pkl")
    plot_raw(tr_all, winA)
    # half sizes of the alternate splits
    rows = []
    for unit in hw.SPLIT_UNITS:
        sp = hw.split_halves(trials, unit, None).rename("half").reset_index()
        d = sp.merge(trials[["ses_idx", "trial", "subject", "kept"]], on=["ses_idx", "trial"])
        for h in (0, 1):
            x = d[(d.half == h) & d.kept]
            rows.append((unit, h, x.ses_idx.nunique(), x.subject.nunique(), len(x)))
    hs = pd.DataFrame(rows, columns=["split", "half", "sessions", "mice", "kept trials"])
    hs.to_csv(f"{OUT}/counts_halves.csv", index=False)
    print(hs.to_string(index=False))
    wins, vals = run_splits(trials, signals, keys, M)
    wins.to_csv(f"{OUT}/windows_by_split.csv", index=False)
    vals.to_parquet(f"{OUT}/values_by_split.parquet")
    tab = stability_table(wins, winA)
    tab.to_csv(f"{OUT}/window_stability.csv", index=False)
    print(tab.to_string(index=False))
    plot_stability(wins, winA)


# --------------------------------------------------------------------------------------
# step 3: held-out check, as M-7 step 2
# --------------------------------------------------------------------------------------
FIXED = ["rachel_0.33_1", "full_0_2"]
TERMS = ["diff", "reward", "rpe_rew", "rpe_unrew"]
TERM_LABEL = {"diff": "rewarded - unrewarded", "reward": "reward term", "rpe_rew": "RPE | rewarded",
              "rpe_unrew": "RPE | unrewarded"}


def selections(trials, signals, poor_fit, log):
    """M-7 step 2's selections: site rule FIP only; each ME trace as a site (>= 5 sessions
    with usable ME). Returns ``{group: resp}`` with the window columns of ``signals``."""
    from analysis import rpe_coding as rc
    from shared import config as cfg
    from shared.motion_energy import me_sessions
    from shared.selection import session_table_from_asset
    from shared.sites import select_sites_with_me
    table = session_table_from_asset(s4.DATA_DIR)
    wcols = [c[:-3] for c in signals.columns if c.endswith("_bs")]
    out = {}
    me_ok = set(me_sessions(s4.ME_ROOT, "BottomCamera"))
    _, _, chans = select_sites_with_me(table, me_ok, None, need_me=False, log=log)
    keep = pd.DataFrame([(s, cfg.fip_key(c)) for s, cs in chans.items() for c in cs], columns=["ses_idx", "signal"])
    resp, _ = rc.site_trials(trials, signals, keep, log, poor_fit, "site rule", windows=wcols)
    for reg in ("latNAcc", "medNAcc", "PL"):
        out[reg] = resp[resp.region == reg]
    for trace, (cam, _) in s4.ME_TRACES.items():
        ok = set(me_sessions(s4.ME_ROOT, cam))
        rmap = dict(cfg.REGION_MAP)
        rmap[trace] = "ME"
        _, _, mchans = select_sites_with_me(table, ok, None, need_me=True, me_channel=trace, region_map=rmap,
                                            channel_order=list(cfg.CHANNEL_ORDER) + [cfg.fip_key(trace)],
                                            regions=["ME"], log=log)
        mk = pd.DataFrame([(s, trace) for s, cs in mchans.items() if trace in [cfg.fip_key(c) for c in cs]],
                          columns=["ses_idx", "signal"])
        out[trace], _ = rc.site_trials(trials, signals, mk, log, poor_fit, trace, windows=wcols)
    return out, wcols


def terms(resp, windows):
    """Per site x session: rewarded - unrewarded mean and fit_rpe_terms (nuisance rt, trial_frac)
    for each window (baseline-subtracted); then site -> mouse means."""
    from shared import task_model as tm
    rows = []
    for (subj, site, sess), g in resp.groupby(["subject", "site", "session"]):
        rw = g["rewarded"].to_numpy(bool)
        r = g["RPE_earned"].to_numpy(float)
        X = np.c_[np.ones(len(g)), rw, r * rw, r * ~rw, g[["rt", "trial_frac"]].to_numpy(float)]
        ok = np.isfinite(X).all(1)
        Y = g[windows].to_numpy(float)
        beta = np.linalg.lstsq(X[ok], Y[ok], rcond=None)[0]
        diff = Y[rw].mean(0) - Y[~rw].mean(0) if rw.any() and (~rw).any() else np.full(len(windows), np.nan)
        for j, w in enumerate(windows):
            rows.append(dict(subject=subj, site=site, session=sess, window=w, diff=diff[j],
                             reward=beta[1, j], rpe_rew=beta[2, j], rpe_unrew=beta[3, j]))
    sess = pd.DataFrame(rows)
    site = sess.groupby(["window", "subject", "site"])[TERMS].mean()
    return site.groupby(level=["window", "subject"]).mean()


def summarise(animal):
    from shared import stats as stt
    rows = []
    for w, g in animal.groupby(level="window"):
        for t in TERMS:
            v = g[t].to_numpy(float)
            m, p, n = stt.wilcoxon_animals(v)
            rows.append(dict(window=w, term=t, mean=m, sd=np.nanstd(v, ddof=1), dz=m / np.nanstd(v, ddof=1),
                             p=p, n_animals=n, n_positive=int((v > 0).sum())))
    return pd.DataFrame(rows)


def step3():
    from analysis import rpe_coding as rc
    os.makedirs(FIG, exist_ok=True)
    trials, signals = s4.load(hw.S4_DIR)
    trials = trials.sort_values(["ses_idx", "trial"]).reset_index(drop=True)
    k = trials.groupby("ses_idx").cumcount()
    n = trials.groupby("ses_idx")["trial"].transform("size")
    trials["trial_frac"] = k / np.maximum(n - 1, 1)
    vals = pd.read_parquet(f"{OUT}/values_by_split.parquet")
    split_names = [split_name(u, s) for u, s in SPLITS]
    keep = ["ses_idx", "trial", "signal", "kept", "rewarded", "subject", "site", "region", "baseline_precue"] + \
           [c for w in FIXED + ["data_A"] for c in (w, f"{w}_bs")]
    sg = signals[keep].merge(vals[["ses_idx", "trial", "signal"] + [c for s in split_names for c in (s, f"{s}_bs")]],
                             on=["ses_idx", "trial", "signal"], how="left", validate="1:1")
    # leave one mouse out: the window chosen on the other mice
    keys, M = hw.load_trial_traces(OUT)
    lw, lv = hw.leave_one_mouse_out_windows(keys, M, trials, signals, "lomo")
    lw.to_csv(f"{OUT}/windows_lomo.csv", index=False)
    sg = sg.merge(lv, on=["ses_idx", "trial", "signal"], how="left", validate="1:1")
    log = []
    poor_fit = rc.poor_fit_sessions(s4.DATA_DIR, None, log)
    sel, wcols = selections(trials, sg, poor_fit, log)
    log_df = pd.DataFrame(log, columns=["step", "N", "animals"])
    log_df.to_csv(f"{OUT}/counts_heldout.csv", index=False)
    print(log_df.to_string(index=False))
    summ, animals = [], []
    for grp, resp in sel.items():
        a = terms(resp, wcols)
        animals.append(a.reset_index().assign(group=grp))
        s = summarise(a).assign(group=grp, n_sites=resp.site.nunique(), n_sessions=resp.session.nunique(),
                                n_trials=resp.drop_duplicates(["session", "trial"]).shape[0])
        summ.append(s)
        print(f"  {grp}: {resp.session.nunique()} sessions, {resp.subject.nunique()} mice, "
              f"{resp.site.nunique()} sites, {len(resp)} rows", flush=True)
    summ = pd.concat(summ, ignore_index=True)
    animals = pd.concat(animals, ignore_index=True)
    summ.to_csv(f"{OUT}/heldout_summary_all.csv", index=False)
    animals.to_csv(f"{OUT}/heldout_animals_all.csv", index=False)
    comp = compare(summ, animals)
    comp.to_csv(f"{OUT}/heldout_comparison.csv", index=False)
    print(comp.to_string(index=False))
    plot_heldout(summ, animals)


def _kind(w):
    if w.startswith("session_"):
        return "B by session"
    if w.startswith("trial_"):
        return "B by trial"
    return {"data_A": "A (all data)", "rachel_0.33_1": "Rachel 0.33-1", "full_0_2": "full 0-2",
            "lomo": "A, leave one mouse out"}[w]


def compare(summ, animals):
    """Per group x term: A, the fixed windows, B (alternate split; median [min, max] over the
    20 seeded splits) as mean over mice (p; positive), and A - B paired per mouse."""
    rows = []
    for (g, t), s in summ.groupby(["group", "term"], sort=False):
        s = s.set_index("window")
        r = dict(group=LABEL[g], term=TERM_LABEL[t], n_mice=int(s.n_animals.iloc[0]))
        for w in ["data_A"] + FIXED + ["lomo"]:
            x = s.loc[w]
            r[_kind(w)] = f"{x['mean']:.3f} ({x.p:.2g}; {x.n_positive}/{x.n_animals})"
        a = animals[animals.group == g].pivot(index="subject", columns="window", values=t)
        for unit in hw.SPLIT_UNITS:
            alt = s.loc[f"{unit}_alt"]
            r[f"B {unit} alt"] = f"{alt['mean']:.3f} ({alt.p:.2g}; {alt.n_positive}/{alt.n_animals})"
            rnd = s.loc[[f"{unit}_s{i:02d}" for i in range(N_SPLITS)]]
            r[f"B {unit} 20 splits: mean med [min, max]"] = \
                f"{rnd['mean'].median():.3f} [{rnd['mean'].min():.3f}, {rnd['mean'].max():.3f}]"
            r[f"B {unit} 20 splits: p max"] = f"{rnd.p.max():.2g}"
            d = a["data_A"].to_numpy()[:, None] - a[[f"{unit}_s{i:02d}" for i in range(N_SPLITS)]].to_numpy()
            # A - B over mice, per split; median over splits; as a share of A's mean
            share = np.nanmean(d, 0) / s.loc["data_A", "mean"]
            r[f"(A-B)/A {unit} med [min, max]"] = f"{np.median(share):+.1%} [{share.min():+.1%}, {share.max():+.1%}]"
        r["(A-LOMO)/A"] = f"{(s.loc['data_A', 'mean'] - s.loc['lomo', 'mean']) / s.loc['data_A', 'mean']:+.1%}"
        rows.append(r)
    return pd.DataFrame(rows)


def plot_heldout(summ, animals):
    fig, axes = plt.subplots(len(TERMS), len(GROUPS), figsize=(17, 11), sharex=True)
    order = ["data_A", "session", "trial", "lomo"] + FIXED
    xl = ["A", "B sess", "B trial", "LOMO", "R 0.33-1", "0-2"]
    for j, g in enumerate(GROUPS):
        for i, t in enumerate(TERMS):
            ax = axes[i, j]
            a = animals[animals.group == g].pivot(index="subject", columns="window", values=t)
            cols = []
            for o in order:
                if o in hw.SPLIT_UNITS:
                    cols.append(a[[f"{o}_s{k:02d}" for k in range(N_SPLITS)]].mean(1))
                else:
                    cols.append(a[o])
            m = np.column_stack(cols)
            for row in m:
                ax.plot(range(len(order)), row, color="0.75", lw=0.6, marker="o", ms=2)
            ax.plot(range(len(order)), np.nanmean(m, 0), color=COLOR[g], lw=2, marker="o", ms=5)
            s = summ[(summ.group == g) & (summ.term == t)].set_index("window")
            ps = [s.loc[o, "p"] if o in s.index else
                  s.loc[[f"{o}_s{k:02d}" for k in range(N_SPLITS)], "p"].median() for o in order]
            ymax = np.nanmax(m)
            for x, p in enumerate(ps):
                ax.text(x, ymax, f"{p:.1g}", ha="center", va="bottom", fontsize=6)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(range(len(order)), xl, fontsize=7, rotation=45)
            if i == 0:
                ax.set_title(f"{LABEL[g]} ({m.shape[0]} mice)", fontsize=10)
            if j == 0:
                ax.set_ylabel(TERM_LABEL[t], fontsize=9)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    fig.suptitle("Held-out check: per mouse (grey), mean (color); B = mean over 20 seeded splits, "
                 "cross-fitted; numbers = Wilcoxon p (B: median over splits)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{FIG}/s4b_3_heldout_terms.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if which in ("1", "all"):
            step1()
        if which in ("3", "all"):
            step3()
