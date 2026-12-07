"""S-4 rt_me investigation: why is there an ME onset between go cue and choice on only 7% of kept trials?

Reads the per-session cache written by ``s4_rtme_why_extract.py`` (run that first; it reproduces the
onsets of ``shared.trial_table`` exactly). Writes figures to ``/root/capsule/scratch/dane/s4/rtme_why/``
and prints every number used in ``s4_rtme_why.md``. No shared code is changed; the alternative onset
rules are prototypes here.

Run: ``python docs/dane_ports/s4_rtme_why.py`` (any directory; ~1 min).
"""
from __future__ import annotations

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

CACHE = "/root/capsule/scratch/dane/s4/rtme_why/cache"
FIG = "/root/capsule/scratch/dane/s4/rtme_why"
LAG100 = np.arange(-200, 100) / 100          # s from the go cue
LAG500 = np.arange(-500, 500) / 500
Z_THR = 2.5
ME_C, LICK_C, ONSET_C, CUE_C = "#333333", "#0072B2", "#D55E00", "#999999"
RT_RNG = np.random.default_rng(0)
_ev: dict = {}   # per-session events, filled by load()

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.dpi": 150})


def first_in(ev, a, b):
    """First event of sorted ``ev`` in [a, b] per trial, as time from ``a``; NaN if none."""
    i = np.searchsorted(ev, a)
    f = np.where(i < len(ev), ev[np.minimum(i, len(ev) - 1)], np.inf)
    return np.where(f <= b, f - a, np.nan)


def load():
    """All sessions: per-trial table (every trial), z100 and 500 Hz ME snippets, events."""
    rows, Z, M, ev = [], [], [], {}
    for f in sorted(glob.glob(f"{CACHE}/*.npz")):
        d = np.load(f)
        ses = os.path.basename(f)[:-4]
        cue, ch = d["go_cue"], d["choice_time"]
        on, cr, crr = d["onsets"], d["cross"], d["cross_raw"]
        rows.append(pd.DataFrame(dict(
            ses=ses, subj=ses.split("_")[0], trial=d["trial"], kept=d["kept"], go_cue=cue, rt=ch - cue,
            responded=np.isfinite(ch),
            on_cc=first_in(on, cue, ch),                  # = rt_me of the table
            on_pre=first_in(on, cue - 0.5, cue),          # onset in the 0.5 s before the cue
            on_post=first_in(on, ch, ch + 1.0),           # first onset in the 1 s after the choice
            on_any1=first_in(on, cue, cue + 1.0),
            cr_cc=first_in(cr, cue, ch),                  # rule without the refractory
            crr_cc=first_in(crr, cue, ch),                # bare crossing (no run, no refractory)
        )))
        Z.append(d["z100"]); M.append(d["me500"].astype(np.float32))
        ev[ses] = dict(onsets=on, licks=d["licks"], frac_above=float(d["frac_task_above"]))
    T = pd.concat(rows, ignore_index=True)
    _ev.update(ev)
    return T, np.vstack(Z), np.vstack(M), ev


def zmax_window(Z, rt, a=0.0):
    out = np.full(len(rt), np.nan)
    for j, (z, r) in enumerate(zip(Z, rt)):
        if np.isfinite(r) and r >= a:
            seg = z[200 + int(round(a * 100)):200 + int(np.floor(r * 100)) + 1]
            if len(seg) and np.isfinite(seg).any():
                out[j] = np.nanmax(seg)
    return out


def run_after_crossing(Z, c):
    out = np.full(len(c), np.nan)
    for j, (z, x) in enumerate(zip(Z, c)):
        if np.isfinite(x):
            i = 200 + int(round(x * 100)); r = 0
            while i + r < 300 and z[i + r] > Z_THR:
                r += 1
            out[j] = r
    return out


# --------------------------------------------------------------------------------------
# alternative onset rules (prototypes)
# --------------------------------------------------------------------------------------
def rules(M, Z, rt, ses):
    """Candidate onset rules per trial; unless stated, each searches [cue + 30 ms, choice lick].

    R0 local baseline from the cue itself (cue twitch included): as R1 with k = 5, searched from the
       cue, run >= 10 ms.
    R2_fixed steepest rise in a window that does not depend on the RT: [cue + 30 ms, cue + 0.5 s].

    R1 local baseline: 10 ms-smoothed 500 Hz ME above (median of -0.5..0 s) + k x (session median
       of the per-trial pre-cue robust SD) for >= 20 ms; k = 5 and k = 10.
    R2 steepest rise: argmax of the slope of the 20 ms-smoothed ME.
    R3 session z without the 30 ms run: first 100 Hz z sample > 2.5 (no run, no refractory).
    """
    out = pd.DataFrame(index=np.arange(len(rt)), columns=["R0", "R1_k5", "R1_k10", "R2", "R2_fixed", "R3"], dtype=float)
    for s in np.unique(ses):
        ix = np.where(ses == s)[0]
        m = uniform_filter1d(M[ix], 5, axis=1)
        pre = m[:, 250:500]
        base = np.nanmedian(pre, 1)
        noise = np.nanmedian(1.4826 * np.nanmedian(np.abs(pre - base[:, None]), 1))
        slope = np.gradient(uniform_filter1d(m, 10, axis=1), axis=1)
        for jj, j in enumerate(ix):
            r = rt[j]
            if not (np.isfinite(r) and r > 0.03):
                continue
            a, e = 515, 500 + int(round(r * 500))
            seg = m[jj, a:e + 1]
            for k, col in ((5, "R1_k5"), (10, "R1_k10")):
                ok = np.convolve(seg > base[jj] + k * noise, np.ones(10), "valid") == 10
                w = np.flatnonzero(ok)
                if len(w):
                    out.at[j, col] = (a + w[0] - 500) / 500
            ok = np.convolve(m[jj, 500:e + 1] > base[jj] + 5 * noise, np.ones(5), "valid") == 5
            w = np.flatnonzero(ok)
            if len(w):
                out.at[j, "R0"] = w[0] / 500
            if np.isfinite(slope[jj, a:750]).any():
                out.at[j, "R2_fixed"] = (a + np.nanargmax(slope[jj, a:750]) - 500) / 500
            if np.isfinite(slope[jj, a:e + 1]).any():
                out.at[j, "R2"] = (a + np.nanargmax(slope[jj, a:e + 1]) - 500) / 500
            w = np.flatnonzero(Z[j, 203:200 + int(np.floor(r * 100)) + 1] > Z_THR)
            if len(w):
                out.at[j, "R3"] = (3 + w[0]) / 100
    return out


def rule_null(M, Z, rt, ses):
    """The same rules with each trial's search window ended at another trial's RT (same session).

    Every rule searches up to the choice lick, so its onset correlates with RT by construction;
    this is the size of that correlation when the ME has nothing to do with the RT.
    """
    rt_shuf = rt.copy()
    for s in np.unique(ses):
        ix = np.where(ses == s)[0]
        rt_shuf[ix] = RT_RNG.permutation(rt[ix])
    return rules(M, Z, rt_shuf, ses), rt_shuf


def within_session_rho(T, col, rtcol="rt", min_n=20):
    rs = []
    for _, g in T.dropna(subset=[col, rtcol]).groupby("ses"):
        if len(g) >= min_n:
            rs.append(spearmanr(g[col], g[rtcol])[0])
    return np.array(rs)


# --------------------------------------------------------------------------------------
def main():
    os.makedirs(FIG, exist_ok=True)
    T, Z, M, ev = load()
    print(f"sessions with usable bottom ME: {T.ses.nunique()}, mice {T.subj.nunique()}, trials {len(T)}")
    K = T.kept.to_numpy()
    print(f"kept: {K.sum()} trials; responded not kept: {(T.responded & ~T.kept).sum()}; "
          f"no response: {(~T.responded).sum()}")
    k = T[K].copy()
    Zk, Mk = Z[K], M[K]
    rtk = k.rt.to_numpy()
    print(f"check: rt_me coverage on kept = {k.on_cc.notna().mean():.4f} ({k.on_cc.notna().sum()})")
    tt = pd.read_parquet("/root/capsule/scratch/dane/s4/trial_table/trials.parquet")
    tt = tt[tt.kept & tt.me_bottom_ok]
    mg = tt.merge(k[["ses", "trial", "on_cc"]], left_on=["ses_idx", "trial"], right_on=["ses", "trial"])
    same = np.isclose(mg.rt_me.fillna(-9), mg.on_cc.fillna(-9)).mean()
    print(f"check: matches trials.parquet rt_me on {same:.5f} of {len(mg)} kept trials")

    # ---------------- step 1: where are onsets, is ME up before the cue -----------------
    k["z_at_cue"] = Zk[:, 200]
    k["zpre_mean"] = np.nanmean(Zk[:, 150:200], 1)
    k["zmax_cc"] = zmax_window(Zk, rtk)
    k["run"] = run_after_crossing(Zk, k.crr_cc.to_numpy())
    print("\n== step 1 ==")
    print(f"z at the cue: median {k.z_at_cue.median():.2f}, > 2.5 on {np.mean(k.z_at_cue > Z_THR):.4f}")
    print(f"z mean -0.5..0: median {k.zpre_mean.median():.2f}")
    print("fraction of kept trials with an onset: -0.5..0 s {:.4f}; cue..choice {:.4f}; choice..choice+1 s {:.4f}; "
          "cue..cue+1 s {:.4f}".format(k.on_pre.notna().mean(), k.on_cc.notna().mean(), k.on_post.notna().mean(),
                                       k.on_any1.notna().mean()))
    for L in [-1, -0.5, -0.1, 0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]:
        i = np.argmin(abs(LAG100 - L)); j = np.argmin(abs(LAG500 - L))
        print(f"  lag {L:+.2f}: z median {np.nanmedian(Zk[:, i]):+.2f}, share z>2.5 {np.nanmean(Zk[:, i] > Z_THR):.3f}; "
              f"ME500 floor_sd mean {np.nanmean(Mk[:, j]):.2f}")
    print("session share of task samples with z > 2.5: median {:.4f}".format(
        np.median([e["frac_above"] for e in ev.values()])))

    # ---------------- step 2: the funnel ----------------
    n = len(k)
    no_rt = ~(rtk > 0)
    above_at_cue = (k.z_at_cue > Z_THR).to_numpy()
    never = (k.zmax_cc <= Z_THR).to_numpy() | k.zmax_cc.isna().to_numpy()
    touch_short = k.crr_cc.notna().to_numpy() & k.cr_cc.isna().to_numpy()
    refr = k.cr_cc.notna().to_numpy() & k.on_cc.isna().to_numpy()
    have = k.on_cc.notna().to_numpy()
    cats = {
        "rt_me found": have,
        "suppressed by refractory (crossing >= 30 ms in window, onset < 0.5 s before it)": refr,
        "z crosses 2.5 but stays above < 30 ms": touch_short,
        "z already > 2.5 at the cue, no new crossing": above_at_cue & ~have & ~refr & ~touch_short,
        "z never reaches 2.5 between cue and choice": never & ~above_at_cue,
    }
    print("\n== step 2: kept trials by why rt_me is missing ==")
    acc = np.zeros(n, bool)
    for name, m in cats.items():
        m = m & ~acc
        acc |= m
        print(f"  {name}: {m.sum()} ({m.mean():.3f})")
    print(f"  other: {(~acc).sum()}  (of which RT <= 0: {(~acc & no_rt).sum()})")
    print("max z between cue and choice: quartiles", k.zmax_cc.quantile([.25, .5, .75]).round(2).tolist())
    print("time above 2.5 after the first bare crossing (10 ms samples):",
          k.run.value_counts().sort_index().head(6).to_dict())
    print("bare crossing time from cue: quartiles", k.crr_cc.quantile([.25, .5, .75]).round(3).tolist())
    print("lick RT quartiles", k.rt.quantile([.25, .5, .75]).round(3).tolist())
    # the step at the cue: 500 Hz ME 10-40 ms after the cue over -0.2..0 s, per trial
    pre5 = np.nanmean(Mk[:, 400:500], 1); post5 = np.nanmean(Mk[:, 505:520], 1); late5 = np.nanmean(Mk[:, 520:575], 1)
    ratio = post5 / pre5
    print("ME 10-40 ms / ME -0.2..0 s per trial: quartiles", np.nanpercentile(ratio, [25, 50, 75]).round(2).tolist(),
          "; share > 1.5: {:.3f}; share > 2: {:.3f}".format(np.nanmean(ratio > 1.5), np.nanmean(ratio > 2)))
    print("ME 40-150 ms / ME -0.2..0 s: median {:.2f}".format(np.nanmedian(late5 / pre5)))
    print("pre-cue session z (-0.5..0 s mean) > 0 on {:.3f}, > 1 on {:.3f} of kept trials".format(
        np.mean(k.zpre_mean > 0), np.mean(k.zpre_mean > 1)))
    have_ = k.on_cc.notna().to_numpy()
    print("median ratio with / without rt_me: {:.2f} / {:.2f}; pre-cue z median with / without: {:.2f} / {:.2f}".format(
        np.nanmedian(ratio[have_]), np.nanmedian(ratio[~have_]), k.zpre_mean[have_].median(), k.zpre_mean[~have_].median()))
    # what sets the session SD: share of above-threshold task time in the 3 s after a choice lick
    print("session SD vs plateau: z of the median post-cue plateau (50-200 ms) = {:.2f}".format(
        np.nanmedian(np.nanmean(Zk[:, 205:220], 1))))
    # (e) movement before the cue and hazard
    ici = T.groupby("ses").go_cue.diff().dropna()
    print("inter-cue interval: min {:.2f} s, quartiles {}".format(ici.min(), ici.quantile([.25, .5, .75]).round(2).tolist()))
    # no-response trials
    nr = ~T.responded.to_numpy()
    Mnr = M[nr]
    for L in [0, 0.014, 0.02, 0.05, 0.1, 0.2, 0.5]:
        j = np.argmin(abs(LAG500 - L))
        print(f"  ME500 at {L:+.3f}: kept {np.nanmean(Mk[:, j]):.2f}, no response {np.nanmean(Mnr[:, j]):.2f}")

    # ---------------- figures ----------------
    fig_population(k, Zk, Mk, Mnr, T, nr)
    fig_examples(T, Z, M, ev)
    fig_heatmaps(k, Zk)
    fig_funnel(cats, n)

    # ---------------- step 4: rules ----------------
    print("\n== step 4: alternative rules (kept trials, search [cue + 30 ms, choice]) ==")
    R = rules(Mk, Zk, rtk, k.ses.to_numpy())
    Rn, rt_sh = rule_null(Mk, Zk, rtk, k.ses.to_numpy())
    for c in R.columns:
        k[c] = R[c].to_numpy(); k[c + "_null"] = Rn[c].to_numpy()
    k["rt_shuf"] = rt_sh
    k["rt_me"] = k.on_cc
    k["rt_me_null"] = np.nan
    for ses_, g in k.groupby("ses"):
        k.loc[g.index, "rt_me_null"] = first_in(_ev[ses_]["onsets"], g.go_cue.to_numpy(),
                                                (g.go_cue + g.rt_shuf).to_numpy())
    summ = []
    for c in ["rt_me", "R0", "R1_k5", "R1_k10", "R2", "R2_fixed", "R3"]:
        rs = within_session_rho(k, c)
        rn = within_session_rho(k, c + "_null", "rt_shuf")
        lead = (k.rt - k[c])
        summ.append(dict(rule=c, coverage=k[c].notna().mean(), n=int(k[c].notna().sum()),
                         onset_q25=k[c].quantile(.25), onset_med=k[c].median(), onset_q75=k[c].quantile(.75),
                         lead_to_lick_med=lead.median(), n_ses=len(rs), rho_med=np.nanmedian(rs),
                         rho_null_med=np.nanmedian(rn)))
    S = pd.DataFrame(summ)
    print(S.round(3).to_string(index=False))
    S.to_csv(f"{FIG}/rules_summary.csv", index=False)
    fig_rules(k)


def fig_population(k, Zk, Mk, Mnr, T, nr):
    fig, ax = plt.subplots(2, 3, figsize=(11, 6))
    a = ax[0, 0]
    rt = k.rt.to_numpy()
    bins = [(0, .12), (.12, .16), (.16, .25), (.25, .4), (.4, 1.0)]
    cols = plt.cm.viridis(np.linspace(0, .9, len(bins)))
    for (lo, hi), c in zip(bins, cols):
        s = (rt >= lo) & (rt < hi)
        a.plot(LAG500, np.nanmean(Mk[s], 0), color=c, lw=1, label=f"lick RT {lo:.2f}-{hi:.2f} s (n={s.sum()})")
    a.plot(LAG500, np.nanmean(Mnr, 0), color="k", lw=1, ls="--", label=f"no response (n={nr.sum()})")
    a.axvline(0, color=CUE_C, lw=.8)
    a.set(xlim=(-0.5, 0.8), xlabel="s from go cue", ylabel="ME (floor_sd), 500 Hz", title="Mean bottom-camera ME")
    a.legend(fontsize=6, frameon=False)
    a = ax[0, 1]
    for (lo, hi), c in zip(bins, cols):
        s = (rt >= lo) & (rt < hi)
        a.plot(LAG500 * 1000, np.nanmean(Mk[s], 0), color=c, lw=1)
        a.axvline(np.median(rt[s]) * 1000, color=c, lw=.6, ls=":")
    a.plot(LAG500 * 1000, np.nanmean(Mnr, 0), color="k", lw=1, ls="--")
    a.axvline(0, color=CUE_C, lw=.8)
    a.set(xlim=(-50, 300), xlabel="ms from go cue", title="Zoom (dotted: median lick RT per bin)")
    a = ax[0, 2]
    a.plot(LAG100, np.nanmedian(Zk, 0), color=ME_C, lw=1.2, label="median")
    a.fill_between(LAG100, *np.nanpercentile(Zk, [25, 75], 0), color=ME_C, alpha=.2, lw=0, label="IQR")
    a.plot(LAG100, np.nanpercentile(Zk, 90, 0), color=ME_C, lw=.6, ls="--", label="90th pct")
    a.axhline(Z_THR, color=ONSET_C, lw=.8, label="threshold 2.5")
    a.axvline(0, color=CUE_C, lw=.8)
    a.set(xlim=(-2, 1), xlabel="s from go cue", ylabel="session z (100 Hz onset trace)",
          title="The onset trace around the cue (kept)")
    a.legend(fontsize=6, frameon=False)
    a = ax[1, 0]
    a.plot(LAG100, np.nanmean(Zk > Z_THR, 0), color=ME_C, lw=1)
    a.axvline(0, color=CUE_C, lw=.8)
    a.set(xlim=(-2, 1), xlabel="s from go cue", ylabel="share of kept trials with z > 2.5",
          title="Share above threshold per 10 ms bin")
    a = ax[1, 1]
    # all onsets relative to each kept cue, -2..+1 s
    rel = []
    cues = k.groupby("ses").go_cue.apply(np.asarray)
    for s, c in cues.items():
        on = _ev[s]["onsets"]
        for x in c:
            lo, hi = np.searchsorted(on, [x - 2, x + 1])
            rel.append(on[lo:hi] - x)
    rel = np.concatenate(rel)
    a.hist(rel, bins=np.arange(-2, 1.0001, 0.02), color=ONSET_C, lw=0)
    a.axvline(0, color=CUE_C, lw=.8)
    a.set(xlabel="s from go cue", ylabel="onsets per 20 ms bin", title=f"All ME onsets near kept cues (n={len(rel)})")
    a = ax[1, 2]
    a.hist(k.rt.clip(upper=1), bins=np.arange(0, 1.0001, 0.01), color=LICK_C, alpha=.6, lw=0, label="lick RT (all kept)")
    a.hist(k.on_cc, bins=np.arange(0, 1.0001, 0.01), color=ONSET_C, alpha=.8, lw=0, label="rt_me (where found)")
    a.hist(k.crr_cc, bins=np.arange(0, 1.0001, 0.01), histtype="step", color="k", lw=.8,
           label="first bare z>2.5 crossing\n(no 30 ms run, no refractory)")
    a.set(xlim=(0, 0.6), xlabel="s from go cue", ylabel="trials", title="Lick RT vs ME onsets in [cue, choice]")
    a.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig1_population.png")
    plt.close(fig)


def fig_examples(T, Z, M, ev):
    """Single trials, one session per mouse for 6 mice: 500 Hz ME and the 100 Hz z with licks/onsets."""
    sess = (T[T.kept].groupby(["subj", "ses"]).size().reset_index(name="n")
            .sort_values("n").groupby("subj").tail(1).sort_values("subj"))
    sess = sess.iloc[np.linspace(0, len(sess) - 1, 6).round().astype(int)]
    fig, ax = plt.subplots(6, 6, figsize=(13, 11), sharex=True)
    for r, ses in enumerate(sess.ses):
        ix = np.where((T.ses == ses) & T.kept)[0]
        ix = np.sort(RT_RNG.choice(ix, 6, replace=False))
        e = ev[ses]
        for c, j in enumerate(ix):
            a = ax[r, c]
            cue, rt = T.go_cue.iat[j], T.rt.iat[j]
            a.plot(LAG500, M[j], color="#bbbbbb", lw=.5)
            z = Z[j]
            # z on the same axis scaled: z mapped to ME via the session's mean/SD is not stored, so twin axis
            b = a.twinx()
            b.plot(LAG100, z, color=ME_C, lw=.9)
            b.axhline(Z_THR, color=ONSET_C, lw=.6, ls="--")
            b.set_ylim(-2, 8)
            b.tick_params(labelsize=6)
            lk = e["licks"][(e["licks"] > cue - 1) & (e["licks"] < cue + 1)] - cue
            for x in lk:
                a.axvline(x, color=LICK_C, lw=.6)
            on = e["onsets"][(e["onsets"] > cue - 1) & (e["onsets"] < cue + 1)] - cue
            for x in on:
                b.plot(x, 7, "v", color=ONSET_C, ms=5)
            a.axvline(0, color=CUE_C, lw=1)
            a.set_xlim(-1, 1)
            a.tick_params(labelsize=6)
            a.set_title(f"{ses} t{T.trial.iat[j]} RT {rt:.2f}", fontsize=6)
    for a in ax[-1]:
        a.set_xlabel("s from go cue")
    fig.suptitle("Single kept trials. Grey: 500 Hz ME (floor_sd, left axis); black: 100 Hz session z (right axis); "
                 "dashed: 2.5; blue: licks; orange triangles: rule onsets", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig2_single_trials.png")
    plt.close(fig)


def fig_heatmaps(k, Zk):
    subs = sorted(k.subj.unique())
    fig, ax = plt.subplots(3, 5, figsize=(13, 8), sharex=True)
    for a, s in zip(ax.flat, subs):
        g = k[k.subj == s]
        ses = g.groupby("ses").size().idxmax()
        ix = np.where((k.ses == ses).to_numpy())[0]
        o = ix[np.argsort(k.rt.to_numpy()[ix])]
        a.imshow(Zk[o], aspect="auto", cmap="magma", vmin=-1, vmax=4, extent=(-2, 1, len(o), 0),
                 interpolation="nearest")
        a.plot(k.rt.to_numpy()[o], np.arange(len(o)) + .5, ",", color="cyan")
        a.plot(k.on_cc.to_numpy()[o], np.arange(len(o)) + .5, ".", color="lime", ms=2)
        a.axvline(0, color="w", lw=.5)
        a.set_xlim(-1, 1)
        a.set_title(f"{ses} (n={len(o)}, rt_me {np.isfinite(k.on_cc.to_numpy()[o]).mean():.0%})", fontsize=7)
    for a in ax[-1]:
        a.set_xlabel("s from go cue")
    fig.suptitle("Session z of bottom ME (color, -1..4), kept trials sorted by lick RT (cyan); green: rt_me", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig3_heatmaps_per_mouse.png")
    plt.close(fig)


def fig_funnel(cats, n):
    acc = np.zeros(n, bool); names, vals = [], []
    for name, m in cats.items():
        m = m & ~acc; acc |= m
        names.append(name); vals.append(m.sum())
    names.append("other"); vals.append((~acc).sum())
    fig, a = plt.subplots(figsize=(10, 2.8))
    y = np.arange(len(names))[::-1]
    a.barh(y, vals, color=[ONSET_C] + [ME_C] * (len(vals) - 1), height=.6)
    for yy, v in zip(y, vals):
        a.text(v, yy, f" {v} ({v / n:.1%})", va="center", fontsize=7)
    a.set_yticks(y, names, fontsize=7)
    a.set(xlim=(0, max(vals) * 1.3), xlabel=f"kept trials with bottom ME (n={n})", title="Why rt_me is missing (first matching reason)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig4_funnel.png")
    plt.close(fig)


def fig_rules(k):
    cols = ["rt_me", "R0", "R1_k5", "R2_fixed", "R3"]
    labels = {"rt_me": "current rt_me", "R0": "R0 local baseline, from cue", "R1_k5": "R1 local baseline, from +30 ms",
              "R2": "R2 steepest rise", "R2_fixed": "R2 steepest rise, 30-500 ms",
              "R3": "R3 session z, no 30 ms run"}
    fig, ax = plt.subplots(2, 5, figsize=(16, 6))
    for a, c in zip(ax[0], cols):
        a.hist(k[c], bins=np.arange(0, .6, .01), color=ONSET_C, alpha=.8, lw=0, label="onset")
        a.hist(k.rt, bins=np.arange(0, .6, .01), histtype="step", color=LICK_C, lw=1, label="lick RT")
        a.set(title=f"{labels[c]}: {k[c].notna().mean():.0%} of kept", xlabel="s from go cue")
        a.legend(fontsize=6, frameon=False)
    for a, c in zip(ax[1], cols):
        rs = within_session_rho(k, c)
        a.hist(rs, bins=np.linspace(-1, 1, 41), color=ME_C, alpha=.7, lw=0, label="real")
        rn = within_session_rho(k, c + "_null", "rt_shuf")
        a.hist(rn, bins=np.linspace(-1, 1, 41), histtype="step", color=ONSET_C, lw=1,
               label="window from another trial's RT")
        a.axvline(0, color=CUE_C, lw=.6)
        a.set(xlabel="within-session Spearman (onset, lick RT)", ylabel="sessions",
              title=f"median {np.nanmedian(rs):.2f}, {len(rs)} sessions")
        a.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig5_rules.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
