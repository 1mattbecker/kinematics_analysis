"""M-16 cue_startle, step 1 (raw look): is the cue-aligned NE (and DA) response tied to the cue-evoked ME step?

Reads the per-session cache of ``m16_cue_startle_extract.py`` (run that first) and the S-4 trial table
(``trials.parquet``: flags ``kept`` / ``responded``, ``rt``; ``rt_me`` is not used). Writes figures and
tables to ``/root/capsule/scratch/dane/m16/`` and prints every number used in ``m16_cue_startle_raw.md``.

Per trial (bottom camera, 500 Hz, ``floor_sd``):
  ``me_pre``   mean ME -0.5..0 s from the cue
  ``me_post``  mean ME 10..40 ms after the cue
  ``step``     me_post - me_pre (floor_sd units); ``ratio`` me_post / me_pre
  ``me_lat``   first time after the cue that the 10 ms-smoothed ME stays above the trial's pre-cue median
               + 5 x the session's pre-cue noise for 10 ms (``s4_rtme_why`` rule R0), searched to +0.2 s
FIP (native df_fip samples, 20 Hz, z-scored as the grid): baseline = mean of the samples in -1..0 s
(``trial_table.BASELINE_PRECUE``); responses = mean of the samples in a window after the cue, minus baseline.
Cue-aligned FIP averages interpolate each trial's native samples (exact times from the cue) onto a
10 ms grid before averaging: the cue falls at a random phase of the 20 Hz frame clock, so the average
is sampled finer than 50 ms. (Until 2026-12-07 the samples were put in 10 ms bins, which averaged a
different fifth of the trials in each bin and drew a 50 ms sawtooth.)

Pooling: trials -> session mean -> site mean (FIP) -> animal mean -> mean +- SEM over animals.
Per-trial correlations: Spearman within session -> site mean -> animal mean -> Wilcoxon over animals.

Run: ``python docs/dane_ports/m16_cue_startle_raw.py`` (any directory).
"""
from __future__ import annotations

import glob
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)

ROOT = "/root/capsule/scratch/dane/m16"
CACHE = f"{ROOT}/cache"
TRIALS = "/root/capsule/scratch/dane/s4/trial_table/trials.parquet"
BIN = 0.01
BINS = np.arange(-1.0, 1.0, BIN) + BIN / 2          # native-FIP bin centres
LAG500 = np.arange(-500, 500) / 500
PRE_ME = (-0.5, 0.0)
POST_ME = (0.010, 0.040)
BASE_FIP = (-1.0, 0.0)
FIP_WINDOWS = {"0_0.1": (0.0, 0.1), "0.1_0.3": (0.1, 0.3), "0_0.3": (0.0, 0.3), "0.3_0.6": (0.3, 0.6),
               "0_0.5": (0.0, 0.5), "0.5_1": (0.5, 1.0)}
NOSTEP_RATIO = 1.1
REGION = {"PL": "NE", "latNAcc": "DA"}
COL = {"NE": "#0072B2", "DA": "#D55E00", "ME_bottom": "#333333", "ME_side": "#777777", "ME_whiskerpad": "#009E73"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.dpi": 150})


def region(ch):
    return "PL" if ch.startswith("PL") else ("latNAcc" if ch.startswith("latNAcc") else "medNAcc")


def r0_latency(me, base, noise, a=500, stop=600):
    """s4_rtme_why R0: 10 ms boxcar, above base + 5 noise for 5 samples (10 ms), searched [cue, cue + 0.2 s]."""
    out = np.full(len(me), np.nan)
    above = me[:, a:stop] > (base + 5 * noise)[:, None]
    run = uniform_filter1d(above.astype(float), 5, axis=1, origin=-2) > 0.999
    first = np.argmax(run, axis=1)
    hit = run[np.arange(len(me)), first]
    out[hit] = first[hit] / 500
    return out


def native_binned(T, V):
    """Trials x len(BINS): each trial's native 20 Hz samples linearly interpolated onto the 10 ms grid.

    Binning the native samples instead (one sample per trial in every fifth bin) averages a different
    fifth of the trials in each bin, which repeats every 50 ms as a sawtooth (worst in small groups).
    df_fip is low-passed at 3 Hz, so interpolating between its 50 ms samples adds nothing it lacks.
    """
    out = np.full((len(T), len(BINS)), np.nan, np.float32)
    for j in range(len(T)):
        ok = np.isfinite(T[j]) & np.isfinite(V[j])
        if ok.sum() > 1:
            out[j] = np.interp(BINS, T[j, ok], V[j, ok], left=np.nan, right=np.nan)
    return out


def win_mean(T, V, a, b):
    m = np.isfinite(T) & (T >= a) & (T < b)
    return np.where(m.any(1), np.nansum(np.where(m, V, 0), 1) / np.maximum(m.sum(1), 1), np.nan)


# --------------------------------------------------------------------------------------
def session(f, tr):
    """Per-trial scalars and per-condition mean traces of one session."""
    d = np.load(f)
    ses = os.path.basename(f)[:-4]
    subj = ses.split("_")[0]
    t = pd.DataFrame(dict(trial=d["trial"]))
    t = t.merge(tr, on="trial", how="left", validate="1:1")
    assert np.allclose(t.go_cue, d["go_cue"])
    t.insert(0, "ses", ses); t.insert(1, "subj", subj)
    me = d["me_bottom"].astype(np.float32)
    pre = me[:, 250:500]
    t["me_pre"] = np.nanmean(pre, 1)
    t["me_post"] = np.nanmean(me[:, 505:520], 1)
    t["step"] = t.me_post - t.me_pre
    t["ratio"] = t.me_post / t.me_pre
    sm = uniform_filter1d(np.nan_to_num(me), 5, axis=1)
    base = np.median(sm[:, 250:500], 1)
    noise = np.nanmedian(1.4826 * np.median(np.abs(sm[:, 250:500] - base[:, None]), 1))
    t["me_lat"] = r0_latency(sm, base, noise)
    t["noresp"] = ~t.responded
    t["still"] = t.me_pre <= t.me_pre.median()      # below the session median of pre-cue ME (all trials)
    k = t.kept.to_numpy()

    # within-session splits
    t["step_t"] = np.nan
    t.loc[k, "step_t"] = pd.qcut(t.loc[k, "step"].rank(method="first"), 3, labels=False).to_numpy() + 1
    t["rt_t"] = np.nan
    t.loc[k, "rt_t"] = pd.qcut(t.loc[k, "rt"].rank(method="first"), 3, labels=False).to_numpy() + 1
    t["lat_t"] = np.nan
    kl = k & t.me_lat.notna().to_numpy()
    if kl.sum() >= 30:
        t.loc[kl, "lat_t"] = pd.qcut(t.loc[kl, "me_lat"].rank(method="first"), 3, labels=False).to_numpy() + 1
    nr = t.noresp.to_numpy()
    t["step_nr"] = np.nan
    if nr.sum() >= 4:
        t.loc[nr, "step_nr"] = (t.loc[nr, "step"] > t.loc[nr, "step"].median()).astype(int).to_numpy() + 1
    conds = {
        "kept": k, "noresp": nr,
        "step1": t.step_t.eq(1).to_numpy(), "step2": t.step_t.eq(2).to_numpy(), "step3": t.step_t.eq(3).to_numpy(),
        "rt1": t.rt_t.eq(1).to_numpy(), "rt3": t.rt_t.eq(3).to_numpy(),
        "lat1": t.lat_t.eq(1).to_numpy(), "lat3": t.lat_t.eq(3).to_numpy(),
        "nostep": k & (t.ratio <= NOSTEP_RATIO).to_numpy(), "bigstep": k & (t.ratio > 2).to_numpy(),
        "nr_small": t.step_nr.eq(1).to_numpy(), "nr_large": t.step_nr.eq(2).to_numpy(),
        "nr_nostep": nr & (t.ratio <= NOSTEP_RATIO).to_numpy(),
        "still_nostep": k & t.still.to_numpy() & (t.ratio <= NOSTEP_RATIO).to_numpy(),
        "still_bigstep": k & t.still.to_numpy() & (t.ratio > 2).to_numpy(),
        "nr_still_nostep": nr & t.still.to_numpy() & (t.ratio <= NOSTEP_RATIO).to_numpy(),
        "nr_still_step": nr & t.still.to_numpy() & (t.ratio > 2).to_numpy(),
    }
    traces = []

    def add(sig, site, arr, cond_masks):
        for c, m in cond_masks.items():
            if m.sum() == 0:
                continue
            traces.append(dict(ses=ses, subj=subj, signal=sig, site=site, cond=c, n=int(m.sum()),
                               trace=np.nanmean(arr[m], 0)))

    for name in d["me_traces"]:
        x = d[f"me_{name}"].astype(np.float32)
        if x.shape[1] != 1000:
            continue
        add(f"ME_{name}", f"ME_{name}", x, conds)
    rhos = []
    for ch in d["channels"]:
        reg = region(str(ch))
        if reg not in REGION:
            continue
        sig, site = REGION[reg], f"{subj}|{ch}"
        T, V = d[f"fip_{ch}_t"], d[f"fip_{ch}_v"]
        b = win_mean(T, V, *BASE_FIP)
        Vb = V - b[:, None]
        add(sig, site, native_binned(T, Vb), conds)
        add(sig + "_grid", site, d[f"fip_{ch}_grid"] - b[:, None], conds)
        for w, (a, e) in FIP_WINDOWS.items():
            t[f"{sig}|{site}|{w}"] = win_mean(T, Vb, a, e)
        t[f"{sig}|{site}|base"] = b
        t[f"{sig}|{site}|raw_0_0.5"] = win_mean(T, V, 0.0, 0.5)      # not baseline-subtracted
    # phase of the cue on the FIP frame clock
    ch0 = d["channels"][0]
    T0 = d[f"fip_{ch0}_t"]
    first_pos = np.where(T0 >= 0, T0, np.inf).min(1)
    t["fip_phase"] = first_pos
    return t, traces


def load():
    tr_all = pd.read_parquet(TRIALS)
    tr_by = {s: g.drop(columns=["subject", "ses_idx"]) for s, g in tr_all.groupby("ses_idx")}
    T, TR = [], []
    for f in sorted(glob.glob(f"{CACHE}/*.npz")):
        ses = os.path.basename(f)[:-4]
        t, traces = session(f, tr_by[ses])
        T.append(t); TR += traces
    return T, pd.DataFrame(TR)


# --------------------------------------------------------------------------------------
# pooling
# --------------------------------------------------------------------------------------
def animal_traces(TR, signal, cond, min_n=1):
    g = TR[(TR.signal == signal) & (TR.cond == cond) & (TR.n >= min_n)]
    if g.empty:
        return np.empty((0, 0)), []
    site = g.groupby(["subj", "site"]).trace.apply(lambda s: np.nanmean(np.vstack(s), 0))
    an = site.groupby(level=0).apply(lambda s: np.nanmean(np.vstack(s), 0))
    return np.vstack(an.to_numpy()), list(an.index)


def msem(A):
    n = np.sum(np.isfinite(A), 0)
    return np.nanmean(A, 0), np.nanstd(A, 0, ddof=1) / np.sqrt(n)


def lags_of(signal):
    if signal.startswith("ME"):
        return LAG500
    if signal.endswith("_grid"):
        return np.arange(-20, 21) / 20
    return BINS


def plot_band(ax, x, A, color, label, ls="-"):
    if len(A) == 0:
        return
    m, s = msem(A)
    ax.plot(x, m, color=color, lw=1, ls=ls, label=f"{label} (n={len(A)})")
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, lw=0)


def site_rho(T, sig, w, x="step", subset=None, min_n=20, method="spearman"):
    """Within-session Spearman of ``x`` with the FIP response; session -> site -> animal."""
    rows = []
    for t in T:
        cols = [c for c in t.columns if c.startswith(f"{sig}|") and c.endswith(f"|{w}")]
        tt = t if subset is None else t[subset(t)]
        for c in cols:
            g = tt[[x, c]].dropna()
            if len(g) >= min_n:
                rows.append(dict(ses=t.ses.iloc[0], subj=t.subj.iloc[0], site=c.split("|")[1] + "|" + c.split("|")[2],
                                 n=len(g), rho=spearmanr(g[x], g[c])[0]))
    r = pd.DataFrame(rows)
    if r.empty:
        return r, pd.Series(dtype=float)
    an = r.groupby(["subj", "site"]).rho.mean().groupby(level=0).mean()
    return r, an


def wil(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    return wilcoxon(x).pvalue


def half_max_latency(x, m, t0=0.0, t1=1.0):
    sel = (x >= t0) & (x <= t1)
    xs, ms = x[sel], m[sel]
    if not np.isfinite(ms).any():
        return np.nan, np.nan, np.nan
    ip = np.nanargmax(ms)
    pk = ms[ip]
    above = np.flatnonzero(ms[:ip + 1] >= pk / 2)
    return (xs[above[0]] if len(above) else np.nan), xs[ip], pk


# --------------------------------------------------------------------------------------
def main():
    T, TR = load()
    A = pd.concat([t[["ses", "subj", "trial", "kept", "responded", "noresp", "rt", "me_pre", "me_post", "step",
                      "ratio", "me_lat", "fip_phase"]] for t in T], ignore_index=True)
    print("== n ==")
    print(f"sessions read (site rule with bottom ME): {A.ses.nunique()}, mice {A.subj.nunique()}, trials {len(A)}")
    print(f"kept {A.kept.sum()}, responded not kept {(A.responded & ~A.kept).sum()}, no response {A.noresp.sum()}")
    sites = TR[~TR.signal.str.startswith("ME")].groupby("signal").agg(sites=("site", "nunique"), mice=("subj", "nunique"),
                                                                       sessions=("ses", "nunique"))
    print(sites)
    for sig in ("NE", "DA"):
        ses = TR[(TR.signal == sig) & (TR.cond == "kept")].ses.unique()
        a = A[A.ses.isin(ses)]
        print(f"{sig}: sessions {len(ses)}, kept trials {a.kept.sum()}, no-response {a.noresp.sum()}")
    for s in ("ME_side", "ME_whiskerpad"):
        g = TR[(TR.signal == s) & (TR.cond == "kept")]
        print(f"{s}: sessions {g.ses.nunique()}, mice {g.subj.nunique()}")
    nr_per = A.groupby("ses").noresp.sum()
    print(f"no-response trials per session: median {nr_per.median():.0f}, IQR {nr_per.quantile(.25):.0f}-"
          f"{nr_per.quantile(.75):.0f}; sessions with >= 10: {(nr_per >= 10).sum()}")
    k = A[A.kept]
    print(f"\nRT kept: median {k.rt.median():.3f}, quartiles {k.rt.quantile(.25):.3f} / {k.rt.quantile(.75):.3f}; "
          f"share RT < 0.1 s {np.mean(k.rt < 0.1):.3f}, < 0.3 s {np.mean(k.rt < 0.3):.3f}, > 0.5 s {np.mean(k.rt > 0.5):.3f}")
    ph = A.fip_phase.dropna()
    print(f"FIP: native rate 20 Hz (df_fip dt 50.016 ms); first sample after the cue at {ph[np.isfinite(ph)].min()*1e3:.1f}-{ph[np.isfinite(ph)].max()*1e3:.1f} ms, "
          f"phase quartiles {np.percentile(ph, [25, 50, 75]) * 1e3} ms (uniform 0-50 ms would be 12.5/25/37.5)")
    print("\n== ME step per trial ==")
    for lab, a in (("kept", A[A.kept]), ("no response", A[A.noresp])):
        print(f"{lab}: me_pre median {a.me_pre.median():.2f}, me_post {a.me_post.median():.2f}, step {a.step.median():.2f} "
              f"(IQR {a.step.quantile(.25):.2f}-{a.step.quantile(.75):.2f}); ratio median {a.ratio.median():.2f}, "
              f"> 1.5 on {np.mean(a.ratio > 1.5):.3f}, <= {NOSTEP_RATIO} on {np.mean(a.ratio <= NOSTEP_RATIO):.3f}; "
              f"R0 latency found {a.me_lat.notna().mean():.3f}, median {a.me_lat.median()*1e3:.0f} ms")
    rr = [spearmanr(g.step, g.rt, nan_policy="omit")[0] for _, g in A[A.kept].groupby("ses") if len(g) > 20]
    print(f"within-session Spearman step vs RT (kept): median {np.median(rr):.3f} over {len(rr)} sessions")
    rr = [spearmanr(g.me_pre, g.step)[0] for _, g in A[A.kept].groupby("ses") if len(g) > 20]
    print(f"within-session Spearman me_pre vs step (kept): median {np.median(rr):.3f}")

    # ---------------- figure 1: cue-aligned traces --------------
    os.makedirs(ROOT, exist_ok=True)
    sigs = ["ME_bottom", "ME_side", "ME_whiskerpad", "NE", "DA"]
    splits = [("responded vs no response", [("kept", "kept (responded)", "-"), ("noresp", "no response", "--")]),
              ("ME step terciles (kept, within session)", [("step1", "small step", ":"), ("step2", "middle", "--"),
                                                           ("step3", "large step", "-")]),
              ("lick RT terciles (kept, within session)", [("rt1", "fast", "-"), ("rt3", "slow", "--")]),
              ("ME step absent (kept)", [("nostep", f"ratio <= {NOSTEP_RATIO}", "--"), ("bigstep", "ratio > 2", "-")]),
              ("still before cue: step absent vs large", [("still_nostep", f"kept, ratio <= {NOSTEP_RATIO}", "--"),
                                                          ("still_bigstep", "kept, ratio > 2", "-"),
                                                          ("nr_still_nostep", f"no resp, ratio <= {NOSTEP_RATIO}", ":"),
                                                          ("nr_still_step", "no resp, ratio > 2", "-.")])]
    for xlim, tag in (((-1, 1), "full"), ((-0.2, 0.6), "zoom")):
        fig, axs = plt.subplots(len(sigs), len(splits), figsize=(3.2 * len(splits), 1.8 * len(sigs)), sharex=True)
        for j, (title, conds) in enumerate(splits):
            for i, s in enumerate(sigs):
                ax = axs[i, j]
                for c, lab, ls in conds:
                    Am, _ = animal_traces(TR, s, c)
                    plot_band(ax, lags_of(s), Am, COL[s], lab, ls)
                ax.axvline(0, color="#999999", lw=0.5)
                if j == 2:
                    for q, ls in ((1, "-"), (3, "--")):
                        ax.axvline(pd.concat([t[t.rt_t == q].rt for t in T]).median(), color="#0072B2",
                                   lw=0.5, ls=ls)
                if j == 0:
                    ax.axvline(A[A.kept].rt.median(), color="#0072B2", lw=0.5)
                if i == 0:
                    ax.set_title(title, fontsize=8)
                if j == 0:
                    ax.set_ylabel(s.replace("_", " ") + ("\n(floor_sd)" if s.startswith("ME") else "\n(z, -1..0 s bs)"))
                ax.set_xlim(*xlim)
                ax.legend(fontsize=6, frameon=False)
        for ax in axs[-1]:
            ax.set_xlabel("s from go cue")
        fig.suptitle("Cue-aligned traces; mean +- SEM over animals (FIP: native samples interpolated to 10 ms)", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{ROOT}/fig1_cue_aligned_{tag}.png")
        plt.close(fig)

    # grid vs native for NE / DA
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.4))
    for ax, s in zip(axs, ("NE", "DA")):
        for c, ls in (("kept", "-"), ("noresp", "--")):
            Am, _ = animal_traces(TR, s, c)
            plot_band(ax, BINS, Am, COL[s], f"{c}, native, interpolated to 10 ms", ls)
            Ag, _ = animal_traces(TR, s + "_grid", c)
            m, _ = msem(Ag)
            ax.plot(np.arange(-20, 21) / 20, m, "o", ms=2, color="k", label=f"{c}, 20 Hz grid" if ls == "-" else None)
        ax.set_xlim(-0.3, 1); ax.axvline(0, color="#999999", lw=0.5); ax.set_title(s); ax.legend(fontsize=6, frameon=False)
        ax.set_xlabel("s from go cue")
    fig.tight_layout(); fig.savefig(f"{ROOT}/fig1b_native_vs_grid.png"); plt.close(fig)

    # ---------------- latencies (Q3) --------------
    print("\n== latencies from the animal-mean traces (half max of the peak in 0..1 s; peak time) ==")
    lat_rows = []
    for s in sigs:
        for c in ("kept", "noresp", "rt1", "rt3", "step1", "step3", "lat1", "lat3"):
            Am, subs = animal_traces(TR, s, c)
            x = lags_of(s)
            for a, row in zip(subs, Am):
                if s.startswith("ME"):
                    b = np.nanmean(row[(x >= -0.5) & (x < 0)])
                    row = row - b
                hm, pk_t, pk = half_max_latency(x, row, 0.0, 1.0)
                lat_rows.append(dict(signal=s, cond=c, subj=a, half_max=hm, peak_t=pk_t, peak=pk))
    L = pd.DataFrame(lat_rows)
    L.to_csv(f"{ROOT}/latencies_per_animal.csv", index=False)
    summ = L.groupby(["signal", "cond"]).agg(n=("subj", "size"), half_max_med=("half_max", "median"),
                                             peak_t_med=("peak_t", "median"), peak_med=("peak", "median"))
    print(summ.round(3).to_string())
    for s in ("NE", "DA"):
        for c1, c2 in (("rt1", "rt3"), ("lat1", "lat3"), ("step1", "step3")):
            p = L[(L.signal == s) & L.cond.isin([c1, c2])].pivot(index="subj", columns="cond", values="half_max").dropna()
            q = L[(L.signal == s) & L.cond.isin([c1, c2])].pivot(index="subj", columns="cond", values="peak_t").dropna()
            print(f"{s} {c1} vs {c2}: half-max diff median {np.median(p[c2]-p[c1])*1e3:.0f} ms (p={wil(p[c2]-p[c1]):.3g}, "
                  f"n={len(p)}); peak-time diff median {np.median(q[c2]-q[c1])*1e3:.0f} ms (p={wil(q[c2]-q[c1]):.3g})")
    k = A[A.kept]
    print("ME R0 latency terciles (kept): medians "
          + ", ".join(f"{g}: {k[k.ses.isin(TR.ses)].me_lat.quantile(q)*1e3:.0f} ms" for g, q in (("1/6", 1/6), ("1/2", .5), ("5/6", 5/6))))
    print("lick RT tercile medians (kept): fast {:.3f}, slow {:.3f}".format(
        pd.concat([t[t.rt_t == 1].rt for t in T]).median(), pd.concat([t[t.rt_t == 3].rt for t in T]).median()))

    # normalized overlay figure
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.6))
    for ax, c, title in zip(axs, ("kept", "noresp", None), ("kept", "no response", "NE by ME-onset latency tercile")):
        if c is None:
            for cc, ls in (("lat1", "-"), ("lat3", "--")):
                for s in ("ME_bottom", "NE", "DA"):
                    Am, _ = animal_traces(TR, s, cc)
                    m, _ = msem(Am); x = lags_of(s)
                    if s.startswith("ME"):
                        m = m - np.nanmean(m[(x >= -0.5) & (x < 0)])
                    ax.plot(x, m / np.nanmax(m[(x >= 0) & (x <= 1)]), color=COL[s], ls=ls, lw=1,
                            label=f"{s} {'early' if cc == 'lat1' else 'late'} ME onset")
        else:
            for s in ("ME_bottom", "ME_whiskerpad", "NE", "DA"):
                Am, _ = animal_traces(TR, s, c)
                m, _ = msem(Am); x = lags_of(s)
                if s.startswith("ME"):
                    m = m - np.nanmean(m[(x >= -0.5) & (x < 0)])
                ax.plot(x, m / np.nanmax(m[(x >= 0) & (x <= 1)]), color=COL[s], lw=1, label=s)
        ax.set_xlim(-0.2, 1); ax.axvline(0, color="#999999", lw=0.5); ax.axhline(0, color="#cccccc", lw=0.5)
        ax.set_title(title, fontsize=8); ax.set_xlabel("s from go cue"); ax.legend(fontsize=6, frameon=False)
    axs[0].set_ylabel("animal mean / its peak in 0..1 s")
    fig.tight_layout(); fig.savefig(f"{ROOT}/fig3_timing_normalized.png"); plt.close(fig)

    # ---------------- correlations (Q2) --------------
    print("\n== per-trial: ME step vs FIP response; within-session Spearman -> site -> animal; Wilcoxon over animals ==")
    rows = []
    subsets = {
        "kept": (lambda t: t.kept, 20),
        "kept, RT > 0.3 s": (lambda t: t.kept & (t.rt > 0.3), 15),
        "no response": (lambda t: t.noresp, 10),
        "kept, still before cue": (lambda t: t.kept & t.still, 20),
        "kept, still, RT > 0.3 s": (lambda t: t.kept & t.still & (t.rt > 0.3), 10),
        "no response, still before cue": (lambda t: t.noresp & t.still, 8),
    }
    for sig in ("NE", "DA"):
        for w in FIP_WINDOWS:
            for lab, (fn, mn) in subsets.items():
                for x in ("step", "me_post", "ratio", "me_pre"):
                    r, an = site_rho(T, sig, w, x=x, subset=fn, min_n=mn)
                    if r.empty:
                        continue
                    rows.append(dict(signal=sig, window=w, subset=lab, x=x, sessions=len(r), sites=r.site.nunique(),
                                     mice=len(an), trials=int(r.n.sum()), rho_ses_median=r.rho.median(),
                                     rho_animal_mean=an.mean(), rho_animal_median=an.median(), p=wil(an.to_numpy())))
    R = pd.DataFrame(rows)
    R.to_csv(f"{ROOT}/step_vs_response_rho.csv", index=False)
    with pd.option_context("display.width", 200):
        print(R[R.x == "step"].round(3).to_string(index=False))
        print(R[(R.x != "step") & R.window.isin(["0_0.3", "0_0.5"])].round(3).to_string(index=False))
    print("\n-- pre-cue ME vs FIP baseline (-1..0 s) and vs the raw (not baseline-subtracted) 0..0.5 s level --")
    rows2 = []
    for sig in ("NE", "DA"):
        for w in ("base", "raw_0_0.5"):
            for lab in ("kept", "no response"):
                for x in ("me_pre", "me_post", "step"):
                    r, an = site_rho(T, sig, w, x=x, subset=subsets[lab][0], min_n=subsets[lab][1])
                    rows2.append(dict(signal=sig, y=w, subset=lab, x=x, sessions=len(r), mice=len(an),
                                      rho_animal_mean=an.mean(), p=wil(an.to_numpy())))
    R2 = pd.DataFrame(rows2)
    print(R2.round(3).to_string(index=False))
    R2.to_csv(f"{ROOT}/pre_me_vs_baseline_rho.csv", index=False)
    still = pd.concat([t[["me_pre", "me_post", "step", "ratio", "kept", "noresp", "still"]] for t in T])
    for lab, m in (("kept", still.kept), ("no response", still.noresp)):
        a = still[m & still.still]
        print(f"still-before-cue {lab}: n {len(a)}, me_pre median {a.me_pre.median():.2f}, step median {a.step.median():.2f}, "
              f"ratio <= {NOSTEP_RATIO} on {np.mean(a.ratio <= NOSTEP_RATIO):.3f}")

    # response size by step group (animal means)
    print("\n== FIP response by ME-step group (animal means of session means; z) ==")
    grp_rows = []
    for sig in ("NE", "DA"):
        for w in ("0_0.3", "0_0.5", "0.3_0.6"):
            for t in T:
                cols = [c for c in t.columns if c.startswith(f"{sig}|") and c.endswith(f"|{w}")]
                for c in cols:
                    site = "|".join(c.split("|")[1:3])
                    for g, m in (("kept step T1", t.step_t == 1), ("kept step T2", t.step_t == 2),
                                 ("kept step T3", t.step_t == 3), (f"kept ratio <= {NOSTEP_RATIO}", t.kept & (t.ratio <= NOSTEP_RATIO)),
                                 ("no resp small step", t.step_nr == 1), ("no resp large step", t.step_nr == 2),
                                 (f"no resp ratio <= {NOSTEP_RATIO}", t.noresp & (t.ratio <= NOSTEP_RATIO)),
                                 ("no resp", t.noresp),
                                 (f"kept still ratio <= {NOSTEP_RATIO}", t.kept & t.still & (t.ratio <= NOSTEP_RATIO)),
                                 ("kept still ratio > 2", t.kept & t.still & (t.ratio > 2)),
                                 (f"no resp still ratio <= {NOSTEP_RATIO}", t.noresp & t.still & (t.ratio <= NOSTEP_RATIO)),
                                 ("no resp still ratio > 2", t.noresp & t.still & (t.ratio > 2))):
                        v = t.loc[m, c].dropna()
                        if len(v):
                            grp_rows.append(dict(signal=sig, window=w, group=g, subj=t.subj.iloc[0], site=site,
                                                 ses=t.ses.iloc[0], n=len(v), mean=v.mean()))
    G = pd.DataFrame(grp_rows)
    Ga = G.groupby(["signal", "window", "group", "subj", "site"])["mean"].mean().groupby(
        ["signal", "window", "group", "subj"]).mean().reset_index()
    Gs = Ga.groupby(["signal", "window", "group"])["mean"].agg(["size", "mean", "sem"])
    Gs["p_vs0"] = Ga.groupby(["signal", "window", "group"])["mean"].apply(lambda v: wil(v.to_numpy()))
    Gs["trials"] = G.groupby(["signal", "window", "group"]).n.sum()
    print(Gs.round(3).to_string())
    Gs.to_csv(f"{ROOT}/response_by_step_group.csv")
    for sig in ("NE", "DA"):
        for w in ("0_0.3", "0_0.5"):
            p = Ga[(Ga.signal == sig) & (Ga.window == w)].pivot(index="subj", columns="group", values="mean")
            for a, b in (("kept step T3", "kept step T1"), ("no resp large step", "no resp small step"),
                         ("kept still ratio > 2", f"kept still ratio <= {NOSTEP_RATIO}"),
                         ("no resp still ratio > 2", f"no resp still ratio <= {NOSTEP_RATIO}")):
                d = (p[a] - p[b]).dropna()
                print(f"{sig} {w}: {a} - {b} = {d.mean():.3f} +- {d.sem():.3f} (n={len(d)}, p={wil(d.to_numpy()):.3g})")

    # figure 2: rho per animal
    W = "0_0.3"
    XS = (("step", COL["ME_bottom"]), ("me_pre", "#999999"), ("me_post", "#009E73"))
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.2), sharey=True)
    for ax, sig in zip(axs, ("NE", "DA")):
        ticks, labels = [], []
        for i, lab in enumerate(subsets):
            for j, (x, c) in enumerate(XS):
                r, an = site_rho(T, sig, W, x=x, subset=subsets[lab][0], min_n=subsets[lab][1])
                xx = i * 4 + j
                ax.scatter(np.full(len(an), xx) + np.random.default_rng(0).uniform(-.15, .15, len(an)), an, s=8, color=c,
                           label=x if i == 0 else None)
                ax.plot([xx - .3, xx + .3], [an.mean()] * 2, color="k", lw=1)
                ax.text(xx, 0.5, f"{wil(an.to_numpy()):.2g}", ha="center", fontsize=5.5)
            ticks.append(i * 4 + 1); labels.append(lab.replace(", ", ",\n"))
        ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=6)
        ax.axhline(0, color="#cccccc", lw=0.5); ax.set_ylim(-0.45, 0.55)
        ax.set_title(f"{sig} response {W} s (z, -1..0 s baseline) vs bottom ME; per animal, Wilcoxon p above", fontsize=8)
        ax.set_ylabel("Spearman rho\n(session -> site -> animal)")
        ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{ROOT}/fig2_step_vs_response_rho.png"); plt.close(fig)

    # figure 2b: response by group, per animal
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.8))
    groups = ["kept step T1", "kept step T2", "kept step T3", f"kept ratio <= {NOSTEP_RATIO}",
              "no resp small step", "no resp large step", f"no resp ratio <= {NOSTEP_RATIO}"]
    for ax, sig in zip(axs, ("NE", "DA")):
        p = Ga[(Ga.signal == sig) & (Ga.window == W)].pivot(index="subj", columns="group", values="mean")[groups]
        for _, row in p.iterrows():
            ax.plot(range(3), row.iloc[:3], color="#cccccc", lw=0.6)
            ax.plot(range(4, 6), row.iloc[4:6], color="#cccccc", lw=0.6)
        for i, g in enumerate(groups):
            xx = i if i < 4 else i + 0.5 if i < 6 else 7
            xx = [0, 1, 2, 3, 4, 5, 6.2][i]
            ax.scatter(np.full(p[g].notna().sum(), xx), p[g].dropna(), s=8, color=COL[sig])
            ax.plot([xx - .3, xx + .3], [p[g].mean()] * 2, color="k")
        ax.set_xticks([0, 1, 2, 3, 4, 5, 6.2]); ax.set_xticklabels(
            ["T1", "T2", "T3", "no\nstep", "nr\nsmall", "nr\nlarge", "nr no\nstep"], fontsize=6)
        ax.axhline(0, color="#cccccc", lw=0.5); ax.set_title(f"{sig} response {W} s (z, bs) by ME step (per animal)")
    fig.tight_layout(); fig.savefig(f"{ROOT}/fig2b_response_by_step_group.png"); plt.close(fig)

    A.to_parquet(f"{ROOT}/trial_scalars.parquet")


if __name__ == "__main__":
    main()
