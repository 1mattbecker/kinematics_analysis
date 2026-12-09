"""M-7 step 3b, raw first: inter-lick intervals (ILI) of the lick times S-4 uses.

S-4 reads ``df_events.parquet`` rows ``left_lick_time`` / ``right_lick_time`` of every session in
DANE_bilateral (``shared.fip_sessions``). Here: the ILI distribution pooled and per mouse, on the
same spout (consecutive licks of one spout) and across spouts (consecutive licks of both spouts
merged, split into same-spout and switch pairs), log x and a 0-200 ms zoom; the fraction of ILIs
below 20/30/40/50 ms. Every lick of the session counts (also before the first and after the last
trial), as S-4 keeps them all before cutting per trial.

Run from ``code/dane``:  python ../../docs/dane_ports/m7_step3b_ili.py [OUT_DIR]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = "/root/capsule/data/DANE_bilateral"
TABLE = "/root/capsule/scratch/dane/s4/trial_table"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/m7/step3b"
os.makedirs(OUT, exist_ok=True)
THR = (0.020, 0.030, 0.040, 0.050)
SPOUT_COLOR = {"left": "#0072B2", "right": "#D55E00", "switch": "#009E73", "merged": "k"}


def ilis():
    cache = f"{OUT}/ili.parquet"
    if os.path.exists(cache):
        return pd.read_parquet(cache), pd.read_csv(f"{OUT}/licks_per_session.csv")
    ses = pd.read_parquet(f"{TABLE}/trials.parquet", columns=["subject", "ses_idx"]).drop_duplicates("ses_idx")
    rows, nl = [], []
    for subj, s in zip(ses.subject, ses.ses_idx):
        e = pd.read_parquet(f"{DATA}/{subj}/{s}/df_events.parquet", columns=["timestamps", "event"])
        e = e[e.event.isin(["left_lick_time", "right_lick_time"])].sort_values("timestamps", kind="stable")
        side = e.event.str.replace("_lick_time", "").to_numpy()
        t = e.timestamps.to_numpy(float)
        nl.append(dict(subject=subj, ses_idx=s, licks=len(t), left=int((side == "left").sum()),
                       right=int((side == "right").sum())))
        # merged stream: every consecutive pair, labelled by its spout or "switch"
        d = np.diff(t)
        kind = np.where(side[1:] == side[:-1], side[1:], "switch")
        rows.append(pd.DataFrame(dict(subject=subj, ses_idx=s, stream="merged", kind=kind, ili=d)))
        # per spout: consecutive licks of one spout (licks on the other spout in between ignored)
        for sp in ("left", "right"):
            ts = t[side == sp]
            rows.append(pd.DataFrame(dict(subject=subj, ses_idx=s, stream="spout", kind=sp, ili=np.diff(ts))))
    df = pd.concat(rows, ignore_index=True)
    nl = pd.DataFrame(nl)
    df.to_parquet(cache)
    nl.to_csv(f"{OUT}/licks_per_session.csv", index=False)
    return df, nl


def frac_table(df):
    out = []
    groups = {"same spout (per-spout stream)": df[df.stream == "spout"],
              "merged, any pair": df[df.stream == "merged"],
              "merged, same-spout pairs": df[(df.stream == "merged") & (df.kind != "switch")],
              "merged, switch pairs": df[(df.stream == "merged") & (df.kind == "switch")]}
    for name, g in groups.items():
        r = dict(ilis=name, n=len(g), exact_zero=int((g.ili <= 0).sum()))
        for th in THR:
            r[f"<{int(th * 1e3)} ms"] = (g.ili < th).mean()
        out.append(r)
    return pd.DataFrame(out)


def per_mouse(df):
    g = df[df.stream == "merged"]
    rows = []
    for subj, h in g.groupby("subject"):
        r = dict(subject=subj, ilis=len(h), median_ms=1e3 * h.ili[h.ili < 0.5].median())
        for th in THR:
            r[f"<{int(th * 1e3)} ms"] = (h.ili < th).mean()
        sw = h[h.kind == "switch"]
        r["switch <40 ms"] = (sw.ili < 0.04).mean()
        same = df[(df.stream == "spout") & (df.subject == subj)]
        r["same spout <40 ms"] = (same.ili < 0.04).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig_pooled(df, path):
    logbins = np.logspace(-4, 1, 121)
    zbins = np.arange(0, 0.2005, 0.002)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    sel = {"left": df[(df.stream == "spout") & (df.kind == "left")].ili,
           "right": df[(df.stream == "spout") & (df.kind == "right")].ili,
           "switch": df[(df.stream == "merged") & (df.kind == "switch")].ili,
           "merged": df[df.stream == "merged"].ili}
    lab = {"left": "left spout (per-spout stream)", "right": "right spout (per-spout stream)",
           "switch": "switch pairs (merged stream)", "merged": "all pairs, both spouts merged"}
    for k, v in sel.items():
        v = v[v > 0]
        axes[0, 0].hist(v, bins=logbins, histtype="step", lw=1.5, color=SPOUT_COLOR[k],
                        label=f"{lab[k]} (n={len(v):,})")
        axes[0, 1].hist(v[v < 0.2], bins=zbins, histtype="step", lw=1.5, color=SPOUT_COLOR[k], label=lab[k])
        axes[1, 0].hist(v, bins=logbins, histtype="step", lw=1.5, color=SPOUT_COLOR[k], density=True)
        axes[1, 1].hist(v[v < 0.2], bins=zbins, histtype="step", lw=1.5, color=SPOUT_COLOR[k])
    axes[0, 0].set_xscale("log")
    axes[1, 0].set_xscale("log")
    axes[1, 1].set_yscale("log")
    for ax in axes.flat:
        for th in (0.03, 0.04):
            ax.axvline(th, color="0.5", ls="--", lw=.8)
        _style(ax)
    axes[0, 0].set_title("ILI, log x (counts)", fontsize=10)
    axes[0, 1].set_title("ILI 0-200 ms, 2 ms bins (counts)", fontsize=10)
    axes[1, 0].set_title("ILI, log x (density per stream)", fontsize=10)
    axes[1, 1].set_title("ILI 0-200 ms, log y (counts)", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("inter-lick interval (s)")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left")
    n_m, n_s = df.subject.nunique(), df.ses_idx.nunique()
    fig.suptitle(f"Inter-lick intervals of S-4's lick times (df_events), {n_m} mice, {n_s} sessions; "
                 "dashed 30 and 40 ms; exact-zero ILIs not on log axes", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_mice(df, path, zoom=False):
    subs = sorted(df.subject.unique())
    nc = 5
    nr = int(np.ceil(len(subs) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.5 * nr), squeeze=False)
    bins = np.arange(0, 0.2005, 0.002) if zoom else np.logspace(-4, 1, 101)
    for ax, s in zip(axes.flat, subs):
        h = df[df.subject == s]
        for k, v in (("left", h[(h.stream == "spout") & (h.kind == "left")].ili),
                     ("right", h[(h.stream == "spout") & (h.kind == "right")].ili),
                     ("switch", h[(h.stream == "merged") & (h.kind == "switch")].ili)):
            v = v[v > 0]
            if zoom:
                v = v[v < 0.2]
            ax.hist(v, bins=bins, histtype="step", lw=1.2, color=SPOUT_COLOR[k], label=k)
        if not zoom:
            ax.set_xscale("log")
        else:
            ax.set_yscale("log")
        for th in (0.03, 0.04):
            ax.axvline(th, color="0.5", ls="--", lw=.7)
        m = h[h.stream == "merged"]
        ax.set_title(f"{s} ({h.ses_idx.nunique()} ses); merged <30/40 ms: "
                     f"{100 * (m.ili < .03).mean():.2f}/{100 * (m.ili < .04).mean():.2f}%", fontsize=7.5)
        _style(ax)
    for ax in axes.flat[len(subs):]:
        ax.set_visible(False)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.supxlabel("inter-lick interval (s)" + (" (0-200 ms, 2 ms bins, log y)" if zoom else " (log)"), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    df, nl = ilis()
    pd.set_option("display.width", 200)
    print(f"sessions {nl.ses_idx.nunique()}, mice {nl.subject.nunique()}, licks {nl.licks.sum():,} "
          f"(left {nl.left.sum():,}, right {nl.right.sum():,})")
    ft = frac_table(df)
    ft.to_csv(f"{OUT}/ili_fractions.csv", index=False)
    print(ft.to_string(index=False, float_format=lambda v: f"{100 * v:.3f}%" if v < 1 else f"{v:.0f}"))
    pm = per_mouse(df)
    pm.to_csv(f"{OUT}/ili_fractions_per_mouse.csv", index=False)
    print(pm.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    edges = np.arange(0, 0.1005, 0.005)
    lab = [f"{int(round(a * 1e3))}-{int(round(b * 1e3))}" for a, b in zip(edges[:-1], edges[1:])]
    tab = {}
    for name, v in (("same spout", df[df.stream == "spout"].ili),
                    ("merged", df[df.stream == "merged"].ili),
                    ("switch", df[(df.stream == "merged") & (df.kind == "switch")].ili)):
        tab[name] = np.histogram(v[v < 0.1], bins=edges)[0]
    tab = pd.DataFrame(tab, index=lab)
    tab.to_csv(f"{OUT}/ili_counts_5ms.csv")
    print("ILI counts per 5 ms bin, 0-100 ms:")
    print(tab.to_string())
    m = df[df.stream == "merged"].ili
    print("median ILI (merged, < 0.5 s):", 1e3 * m[m < 0.5].median(), "ms")
    fig_pooled(df, f"{OUT}/g1_ili_pooled.png")
    fig_mice(df, f"{OUT}/g2_ili_per_mouse_log.png")
    fig_mice(df, f"{OUT}/g3_ili_per_mouse_zoom.png", zoom=True)


if __name__ == "__main__":
    main()
