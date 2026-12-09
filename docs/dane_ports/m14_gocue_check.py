"""M-14 check: is DA x movement's +0.6 s peak outside lick bouts the go cue?

Matt 2026-12-09 ("fine to check go cue"). Step 1 (``m14_effectors_raw.md``) found DA x movement ~0 at zero lag
outside lick bouts, with one peak of ~0.09 at +0.6 s (DA later), probably the go cue. Here the "outside lick bouts"
mask is narrowed further by removing the cue period (go cue - 0.5 s to + 3 s around every go cue), and the masked
cross-correlation is recomputed with step 1's machinery and shift null. Reads step 1's session cache.

Run from ``code/dane``: ``python ../../docs/dane_ports/m14_gocue_check.py [N_JOBS]``.
Writes ``/root/capsule/scratch/dane/m14/gocue_check/``.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import m14_effectors_raw as m14  # noqa: E402
from shared import signal as su  # noqa: E402

OUT = "/root/capsule/scratch/dane/m14/gocue_check"
CUE_PRE_S, CUE_POST_S = 0.5, 3.0


def cue_mask(ses, t):
    """True outside [cue - CUE_PRE_S, cue + CUE_POST_S] for every go cue of the session."""
    subj = ses.split("_")[0]
    tr = pd.read_parquet(f"{m14.DATA_DIR}/{subj}/{ses}/df_trials.parquet", columns=["goCue_start_time_in_session"])
    cues = tr.goCue_start_time_in_session.dropna().to_numpy()
    near = np.zeros(len(t), bool)
    idx0 = np.searchsorted(t, cues - CUE_PRE_S)
    idx1 = np.searchsorted(t, cues + CUE_POST_S)
    for a, b in zip(idx0, idx1):
        near[a:b] = True
    return ~near


def analyse(args):
    s, chans, regions = args
    rng = np.random.default_rng([m14.SEED, int(s["subject_id"]), int(s["ses_idx"][-10:].replace("-", ""))])
    n = len(s["t"])
    shifts = su.circular_shifts(n, m14.FS, m14.N_SHIFT, m14.MIN_SHIFT_S, rng)
    nocue = cue_mask(s["ses_idx"], np.asarray(s["t"], float))
    masks = {"out": s["outside"], "out_nocue": s["outside"] & nocue, "nocue": nocue}
    rows, curves = [], []
    base = dict(ses_idx=s["ses_idx"], subject_id=s["subject_id"],
                frac_out=s["outside"].mean(), frac_out_nocue=masks["out_nocue"].mean(),
                frac_nocue=nocue.mean())
    for ch in chans:
        y = np.asarray(s["z"][ch], float)
        sb = dict(base, channel=ch, region=regions[ch], site=m14.cfg.site_id(s["subject_id"], ch))
        for a in m14.TRACES:
            for mk, m in masks.items():
                meas, xc = m14.masked_measures(y, np.asarray(s[a], float), m, shifts)
                rows.append(dict(sb, trace=a, mask=mk, **meas))
                curves.append(dict(sb, trace=a, mask=mk, xc=np.asarray(xc, np.float32)))
    return rows, curves


def animal(df, cols):
    g = df.groupby(["region", "trace", "mask", "site", "subject_id"])[cols].mean().reset_index()
    return g.groupby(["region", "trace", "mask", "subject_id"])[cols].mean().reset_index()


def main(n_jobs=4):
    os.makedirs(OUT, exist_ok=True)
    log = []
    sites, load_rows, chans = m14.selection(log)
    sessions = sorted(load_rows["ses_idx"].unique())
    data = m14.load_cache([s for s in sessions if os.path.exists(f"{m14.CACHE}/{s}.pkl")])
    regions = {ch: m14.cfg.region_of(ch) for chs in chans.values() for ch in chs}
    args = [(s, [c for c in chans[s["ses_idx"]] if c in s["z"]], regions) for s in data]
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(analyse, args))
    rows = pd.DataFrame([x for r in res for x in r[0]])
    rows.to_csv(f"{OUT}/session_site.csv", index=False)
    cur = [x for r in res for x in r[1]]
    print(f"sessions {len(data)}, mice {rows.subject_id.nunique()}; time kept: outside bouts "
          f"{rows.drop_duplicates('ses_idx').frac_out.median():.3f}, outside bouts and cue periods "
          f"{rows.drop_duplicates('ses_idx').frac_out_nocue.median():.3f}, outside cue periods "
          f"{rows.drop_duplicates('ses_idx').frac_nocue.median():.3f} (session medians)")
    an = animal(rows, ["r0", "peak_r", "peak_lag", "peak_effect", "r0_effect"])
    an.to_csv(f"{OUT}/animal.csv", index=False)
    out = []
    for (reg, tr, mk), g in an.groupby(["region", "trace", "mask"]):
        out.append(dict(region=reg, trace=tr, mask=mk, mice=len(g), r0=m14.summ(g.r0), peak_r=m14.summ(g.peak_r),
                        peak_lag_median=g.peak_lag.median(), peak_effect=m14.summ(g.peak_effect)))
    out = pd.DataFrame(out)
    out.to_csv(f"{OUT}/summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(out[out.region.isin(["latNAcc", "PL"])].to_string(index=False))

    # curves: session -> site -> animal mean, per mask
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "xc"} for c in cur])
    X = np.stack([c["xc"] for c in cur])
    fig, ax = plt.subplots(2, 4, figsize=(13, 5.5), sharex=True)
    col = {"out": "0.5", "out_nocue": "#D55E00", "nocue": "#0072B2"}
    lab = {"out": "outside lick bouts", "out_nocue": "outside bouts and cue periods", "nocue": "outside cue periods"}
    for i, reg in enumerate(["latNAcc", "PL"]):
        for j, tr in enumerate(m14.TRACES):
            for mk in ["out", "out_nocue", "nocue"]:
                sel = (cdf.region == reg) & (cdf.trace == tr) & (cdf["mask"] == mk)
                d = cdf[sel].copy()
                xc = X[sel.to_numpy()]
                d["i"] = range(len(d))
                site = d.groupby(["subject_id", "site"]).i.apply(list)
                site_m = {k: np.nanmean(xc[v], 0) for k, v in site.items()}
                mice = pd.Series(site_m).groupby(level=0).apply(lambda v: np.nanmean(np.stack(v.values), 0))
                M = np.stack(mice.values)
                m, se = np.nanmean(M, 0), np.nanstd(M, 0, ddof=1) / np.sqrt(len(M))
                ax[i, j].plot(m14.LAGS, m, color=col[mk], label=lab[mk])
                ax[i, j].fill_between(m14.LAGS, m - se, m + se, color=col[mk], alpha=0.2)
            ax[i, j].axhline(0, color="k", lw=0.5)
            ax[i, j].axvline(0, color="k", lw=0.5)
            ax[i, j].set_title(f"{'DA lateral NAc' if reg == 'latNAcc' else 'NE PL'} x {tr} ({len(M)} mice)", fontsize=8)
            if i == 1:
                ax[i, j].set_xlabel("lag (s, + = signal later)")
    ax[0, 0].set_ylabel("r")
    ax[1, 0].set_ylabel("r")
    ax[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("M-14: masked cross-correlation with and without the cue periods (go cue -0.5 to +3 s); "
                 "mean ± SEM over mice", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/xcorr_masks.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
