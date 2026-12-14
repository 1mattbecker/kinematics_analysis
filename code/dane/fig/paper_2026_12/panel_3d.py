"""Fig 3d. Go-cue-aligned NE and DA, observed against the between-trial movement model.

Inputs
    M-9's session records (``scratch/dane/m9/cache/records.pkl``): 258 sessions with usable bottom-camera ME, the
    channels of stage 3's site rule (>= 5 sessions with usable ME per site).
Rows used
    Stage 3's rows: every PL (NE) and latNAcc (DA) site x session of the records (NE 111 fits, 10 sites, 9 mice;
    DA 392 fits, 24 sites, 15 mice; medNAcc left out). Trials: responded, no auto water, not after auto water
    (``trial_table.trial_flags`` ``kept``), split rewarded / unrewarded / pooled.
Model
    Stage 3 section 5 default (``me_lick_iti``, default fit set = outcome + 3 s -> next go cue - 0.5 s): bottom ME +
    lick rate (choice lick kept), 12 raised cosines, ridge, fit per site x session
    (:func:`common.kernel_prediction`, the same fit as ``rpe_psth.kernel_cue``), predicted over the whole session.
Traces
    -2 to 6 s from the go cue at 20 Hz, each trial cut at the next go cue (later samples missing). Observed z as
    recorded (no baseline), predicted, observed - predicted. Trials -> session mean -> site -> mouse.
Outputs (``scratch/dane/paper_panels/fig3d/``)
    ``traces.parquet`` (time_s, signal, outcome, trace, mouse, value, trials_at_time, trials, sessions, sites),
    ``summary.csv`` (per mouse, observed - predicted in 0-2 s and 2-6 s after the go cue), ``tests.csv``,
    ``counts.csv``, ``quicklook.png``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_3d
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fig.paper_2026_12 import common as cm  # noqa: E402
from shared import stats as st  # noqa: E402
from shared import trial_table as s4  # noqa: E402

PANEL = "fig3d"
LAGS = cm.lags(-2.0, 6.0)
REGIONS = {"PL": "NE", "latNAcc": "DA"}


def check_against_kernel_cue(rec):
    """The prediction cut at the go cue equals ``rpe_psth.kernel_cue``'s (same fit)."""
    from fig.wip_2026_12_14 import rpe_psth
    chans = [c for c in rec["z"] if cm.region_of(c) in REGIONS]
    ref = rpe_psth.kernel_cue(rec, chans, LAGS)
    kp = cm.kernel_prediction(rec, chans)
    fl = s4.trial_flags(rec["trials"])
    for c in chans:
        mine = cm.peri(kp[c][1], rec, fl["go_cue"], fl["next_cue"], LAGS)
        assert np.allclose(np.nan_to_num(mine), np.nan_to_num(ref[c][1][1]), atol=1e-10), c
    return len(chans)


def compute():
    recs = cm.records()
    check_against_kernel_cue(recs[0])
    rows, counts = [], []
    for rec in recs:
        chans = [c for c in rec["z"] if cm.region_of(c) in REGIONS]
        if not chans:
            continue
        fl = s4.trial_flags(rec["trials"])
        n_all = len(fl)
        keep = fl[fl["kept"] & fl["responded"] & np.isfinite(fl["outcome"])]
        kp = cm.kernel_prediction(rec, chans)
        for c in chans:
            reg = cm.region_of(c)
            y, p = kp[c]
            site = f"{rec['subject']}|{c}"
            counts.append(dict(signal=REGIONS[reg], mouse=str(rec["subject"]), site=site, session=rec["ses_idx"],
                               trials_all=n_all, trials_kept=len(keep),
                               rewarded=int(keep["rewarded"].sum()), unrewarded=int((~keep["rewarded"]).sum())))
            for outcome, g in (("rewarded", keep[keep["rewarded"]]), ("unrewarded", keep[~keep["rewarded"]]),
                               ("pooled", keep)):
                if not len(g):
                    continue
                Mo = cm.peri(rec["z"][c], rec, g["go_cue"], g["next_cue"], LAGS)   # as recorded (NaN kept)
                Mp = cm.peri(p, rec, g["go_cue"], g["next_cue"], LAGS)
                Mp[~np.isfinite(Mo)] = np.nan
                for kind, M in (("observed", Mo), ("predicted", Mp), ("observed minus predicted", Mo - Mp)):
                    rows.append(dict(signal=REGIONS[reg], outcome=outcome, kind=kind, mouse=str(rec["subject"]),
                                     site=site, session=rec["ses_idx"], trials=len(g), trace=cm.nanmean0(M),
                                     n_at=np.isfinite(M).sum(0)))
    tr, _ = cm.trace_rows(rows, ["signal", "outcome", "kind"], LAGS)
    tr = tr.rename(columns={"kind": "trace"})
    return tr, pd.DataFrame(counts)


def summarise(tr):
    w = pd.concat([cm.window_mean(tr, a, b, ["signal", "outcome", "trace"]).assign(window=f"{a:g}-{b:g} s after go cue")
                   for a, b in ((0, 2), (2, 6), (-2, 0))])
    tests = []
    for (sig, oc, win), g in w[w["trace"] == "observed minus predicted"].groupby(["signal", "outcome", "window"]):
        m, p, n = st.wilcoxon_animals(g["value"].to_numpy())
        tests.append(dict(signal=sig, outcome=oc, window=win, measure="observed minus predicted, mouse mean",
                          mean=m, mice_positive=int((g["value"] > 0).sum()), mice=n, p_wilcoxon=p))
    return w.rename(columns={"value": "mean_z"}), pd.DataFrame(tests)


def counts_table(c):
    out = []
    for sig, g in c.groupby("signal"):
        out.append(dict(signal=sig, mice=g.mouse.nunique(), sites=g.site.nunique(), sessions=g.session.nunique(),
                        site_sessions=len(g), trials_all=int(g.drop_duplicates("session").trials_all.sum()),
                        trials_kept=int(g.drop_duplicates("session").trials_kept.sum()),
                        rewarded=int(g.drop_duplicates("session").rewarded.sum()),
                        unrewarded=int(g.drop_duplicates("session").unrewarded.sum()),
                        site_trials_kept=int(g.trials_kept.sum()),
                        excluded="trials without a response, auto-water trials and the trial after one; "
                                 "medNAcc sites (2 mice); samples after the next go cue"))
    return pd.DataFrame(out)


def quicklook(tr, path):
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    col = {"observed": "k", "predicted": "tab:orange", "observed minus predicted": "tab:blue"}
    for i, sig in enumerate(("NE", "DA")):
        for j, oc in enumerate(("rewarded", "unrewarded", "pooled")):
            a = axs[i, j]
            for kind, c in col.items():
                w = tr[(tr.signal == sig) & (tr.outcome == oc) & (tr.trace == kind)].pivot(
                    index="mouse", columns="time_s", values="value")
                m, se, _ = st.mean_sem(w.to_numpy(float))
                a.plot(w.columns, m, color=c, label=kind)
                a.fill_between(w.columns, m - se, m + se, color=c, alpha=0.2, lw=0)
            a.axvline(0, color="0.5", lw=0.6); a.axhline(0, color="0.5", lw=0.6, ls=":")
            a.set_title(f"{sig}, {oc} ({w.shape[0]} mice)", loc="left")
    axs[0, 0].legend(frameon=False, fontsize=8)
    for a in axs[1]:
        a.set_xlabel("time from go cue (s)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    out = cm.out_dir(PANEL)
    tr, c = compute()
    tr.to_parquet(os.path.join(out, "traces.parquet"), index=False)
    w, tests = summarise(tr)
    w.to_csv(os.path.join(out, "summary.csv"), index=False)
    tests.to_csv(os.path.join(out, "tests.csv"), index=False)
    ct = counts_table(c)
    ct.to_csv(os.path.join(out, "counts.csv"), index=False)
    c.to_csv(os.path.join(out, "counts_per_site_session.csv"), index=False)
    quicklook(tr, os.path.join(out, "quicklook.png"))
    print(ct.to_string()); print(tests.to_string())


if __name__ == "__main__":
    main()
