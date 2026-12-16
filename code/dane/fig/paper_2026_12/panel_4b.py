"""Fig 4b. Outcome-aligned DA and NE out to 20 s, rewarded against unrewarded, with lick rate and ME.

Since 2026-12-17 (I-9) this script only reads stored tables: the computation described below moved unchanged into
stage 6's supporting tail section T5 ``post_outcome`` (``analysis.precue_state_supp.panel_4b_tables``; tables
``t5_p4b_*`` in ``common.STAGE6_SUPP_TAIL`` / ``DANE_STAGE6_SUPP_TAIL``), whose lick rate follows
``Settings.lick_smooth_samples`` (0 = per 50 ms bin, the default; T5 and this view use one rule).

Inputs
    M-9's session records (``scratch/dane/m9/cache/records.pkl``).
Rows used
    ``fig_tail_deck.t0_post_outcome``'s trials: every session of the records (258, usable bottom-camera ME),
    responded trials without auto water and not after it (``kept``), split by ``rewarded``. DA = latNAcc and NE = PL
    channels of the records (stage 3/4's site rule: DA 24 sites in 15 mice, NE 10 sites in 9 mice); lick rate and
    ME once per session.
Traces
    -2 to 20 s from the outcome at 20 Hz; each trial cut at the next go cue (later samples missing, not zero).
    DA, NE as recorded (z, no baseline); lick rate (S-4 v2 licks, 40 ms refractory, choice lick kept, counted
    per 50 ms bin, not smoothed; licks/s); ME (bottom camera, SD above floor). Trials -> session -> site -> mouse.
    ``trials_at_time``: trials still before their next go cue at that time, per mouse (summed over sessions and
    sites).
Outputs (``scratch/dane/paper_panels/fig4b/``)
    ``traces.parquet`` (time_s, signal, outcome, mouse, value, trials_at_time, trials, sessions, sites),
    ``trials_at_time.parquet`` (all mice together), ``summary.csv`` (window means per mouse), ``tests.csv``
    (rewarded - unrewarded per window), ``counts.csv``, ``quicklook.png``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_4b
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fig.paper_2026_12 import common as cm  # noqa: E402
from shared import stats as st  # noqa: E402

PANEL = "fig4b"


def compute():
    """The stored tables (``precue_state_supp`` T5, panel 4b's view: ``t5_p4b_*``)."""
    return {k: cm.supp6_table(f"t5_p4b_{k}") for k in ("traces", "trials_at_time", "summary", "tests", "counts")}


def quicklook(tr, path):
    sigs = ["DA", "NE", "lick rate", "ME"]
    fig, axs = plt.subplots(5, 1, figsize=(8, 12), sharex=True)
    for a, sig in zip(axs, sigs):
        for oc, c in (("rewarded", "#E69F00"), ("unrewarded", "0.4")):
            w = tr[(tr.signal == sig) & (tr.outcome == oc)].pivot(index="mouse", columns="time_s", values="value")
            m, se, _ = st.mean_sem(w.to_numpy(float))
            a.plot(w.columns, m, color=c, label=f"{oc} ({w.shape[0]} mice)")
            a.fill_between(w.columns, m - se, m + se, color=c, alpha=0.2, lw=0)
        a.set_ylabel(sig); a.axvline(0, color="0.5", lw=0.6); a.axhline(0, color="0.5", lw=0.6, ls=":")
        a.legend(frameon=False, fontsize=8)
    n = tr[tr.signal == "lick rate"].groupby(["outcome", "time_s"])["trials_at_time"].sum().unstack(0)
    axs[4].plot(n.index, n.values); axs[4].set_ylabel("trials before\nnext go cue"); axs[4].legend(n.columns, frameon=False)
    axs[4].set_xlabel("time from outcome (s)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    out = cm.out_dir(PANEL)
    T = compute()
    T["traces"].to_parquet(os.path.join(out, "traces.parquet"), index=False)
    T["trials_at_time"].to_parquet(os.path.join(out, "trials_at_time.parquet"), index=False)
    for k in ("summary", "tests", "counts"):
        T[k].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    quicklook(T["traces"], os.path.join(out, "quicklook.png"))
    print(T["counts"].to_string()); print(T["tests"].to_string())


if __name__ == "__main__":
    main()
