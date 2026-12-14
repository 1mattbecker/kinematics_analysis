"""Fig 7c. Reward tail by RPE bin: pre-cue level and the held-out tail prediction at the go cue, per RPE bin.

Inputs
    Stage 4's trial frame (``analysis.outcome_coding.load_inputs``); stage 6 section 5 rows
    (``scratch/dane/reorg/precue_state/s5_rows.parquet``, column ``tail_cue``: the held-out tail, kernels fitted
    without the row's session, evaluated at the pre-cue window from outcomes before it).
Rows used
    The rows of Fig 7a / 6b (``rpe_rachel_psth.py``; ``fig_rpe_mock._psth_row("latNAcc")`` and ``("PL")``): stage
    4's trial set, DA latNAcc (24 sites, 15 mice) and NE PL (10 sites, 9 mice), Rachel's six fixed ``RPE_earned``
    bins, (site, session, bin) cells >= 5 trials; then only rows with a held-out tail (``tail_cue`` finite), so both
    numbers come from the same trials.
Values
    ``precue``: mean signal -1 to 0 s before the go cue (S-4 ``baseline_precue``, as recorded, z). ``tail``: mean
    ``tail_cue``. The tail has no intercept (the tail model's per-session intercept is not part of it), so the two
    are also given with the site x session mean removed (``*_session_mean_removed``; mean over that site x session's
    rows here), as in ``fig_tail_deck.t6``. Trials -> session -> site -> mouse.
Outputs (``scratch/dane/paper_panels/fig7c/``)
    ``summary.csv`` (signal, rpe_bin, bin_label, outcome, mouse, mean_rpe, rewarded_share, precue, tail,
    precue_session_mean_removed, tail_session_mean_removed, trials, sessions, sites), ``tests.csv`` (highest minus
    lowest bin within outcome), ``counts.csv``, ``quicklook.png``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_7c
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

PANEL = "fig7c"
REGIONS = {"latNAcc": "DA", "PL": "NE"}
VALUES = ["mean_rpe", "rewarded_share", "precue", "tail", "precue_session_mean_removed", "tail_session_mean_removed"]


def compute():
    d, counts = cm.rachel_rows(list(REGIONS))
    s5 = pd.read_parquet(os.path.join(cm.S6, "s5_rows.parquet"), columns=["ses_idx", "trial", "site", "tail_cue",
                                                                          "pre", "s5_ok"])
    d = d.merge(s5.rename(columns={"pre": "pre_s6"}), on=["ses_idx", "trial", "site"], how="left", validate="1:1")
    assert np.allclose(d["pre"], d["pre_s6"], equal_nan=True)
    lost = d[~np.isfinite(d["tail_cue"])]
    d = d[np.isfinite(d["tail_cue"])].copy()
    counts.append(cm._count("with a held-out tail at the cue (stage 6 tail_cue)", d,
                            excluded=f"{len(lost)} site-trial rows without tail_cue"))
    for c, src in (("precue_session_mean_removed", "pre"), ("tail_session_mean_removed", "tail_cue")):
        d[c] = d[src] - d.groupby(["site", "ses_idx"])[src].transform("mean")
    d["signal_name"] = d["region"].map(REGIONS)
    ses = (d.groupby(["signal_name", "bin", "subject", "site", "ses_idx"])
           .agg(mean_rpe=("RPE_earned", "mean"), rewarded_share=("rewarded", "mean"), precue=("pre", "mean"),
                tail=("tail_cue", "mean"), precue_session_mean_removed=("precue_session_mean_removed", "mean"),
                tail_session_mean_removed=("tail_session_mean_removed", "mean"), trials=("trial", "size"))
           .reset_index().rename(columns={"signal_name": "signal", "bin": "rpe_bin", "subject": "mouse",
                                          "ses_idx": "session"}))
    m = cm.to_mouse(ses, ["signal", "rpe_bin"], VALUES)
    m["bin_label"] = [cm.BIN_LABELS[b] for b in m["rpe_bin"]]
    m["outcome"] = np.where(m["rpe_bin"] >= 3, "rewarded", "unrewarded")
    return m, pd.concat(counts, ignore_index=True)


def tests(m):
    out = []
    for (sig, oc), g in m.groupby(["signal", "outcome"]):
        hi, lo = (5, 3) if oc == "rewarded" else (2, 0)
        for v in ("precue", "tail", "precue_session_mean_removed", "tail_session_mean_removed"):
            out += cm.paired_test(g.assign(signal_=sig, outcome_=oc), "rpe_bin", hi, lo, ["signal_", "outcome_"],
                                  value=v)
    return pd.DataFrame(out).rename(columns={"signal_": "signal", "outcome_": "outcome"})


def quicklook(m, path):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    for i, sig in enumerate(("DA", "NE")):
        for j, (a_, b_, lab) in enumerate((("precue", "tail", "as computed"),
                                          ("precue_session_mean_removed", "tail_session_mean_removed",
                                           "site x session mean removed"))):
            a = axs[i, j]
            g = m[m.signal == sig]
            for v, c in ((a_, "k"), (b_, "tab:red")):
                w = g.pivot(index="mouse", columns="rpe_bin", values=v)
                mm, se, _ = st.mean_sem(w.to_numpy(float))
                a.errorbar(w.columns, mm, se, color=c, marker="o", label=v)
            a.set_xticks(range(6), cm.BIN_LABELS, rotation=30, fontsize=7)
            a.set_title(f"{sig} ({g.mouse.nunique()} mice), {lab}", loc="left"); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    out = cm.out_dir(PANEL)
    m, counts = compute()
    m.to_csv(os.path.join(out, "summary.csv"), index=False)
    t = tests(m)
    t.to_csv(os.path.join(out, "tests.csv"), index=False)
    per = m.groupby(["signal", "rpe_bin", "bin_label"]).agg(mice=("mouse", "nunique"), trials=("trials", "sum"),
                                                            sessions=("sessions", "sum"),
                                                            rewarded_share_mean=("rewarded_share", "mean")).reset_index()
    counts = pd.concat([counts, per.assign(step="per bin (site x trial rows)")], ignore_index=True)
    counts.to_csv(os.path.join(out, "counts.csv"), index=False)
    quicklook(m, os.path.join(out, "quicklook.png"))
    print(counts.to_string()); print(t.to_string())
    print(m.groupby(["signal", "rpe_bin"])[VALUES].mean().round(3).to_string())


if __name__ == "__main__":
    main()
