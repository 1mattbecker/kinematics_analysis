"""RPE PSTHs on stage 4's trial set: DA, NE and ME aligned to the outcome (choice), split by RPE third
within outcome (stage 4's ``rpe_bin``: rank thirds within each session x outcome), drawn raw and minus the
pre-cue level (-1 to 0 s from the go cue). Session means -> site -> mouse; mean ± SEM over mice.

Uses stage 4's own inputs and per-trial choice-aligned matrices (``outcome_coding.load_inputs``,
``load_records``, ``session_values``); no new analysis. Writes ``rpe_psth_traces.csv`` and the figures to
``scratch/dane/rpe_psth/``.

Run from ``code/dane``:  python -m fig.wip_2026_12_14.rpe_psth
"""
from __future__ import annotations

import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import outcome_coding as oc  # noqa: E402
from shared import movement_kernel as mk  # noqa: E402
from shared import stats as st  # noqa: E402
from shared import trial_table as s4  # noqa: E402

SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")   # stored tables; set DANE_SCRATCH to a local copy
OUT = os.path.join(SCRATCH, "rpe_psth")
REG_NAME = {"latNAcc": "DA", "PL": "NE", "ME": "ME"}
REG_COLOR = {"latNAcc": "#1f4e9c", "PL": "#d95f02", "ME": "#404040"}
#: thirds, low -> high RPE: light -> dark of the outcome's hue
BIN_COLOR = {True: ["#F0D9A0", "#D9A93C", "#8C6200"], False: ["#C8C8C8", "#8C8C8C", "#3A3A3A"]}
OUTCOME = {True: "rewarded", False: "unrewarded"}


def traces(n_jobs: int = 4) -> pd.DataFrame:
    """Mouse-level mean traces per region x outcome x RPE third x kind (raw, baselined)."""
    s = oc.Settings()
    inp = oc.load_inputs(s, oc.DATA_DIR, oc.ME_ROOT, oc.TABLE_DIR)
    d = inp["d"]
    recs = oc.load_records(s, inp["keep"], inp["table"], oc.DATA_DIR, oc.ME_ROOT, oc.OUT_DIR, n_jobs)
    sv = oc.session_values(recs, d, {}, s, kernels=[], n_jobs=n_jobs)
    lc = oc._lags(s.cue_lags)
    lch = oc._lags(s.choice_lags)
    pre_sel = (lc >= -1.0 - 1e-9) & (lc < 0.0 - 1e-9)
    rec_of = {r["ses_idx"]: r for r in recs}
    kern = {}
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for (ses, sig, reg, site, subj), g in d.groupby(["ses_idx", "signal", "region", "site", "subject"]):
            if ses not in sv["grid"]:
                continue
            trials, grid = sv["grid"][ses]
            if sig not in grid:
                continue
            cue, ch = grid[sig]
            pos = pd.Series(np.arange(len(trials)), index=trials)
            for (rew, b), gg in g.groupby(["rewarded", "rpe_bin"]):
                idx = pos.reindex(gg["trial"].to_numpy()).dropna().astype(int).to_numpy()
                if not len(idx):
                    continue
                pre = np.nanmean(cue[idx][:, pre_sel], 1)
                mats = [("outcome", ch), ("cue", cue)]
                if reg != "ME":
                    if (ses, sig) not in kern:
                        kern.update({(ses, c): v for c, v in kernel_cue(rec_of[ses], [sig], lc).items()})
                    kt, (res, prd) = kern[(ses, sig)]
                    assert np.array_equal(kt, trials)
                    mats += [("cue_resid", res), ("cue_pred", prd)]
                for align, mat in mats:
                    raw = mat[idx]
                    # each trace minus its own pre-cue level (the outcome-aligned one: the raw signal's)
                    p0 = np.nanmean(raw[:, pre_sel], 1) if align.startswith("cue") else pre
                    for kind, m in (("raw", raw), ("baselined", raw - p0[:, None])):
                        rows.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, rewarded=bool(rew),
                                         rpe_bin=int(b), kind=kind, align=align, n=len(idx),
                                         trace=np.nanmean(m, 0), frac=np.mean(np.isfinite(m), 0)))
    x = pd.DataFrame(rows)
    keys = ["region", "rewarded", "rpe_bin", "kind", "align"]
    site = x.groupby(keys + ["subject", "site"])["trace"].apply(lambda v: np.nanmean(np.stack(v), 0))
    mouse = site.groupby(level=keys + ["subject"]).apply(lambda v: np.nanmean(np.stack(v), 0))
    fsite = x.groupby(keys + ["subject", "site"])["frac"].apply(lambda v: np.nanmean(np.stack(v), 0))
    fmouse = fsite.groupby(level=keys + ["subject"]).apply(lambda v: np.nanmean(np.stack(v), 0))
    out = []
    for k, v in mouse.items():
        lags = lch if dict(zip(keys, k))["align"] == "outcome" else lc
        out.append(pd.DataFrame(dict(zip(keys + ["subject"], k), lag_s=lags, value=v, frac=fmouse[k])))
    tr = pd.concat(out, ignore_index=True)
    n = x[x["align"] == "outcome"].groupby(keys)[["n"]].sum().reset_index().rename(columns={"n": "trials"})
    return tr, n


def kernel_cue(rec: dict, chans, lc: np.ndarray) -> dict:
    """Stage 4's default movement kernel (``iti_me_lick``: ME + lick rate with the choice lick kept, raised
    cosines over -1..3 s, ridge fit on ITI samples only; ``outcome_coding._session_values``), its prediction
    and residual on the 20 Hz grid, cut around each go cue up to the next one. ``{signal: (trials, (resid,
    pred))}``."""
    fl = s4.trial_flags(rec["trials"])
    go, nxt = fl["go_cue"].to_numpy(float), fl["next_cue"].to_numpy(float)
    Y = np.column_stack([np.nan_to_num(rec["z"][c]) for c in chans])
    lick = mk.lick_rate(rec, keep_choice=True)[0]
    _, masks = mk.session_masks(rec, span=mk.COS_SPAN)
    X = mk.design([np.asarray(rec["me"], float), lick], "cos")
    P = X @ mk.fit(X, Y, masks["iti_span"])
    out = {}
    for j, c in enumerate(chans):
        out[c] = (fl["trial"].to_numpy(), (s4.peri(Y[:, j] - P[:, j], rec["t0"], rec["fs"], go, nxt, lc),
                                           s4.peri(P[:, j], rec["t0"], rec["fs"], go, nxt, lc)))
    return out


def plot(tr: pd.DataFrame, kind: str, align: str = "outcome", regions=("latNAcc", "PL", "ME")):
    tr = tr[tr["align"] == align]
    fig, axs = plt.subplots(len(regions), 2, figsize=(9, 2.9 * len(regions)), sharex=True)
    for i, reg in enumerate(regions):
        for j, rew in enumerate((True, False)):
            a = axs[i, j]
            for b in range(3):
                g = tr[(tr.region == reg) & (tr.rewarded == rew) & (tr.rpe_bin == b) & (tr.kind == kind)]
                w = g.pivot(index="subject", columns="lag_s", values="value")
                m, se, nn = st.mean_sem(w.to_numpy(float))
                x = w.columns.to_numpy(float)
                c = BIN_COLOR[rew][b]
                a.plot(x, m, color=c, lw=1.6, label=f"{['low', 'mid', 'high'][b]} RPE")
                a.fill_between(x, m - se, m + se, color=c, alpha=0.25, lw=0)
            a.axvline(0, color="k", lw=0.6)
            a.axhline(0, color="0.6", lw=0.6, ls=":")
            a.axvspan(*((0, 2) if align == "outcome" else (-1, 0)), color="0.94", zorder=0, lw=0)
            a.set_xlim(-1, 3)
            nm = int(w.shape[0])
            a.set_title(f"{REG_NAME[reg]}, {OUTCOME[rew]} ({nm} mice)", loc="left", color=REG_COLOR[reg])
            if j == 0:
                a.set_ylabel(("ME (SD above floor)" if reg == "ME" else "z") +
                             (", minus pre-cue" if kind == "baselined" else ""))
            if i == len(regions) - 1:
                a.set_xlabel(f"time from {'outcome' if align == 'outcome' else 'go cue'} (s)")
            a.legend(frameon=False, fontsize=8, loc="upper right")
            a.spines[["top", "right"]].set_visible(False)
        lo = min(ax.get_ylim()[0] for ax in axs[i]); hi = max(ax.get_ylim()[1] for ax in axs[i])
        for ax in axs[i]:
            ax.set_ylim(lo, hi)
    fig.suptitle(f"{'Outcome' if align == 'outcome' else 'Go-cue'}-aligned, by RPE third within outcome ({'minus pre-cue level' if kind == 'baselined' else 'raw level, not baselined'}); "
                 f"mean ± SEM over mice; grey = {'0–2 s window' if align == 'outcome' else 'pre-cue window'}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def main(from_csv: bool = False):
    os.makedirs(OUT, exist_ok=True)
    if from_csv:
        tr = pd.read_csv(os.path.join(OUT, "rpe_psth_traces.csv"))
    else:
        tr, n = traces()
        tr.to_csv(os.path.join(OUT, "rpe_psth_traces.csv"), index=False)
        n.to_csv(os.path.join(OUT, "rpe_psth_counts.csv"), index=False)
        print(n.to_string())
    for align in ("outcome", "cue"):
        for kind in ("baselined", "raw"):
            fig = plot(tr, kind, align)
            fig.savefig(os.path.join(OUT, f"rpe_psth_{align}_{kind}.png"), dpi=200)
            plt.close(fig)


if __name__ == "__main__":
    import sys
    main(from_csv="--from-csv" in sys.argv)
