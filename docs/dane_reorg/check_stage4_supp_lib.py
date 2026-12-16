"""Shared helpers of the independent check of stage 4's supporting sections (I-3, I-4).

Own code: per-trial traces (0-2 s after the outcome, cut at the next go cue) are cut from the asset by
``check_stage4_supp_extract.py`` (z and dF/F, with each session's signal distribution) and joined to stage 6's stored
``s5_rows.parquet`` (held-out tail ``tail_win``, level before ``preout``, pre-cue level ``pre``, ``s5_ok``).
Scratch output: /root/capsule/scratch/dane/r_check_stage4_supp/.
"""
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
OUT = "/root/capsule/scratch/dane/r_check_stage4_supp"
S5 = "/root/capsule/scratch/dane/reorg/precue_state/s5_rows.parquet"
LAGS = np.round(np.arange(0, 2, 0.05), 3)
DIP = (LAGS >= 0.7 - 1e-9) & (LAGS < 1.2 - 1e-9)


def load():
    """s5_ok rows of DA (latNAcc) and NE (PL) with z and dF/F traces. Returns ``(rows, Z, D, P, n_before)``."""
    P = pickle.load(open(OUT + "/traces.pkl", "rb"))
    s5 = pd.read_parquet(S5, columns=["ses_idx", "trial", "region", "site", "signal", "subject", "rewarded", "RPE_earned",
                                      "Q_chosen", "trial_frac", "pre", "preout", "full_0_2", "tail_cue", "tail_win",
                                      "s5_ok", "post", "post_tc", "outcome", "next_cue", "go_cue", "s_lastR"])
    s5 = s5[s5.region.isin(["latNAcc", "PL"])]
    n_all = len(s5)
    s5 = s5[s5.s5_ok.fillna(False).astype(bool)].copy().reset_index(drop=True)
    s5["subject"] = s5.subject.astype(str)
    Z = np.full((len(s5), len(LAGS)), np.nan, np.float32)
    D = Z.copy()
    for (ses, sig), ix in s5.groupby(["ses_idx", "signal"]).indices.items():
        tr, mz = P["traces"][(ses, sig, "z")]
        _, md = P["traces"][(ses, sig, "dff")]
        pos = pd.Series(np.arange(len(tr)), index=tr).reindex(s5["trial"].to_numpy()[ix]).to_numpy()
        ok = np.isfinite(pos)
        p = pos[ok].astype(int)
        Z[ix[ok]] = mz[p]
        D[ix[ok]] = md[p]
    return s5, Z, D, P, n_all


def measures(M):
    """Minimum, maximum, mean in 0.7-1.2 s, and whether any sample exists."""
    fin = np.isfinite(M)
    anyf = fin.any(1)
    mn = np.where(anyf, np.min(np.where(fin, M, np.inf), 1), np.nan)
    mx = np.where(anyf, np.max(np.where(fin, M, -np.inf), 1), np.nan)
    dip = np.nanmean(np.where(DIP[None, :], M, np.nan), 1)
    return mn, mx, dip, anyf


def wil(x, ref=0.0):
    """Two-sided Wilcoxon p of ``x - ref`` (NaN when fewer than 6 finite values)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 6:
        return np.nan
    try:
        return wilcoxon(x - ref).pvalue
    except Exception:
        return np.nan


def qbin(x, k):
    """Quantile bins 0..k-1 by rank (ties broken by order)."""
    return pd.qcut(pd.Series(x).rank(method="first"), k, labels=False).to_numpy()


def slope(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.unique(x[ok]).size < 2:
        return np.nan
    return np.polyfit(x[ok], y[ok], 1)[0]
