"""Coarsened exact matching within session x outcome (stage 4's covariate-free movement control).

Within each cell (``by``, default session x outcome) trials are binned on the expectation (RPE
terciles, :func:`add_bins`) and grouped into strata on the matching variables (the caller's
stratum label: :func:`lick_strata`, :func:`quantile_bins` combined as integers, or any other).
A stratum is kept if every expectation bin has a trial in it; weights ``w = p_s · n_b / n_sb``
make every bin's stratum distribution equal to the matched pool's. A cell is usable when every
bin keeps ``min_per_bin`` matched trials.

One implementation of ``analysis.lick_matched_outcome`` (``add_rpe_bins``, ``strata``, ``match``,
``survival``, ``balance``, ``_slope``, ``_wmean``) and ``analysis.lick_matched_outcome_step2``
(``qbin``, ``match_on``, ``balance``): the stratum definition is an argument.

Usage
-----
::

    from shared import matching as mt
    t = mt.add_bins(t, "RPE_earned", 3)                         # rpe_bin within session x outcome
    s = mt.quantile_bins(t, "me_bl_precue", 5) * 10 + mt.quantile_bins(t, "me_full", 5)
    t = mt.match(t, s)                                          # stratum, matched, w, cell_ok
    per_bin, cells = mt.survival(t)
    bal = mt.balance(t, ["me_bl_precue", "me_full", "RPE_earned"])
    mouse, summ = mt.balance_summary(bal)
    mt.slope(x, y, w)                                           # weighted OLS slope
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["BY", "LICK_SCHEMES", "add_bins", "quantile_bins", "lick_strata", "match", "survival",
           "balance", "balance_summary", "wmean", "slope"]

#: cell within which trials are matched
BY = ("ses_idx", "rewarded")
#: coarsening of the lick measures (M-10 step 1): ``licks_0_2s`` top-code and step,
#: ``bout_duration`` bin edges (s; a single-lick bout has duration 0 and its own bin)
LICK_SCHEMES = {
    "fine": dict(count_step=1, count_cap=14, dur_edges=[0.0, 1e-9] + list(np.arange(0.25, 3.01, 0.25)) + [np.inf]),
    "coarse": dict(count_step=2, count_cap=14, dur_edges=[0.0, 1e-9, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf]),
}


def add_bins(t: pd.DataFrame, col: str = "RPE_earned", k: int = 3, by: Sequence[str] = BY,
             name: str = "rpe_bin") -> pd.DataFrame:
    """Rank bins ``0..k-1`` of ``col`` within each cell: ``floor(k (rank - 1) / n)``, ranks by
    order of appearance for ties (M-10's ``add_rpe_bins``). Returns a copy with ``name``."""
    t = t.copy()
    r = t.groupby(list(by))[col].rank(method="first")
    n = t.groupby(list(by))[col].transform("size")
    t[name] = np.minimum((k * (r - 1) / n).astype(int), k - 1)
    return t


def quantile_bins(t: pd.DataFrame, col: str, k: int, by: Sequence[str] = BY) -> np.ndarray:
    """Quantile bins ``0..k-1`` of ``col`` within each cell: ``ceil(k · pct rank) - 1``, ties by
    order (M-10 step 2's ``qbin``; it splits ``n`` trials slightly differently from
    :func:`add_bins`). Returns an int array aligned with ``t``."""
    r = t.groupby(list(by))[col].rank(method="first", pct=True)
    return np.minimum(np.ceil(r * k) - 1, k - 1).astype(int).to_numpy()


def lick_strata(t: pd.DataFrame, scheme="fine", count: str = "licks_0_2s",
                duration: str = "bout_duration") -> np.ndarray:
    """Stratum label from the lick count (top-coded, stepped) and the bout duration (binned):
    ``count_bin * 100 + duration_bin`` (M-10 step 1's ``strata``). ``scheme`` is a key of
    :data:`LICK_SCHEMES` or a dict of the same form."""
    sc = LICK_SCHEMES[scheme] if isinstance(scheme, str) else scheme
    c = np.minimum(t[count].to_numpy(), sc["count_cap"])
    c = (c // sc["count_step"]).astype(int)
    d = np.digitize(t[duration].to_numpy(), sc["dur_edges"][1:-1], right=False)
    return c * 100 + d


def match(t: pd.DataFrame, stratum, by: Sequence[str] = BY, bin_col: str = "rpe_bin", n_bins: int = 3,
          min_per_bin: int = 5, count_col: str = "trial") -> pd.DataFrame:
    """CEM within each cell on a given stratum label.

    Parameters
    ----------
    t : pandas.DataFrame
        One row per trial with ``by``, ``bin_col`` and ``count_col``.
    stratum : array-like or str
        Stratum label per row of ``t`` (or a column name).
    by : sequence of str
        Cell columns.
    bin_col, n_bins
        Expectation bins (:func:`add_bins`); a stratum is kept if it has all ``n_bins``.
    min_per_bin : int
        Matched trials every bin of a cell needs for ``cell_ok``.

    Returns
    -------
    pandas.DataFrame
        A copy (rows re-indexed 0..n-1, order kept) with ``stratum``, ``matched``, ``w`` (0 if
        unmatched) and ``cell_ok``.
    """
    stratum = t[stratum].to_numpy() if isinstance(stratum, str) else stratum
    t = t.drop(columns=[c for c in ("stratum", "matched", "w", "cell_ok") if c in t]).copy()
    t["stratum"] = stratum
    key = list(by)
    nb = t.groupby(key + ["stratum"])[bin_col].nunique()
    good = nb[nb == n_bins].reset_index()[key + ["stratum"]].assign(matched=True)
    t = t.merge(good, on=key + ["stratum"], how="left")
    t["matched"] = t["matched"].astype("boolean").fillna(False).astype(bool)
    m = t[t["matched"]]
    n_sb = m.groupby(key + ["stratum", bin_col])[count_col].transform("size")
    n_s = m.groupby(key + ["stratum"])[count_col].transform("size")
    n_b = m.groupby(key + [bin_col])[count_col].transform("size")
    n_c = m.groupby(key)[count_col].transform("size")
    t["w"] = 0.0
    t.loc[m.index, "w"] = (n_s / n_c) * n_b / n_sb
    cnt = m.groupby(key + [bin_col]).size().unstack(fill_value=0).reindex(columns=range(n_bins), fill_value=0)
    ok = cnt.min(axis=1) >= min_per_bin
    t = t.merge(ok.rename("cell_ok").reset_index(), on=key, how="left")
    t["cell_ok"] = t["cell_ok"].astype("boolean").fillna(False).astype(bool)
    return t


def survival(t: pd.DataFrame, outcome: str = "rewarded", subject: str = "subject",
             session: str = "ses_idx", bin_col: str = "rpe_bin") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Trials per outcome x mouse x bin before matching, matched, and matched in usable cells;
    sessions per outcome x mouse, and those with a usable cell. Returns ``(per_bin, cells)``."""
    t = t.assign(matched_cell_ok=t["matched"] & t["cell_ok"], ses_ok=t[session].where(t["cell_ok"]))
    g = t.groupby([outcome, subject, bin_col])
    out = pd.DataFrame(dict(before=g.size(), matched=g["matched"].sum(),
                            matched_cell_ok=g["matched_cell_ok"].sum()))
    gc = t.groupby([outcome, subject])
    cells = pd.DataFrame(dict(sessions=gc[session].nunique(), sessions_ok=gc["ses_ok"].nunique()))
    return out.reset_index(), cells.reset_index()


def wmean(x, w) -> float:
    """Weighted mean; NaN when the weights sum to 0."""
    return np.sum(x * w) / np.sum(w) if np.sum(w) > 0 else np.nan


def balance(t: pd.DataFrame, measures: Sequence[str], unscaled: Sequence[str] = ("RPE_earned",),
            outcome: str = "rewarded", subject: str = "subject", session: str = "ses_idx",
            bin_col: str = "rpe_bin", n_bins: int = 3) -> pd.DataFrame:
    """High - low bin difference of each measure per usable cell: ``before`` (all trials,
    unweighted) and ``after`` (matched, weighted), in units of the cell's SD (ddof 1), except
    ``unscaled`` measures (raw). NaN-skipping (M-10 step 2's rule; step 1's matches it on its
    trial set, which has no missing values).

    Returns
    -------
    pandas.DataFrame
        One row per outcome x mouse x session x measure (cells where the SD is not > 0 are
        left out).
    """
    rows = []
    for (rew, subj, ses), g in t[t["cell_ok"]].groupby([outcome, subject, session]):
        hi, lo = (g[bin_col] == n_bins - 1).to_numpy(), (g[bin_col] == 0).to_numpy()
        w = g["w"].to_numpy()
        for m in measures:
            x = g[m].to_numpy(float)
            sd = 1.0 if m in unscaled else np.nanstd(x, ddof=1)
            if not sd > 0:
                continue
            before = (np.nanmean(x[hi]) - np.nanmean(x[lo])) / sd
            after = (wmean(x[hi], w[hi]) - wmean(x[lo], w[lo])) / sd
            rows.append({outcome: rew, subject: subj, session: ses, "measure": m,
                         "before": before, "after": after})
    return pd.DataFrame(rows)


def balance_summary(bal: pd.DataFrame, outcome: str = "rewarded",
                    subject: str = "subject") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Session -> mouse means of :func:`balance`; mean, min and max over mice. Returns
    ``(mouse, summary)``."""
    mouse = bal.groupby([outcome, "measure", subject])[["before", "after"]].mean().reset_index()
    summ = mouse.groupby([outcome, "measure"])[["before", "after"]].agg(["mean", "min", "max"])
    return mouse, summ


def slope(x, y, w: Optional[np.ndarray] = None) -> float:
    """(Weighted) OLS slope of ``y`` on ``x`` over the finite rows (and ``w > 0``); NaN with
    fewer than 3 rows or a constant ``x``."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if w is not None:
        w = np.asarray(w, float)
        ok &= w > 0
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan
    w = np.ones(len(x)) if w is None else w[ok]
    xm, ym = wmean(x, w), wmean(y, w)
    return np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)
