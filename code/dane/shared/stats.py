"""Across-animal (or across-site) summary statistics.

Copied unchanged from ``stats_utils`` on the ``movement-da-ne`` branch; only the functions
the movement analyses use.

Pooling convention: average within session, then within the group (animal or site), then
across groups, so every group weighs the same; tests run on the group means.

Pooling
    :func:`mean_sem`, :func:`group_means`, :func:`animal_means`
Tests and formatting
    :func:`wilcoxon_animals`, :func:`stars`
Against a null sample (S-9, moved from ``analysis.signal_correlation`` and
``analysis.transients``, where they were identical copies of the flat ``stats_utils`` ones)
    :func:`shift_p`, :func:`shift_z`
"""

from __future__ import annotations

import warnings
from typing import Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["mean_sem", "group_means", "animal_means", "wilcoxon_animals", "stars", "shift_p",
           "shift_z"]


def mean_sem(arr, axis: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NaN-aware mean, SEM (ddof=1) and n along ``axis``.

    ``n`` is counted per point, so an animal missing part of a trace lowers n only there. SEM is
    NaN where n < 2.
    """
    a = np.asarray(arr, float)
    n = np.sum(np.isfinite(a), axis=axis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        m = np.nanmean(a, axis=axis)
        sd = np.nanstd(a, axis=axis, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sem = np.where(n > 1, sd / np.sqrt(n), np.nan)
    return m, sem, n


def group_means(values, groups) -> Tuple[list, np.ndarray]:
    """NaN-aware mean of per-session arrays within each group (e.g. animal).

    Parameters
    ----------
    values : sequence of array_like
        One array (scalar, trace, matrix) per session, all the same shape.
    groups : sequence
        Group label per session.

    Returns
    -------
    labels : list
        Sorted group labels.
    means : numpy.ndarray
        ``(n_groups, *value_shape)``; empty when there are no values.
    """
    values = list(values)
    if not values:
        return [], np.empty((0, 0))
    v = np.stack([np.asarray(x, float) for x in values])
    g = np.asarray(list(groups))
    labels = sorted(set(g.tolist()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return labels, np.stack([np.nanmean(v[g == lab], axis=0) for lab in labels])


def animal_means(df: pd.DataFrame, cols: Sequence[str], by_session: bool = True) -> pd.DataFrame:
    """Mean within session, then within animal, so every animal and session weighs equally.

    Parameters
    ----------
    df : pandas.DataFrame
        Must have ``subject`` (and ``session`` if ``by_session``).
    cols : sequence of str
    by_session : bool
        If False, rows are already one per session (or are pooled within animal directly).

    Returns
    -------
    pandas.DataFrame
        Indexed by subject.
    """
    if by_session:
        df = df.groupby(["subject", "session"])[list(cols)].mean().reset_index()
    return df.groupby("subject")[list(cols)].mean()


def wilcoxon_animals(values, alternative: str = "two-sided") -> Tuple[float, float, int]:
    """Mean, Wilcoxon signed-rank p against zero, and n, over the finite per-animal values."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (float(np.mean(v)) if len(v) else np.nan), np.nan, len(v)
    return float(v.mean()), float(stats.wilcoxon(v, alternative=alternative).pvalue), len(v)


def stars(p: float) -> str:
    """``***`` / ``**`` / ``*`` / ``n.s.``; ``n/a`` for a missing p."""
    if p is None or not np.isfinite(p):
        return "n/a"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def shift_p(obs, null) -> float:
    """One-sided p of ``obs`` against a null sample: ``(1 + #{null >= obs}) / (1 + n)``, over
    the finite null values (``n`` of them). NaN when ``obs`` is not finite or no null value is (review of group 1:
    ``null >= NaN`` is all False, which gave the smallest p)."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or not len(null):
        return np.nan
    return (1 + int(np.sum(null >= obs))) / (1.0 + len(null))


def shift_z(obs, null) -> float:
    """``obs`` in SDs (ddof 0) of the null above the null mean, over the finite null values;
    NaN with fewer than 2 values or a zero SD."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if len(null) < 2 or np.std(null) == 0:
        return np.nan
    return float((obs - np.mean(null)) / np.std(null))
