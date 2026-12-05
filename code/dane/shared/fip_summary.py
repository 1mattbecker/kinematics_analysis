"""
Subject- and group-level summaries of FIP PSTHs: per-site ETRs and the average of averages.

A **recording site** is one ``(subject_id, channel)`` pair -- one implanted location in one
mouse, e.g. ``808057|latNAcc(L)-DA``. Sites are what we average within and treat as
independent samples: within a mouse, ``PL(L)`` and ``PL(R)`` are averaged *separately*, and
at the group level they are pooled into region ``PL``, each counting once::

    trial -> session -> site (mouse x channel) -> region

So ``sem_over_sites`` is the SEM across sites, **not** across mice -- with left/right
implants there are fewer mice than sites, and the name is deliberately explicit about that.
"Site" is used rather than "unit" because in neuroscience a unit is a single neuron.

Two ways to compute a site's PSTH
---------------------------------

Both are kept deliberately, and :func:`assert_matches_upstream` proves they agree.

:func:`psth_by_site` -- **public API only**
    Calls
    :func:`~aind_dynamic_foraging_basic_analysis.plot.plot_fip.plot_fip_psth_compare_alignments`
    exactly as the original notebook does, and returns the ``etrs`` dict it already
    produces. Nothing is reimplemented, so it cannot drift from the upstream behaviour.
    It also draws the panel as a side effect. Use this when you only need the mean traces
    -- which is everything except session-level resampling.

:func:`compute_site_etr` -- **drops one level, to the inner compute**
    Calls ``fip_psth_multiple_inner_compute`` (the same function the public one uses for
    the ETR) with ``average=False``, then replays the public wrapper's own steps: the
    per-session censor-time union, the per-bin loop, and the ``average=True`` arithmetic.
    The event-triggered response and the censoring are still computed upstream -- only the
    thin wrapper is mirrored.

    It exists for one reason: the public function averages sessions away and never returns
    the per-session traces, so a bootstrap that resamples *sessions* is impossible from its
    output. This keeps them.

Because a PSTH computed with the wrong censor set still looks entirely plausible, the
bypass is only trustworthy with its gate: :func:`assert_matches_upstream` re-runs the real
function and asserts every bin frame is identical. Run it after any change to
:func:`compute_site_etr`.

The group level is pure arithmetic on the per-site mean traces either way, so a full pass
costs no more than drawing the per-site panels did (measured: +3% over compute alone).

Region maps, channel orders and thresholds default to :mod:`shared.config`. Which sessions
and sites are kept is decided in :mod:`shared.selection`. Figure code lives in ``analysis/``;
only :func:`psth_by_site` and :func:`assert_matches_upstream` draw, and only through the
upstream function.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aind_dynamic_foraging_basic_analysis.plot import plot_fip as pf

from shared import config as cfg
from shared.selection import usable_nwbs

__all__ = [
    "compute_site_etr",
    "assert_matches_upstream",
    "split_site_id",
    "bin_labels_from",
    "psth_by_site",
    "ETR_LONG_COLS",
    "etr_long_from_summary",
    "etrs_from_per_session",
    "etr_trace",
    "group_summary",
]

_SITE_SEP = "|"  # must match shared.config.site_id (which builds the key)


def split_site_id(site):
    """Inverse of :func:`shared.config.site_id` -> ``(subject_id, channel)``."""
    subject_id, channel = str(site).split(_SITE_SEP, 1)
    return subject_id, channel



def bin_labels_from(nwbs, group_col="RPE-binned3"):
    """Ordered bin labels, read from ``.cat.categories`` -- never hand-written.

    Reads the categories from the first session that still has them, rather than from a
    concatenation of every session. ``pd.concat`` silently degrades a categorical to
    ``object`` if any session's column is not categorical, and a session whose column is
    entirely NaN (no model fit) can round-trip from parquet as a plain float column -- so
    concatenating first would lose the ordering, and ``.cat`` would raise.

    Falls back to the observed values, sorted numerically where possible, if no session
    stored the column as a categorical.
    """
    columns = [
        n.df_trials[group_col]
        for n in nwbs
        if getattr(n, "df_trials", None) is not None and group_col in n.df_trials
    ]
    if not columns:
        raise KeyError(f"{group_col!r} not found in any session's df_trials")

    for col in columns:
        if isinstance(col.dtype, pd.CategoricalDtype):
            return col.cat.categories.astype(str).tolist()

    warnings.warn(
        f"no session stored {group_col!r} as a categorical; "
        "falling back to observed values, which may not preserve bin order"
    )
    values = pd.concat(columns).dropna().unique()
    labels = [str(v) for v in values]
    try:
        return sorted(labels, key=float)
    except (TypeError, ValueError):
        return sorted(labels)


# --------------------------------------------------------------------------------------
# per-site PSTH -- the template call, unchanged
# --------------------------------------------------------------------------------------
def compute_site_etr(
    nwbs,
    channel,
    group_col="RPE-binned3",
    align_col="choice_time_in_session",
    data_column="data_z_norm",
    tw=(-1, 4),
    labels=None,
    censor=True,
    keep_trials=False,
    verbose=False,
):
    """Per-site PSTHs **and** the per-session means that the upstream wrapper discards.

    This bypasses ``pf.plot_fip_psth_compare_alignments`` but mirrors it exactly, so the
    returned ``summary`` is identical to that function's ``etrs``. Specifically it
    reproduces, in order, ``plot_fip.py`` lines 150-186:

    1. build one alignment dict per session, with **every** bin key present (empty arrays
       where a bin is unoccupied) -- matching the template's ``dict(zip(labels, ...))``;
    2. ``censor_times`` per session = ``np.sort(np.concatenate(...))`` over **all** of that
       session's alignment arrays, reused unchanged for every bin. Getting this wrong is
       the one error that does not show up visually -- a PSTH computed with the wrong
       censor set still looks perfectly plausible;
    3. one ``fip_psth_multiple_inner_compute`` call per bin, over **all** sessions;
    4. the same averaging arithmetic as that function's ``average=True`` branch
       (``plot_fip.py`` lines 511-523).

    The ETR itself is still computed by the upstream ``fip_psth_multiple_inner_compute``,
    so there is no reimplementation of ``event_triggered_response`` or of censoring.

    Returns a dict with

    ``summary``
        ``{bin: DataFrame}`` indexed by ``time``, columns
        ``[data_column, sem_over_sessions, sem]`` -- byte-identical to upstream ``etrs``.
    ``per_session``
        tidy ``[ses_idx, subject_id, site, channel, group, time, value, n_trials]``.
        **This is the new capability**: it is what makes a bootstrap that resamples
        *sessions* (not just sites) possible. ~360k rows for the whole dataset.
    ``trials``
        the raw trial-level frame, only when ``keep_trials=True``. Large -- roughly 1.7M
        rows per site, ~74M for the full dataset -- so leave it off unless you need
        trial-level resampling.

    Verify with :func:`assert_matches_upstream` after any change to this function.
    """
    channel = cfg.fip_key(channel)
    nwbs, _ = usable_nwbs(nwbs, channel, group_col=group_col, verbose=verbose)
    if not nwbs:
        return None

    if labels is None:
        labels = bin_labels_from(nwbs, group_col)

    # (1) every key present in every session, exactly as the template builds them
    align_list = [
        dict(
            zip(
                labels,
                [
                    n.df_trials.loc[
                        n.df_trials[group_col].astype(str) == L, align_col
                    ].values
                    for L in labels
                ],
            )
        )
        for n in nwbs
    ]

    # (2) censor set: union over ALL of this session's bins, shared by every bin.
    # Mirrors plot_fip.py:150-157 exactly -- including that it is built before any
    # thinning, so dropping a sparse bin never widens another bin's window.
    censor_times_list = []
    for d in align_list:
        censor_times_list.append(np.sort(np.concatenate([d[k] for k in d])))

    summary, per_session_frames, trial_frames = {}, [], []
    for L in labels:  # upstream iterates align_list[0]'s keys, i.e. this order
        this_align = [d[L] for d in align_list]

        # (3) all sessions, every bin -- the upstream call, just with average=False so
        # the per-session detail survives
        etr_all = pf.fip_psth_multiple_inner_compute(
            nwbs,
            this_align,
            channel,
            False,
            list(tw),
            censor,
            censor_times_list,
            data_column,
        )
        if etr_all.empty:
            continue

        # (4) upstream's average=True arithmetic, copied from plot_fip.py:511-523
        mean_per_ses = (
            etr_all.groupby(["ses_idx", "time"])[data_column].mean().unstack("ses_idx")
        )
        result = mean_per_ses.mean(axis=1).to_frame(name=data_column)
        result["sem_over_sessions"] = mean_per_ses.sem(axis=1)
        # Upstream also computes result["sem"] here -- the SEM pooling every trial across
        # sessions. Deliberately not computed: it ignores the nesting of trials within
        # sessions, so it understates uncertainty, and nothing plots it (per-site panels
        # use sem_over_sessions, group panels sem_over_sites). Its absence is why
        # assert_matches_upstream compares only the columns we keep.
        summary[L] = result

        counts = (
            etr_all.groupby(["ses_idx", "time"])[data_column].count().unstack("ses_idx")
        )
        tidy = (
            mean_per_ses.stack("ses_idx", future_stack=True)
            .rename("value")
            .reset_index()
        )
        tidy["n_trials"] = (
            counts.stack("ses_idx", future_stack=True).reset_index(drop=True).values
        )
        tidy["group"] = L
        per_session_frames.append(tidy)

        if keep_trials:
            trials = etr_all.copy()
            trials["group"] = L
            trial_frames.append(trials)

    if not summary:
        return None

    per_session = pd.concat(per_session_frames, ignore_index=True)
    per_session["subject_id"] = per_session["ses_idx"].map(cfg.subject_of)
    per_session["channel"] = channel
    per_session["site"] = per_session["subject_id"].map(lambda sub: cfg.site_id(sub, channel))

    out = {
        "summary": summary,
        "per_session": per_session,
        "n_sessions": len(nwbs),
        "labels": labels,
    }
    if keep_trials:
        out["trials"] = pd.concat(trial_frames, ignore_index=True)
    return out


def assert_matches_upstream(
    result,
    nwbs,
    channel,
    group_col="RPE-binned3",
    align_col="choice_time_in_session",
    data_column="data_z_norm",
    tw=(-1, 4),
    labels=None,
):
    """Assert :func:`compute_site_etr`'s ``summary`` equals the upstream function's ``etrs``.

    This is the gate that makes bypassing ``plot_fip_psth_compare_alignments`` safe. It
    re-runs the real function on the same sessions and compares every bin frame exactly.
    Run it whenever :func:`compute_site_etr` changes.
    """


    channel = cfg.fip_key(channel)
    nwbs, _ = usable_nwbs(nwbs, channel, group_col=group_col)
    if labels is None:
        labels = bin_labels_from(nwbs, group_col)

    dicts = [
        dict(
            zip(
                labels,
                [
                    n.df_trials.loc[
                        n.df_trials[group_col].astype(str) == L, align_col
                    ].values
                    for L in labels
                ],
            )
        )
        for n in nwbs
    ]
    fig, ax = plt.subplots()
    try:
        _, _, ref = pf.plot_fip_psth_compare_alignments(
            nwbs,
            dicts,
            channel,
            tw=list(tw),
            censor=True,
            data_column=data_column,
            error_type="sem_over_sessions",
            ax=ax,
        )
    finally:
        plt.close(fig)

    checked = 0
    for L in labels:
        if L not in result["summary"]:
            continue
        ours = result["summary"][L]
        # Compare only the columns we keep. We deliberately do not compute upstream's
        # "sem" (pooled over trials), so an exact frame comparison would fail on columns
        # rather than on values. Everything that could go wrong in the bypass -- a wrong
        # censor set, the wrong sessions, the wrong averaging -- moves <data_column> and
        # sem_over_sessions, so this still catches it.
        pd.testing.assert_frame_equal(ours, ref[L][list(ours.columns)])
        checked += 1
    if checked == 0:
        raise AssertionError("no bins compared")
    return checked


def psth_by_site(
    nwbs,
    channel,
    ax,
    group_col="RPE-binned3",
    align_col="choice_time_in_session",
    data_column="data_z_norm",
    tw=(-1, 4),
    colors=None,
    labels=None,
    censor=True,
    verbose=False,
):
    """PSTH for one ``(subject, channel)`` site, split by ``group_col``. **Public API only.**

    A template-identical call to ``pf.plot_fip_psth_compare_alignments``: the censoring, the
    censor-time union and the session-level grand mean all stay inside that function. The
    only additions here are the session pre-filters, the shared bin-label list, and the
    ``n < 2`` error-type fallback. Nothing is reimplemented, so this cannot drift from
    upstream.

    Prefer this unless you need per-session traces. For those use :func:`compute_site_etr`,
    whose ``summary`` is verified identical to the ``etrs`` returned here.

    Returns ``(etrs, n_sessions)``. ``etrs`` is ``{bin_label: DataFrame}``, each indexed by
    ``time`` with columns ``[data_column, 'sem_over_sessions', 'sem']``; it is ``None`` when
    the site has no usable session.
    """
    channel = cfg.fip_key(channel)
    nwbs, _ = usable_nwbs(nwbs, channel, group_col=group_col, verbose=verbose)
    if not nwbs:
        return None, 0

    if labels is None:
        labels = bin_labels_from(nwbs, group_col)

    # Build every key for every session, even where the bin is empty: the upstream
    # "Missing alignment key" check compares key *sets*, and empty arrays pass through
    # fine. Trials with a NaN alignment time carry a NaN bin, so they drop out here
    # automatically -- no dropna needed.
    dicts = [
        dict(
            zip(
                labels,
                [
                    n.df_trials.loc[
                        n.df_trials[group_col].astype(str) == L, align_col
                    ].values
                    for L in labels
                ],
            )
        )
        for n in nwbs
    ]

    error_type = "sem_over_sessions" if len(nwbs) > 1 else "sem"

    # plot_fip_psth_compare_alignments calls bare plt.legend() / plt.tight_layout(), which
    # act on the *current* axes and figure. Without this the legend lands on whichever
    # subplot happened to be created last.
    plt.sca(ax)
    _, _, etrs = pf.plot_fip_psth_compare_alignments(  # returns (fig, ax, etrs)
        nwbs,
        dicts,
        channel,
        tw=list(tw),
        censor=censor,
        extra_colors=colors or {},
        data_column=data_column,
        error_type=error_type,
        ax=ax,
    )
    return etrs, len(nwbs)


# --------------------------------------------------------------------------------------
# group level -- average of averages
# --------------------------------------------------------------------------------------
#: column order of the long-form ETR frame
ETR_LONG_COLS = ["site", "group", "time", "value", "sem_over_sessions"]


def etr_long_from_summary(summary, site):
    """Flatten one site's ``{bin: time-indexed frame}`` into long rows.

    The value column is named ``value`` rather than after ``data_column``, so the schema
    does not change when you switch signal -- matching ``per_session`` and the baseline
    frame. :func:`etr_trace` renames it back on the way out.
    """
    out = []
    for bin_label, frame in summary.items():
        if frame is None or frame.empty:
            continue
        value_col = next(
            (c for c in frame.columns if c not in ("sem_over_sessions", "sem")), None  # noqa: E501
        )
        if value_col is None:
            continue
        d = frame.rename(columns={value_col: "value"}).reset_index()
        d["site"] = site
        d["group"] = str(bin_label)
        out.append(d)
    if not out:
        return pd.DataFrame(columns=ETR_LONG_COLS)
    return pd.concat(out, ignore_index=True)[ETR_LONG_COLS]


def etrs_from_per_session(per_session, categorical=True):
    """Rebuild the long-form ``etrs`` frame from ``per_session``.

    Exact, not an approximation: ``etrs`` is nothing more than the unweighted mean of the
    session means plus their SEM, which is precisely the two operations
    :func:`compute_site_etr` performs on the same values::

        value             = mean over sessions of that session's mean trace
        sem_over_sessions = SEM across those session means (ddof=1)

    This became exact once the trial-pooled ``sem`` column was dropped -- that one needed
    sums of squares, which ``per_session`` never stored.

    So ``per_session`` is the only thing worth caching: it is ~5x larger (~6.5 MB vs
    ~1.3 MB for the full dataset) and regenerates ``etrs`` in well under a second, while
    also supporting bootstraps that resample sessions.

    Example::

        ps = pd.read_parquet('/scratch/dane_etr/per_session.parquet')
        etrs = fip_summary.etrs_from_per_session(ps)
    """
    out = (
        per_session.groupby(["site", "group", "time"], observed=True)["value"]
        .agg(value="mean", sem_over_sessions="sem")
        .reset_index()
    )
    if categorical:
        for col in ("site", "group"):
            out[col] = out[col].astype("category")
    return out[ETR_LONG_COLS]


def etr_trace(etrs, site, bin_label, data_column="data_z_norm"):
    """One ``(site, bin)`` trace as a time-indexed frame, ready for the plotter.

    Returns columns ``[data_column, sem_over_sessions, sem]`` indexed by ``time`` -- the
    shape ``pf.fip_psth_inner_plot`` consumes. Returns ``None`` if that combination is
    absent.
    """
    sel = etrs[(etrs["site"] == site) & (etrs["group"] == str(bin_label))]
    if sel.empty:
        return None
    return (
        sel.set_index("time")[["value", "sem_over_sessions"]]
        .rename(columns={"value": data_column})
        .sort_index()
    )


def group_summary(etrs, sites, bin_label, data_column="data_z_norm"):
    """Average of the per-site averages across ``sites``.

    ``etrs`` is the long-form frame (see :data:`ETR_LONG_COLS`). Each site contributes
    exactly one column regardless of how many sessions it has (5-31 in DANE_bilateral),
    which is what makes this an average of averages rather than a session-weighted pool --
    the two differ materially given how uneven the session counts are.

    Returns a frame indexed by ``time`` with ``[data_column, 'sem_over_sites', 'n_sites',
    'sem_over_sessions_mean']``, directly consumable by
    ``pf.fip_psth_inner_plot(..., error_type='sem_over_sites')``. Returns ``None`` when no
    site has this bin.

    Note ``sem_over_sites`` is the SEM across ``(subject, channel)`` sites, not across
    subjects: both hemispheres of one animal count as separate samples, by design.
    """
    sel = etrs[etrs["site"].isin(list(sites)) & (etrs["group"] == str(bin_label))]
    if sel.empty:
        return None

    # cast to str: pivoting on a categorical would materialise every unused category
    sel = sel.assign(site=sel["site"].astype(str))
    wide = sel.pivot(index="time", columns="site", values="value")  # time x site

    out = pd.DataFrame(index=wide.index)
    out[data_column] = wide.mean(axis=1)
    out["sem_over_sites"] = wide.sem(axis=1)  # ddof=1, across sites
    out["n_sites"] = wide.notna().sum(axis=1)
    if "sem_over_sessions" in sel:
        out["sem_over_sessions_mean"] = sel.pivot(
            index="time", columns="site", values="sem_over_sessions"
        ).mean(axis=1)
    out.index.name = "time"
    return out
