"""
Reusable panels and figure assembly for the DA/NE paper figures.

Two levels, from one pass over the data:

* **per site** -- one panel per ``(subject, channel)``, error = ``sem_over_sessions``
* **group** -- the average of those per-site averages, error = ``sem_over_sites``
  (SEM across ``(subject, channel)`` sites within a region)

Layout: one figure per region, with the group summary as its own figure. Rows are panel
types, columns are sites.

Keep/drop rules live in :mod:`shared.selection` and the ETR/group summaries in
:mod:`shared.fip_summary`; this module only arranges
axes and applies :mod:`figs.style`.
"""

from typing import NamedTuple

import matplotlib.pyplot as plt
import os

import matplotlib
import pandas as pd
import seaborn as sns
from aind_dynamic_foraging_basic_analysis.plot import plot_fip as pf
import argparse

from shared import selection
from shared import config as cfg
from shared import fip_summary as fs
from shared import style as st

__all__ = [
    "RPE_GROUP_COL",
    "HISTORY_COL",
    "ALIGN_COL",
    "PSTH_DATA_COLUMN",
    "BASELINE_DATA_COLUMN",
    "PSTH_WINDOW",
    "HISTORY_MAX",
    "MIN_TRIALS_PER_GROUP",
    "SitePanels",
    "compute_psth_panels",
    "compute_baseline_panels",
    "plot_psth_region_figure",
    "plot_psth_group_figure",
    "plot_baseline_region_figure",
    "pool_baseline_by_region",
    "plot_baseline_group_figure",
    "tidy_psth_axis",
]

# --------------------------------------------------------------------------------------
# What these figures plot. These are per-figure choices, not dataset facts, so they live
# here rather than in config -- they will not always be the same, and another figure can
# split by a different column, align to a different event, or use a different window
# without touching shared settings. Every function below takes them as a default argument,
# so a caller can override per call.
# --------------------------------------------------------------------------------------
#: trial column the PSTHs are split by. Categories are
#: ``['-1.0','-0.67','-0.33','-0.0','0.33','0.67']`` -- note the literal ``'-0.0'``.
#: Always read them from ``.cat.categories``, never hand-write them.
RPE_GROUP_COL = "RPE-binned3"

#: signed run length of rewards (+) or omissions (-) preceding a trial
HISTORY_COL = "num_reward_past"

#: event the PSTHs are aligned to
ALIGN_COL = "choice_time_in_session"

#: PSTH signal: z-scored df/f with the per-trial baseline **removed** (lives in ``df_fip``)
PSTH_DATA_COLUMN = "data_z_norm"

#: baseline-panel signal: z-scored df/f with the baseline **retained**. The quantity being
#: plotted *is* the baseline, so the norm version would zero it out. Per-trial values live
#: in ``df_trials`` as ``f"{BASELINE_DATA_COLUMN}_{channel}_baseline"``.
BASELINE_DATA_COLUMN = "data_z"

#: PSTH time window, seconds relative to the alignment event
PSTH_WINDOW = (-1.0, 4.0)

#: largest |num_reward_past| run length shown in the baseline panel (bins -6..+6)
HISTORY_MAX = 6

#: a (session, bin) cell needs at least this many trials to enter a summary
MIN_TRIALS_PER_GROUP = 5


# --------------------------------------------------------------------------------------
# low-level plotting (moved from rachel_analysis_utils.plot_utils)
# --------------------------------------------------------------------------------------
def plot_site_psth(
    ax,
    etrs,
    site,
    labels,
    colors,
    data_column="data_z_norm",
    error_type="sem_over_sessions",
    linewidth=None,
):
    """Redraw one site's cached PSTH onto ``ax``.

    ``etrs`` is the long-form frame; ``site`` selects which site to draw. This replays
    already-computed traces rather than recomputing them -- which is what lets the region
    figures and the group figure come out of a single pass over the data.

    Note this is *not* plot_group_psth with one site: the per-site rows carry
    ``sem_over_sessions`` and ``sem``, whereas a group summary carries ``sem_over_sites``.
    """
    drawn = 0
    for L in labels:
        frame = fs.etr_trace(etrs, site, L, data_column=data_column)
        if frame is None or error_type not in frame:
            continue
        pf.fip_psth_inner_plot(ax, frame, colors.get(L, ""), L, data_column, error_type)
        drawn += 1
        if linewidth is not None:
            # the trace just drawn; set it here rather than sweeping ax.get_lines()
            # afterwards, which would also catch the axvline below
            ax.get_lines()[-1].set_linewidth(linewidth)
    ax.axvline(0, color="k", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def plot_group_psth(
    ax,
    etrs,
    sites,
    labels,
    colors,
    data_column="data_z_norm",
    error_type="sem_over_sites",
    linewidth=None,
):
    """Draw the group mean for every bin onto ``ax``.

    ``linewidth`` applies to the traces only, not to the zero marker.

    Returns ``{bin_label: summary_frame}`` so the numbers behind the figure stay available.
    """
    summaries = {}
    for L in labels:
        summary = fs.group_summary(etrs, sites, L, data_column=data_column)
        if summary is None:
            continue
        # fip_psth_inner_plot only does etr[data_column] +/- etr[error_type], so a new
        # error-column name plugs in with no upstream change.
        pf.fip_psth_inner_plot(ax, summary, colors.get(L, ""), L, data_column, error_type)
        if linewidth is not None:
            # the trace just drawn; set it here rather than sweeping ax.get_lines()
            # afterwards, which would also catch the axvline below
            ax.get_lines()[-1].set_linewidth(linewidth)
        summaries[L] = summary

    ax.axvline(0, color="k", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return summaries


def plot_baseline_panel(ax, frame, level="site", colors=None, site=None):
    """Bar-plot one level of a ``summarize_trial_metric`` / ``pool_trial_metric``
    frame. Returns ``ax``.
    """
    sel = frame[frame["level"] == level] if "level" in frame else frame
    if site is not None and "site" in sel:
        sel = sel[sel["site"] == site]
    sel = sel.sort_values("group")
    if sel.empty:
        ax.axis("off")
        return ax

    ax.bar(sel["group"], sel["value"], yerr=sel["sem"], color=colors, capsize=3)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(sorted(sel["group"].unique()))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def tidy_psth_axis(ax, title="", xlabel="", ylabel="", drop_legend=True):
    """Strip the title/label/legend that the upstream plotter sets on every axis."""
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=9)
    legend = ax.get_legend()
    if drop_legend and legend is not None:
        legend.remove()
    return ax


class SitePanels(NamedTuple):
    """What one PSTH pass over the data produces.

    Unpacks as a tuple, but prefer the field names -- the arity may grow.

    ``etrs``
        long frame ``[site, group, time, value, sem_over_sessions, sem]`` -- the per-site
        mean traces, one row per (site, bin, timepoint). All the PSTH figures are drawn
        from this, so replotting is free. ``site``/``group`` are ``category`` dtype, which
        keeps it ~1.5 MB for the full dataset; leave them as plain strings and it
        quadruples. Slice with ``fs.etr_trace(etrs, site, bin)`` to get the
        time-indexed frame the plotter wants.
    ``n_sessions``
        ``{site: int}``, the sessions that actually contributed.
    ``per_session``
        tidy ``[ses_idx, subject_id, site, channel, group, time, value, n_trials]``,
        concatenated over sites. Empty when ``save_etr_for_bootstraps=False``. This is what
        makes a bootstrap that resamples *sessions* possible; ``etrs`` alone cannot support
        one, because sessions are already averaged away in it.

    The ``num_reward_past`` baseline is a separate pass -- see
    :func:`compute_baseline_panels`.
    """

    etrs: dict
    n_sessions: dict
    per_session: pd.DataFrame


def compute_psth_panels(
    nwbs_by_subject,
    inventory,
    labels,
    colors=None,
    data_column=PSTH_DATA_COLUMN,
    group_col=RPE_GROUP_COL,
    align_col=ALIGN_COL,
    tw=PSTH_WINDOW,
    save_etr_for_bootstraps=True,
    verbose=True,
):
    """Run the single expensive pass: one PSTH computation per site.

    ``nwbs_by_subject`` is ``{subject_id: [nwb, ...]}`` (e.g. from
    ``r_utils.split_nwbs_by_subject``); ``inventory`` is a
    :func:`shared.selection.build_site_inventory` frame.

    ``save_etr_for_bootstraps`` (default ``True``) keeps each session's own mean trace in
    ``per_session``, which is what a bootstrap resampling *sessions* needs -- ``etrs``
    alone cannot support one, since sessions are averaged away in it. It routes through
    :func:`shared.fip_summary.compute_site_etr`.

    Set it to ``False`` to go through :func:`shared.fip_summary.psth_by_site`
    instead, which calls only the public ``plot_fip_psth_compare_alignments``. The mean
    traces are identical either way -- ``fs.assert_matches_upstream`` enforces that
    -- but ``per_session`` comes back empty.

    For trial-level frames (a fully hierarchical bootstrap, single-trial heatmaps) call
    :func:`shared.fip_summary.compute_site_etr` per site with

    ``colors`` is only needed when ``save_etr_for_bootstraps=False``, since that path draws
    as a side effect.

    Returns a :class:`SitePanels`.
    """
    etr_frames, n_by_site, session_frames = [], {}, []
    scratch_fig = scratch_ax = None
    if not save_etr_for_bootstraps:
        # psth_by_site draws as a side effect; give it somewhere to throw the ink
        scratch_fig, scratch_ax = plt.subplots()

    try:
        for row in inventory.itertuples():
            subject_nwbs = nwbs_by_subject.get(row.subject_id, [])
            if not subject_nwbs:
                continue

            if not save_etr_for_bootstraps:
                scratch_ax.clear()
                etrs, n = fs.psth_by_site(
                    subject_nwbs,
                    row.channel,
                    scratch_ax,
                    group_col=group_col,
                    align_col=align_col,
                    data_column=data_column,
                    tw=tw,
                    colors=colors or {},
                    labels=labels,
                )
            else:
                res = fs.compute_site_etr(
                    subject_nwbs,
                    row.channel,
                    group_col=group_col,
                    align_col=align_col,
                    data_column=data_column,
                    tw=tw,
                    labels=labels,
                )
                if res is None:
                    etrs, n = None, 0
                else:
                    etrs, n = res["summary"], res["n_sessions"]
                    session_frames.append(res["per_session"])

            if not etrs:
                if verbose:
                    print(f"  {row.site}: no usable session, skipped")
                continue

            etr_frames.append(fs.etr_long_from_summary(etrs, row.site))
            n_by_site[row.site] = n
            if verbose:
                print(f"  {row.site}: {n} sessions")
    finally:
        if scratch_fig is not None:
            plt.close(scratch_fig)

    etrs_long = (
        pd.concat(etr_frames, ignore_index=True)
        if etr_frames
        else pd.DataFrame(columns=fs.ETR_LONG_COLS)
    )
    for col in ("site", "group"):
        if col in etrs_long:
            etrs_long[col] = etrs_long[col].astype("category")

    per_session = (
        pd.concat(session_frames, ignore_index=True) if session_frames else pd.DataFrame()
    )
    return SitePanels(etrs_long, n_by_site, per_session)


# --------------------------------------------------------------------------------------
# per-trial metric (the num_reward_past baseline panel)
# --------------------------------------------------------------------------------------
_METRIC_COLS = [
    "level", "region", "site", "subject_id", "channel",
    "ses_idx", "group", "value", "sem", "n",
]


def summarize_trial_metric(
    nwbs,
    channel,
    data_column="data_z",
    group_col="num_reward_past",
    region_map=None,
    window=(-7, 7),
    min_trials_per_group=5,
    shift_by_one=True,
):
    """Two-stage summary of a per-trial metric for one site.

    Pure ``df_trials``; the PSTH plotter is not involved. The value column is
    ``f'{data_column}_{channel}_baseline'``. ``data_column`` is ``'data_z'`` here, **not**
    ``'data_z_norm'`` -- the quantity being plotted *is* the baseline, so the norm version
    would zero it out.

    Stages mirror the PSTH hierarchy as far as one site goes:

    ``level == 'session'``
        one row per session x bin; ``value`` is the mean over that session's trials,
        ``sem`` is across trials, ``n`` is the trial count (cells below
        ``min_trials_per_group`` are dropped).
    ``level == 'site'``
        one row per bin; ``value`` is the mean of the session means, ``sem`` is across
        **sessions**, ``n`` is the session count.

    There is deliberately no region level here -- this function sees one subject and one
    channel, so it has nothing to pool. Use :func:`pool_trial_metric` across sites for that.

    ``shift_by_one`` applies the template's ``groupby('ses_idx')[group_col].shift(1)``, so
    the baseline of trial *t* is indexed by the reward history *entering* it.

    Returns one long frame with ``level`` in ``{'session', 'site'}``.
    """
    region_map = cfg.REGION_MAP if region_map is None else region_map
    regions = {cfg.fip_key(k): v for k, v in region_map.items()}
    channel = cfg.fip_key(channel)
    value_col = f"{data_column}_{channel}_baseline"
    shifted = f"{group_col}_baseline"

    kept, _ = selection.usable_nwbs(nwbs, channel, group_col=group_col)
    frames = [
        n.df_trials
        for n in kept
        if value_col in n.df_trials and group_col in n.df_trials
    ]
    if not frames:
        return pd.DataFrame(columns=_METRIC_COLS)

    df = pd.concat(frames, ignore_index=True)
    if shift_by_one:
        df[shifted] = df.groupby("ses_idx")[group_col].shift(1)
    else:
        df[shifted] = df[group_col]

    lo, hi = window
    df = df[(df[shifted] > lo) & (df[shifted] < hi)]
    df = df.dropna(subset=[value_col, shifted])
    if df.empty:
        return pd.DataFrame(columns=_METRIC_COLS)

    df = df.copy()
    df["subject_id"] = df["ses_idx"].map(cfg.subject_of)
    df["group"] = df[shifted].astype(int)

    # stage 1: trial -> session
    per_ses = (
        df.groupby(["subject_id", "ses_idx", "group"])[value_col]
        .agg(value="mean", sem="sem", n="count")
        .reset_index()
    )
    per_ses = per_ses[per_ses["n"] >= min_trials_per_group]
    if per_ses.empty:
        return pd.DataFrame(columns=_METRIC_COLS)

    # stage 2: session -> site (SEM across sessions)
    per_site = (
        per_ses.groupby(["subject_id", "group"])["value"]
        .agg(value="mean", sem="sem", n="count")
        .reset_index()
    )

    # No third stage here. Pooling across sites is pool_trial_metric's job: this function
    # is called with one subject and one channel, so a "group" level computed here would
    # average a single value and come back as the site mean with n=1 and sem=NaN -- a row
    # labelled "group" that is not the region value is worse than no row at all.

    per_ses["level"] = "session"
    per_site["level"] = "site"
    per_site["ses_idx"] = pd.NA

    out = pd.concat([per_ses, per_site], ignore_index=True)
    out["channel"] = channel
    out["region"] = regions.get(channel)
    out["site"] = [
        cfg.site_id(s, channel) if pd.notna(s) else pd.NA for s in out["subject_id"]
    ]
    return (
        out[_METRIC_COLS]
        .sort_values(["level", "site", "group"], na_position="last")
        .reset_index(drop=True)
    )


def pool_trial_metric(frames):
    """Pool per-site :func:`summarize_trial_metric` frames into a region-level summary.

    Takes the ``level == 'site'`` rows from each site and averages across sites, with SEM
    across sites -- the same average-of-averages rule as ``fip_summary.group_summary``. Returns a
    frame with ``[group, value, sem, n, level]`` where ``n`` counts sites.
    """
    usable = [
        f[f["level"] == "site"] for f in frames if f is not None and not f.empty
    ]
    if not usable:
        return None
    sites = pd.concat(usable, ignore_index=True)
    if sites.empty:
        return None
    out = (
        sites.groupby("group")["value"]
        .agg(value="mean", sem="sem", n="count")
        .reset_index()
    )
    out["level"] = "group"
    return out


def compute_baseline_panels(
    nwbs_by_subject,
    inventory,
    data_column=BASELINE_DATA_COLUMN,
    group_col=HISTORY_COL,
    history_max=HISTORY_MAX,
    min_trials_per_group=MIN_TRIALS_PER_GROUP,
    verbose=True,
):
    """Baseline-vs-``num_reward_past`` summaries, one per site.

    Independent of :func:`compute_psth_panels`: this reads only ``df_trials`` and never
    touches the photometry traces, so it runs in seconds rather than minutes. Keeping the
    two passes separate means you can re-run either without paying for the other.

    Note the signal differs from the PSTH's on purpose: this uses ``data_z`` (baseline
    **retained**), because the baseline *is* the quantity being plotted. The PSTH uses
    ``data_z_norm``, with the baseline removed.

    Returns **one long DataFrame** covering every site, with a ``level`` column in
    ``{'session', 'site'}``:

    ``level == 'session'``
        one row per site x session x bin; mean over that session's trials.
    ``level == 'site'``
        one row per site x bin; mean of the session means, ``sem`` across sessions.

    Each row carries ``site``, ``subject_id``, ``channel`` and ``region``, so slice it with
    ``.query()`` rather than looking anything up by key::

        base.query("site == '808057|latNAcc(L)-DA' and level == 'site'")
        base.query("region == 'latNAcc' and level == 'site'")

    There is no region level in here -- see :func:`pool_baseline_by_region`.
    """
    frames = []
    for row in inventory.itertuples():
        subject_nwbs = nwbs_by_subject.get(row.subject_id, [])
        if not subject_nwbs:
            continue
        frame = summarize_trial_metric(
            subject_nwbs,
            row.channel,
            data_column=data_column,
            group_col=group_col,
            region_map=cfg.REGION_MAP,
            window=(-history_max - 1, history_max + 1),
            min_trials_per_group=min_trials_per_group,
        )
        if frame is None or frame.empty:
            if verbose:
                print(f"  {row.site}: no baseline data, skipped")
            continue
        frames.append(frame)
        if verbose:
            print(f"  {row.site}: {frame.ses_idx.nunique()} sessions")

    if not frames:
        return pd.DataFrame(columns=_METRIC_COLS)
    return pd.concat(frames, ignore_index=True)


def plot_psth_region_figure(
    region,
    inventory,
    etrs,
    n_by_site,
    labels,
    colors,
    data_column=PSTH_DATA_COLUMN,
    panel_w=2.4,
    panel_h=2.6,
):
    """PSTHs for one ``region``: one panel per ``(subject, channel)`` site.

    Redraws from the cached ``etrs`` rather than recomputing. For the baseline bars see
    :func:`plot_baseline_region_figure`.
    """
    in_region = inventory.loc[inventory["region"] == region, "site"].tolist()
    have = set(etrs["site"].astype(str))
    sites = [s for s in in_region if s in have]
    if not sites:
        return None

    fig, axes = plt.subplots(
        1,
        len(sites),
        figsize=(panel_w * len(sites), panel_h),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for j, site in enumerate(sites):
        subject_id, channel = fs.split_site_id(site)

        ax = axes[0, j]
        # Replay this site's cached frames, which carry sem_over_sessions. Routing a
        # single site through plot_group_psth would not work: a group summary carries
        # sem_over_sites instead.
        plot_site_psth(
            ax,
            etrs,
            site,
            labels,
            colors,
            data_column=data_column,
            error_type="sem_over_sessions",
            linewidth=st.UNIT_LINEWIDTH,
        )
        tidy_psth_axis(
            ax,
            title=f"{subject_id}\n{channel}",
            xlabel="Time (s)",
            ylabel=data_column if j == 0 else "",
        )
        ax.text(
            0.03,
            0.05,
            f"n={n_by_site.get(site, 0)}",
            transform=ax.transAxes,
            fontsize=8,
            ha="left",
            va="bottom",
        )

    handles = [
        plt.Line2D([], [], color=colors[L], label=L) for L in labels if L in colors
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=8,
    )
    fig.suptitle(f"{region} — PSTH per subject × channel", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    return fig


def pool_baseline_by_region(inventory, baseline, regions=None):
    """Pool per-site baselines into region-level values, and show the working.

    This is the computation behind :func:`plot_baseline_group_figure`, exposed so you can
    check the pooling rather than trust the figure. Each site contributes **one** value per
    bin, so both hemispheres of a mouse enter as two independent samples and a site with 31
    sessions counts the same as one with 5.

    Returns a long frame, one row per ``(region, bin)``:

    ======== ======================================================================
    column   meaning
    ======== ======================================================================
    value    mean of the per-site means
    sem      SEM **across sites**, ``std(ddof=1)/sqrt(n)``
    n        sites actually contributing at this bin (NaNs skipped)
    n_sites  sites in this region that have baseline data at all
    sites    the contributing site ids, so you can see L and R are both in there
    ======== ======================================================================

    ``n`` below ``n_sites`` means some site had no data in that bin. The PSTH equivalent is
    :func:`shared.fip_summary.group_summary`.
    """
    regions = regions or [
        r for r in cfg.REGION_ORDER if (inventory["region"] == r).any()
    ]
    cols = ["region", "group", "value", "sem", "n", "n_sites", "sites"]

    rows = []
    for region in regions:
        in_region = inventory.loc[inventory["region"] == region, "site"].tolist()
        sel = baseline[baseline["site"].isin(in_region)]
        used = sorted(sel["site"].unique())
        # pool_trial_metric takes a list of frames; one frame holding every site of this
        # region gives the identical result, since it concatenates before grouping
        pooled = pool_trial_metric([sel])
        if pooled is None or pooled.empty:
            continue
        pooled = pooled.copy()
        pooled["region"] = region
        pooled["n_sites"] = len(used)
        pooled["sites"] = ", ".join(sorted(used))
        rows.append(pooled)

    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.concat(rows, ignore_index=True)[cols]


def plot_baseline_region_figure(
    region,
    inventory,
    baseline,
    data_column=BASELINE_DATA_COLUMN,
    group_col=HISTORY_COL,
    panel_w=2.4,
    panel_h=2.6,
):
    """Baseline-vs-``num_reward_past`` bars for one ``region``, one panel per site.

    The per-site level: each bar is the mean of that site's session means, with SEM across
    sessions.
    """
    in_region = inventory.loc[inventory["region"] == region, "site"].tolist()
    per_site = baseline[
        baseline["site"].isin(in_region) & (baseline["level"] == "site")
    ]
    sites = [s for s in in_region if s in set(per_site["site"])]
    if not sites:
        return None

    fig, axes = plt.subplots(
        1,
        len(sites),
        figsize=(panel_w * len(sites), panel_h),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for j, site in enumerate(sites):
        subject_id, channel = fs.split_site_id(site)
        ax = axes[0, j]
        sel = per_site[per_site["site"] == site]
        plot_baseline_panel(
            ax,
            sel,
            colors=sns.color_palette(st.BASELINE_PALETTE, len(sel)),
        )
        ax.set_title(f"{subject_id}\n{channel}", fontsize=9)
        ax.set_xlabel(group_col, fontsize=9)
        ax.set_ylabel(f"{data_column} baseline" if j == 0 else "", fontsize=9)

    fig.suptitle(f"{region} — baseline per subject × channel", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_psth_group_figure(
    inventory,
    etrs,
    labels,
    colors,
    data_column=PSTH_DATA_COLUMN,
    regions=None,
    panel_w=3.2,
    panel_h=3.0,
    linewidth=None,
):
    """The PSTH summary figure: one panel per region.

    Each panel is the average of the per-site averages for that region, with
    ``sem_over_sites`` across ``(subject, channel)`` sites. For the baseline summary see
    :func:`plot_baseline_group_figure`.

    ``linewidth`` sets the width of the traces, defaulting to ``style.GROUP_LINEWIDTH``. It
    applies to the traces only — the zero marker keeps its own hairline width.
    """
    linewidth = st.GROUP_LINEWIDTH if linewidth is None else linewidth
    regions = regions or [
        r for r in cfg.REGION_ORDER if (inventory["region"] == r).any()
    ]
    fig, axes = plt.subplots(
        1,
        len(regions),
        figsize=(panel_w * len(regions), panel_h),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for j, region in enumerate(regions):
        in_region = inventory.loc[inventory["region"] == region, "site"].tolist()
        have = set(etrs["site"].astype(str))
        sites = [s for s in in_region if s in have]

        ax = axes[0, j]
        summaries = plot_group_psth(
            ax,
            etrs,
            sites,
            labels,
            colors,
            data_column=data_column,
            error_type="sem_over_sites",
            linewidth=linewidth,
        )
        tidy_psth_axis(
            ax,
            title=f"{region}  (n={len(sites)} sites)",
            xlabel="Time (s)",
            ylabel=data_column if j == 0 else "",
        )
        if not summaries:
            ax.axis("off")

    handles = [
        plt.Line2D([], [], color=colors[L], label=L) for L in labels if L in colors
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Group PSTH — average of (subject × channel) averages, ±SEM over sites",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.92))
    return fig


def plot_baseline_group_figure(
    inventory,
    baseline,
    data_column=BASELINE_DATA_COLUMN,
    group_col=HISTORY_COL,
    regions=None,
    panel_w=3.2,
    panel_h=3.0,
):
    """The baseline summary figure: one panel per region.

    Each bar is the mean of the per-site means for that region, with SEM across sites --
    the same average-of-averages rule as the PSTH group figure.

    Returns ``(fig, pooled)``, where ``pooled`` is the full
    :func:`pool_baseline_by_region` frame for **every** region drawn -- including the
    contributing site ids, so the pooling can be checked rather than assumed. The figure is
    drawn from that same frame, so the two cannot disagree.
    """
    regions = regions or [
        r for r in cfg.REGION_ORDER if (inventory["region"] == r).any()
    ]
    pooled = pool_baseline_by_region(inventory, baseline, regions=regions)

    fig, axes = plt.subplots(
        1,
        len(regions),
        figsize=(panel_w * len(regions), panel_h),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for j, region in enumerate(regions):
        ax = axes[0, j]
        sel = pooled[pooled["region"] == region].sort_values("group")
        if sel.empty:
            ax.axis("off")
            continue
        plot_baseline_panel(
            ax,
            sel,
            colors=sns.color_palette(st.BASELINE_PALETTE, len(sel)),
        )
        ax.set_title(
            f"{region}  (n={int(sel['n_sites'].iloc[0])} sites)", fontsize=9
        )
        ax.set_xlabel(group_col, fontsize=9)
        ax.set_ylabel(f"{data_column} baseline" if j == 0 else "", fontsize=9)

    fig.suptitle(
        "Group baseline — average of per-site averages, ±SEM over sites",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig, pooled




def save(fig, name, fig_dir, tag):
    if fig is None:
        return
    path = os.path.join(fig_dir, f"{name}_{tag}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)

def default_fig_name(data_dir, subject=None, regions=None, base="psth_by_subject_and_group"):
    """``<base>_<data name>[_<regions>][_<subject>]``, e.g.
    ``psth_by_subject_and_group_DANE_bilateral_PL_800886``.

    The data name is the path after ``/data/`` (``/`` becomes ``_``); regions are joined
    with ``-``. Regions and subject are left out when not given.
    """
    d = os.path.normpath(str(data_dir))
    d = d.split("/data/", 1)[1] if "/data/" in d + "/" and d.startswith("/data/") else os.path.basename(d)
    parts = [base, d.strip("/").replace("/", "_")]
    if regions:
        parts.append("-".join(regions))
    if subject is not None:
        parts.append(str(subject))
    return "_".join(parts)


def main(data_dir, subject=None, out_dir="/scratch", regions=None, fig_name=None):
    """Compute and save the PSTH and baseline figures as PDFs.

    One figure, one folder: every PDF goes to ``<out_dir>/<fig_name>/`` as
    ``<panel>_<subject or all>.pdf``. ``fig_name`` defaults to
    :func:`default_fig_name` (built from ``data_dir``, ``regions`` and ``subject``); pass
    one to override it.

    ``subject=None`` uses every subject. ``regions`` limits the per-region figures and the
    inventory (default: all in ``config.REGION_ORDER``). Paths are arguments so the module
    stays free of capsule-specific constants.
    """


    matplotlib.use("Agg")  # here, not at import, so notebooks keep their own backend
    from rachel_analysis_utils import nwb_utils as r_utils

    fig_name = fig_name or default_fig_name(data_dir, subject, regions)
    fig_dir = os.path.join(out_dir, fig_name)  # all outputs of this figure live here
    os.makedirs(fig_dir, exist_ok=True)
    regions = list(regions) if regions else list(cfg.REGION_ORDER)

    nwb_list, *_ = r_utils.load_nwb_list(data_dir, load_fip=True)
    by_subject = r_utils.split_nwbs_by_subject(nwb_list)
    if subject is not None:
        if subject not in by_subject:
            raise KeyError(f"subject {subject!r} not found; have {sorted(by_subject)}")
        by_subject = {subject: by_subject[subject]}
    all_nwbs = [n for v in by_subject.values() for n in v]
    tag = subject or "all"

    inv = selection.build_site_inventory(
        all_nwbs,
        cfg.REGION_MAP,
        min_sessions=cfg.MIN_SESSIONS,
        group_col=RPE_GROUP_COL,
        channel_order=cfg.CHANNEL_ORDER,
    )
    inv = inv[inv["region"].isin(regions)]
    if inv.empty:
        raise SystemExit("no sites survive the inventory filters")

    labels = fs.bin_labels_from(all_nwbs, RPE_GROUP_COL)
    colors = st.bin_colors(labels)
    psth = compute_psth_panels(by_subject, inv, labels, colors)
    base = compute_baseline_panels(by_subject, inv)

    for region in regions:
        save(
            plot_psth_region_figure(region, inv, psth.etrs, psth.n_sessions, labels, colors),
            f"psth_{region}", fig_dir, tag,
        )
        save(plot_baseline_region_figure(region, inv, base), f"baseline_{region}", fig_dir, tag)
    save(plot_psth_group_figure(inv, psth.etrs, labels, colors), "psth_group", fig_dir, tag)
    fig, _pooled = plot_baseline_group_figure(inv, base)
    save(fig, "baseline_group", fig_dir, tag)

# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/``; as a module, because the file uses absolute imports of
# ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.psth_by_subject_and_group --data-dir /data/DANE_bilateral/
#     python -m analysis.psth_by_subject_and_group --data-dir /data/DANE_bilateral/ --subject 800886
#     python -m analysis.psth_by_subject_and_group --data-dir /data/DANE_bilateral/ --regions PL
#     python -m analysis.psth_by_subject_and_group --data-dir /data/DANE_bilateral/ --subject 800886 --regions PL latNAcc
#
# From Python or a notebook:
#
#     from analysis import psth_by_subject_and_group as pn
#     pn.main("/data/DANE_bilateral/")                                       # everything
#     pn.main("/data/DANE_bilateral/", subject="800886")                     # one subject
#     pn.main("/data/DANE_bilateral/", regions=["PL"])                       # one region
#     pn.main("/data/DANE_bilateral/", subject="800886", regions=["PL"])     # both
#
# ``subject`` is a single id (default: all). ``regions`` is a list from
# ``shared.config.REGION_ORDER`` -- PL, latNAcc, medNAcc (default: all). PDFs go to
# ``<out_dir>/<fig_name>/<panel>_<subject or all>.pdf``; ``out_dir`` defaults to /scratch.
# ``fig_name`` defaults to ``psth_by_subject_and_group_<data name>[_<regions>][_<subject>]``,
# e.g. ``..._DANE_bilateral_PL_800886``; pass ``--fig-name`` / ``fig_name=`` to override.
# A single subject may have sites below ``MIN_SESSIONS`` that get dropped.
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":


    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--subject", help="subject id; default is all subjects")
    p.add_argument("--data-dir", required=True, help="folder passed to load_nwb_list")
    p.add_argument("--out-dir", default="/scratch")
    p.add_argument("--fig-name", default=None,
                   help="folder under out-dir holding all PDFs; default is built from "
                        "data-dir, regions and subject")
    p.add_argument("--regions", nargs="+", help="e.g. PL latNAcc; default is all")
    a = p.parse_args()
    main(a.data_dir, a.subject, a.out_dir, a.regions, a.fig_name)
