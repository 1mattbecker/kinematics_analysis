"""Which sessions and sites go into an analysis: the session table and the keep/drop rules.

Every analysis applies these the same way, so they live in one place. Thresholds come from
:mod:`shared.config` (``MIN_SESSIONS``, ``REGION_MAP``, ``CHANNEL_ORDER``).

**Session table** -- which channels each session recorded, no traces. One row per
session x channel::

    ses_idx            subject_id  channel          has_RPE-binned3
    808057_2025-08-22  808057      latNAcc(L)-DA    True
    808057_2025-08-22  808057      PL(L)-LCAxonCa   True
    808057_2025-08-25  808057      latNAcc(L)-DA    False

``channel`` uses the ``df_fip['event']`` spelling. ``has_<group_col>`` is True if the session
has any non-NaN value in ``df_trials[group_col]`` (see :func:`has_group_data`). Two ways to
build it, same result:

:func:`session_table`
    from ``dummy_nwb`` objects that are already loaded.
:func:`session_table_from_asset`
    straight from the asset folders, reading only the channel names and the group columns.
:func:`add_channel`
    adds rows for a channel that is not in ``df_fip``, e.g. motion energy::

        table = add_channel(table, me_sessions, "ME-BottomCamera")
        sites = build_site_inventory(table, {**cfg.REGION_MAP, "ME-BottomCamera": "ME"})

**Keep/drop rules**

:func:`has_group_data`
    does a session have usable values in the grouping column (e.g. the RPE bins)?
:func:`usable_nwbs`
    sessions that recorded a channel, have ``df_fip`` and have group data.
:func:`build_site_inventory`
    one row per ``(subject, channel)`` site, dropping sites with fewer than
    ``MIN_SESSIONS`` sessions. Counts from a session table, built from the loaded sessions
    when given a list, so it works the same however the sessions were loaded.

A **site** is one ``(subject, channel)`` pair; see :func:`shared.config.site_id`.
Averaging and PSTH code is in :mod:`shared.fip_summary`.
"""

import warnings
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from shared import config as cfg

__all__ = [
    "session_table",
    "session_table_from_asset",
    "add_channel",
    "has_col",
    "has_group_data",
    "usable_nwbs",
    "build_site_inventory",
]


# --------------------------------------------------------------------------------------
# session table
# --------------------------------------------------------------------------------------
def has_col(group_col):
    """Name of the table column that flags data in ``group_col``, e.g. ``has_RPE-binned3``."""
    return f"has_{group_col}"


def _table(rows, group_cols):
    cols = ["ses_idx", "subject_id", "channel"] + [has_col(g) for g in group_cols]
    return pd.DataFrame(rows, columns=cols)


def _rows(ses_idx, channels, flags):
    return [
        [ses_idx, cfg.subject_of(ses_idx), cfg.fip_key(ch), *flags]
        for ch in channels
    ]


def session_table(nwbs, group_cols=("RPE-binned3",)):
    """Session table from loaded ``dummy_nwb`` objects (``load_fip=True``).

    Skips objects without ``df_fip`` and grouped objects (comma-joined ``session_id``).
    """
    rows = []
    for nwb in nwbs:
        ses = str(getattr(nwb, "session_id", ""))
        if "," in ses or not hasattr(nwb, "df_fip"):
            continue
        flags = [has_group_data(nwb, g) for g in group_cols]
        rows += _rows(ses, nwb.df_fip["event"].unique(), flags)
    return _table(rows, group_cols)


def session_table_from_asset(root, group_cols=("RPE-binned3",)):
    """Session table from an asset folder laid out as ``<root>/<subject>/<session>/``.

    The same folders ``rachel_analysis_utils.nwb_utils.load_nwb_list`` loads, but only
    ``df_fip['event']`` and the group columns of ``df_trials`` are read, so it is fast.
    """
    rows = []
    for fip in sorted(Path(root).glob("*/*/df_fip.parquet")):
        ses = fip.parent.name
        trials = fip.parent / "df_trials.parquet"
        names = set(pq.ParquetFile(trials).schema_arrow.names) if trials.exists() else set()
        flags = [
            g in names and bool(pd.read_parquet(trials, columns=[g])[g].notna().any())
            for g in group_cols
        ]
        rows += _rows(ses, pd.read_parquet(fip, columns=["event"])["event"].unique(), flags)
    return _table(rows, group_cols)


def add_channel(table, sessions, channel, verbose=True):
    """Add a ``channel`` row for each session in ``sessions`` that is already in ``table``.

    For channels that are not in ``df_fip``, such as motion energy. The new rows copy the
    session's ``has_*`` flags, which describe the session rather than the channel.
    ``channel`` is normalized with :func:`shared.config.fip_key`.

    Sessions not in ``table`` (no ``df_fip``) get no row; ``verbose`` prints how many.
    """
    channel = cfg.fip_key(channel)
    sessions = set(sessions)
    new = table.drop_duplicates("ses_idx")
    new = new[new["ses_idx"].isin(sessions)].assign(channel=channel)
    if verbose:
        missing = sorted(sessions - set(new["ses_idx"]))
        print(
            f"add_channel {channel}: {len(sessions)} session(s) given, {len(new)} added, "
            f"{len(missing)} not in table (no df_fip)"
        )
        for ses in missing:
            print(f"  skip {ses}: not in session table")
    return pd.concat([table, new], ignore_index=True)


# --------------------------------------------------------------------------------------
# session filtering
# --------------------------------------------------------------------------------------
def has_group_data(nwb, group_col):
    """True if the session has any non-NaN value in ``group_col``.

    ``group_col=None`` turns the check off (always True), for inventories that should not
    depend on the RPE model fit.

    Sessions with no model fit have an all-NaN ``RPE-binned3``. They do not crash the PSTH
    call -- every bin is simply empty -- but they contribute nothing while still being
    counted, which inflates the reported ``n``, so they are skipped outright.
    """
    if group_col is None:
        return True
    df = getattr(nwb, "df_trials", None)
    if df is None or group_col not in df:
        return False
    return bool(df[group_col].notna().any())


def usable_nwbs(nwbs, channel, group_col="RPE-binned3", verbose=False):
    """Sessions that have ``df_fip``, recorded ``channel``, and data in ``group_col``.

    Channel presence is decided from ``df_fip['event']``, never from ``df_trials.columns``:
    a ``<col>_<channel>_baseline`` column can exist for a channel that was never recorded in
    that session.

    Returns ``(kept, skipped)`` where ``skipped`` is a list of ``(session_id, reason)``.
    """
    channel = cfg.fip_key(channel)
    keep, skipped = [], []
    for nwb in nwbs:
        ses = str(getattr(nwb, "session_id", "<unknown>"))
        if "," in ses:
            skipped.append((ses, "grouped dummy_nwb (comma-joined session_id)"))
        elif not hasattr(nwb, "df_fip"):
            skipped.append((ses, "no df_fip (loaded with load_fip=False?)"))
        elif channel not in set(nwb.df_fip["event"].unique()):
            skipped.append((ses, f"channel {channel} not recorded"))
        elif not has_group_data(nwb, group_col):
            skipped.append((ses, f"all-NaN {group_col}"))
        else:
            keep.append(nwb)
    if verbose:
        for ses, why in skipped:
            print(f"  skip {ses}: {why}")
    return keep, skipped


def build_site_inventory(
    nwbs,
    region_map=None,
    min_sessions=None,
    group_col="RPE-binned3",
    channel_order=None,
    verbose=True,
):
    """One row per kept ``(subject, channel)`` site.

    Defaults come from :mod:`shared.config`: ``region_map`` -> ``REGION_MAP`` (either
    channel spelling is accepted), ``min_sessions`` -> ``MIN_SESSIONS``, ``channel_order``
    -> ``CHANNEL_ORDER``. Returns a frame with
    ``[site, subject_id, channel, region, n_sessions]``, sorted by region and by
    ``channel_order`` within a region, after dropping sites with fewer than
    ``min_sessions`` sessions.

    A session counts only if it has ``df_fip`` and non-NaN data in ``group_col`` (the RPE
    bins). Pass ``group_col=None`` to count every session with ``df_fip`` regardless of the
    RPE model fit.

    ``nwbs`` is a list of loaded ``dummy_nwb`` objects, or a session table
    (:func:`session_table`). A list is turned into a table first, so both give the
    same sites. A table can also hold channels that are not in ``df_fip``, such as motion
    energy; give them a region in ``region_map``.
    """
    region_map = cfg.REGION_MAP if region_map is None else region_map
    min_sessions = cfg.MIN_SESSIONS if min_sessions is None else min_sessions
    channel_order = cfg.CHANNEL_ORDER if channel_order is None else channel_order
    regions = {cfg.fip_key(k): v for k, v in region_map.items()}

    if isinstance(nwbs, pd.DataFrame):
        table = nwbs
    else:
        table = session_table(nwbs, group_cols=[group_col] if group_col else [])
    if group_col is not None:
        if has_col(group_col) not in table:
            raise KeyError(f"session table has no {has_col(group_col)!r} column")
        table = table[table[has_col(group_col)]]

    cols = ["site", "subject_id", "channel", "region", "n_sessions"]
    if table.empty:
        return pd.DataFrame(columns=cols)

    inv = table.assign(
        site=[cfg.site_id(s, c) for s, c in zip(table["subject_id"], table["channel"])],
        region=table["channel"].map(regions),
    )
    if inv["region"].isna().any():
        # review G-1 (Matt 2026-12-18): a channel without a region is an error, not a site with region NaN
        unknown = sorted(inv.loc[inv["region"].isna(), "channel"].astype(str).unique())
        raise KeyError(f"channels with no region in region_map / REGION_MAP: {unknown}")
    counts = (
        inv.groupby(["site", "subject_id", "channel", "region"], dropna=False)["ses_idx"]
        .nunique()
        .reset_index(name="n_sessions")
    )

    if verbose:
        for _, r in counts[counts["n_sessions"] < min_sessions].iterrows():
            print(
                f"Dropped site {r['site']}: only {r['n_sessions']} session(s) "
                f"(< {min_sessions})"
            )
    kept = counts[counts["n_sessions"] >= min_sessions].copy()

    order = {cfg.fip_key(c): i for i, c in enumerate(channel_order)}
    kept["_ch"] = kept["channel"].map(lambda c: order.get(c, len(order)))
    kept = kept.sort_values(["region", "_ch", "subject_id"]).drop(columns="_ch")
    return kept.reset_index(drop=True)
