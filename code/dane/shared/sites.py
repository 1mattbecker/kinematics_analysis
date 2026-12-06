"""The site rule restricted to sessions with usable motion energy (ME).

Runs on the session table (:mod:`shared.selection`), so it needs no traces. A **site** is one
``(animal, channel)``; it is kept when it has at least ``min_sessions`` sessions
(``cfg.MIN_SESSIONS`` by default) counted by :func:`shared.selection.build_site_inventory`
with ``group_col=None`` (every session with ``df_fip``, whether or not the RPE model fit).

Moved here in S-9 from ``analysis.movement_responses.select_sites`` (M-2) and
``analysis.task_regression.select_sites`` (M-3), which were two copies of the same rule. They
differ in three ways, each kept as an argument so both modules give what they gave before:

* ``need_me``: M-2 can count all sessions with the channel (``need_me=False``); M-3 always
  counts only sessions with usable ME (``need_me=True``, both modules' default).
* ``me_channel``: M-2 adds ME as one more channel (a site of its own, region ``"ME"``) with
  :func:`shared.selection.add_channel`; M-3 does not (``me_channel=None``).
* ``detail_log``: M-3 logs two more steps (session x channel rows; session x site fits).

Kept apart from :mod:`shared.pairs` (the pair rule) because the two rules select different
things; :mod:`shared.selection` is upstream-owned and not changed here.
"""

import numpy as np

from shared import config as cfg
from shared.selection import add_channel, build_site_inventory

__all__ = ["select_sites_with_me"]


def select_sites_with_me(table, me_ok, subjects=None, min_sessions=None, need_me=True,
                         me_channel=None, region_map=None, channel_order=None, regions=None,
                         detail_log=False, log=None):
    """Site rule on the session table, counting (by default) only sessions with usable ME.

    Parameters
    ----------
    table : pandas.DataFrame
        Session table (``ses_idx, subject_id, channel, ...``), one row per session x channel.
    me_ok : iterable of str
        Sessions (``ses_idx``) whose camera passes the ME screen.
    subjects : sequence, optional
        Keep only these subject ids.
    min_sessions : int, optional
        Sessions a site needs; ``cfg.MIN_SESSIONS`` by default.
    need_me : bool
        True: only sessions in ``me_ok`` count for any site. False: every session counts (the
        number with ME is only logged).
    me_channel : str, optional
        Add ME as a channel of this name to every session in ``me_ok`` (it then becomes a site
        like any other). Give ``region_map`` / ``channel_order`` / ``regions`` that include it.
        Its rows are left out of ``load_rows``.
    region_map, channel_order : optional
        Passed to :func:`shared.selection.build_site_inventory` (``None``: the config defaults).
    regions : sequence of str, optional
        Regions to log site counts for; ``cfg.REGION_ORDER`` by default.
    detail_log : bool
        Also log the session x channel rows after the subject filter and the session x site
        fits at the end.
    log : list, optional
        ``(step, N, animals)`` tuples are appended here.

    Returns
    -------
    sites : pandas.DataFrame
        Kept sites: ``site, subject_id, channel, region, n_sessions``.
    load_rows : pandas.DataFrame
        ``ses_idx, subject_id, channel``: every recorded FIP channel of a used session (so the
        stored-rows grid does not depend on which sites are kept).
    chans : dict
        ``{ses_idx: [kept site channels in that session]}`` (incl. ``me_channel`` if given).
    """
    log = [] if log is None else log
    min_sessions = cfg.MIN_SESSIONS if min_sessions is None else min_sessions
    regions = list(cfg.REGION_ORDER) if regions is None else regions

    def n(tab, step):
        log.append((step, tab["ses_idx"].nunique(), tab["subject_id"].nunique()))

    n(table, "session table: sessions")
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
        n(table, "subjects requested: sessions")
    if detail_log:
        log.append(("  session x channel rows", len(table), table["subject_id"].nunique()))
    me_ok = set(me_ok)
    if need_me:
        table = table[table["ses_idx"].isin(me_ok)]
        n(table, "with usable ME (only these sessions count for a site)")
    else:
        n(table[table["ses_idx"].isin(me_ok)], "  of which with usable ME")
    if me_channel is not None:
        table = add_channel(table, me_ok, me_channel, verbose=False)
    counts = table.groupby(["subject_id", "channel"])["ses_idx"].nunique()
    label = "candidate sites (animal x channel, incl. ME)" if me_channel is not None \
        else "candidate sites (animal x channel)"
    log.append((label, len(counts), counts.index.get_level_values(0).nunique()))
    sites = build_site_inventory(table, region_map, min_sessions, group_col=None,
                                 channel_order=channel_order, verbose=False)
    kept = set(zip(sites["subject_id"], sites["channel"]))
    for (subj, ch), k in counts.items():
        if (subj, ch) not in kept:
            log.append((f"  dropped site {cfg.site_id(subj, ch)}: sessions < {min_sessions}",
                        int(k), np.nan))
    log.append((f"sites with >= {min_sessions} sessions", len(sites), sites["subject_id"].nunique()))
    for region in regions:
        g = sites[sites["region"] == region]
        log.append((f"  {region} sites", len(g), g["subject_id"].nunique()))
    use = table.merge(sites[["subject_id", "channel"]], on=["subject_id", "channel"])
    chans = use.groupby("ses_idx")["channel"].agg(list).to_dict()
    load_rows = table[table["ses_idx"].isin(chans)]
    if me_channel is not None:
        load_rows = load_rows[load_rows["channel"] != cfg.fip_key(me_channel)]
    log.append(("sessions to read", load_rows["ses_idx"].nunique(), load_rows["subject_id"].nunique()))
    if detail_log:
        log.append(("  session x site fits", len(use), use["subject_id"].nunique()))
    return sites, load_rows[["ses_idx", "subject_id", "channel"]], chans
