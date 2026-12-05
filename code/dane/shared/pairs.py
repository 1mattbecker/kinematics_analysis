"""The pair rule: same-side DA + NE, one hemisphere per animal, enough sessions.

Runs on the session table (:mod:`shared.selection`), so it needs no traces. Moved from
``fip_utils.inventory_pairs`` + ``choose_side`` on the ``movement-da-ne`` branch.

A **pair** is one session x hemisphere with both ``latNAcc(<side>)-DA`` and
``PL(<side>)-LCAxonCa``. ``medNAcc`` is left out so every animal contributes one DA site
(lateral NAc). Each animal is held to the side with more pair sessions (ties go to L), and
animals with fewer than ``min_sessions`` such sessions are dropped.
"""

import re

import numpy as np
import pandas as pd

from shared import config as cfg

__all__ = ["DA_RE", "NE_RE", "PAIR_MIN_SESSIONS", "pair_inventory", "pair_filter"]

#: same-side DA and NE channel names (``df_fip['event']`` spelling)
DA_RE = re.compile(r"^latNAcc\((L|R)\)-DA$")
NE_RE = re.compile(r"^PL\((L|R)\)-LCAxonCa$")

#: an animal needs this many same-side pair sessions
PAIR_MIN_SESSIONS = 3


def pair_inventory(table: pd.DataFrame) -> pd.DataFrame:
    """One row per (session, side) with both a DA and an NE channel.

    Returns ``ses_idx, subject_id, side, da, ne`` (channel names).
    """
    rows = []
    for (ses, subj), g in table.groupby(["ses_idx", "subject_id"], sort=True):
        chans = {cfg.fip_key(c) for c in g["channel"]}
        da = {DA_RE.match(c).group(1): c for c in chans if DA_RE.match(c)}
        ne = {NE_RE.match(c).group(1): c for c in chans if NE_RE.match(c)}
        for side in sorted(set(da) & set(ne)):
            rows.append(dict(ses_idx=ses, subject_id=str(subj), side=side, da=da[side], ne=ne[side]))
    return pd.DataFrame(rows, columns=["ses_idx", "subject_id", "side", "da", "ne"])


def pair_filter(table: pd.DataFrame, min_sessions: int = PAIR_MIN_SESSIONS):
    """Apply the pair rule to a session table.

    Returns
    -------
    kept : pandas.DataFrame
        ``ses_idx, subject_id, side, da, ne`` for the pairs used.
    animals : pandas.DataFrame
        Per animal: pair sessions per side, the side used, sessions on it, and ``kept``.
    """
    inv = pair_inventory(table)
    animals = pd.crosstab(inv["subject_id"], inv["side"])
    for s in ("L", "R"):
        if s not in animals:
            animals[s] = 0
    animals["side_used"] = np.where(animals["L"] >= animals["R"], "L", "R")
    animals["n_used"] = np.where(animals["side_used"] == "L", animals["L"], animals["R"])
    animals["kept"] = animals["n_used"] >= min_sessions
    kept = inv[(inv["side"] == inv["subject_id"].map(animals["side_used"]))
               & inv["subject_id"].map(animals["kept"])].reset_index(drop=True)
    return kept, animals[["L", "R", "side_used", "n_used", "kept"]]
