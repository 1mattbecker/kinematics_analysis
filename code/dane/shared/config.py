"""
Shared configuration for the DA/NE paper figures.

Everything here describes *the dataset* -- which channels exist, how they map to regions,
the inclusion thresholds -- as opposed to how it is drawn (``shared.style``) or how sessions
are kept and averaged (``shared.selection``, ``shared.fip_summary``, which take their
defaults from here).

Part of the group's shared layout (``shared/``, ``analysis/``, ``fig/``, ``exploratory/``).

Channel naming, the one real trap
---------------------------------
``df_fip['event']`` holds bare region names -- ``latNAcc(L)-DA``, ``PL(L)-LCAxonCa`` -- with
**no** ``_dff`` suffix and **no** trailing underscore (``split_fiber`` already ran; patch cord
and preprocessing are separate columns). The keys below, and ``df_bg['channel']``, **do**
carry a trailing underscore, because they come from the ``bg_coef_*.csv`` filenames.

Two consequences:

* ``channel.split('_dff')[0]`` is a **no-op** on this dataset.
* A dict keyed as below, looked up with a raw ``df_fip`` name, silently misses.

Always go through :func:`fip_key` / :func:`style_key`. They raise on an unknown channel
rather than defaulting, because a missed lookup surfaces as a wrong color or an empty panel
rather than as an error.

Channel coverage is ragged -- no subject has all five channels -- so take the channels
actually present from ``nwb.df_fip['event'].unique()`` and never
assume a fixed set. A ``<col>_<channel>_baseline`` column can exist in ``df_trials`` for a
channel that was never recorded in that session, so ``df_trials.columns`` is not a safe
source of truth.
"""

__all__ = [
    "REGION_MAP",
    "region_map",
    "CHANNEL_ORDER",
    "REGION_ORDER",
    "MIN_SESSIONS",
    "N_BOOT",
    "SEED",
    "fip_key",
    "style_key",
    "region_of",
    "subject_of",
    "site_id",
]

# --------------------------------------------------------------------------------------
# channels and regions
# --------------------------------------------------------------------------------------
#: canonical channel -> region, keyed in the trailing-underscore convention
REGION_MAP = {
    "PL(L)-LCAxonCa_": "PL",
    "PL(R)-LCAxonCa_": "PL",
    "latNAcc(L)-DA_": "latNAcc",
    "latNAcc(R)-DA_": "latNAcc",
    "medNAcc(R)-DA_": "medNAcc",
}

#: lowercase alias, for old notebook cells that say ``region_map``; prefer ``REGION_MAP``
region_map = REGION_MAP

#: display order for channels
CHANNEL_ORDER = [
    "PL(L)-LCAxonCa_",
    "PL(R)-LCAxonCa_",
    "latNAcc(L)-DA_",
    "latNAcc(R)-DA_",
    "medNAcc(R)-DA_",
]

#: display order for regions
REGION_ORDER = ["PL", "latNAcc", "medNAcc"]

# --------------------------------------------------------------------------------------
# inclusion thresholds
# --------------------------------------------------------------------------------------
#: a (subject, channel) site needs at least this many sessions to be plotted.
#: On DANE_bilateral this keeps 38 of 40 sites: PL 12, latNAcc 24, medNAcc 2.
#: Study-wide inclusion criterion, so it belongs here rather than in a figure.
MIN_SESSIONS = 5

#: a window mean needs at least this share of its samples present, else it is missing (coordinator's rule of
#: 2026-12-19 after the group-1 check, to be shown to Matt). "Its samples": the grid samples the window spans (for
#: an outcome window, up to the next go cue); a sample missing or off the grid counts as absent. Applied the same
#: way to observed values and nulls: trial_table._window_mean (with window_intended), movement_kernel's window
#: operator, tail_movement.window_means, signal.window_mean_grid, precue_state's ME lag bins, heldout_windows.
MIN_WINDOW_COVERAGE = 0.9

# Per-figure choices -- which column to plot, what to align to, the time window, how many
# history bins to show -- are NOT here. They will not always be the same, so they live next
# to the analysis that makes them (see ``analysis/psth_by_subject_and_group.py``).

# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------
#: bootstrap iterations, for when sem_over_sites is replaced by a bootstrap
N_BOOT = 5000
SEED = 0

# --------------------------------------------------------------------------------------
# name normalization
# --------------------------------------------------------------------------------------
_STYLE_BY_FIP = {k.rstrip("_"): k for k in REGION_MAP}


def fip_key(channel):
    """Normalize any spelling to the ``df_fip['event']`` form (no trailing underscore)."""
    return str(channel).rstrip("_")


def style_key(channel):
    """Normalize any spelling to the keyed form used by :data:`REGION_MAP` and the style
    dicts (trailing underscore).

    Raises ``KeyError`` on an unknown channel rather than defaulting.
    """
    key = fip_key(channel)
    if key not in _STYLE_BY_FIP:
        raise KeyError(
            f"channel {channel!r} (normalized {key!r}) is not a known channel; "
            f"known: {sorted(_STYLE_BY_FIP)!r}"
        )
    return _STYLE_BY_FIP[key]


def region_of(channel):
    """Region for a channel, accepting either spelling."""
    return REGION_MAP[style_key(channel)]


def subject_of(session_id):
    """Subject id from a ``ses_idx`` / ``session_id`` of the form ``<subject>_<date>``."""
    return str(session_id).split("_")[0]


def site_id(subject_id, channel):
    """One recording site: ``'<subject>|<channel>'``, e.g. ``'808057|latNAcc(L)-DA'``.

    A site is one implanted location in one mouse. Within a mouse the hemispheres are
    averaged separately; at the group level they are pooled into a region, each site
    counting once. So n_sites exceeds the number of mice wherever both hemispheres were
    implanted.
    """
    return f"{subject_id}|{fip_key(channel)}"
