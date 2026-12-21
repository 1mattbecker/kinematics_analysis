"""Motion energy (ME) from the aligned ME table, on the session clock.

Moved from ``fip_utils`` on the ``movement-da-ne`` branch (whole-frame ME only; the ROI
traces stay there until an analysis needs them).

The ME table (Code Ocean asset ``fa56230e-8633-4e0f-9177-cfbcabb9dba2``, mounted as
``/data/fip_motion_energy_aligned``) holds, per session and camera, the corrected Harp time
and ``me_clean`` of every video frame, plus ``index.csv`` with each camera's timing status.
Every function here takes ``me_root``, the table folder itself.

The ME screen
    :func:`load_me_index` marks a camera usable when the table build kept it (``status ==
    "ok"``) **and** the video screen (:data:`VIDEO_SCREEN_CSV`, timing + image quality) does
    not exclude it. :func:`me_sessions` lists the sessions that pass.
Reading
    :func:`load_me` (per-exposure ME on an even Harp grid), :func:`motion_energy_to_session`
    (session clock, cut to the task +- :data:`ME_TASK_PAD_S`).
On a FIP grid
    :func:`normalise_me`, :func:`me_on_grid`, :func:`me_onsets` (:data:`ME_ONSET_KW` on the
    z-scored trace at ``onset_fs``).
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared import signal as su

__all__ = [
    "ME_TABLE_NAME", "VIDEO_SCREEN_CSV", "ME_TASK_PAD_S", "ME_ONSET_KW", "ME_FLOOR_PCT",
    "ME_NORMS", "MotionEnergyRefused", "load_me_index", "me_sessions", "load_me",
    "motion_energy_to_session", "normalise_me", "me_on_grid", "me_onsets", "cache_fingerprint",
]

#: Folder name of the ME table on Code Ocean (``/data/<ME_TABLE_NAME>``).
ME_TABLE_NAME = "fip_motion_energy_aligned"

#: Per-camera video screen (timing + image quality) from the video-analysis library's
#: ``screen_sessions`` over the 301 curated FIP sessions (library 0.2.0). ``use`` is False for
#: a camera that failed either check; the ME table's own build applied the timing check only.
VIDEO_SCREEN_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs",
                                "video_screen_fip.csv")

#: Seconds of ME kept before the first and after the last go cue. The video runs for minutes
#: outside the task (about 10 min of setup), and movement there would otherwise set the SD of
#: every z-score taken over the trace.
ME_TASK_PAD_S = 30.0

#: ME onset rule: an upward crossing of 2.5 SD that stays above for 30 ms, at most one per
#: 0.5 s. The run length is in seconds so it means the same at any grid rate.
ME_ONSET_KW = {"z_thresh": 2.5, "refractory": 0.5, "min_run_s": 0.03}

#: Percentile of a session's ME taken as its floor by ``normalise_me(..., "floor_sd")``.
ME_FLOOR_PCT = 1.0

#: ``normalise_me`` scales: ``zscore`` (x - mean) / SD; ``sd`` x / SD;
#: ``floor_sd`` max(0, x - floor) / SD, with the floor at :data:`ME_FLOOR_PCT`.
ME_NORMS = ("zscore", "sd", "floor_sd")

_ME_INDEX: Dict[Tuple[str, bool], pd.DataFrame] = {}


def cache_fingerprint() -> tuple:
    """What a cache of ME read through this module depends on beyond its arguments (review F-3): the module
    constants :data:`ME_ONSET_KW`, :data:`ME_TASK_PAD_S`, :data:`ME_FLOOR_PCT` and the content (md5) of the
    video screen :data:`VIDEO_SCREEN_CSV`. Put it in every cache key, so a change to any of them rebuilds."""
    import hashlib
    with open(VIDEO_SCREEN_CSV, "rb") as fh:
        screen = hashlib.md5(fh.read()).hexdigest()
    return (("ME_ONSET_KW", tuple(sorted(ME_ONSET_KW.items()))), ("ME_TASK_PAD_S", ME_TASK_PAD_S),
            ("ME_FLOOR_PCT", ME_FLOOR_PCT), ("VIDEO_SCREEN_CSV", screen), ("empty_me_bins", "nan"))


class MotionEnergyRefused(ValueError):
    """The camera has no usable ME: the table build refused it, or the video screen excluded it."""


# --------------------------------------------------------------------------------------
# the index and the screen
# --------------------------------------------------------------------------------------
def load_me_index(me_root: str, screen: bool = True) -> pd.DataFrame:
    """``index.csv`` of the ME table: one row per session x camera.

    Adds ``ses_idx`` (``<subject>_<date>``) to the table's ``session``
    (``behavior_<subject>_<date>_<time>``). Read once per ``me_root`` and cached.

    Parameters
    ----------
    me_root : str
        The ME table folder.
    screen : bool
        Apply :data:`VIDEO_SCREEN_CSV`: a camera the build kept but the screen excludes gets
        ``status = "excluded"`` and the screen's ``reason`` as ``error``. A camera missing
        from the screen is kept as built.
    """
    path = os.path.join(me_root, "index.csv")
    if (path, screen) not in _ME_INDEX:
        if not os.path.exists(path):
            raise FileNotFoundError("ME table not found: %s" % path)
        index = pd.read_csv(path)
        index["ses_idx"] = index["session"].str.split("_").str[1:3].str.join("_")
        if screen:
            verdict = pd.read_csv(VIDEO_SCREEN_CSV).set_index(["session", "camera"])
            key = pd.MultiIndex.from_frame(index[["session", "camera"]])
            use = verdict["use"].reindex(key).to_numpy()
            reason = verdict["reason"].reindex(key).to_numpy()
            excluded = (index["status"] == "ok").to_numpy() & (use == False)  # noqa: E712 (NaN = not screened)
            index.loc[excluded, "status"] = "excluded"
            index["error"] = index["error"].astype(object)
            index.loc[excluded, "error"] = reason[excluded]
        _ME_INDEX[(path, screen)] = index
    return _ME_INDEX[(path, screen)]


def me_sessions(me_root: str, camera: str = "BottomCamera",
                exclude_actions: Sequence[str] = ()) -> List[str]:
    """Sorted session ids (``<subject>_<date>``) whose ``camera`` passes the ME screen.

    ``exclude_actions`` leaves out timing actions too, e.g. ``("re-index",)``.
    """
    index = load_me_index(me_root)
    usable = (
        (index["camera"] == camera)
        & (index["status"] == "ok")
        & ~index["action"].isin(list(exclude_actions))
    )
    return sorted(index.loc[usable, "ses_idx"])


def _me_row(session_id: str, camera: str, me_root: str) -> dict:
    index = load_me_index(me_root)
    rows = index[(index["ses_idx"] == session_id) & (index["camera"] == camera)]
    if len(rows) == 0:
        raise FileNotFoundError("no %s motion energy for %s in the ME table" % (camera, session_id))
    if len(rows) > 1:
        raise ValueError("%d ME table rows for %s %s" % (len(rows), session_id, camera))
    info = rows.iloc[0].to_dict()
    if info["status"] != "ok":
        raise MotionEnergyRefused(
            "%s %s has no usable ME (%s): %s" % (session_id, camera, info["status"], info["error"])
        )
    return info


# --------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------
def load_me(session_id: str, me_root: str, camera: str = "BottomCamera",
            roi: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Whole-frame ME for one camera, per exposure, on an even Harp-time grid.

    1. **Per-exposure ME.** After a dropped frame a value spans 2 (or more) exposures, so each
       value is divided by ``diff(frame_number)``.
    2. **Even sampling.** Linear interpolation on ``harp_time`` onto a grid at the camera rate.

    Frame 0 has no ME value, so the grid starts at frame 1.

    ``roi`` reads an ROI trace instead of the whole frame: the column ``me_clean_<roi>``, where
    ``roi`` is the full id (``SideCameraRight_whiskerpad_box``) or the id without the
    ``<camera>_`` prefix (``whiskerpad_box``). The ROI inherits the camera's screen and timing.

    Returns ``(t_harp, me, info)``: grid times on the Harp clock (s), ME on that grid, and the
    camera's ``index.csv`` row.

    Raises ``FileNotFoundError`` (no row), :class:`MotionEnergyRefused` (screened out) or
    ``ValueError`` (file and index disagree).
    """
    info = _me_row(session_id, camera, me_root)
    column = "me_clean"
    if roi is not None:
        rois = info.get("rois")
        rois = rois.split(";") if isinstance(rois, str) and rois else []
        full = roi if roi in rois else "%s_%s" % (camera, roi)
        if full not in rois:
            raise FileNotFoundError("%s %s has no ROI %r (has %s)" % (session_id, camera, roi, rois))
        column = "me_clean_%s" % full
    frames = pd.read_parquet(
        os.path.join(me_root, info["session"], "%s.parquet" % camera),
        columns=["harp_time", "frame_number", column],
    ).rename(columns={column: "me_clean"})
    if len(frames) != info["n_frames"]:
        raise ValueError(
            "%s %s: %d rows in the file, index.csv says %d"
            % (session_id, camera, len(frames), info["n_frames"])
        )
    harp = frames["harp_time"].to_numpy(float)
    exposures = np.diff(frames["frame_number"].to_numpy())
    if (exposures < 1).any():
        # Camera metadata glitch (820691_2026-01-16): count exposures from harp_time instead
        exposures = np.rint(np.diff(harp) / float(info["frame_interval_s"])).astype(int)
        if (exposures < 1).any():
            raise ValueError("%s %s: frame numbers and harp_time do not increase" % (session_id, camera))

    me = frames["me_clean"].to_numpy(float)[1:] / exposures
    t = harp[1:]
    finite = np.isfinite(me)

    dt = float(info["frame_interval_s"])
    t_harp = t[0] + np.arange(int(np.floor((t[-1] - t[0]) / dt)) + 1) * dt
    return t_harp, np.interp(t_harp, t[finite], me[finite]), info


def motion_energy_to_session(
    session_id: str,
    df_trials: pd.DataFrame,
    me_root: str,
    camera: str = "BottomCamera",
    go_cue_col: str = "goCue_start_time_raw",
    pad_s: Optional[float] = ME_TASK_PAD_S,
    roi: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """ME on the session clock (t = 0 at the first go cue), cut to the task.

    ``t_session = harp_time - first_go_cue``: go cues and camera triggers share the Harp
    clock, and ``df_fip['timestamps']`` is zeroed at the same go cue. The trace is cut to
    ``pad_s`` before the first go cue to ``pad_s`` after the last (``None``: whole video).

    ``df_trials`` needs ``trial`` and ``go_cue_col`` (absolute Harp clock).

    Returns ``(t_session, me, offset)`` with ``offset`` = s from the first frame to the first
    go cue.
    """
    t_harp, me, info = load_me(session_id, me_root, camera, roi)
    go_cues = df_trials.sort_values("trial")[go_cue_col].dropna()
    first_go_cue = float(go_cues.iloc[0])
    t_session = t_harp - first_go_cue
    if pad_s is not None:
        last = float(go_cues.max()) - first_go_cue
        keep = (t_session >= -pad_s) & (t_session <= last + pad_s)
        t_session, me = t_session[keep], me[keep]
    return t_session, me, first_go_cue - float(info["harp_start"])


# --------------------------------------------------------------------------------------
# on a FIP grid
# --------------------------------------------------------------------------------------
def normalise_me(x: np.ndarray, how: str = "zscore", floor_pct: float = ME_FLOOR_PCT,
                 ref: Optional[np.ndarray] = None) -> np.ndarray:
    """One session's ME on a common scale, so sessions can be pooled.

    All three scales divide by the session SD (ddof=1, NaNs ignored), so within a session
    they differ only by an offset (and, for ``floor_sd``, clipping of the lowest
    ``floor_pct`` %). They differ in where stillness sits: below 0 for ``zscore``, at a
    positive session-dependent level for ``sd``, near 0 for ``floor_sd``.

    ``ref`` (optional): take the mean, SD and floor from ``ref`` instead of ``x`` and apply them to ``x``
    (2026-12-21: the scale of the stored span applied to the grid's lead, :func:`me_on_grid`). With
    ``ref is x`` the result is the same as without it.
    """
    x = np.asarray(x, float)
    r = x if ref is None else np.asarray(ref, float)
    if how not in ME_NORMS:
        raise ValueError(f"how must be one of {ME_NORMS}")
    sd = np.nanstd(r, ddof=1)
    if how == "zscore":
        if not np.isfinite(sd) or sd == 0:          # as signal.zscore
            return x - np.nanmean(r)
        return (x - np.nanmean(r)) / sd
    if how == "sd":
        return x / sd
    return np.clip(x - np.nanpercentile(r, floor_pct), 0, None) / sd   # = signal.floor_scale


def me_on_grid(t_me: np.ndarray, y: np.ndarray, t0: float, fs: float, n: int,
               how: str = "floor_sd", n_lead: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """ME averaged into the bins of a FIP grid, then put on the scale ``how``.

    Returns ``(me, raw)``: ``me`` on the scale and ``raw``, the binned ME before scaling. Bins
    without video are NaN in both (review M-1, Matt 2026-12-18: no value is invented where there is
    no video; until 2026-12-19 ``me`` held the session mean there).

    ``n_lead`` (2026-12-21, option (iii)): the first ``n_lead`` samples are the grid's lead before the stored
    photometry (:data:`shared.fip_sessions.GRID_LEAD_S`). The rest is binned exactly as a grid starting at
    sample ``n_lead`` would bin it, and the scale (floor, SD) is taken from that stored span only and applied
    to the lead too, so ME on the stored span is the same number as without the lead.
    """
    if not n_lead:
        raw = su.bin_to_grid(t_me, y, t0, fs, n)
        return normalise_me(raw, how), raw
    t0s = t0 + n_lead / fs
    raw = np.concatenate([su.bin_to_grid(t_me, y, t0, fs, n_lead),
                          su.bin_to_grid(t_me, y, t0s, fs, n - n_lead)])
    return normalise_me(raw, how, ref=raw[n_lead:]), raw


def me_onsets(t_me: np.ndarray, y: np.ndarray, t0: float, fs: float, n: int,
              onset_fs: float = 100.0) -> np.ndarray:
    """ME onset times (s) inside a FIP grid of ``n`` samples at ``fs`` starting at ``t0``.

    ME is averaged onto an ``onset_fs`` grid covering the same span, z-scored over it, and
    passed to :func:`shared.signal.threshold_onsets` with :data:`ME_ONSET_KW`.
    """
    n_on = int(n * onset_fs / fs)
    z = su.zscore(su.bin_to_grid(t_me, y, t0, onset_fs, n_on))
    return su.threshold_onsets(t0 + np.arange(n_on) / onset_fs, z, already_z=True, **ME_ONSET_KW)
