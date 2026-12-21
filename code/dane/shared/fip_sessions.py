"""Read selected sessions onto one uniform grid: FIP channels, trials, licks and motion energy.

Discovery is shared (:mod:`shared.selection`); this module only reads. Given a selection
of the session table (rows ``ses_idx, subject_id, channel``), it opens each session's folder
``<root>/<subject>/<ses_idx>/`` (the layout ``load_nwb_list`` and
:func:`shared.selection.session_table_from_asset` use) and reads only:

* ``df_fip``: ``timestamps, data, event`` -- the ``data`` column (dF/F), never ``data_z`` /
  ``data_z_norm``;
* ``df_trials``: :data:`TRIAL_COLS`;
* ``df_events``: the lick rows (``left_lick_time``, ``right_lick_time``).

The grid and the z-score window
-------------------------------
Every channel of a session is interpolated onto one ``fs``-Hz grid and z-scored over that grid (its
finite samples). Grid samples inside a gap of more than :data:`FIP_GAP_MAX_S` between the channel's
rows are NaN (review F-1); :func:`missing_report` counts them per session.
``window`` sets the grid:

``"stored"`` (default)
    The rows the asset stores (about 1 s before the first go cue to about the last go cue),
    clipped so the grid never runs past the data: no padded edges. The grid keeps the
    first go cue on a sample. Since 2026-12-21 (Fig 6e first trial, option (iii), Matt) the grid
    starts :data:`GRID_LEAD_S` before the first go cue: the first ``n_lead`` samples come before the
    stored photometry. Photometry (``dff``, ``z``) is NaN there, never held or interpolated; its
    z-score is taken over the stored span only, so it is the same number as before. ME (and the
    licks, which the record keeps as times) are measured there, so a kernel whose lags reach before
    the first stored row has its ME. ME's scale (floor and SD) and its onsets are computed over the
    stored span only (:func:`shared.motion_energy.me_on_grid` ``n_lead``), so they too are unchanged.
    The lead is not data for any session-wide statistic: use :func:`stored_slice` /
    :func:`stored_mask` for correlations, spectra, scales and shift nulls.
``(pre_s, post_s)``
    ``pre_s`` before the first go cue to ``post_s`` after the last, filled by ``np.interp``,
    which holds the first / last stored value constant past the data. This reproduces the
    ``movement-da-ne`` notebooks' grid (``(5.0, 10.0)``) and is kept for checks against them.

Records
-------
:func:`load_sessions` returns one dict per session::

    ses_idx, subject_id, path, fs, t0, n, window
    channels       selected channels found in df_fip (cfg.fip_key spelling)
    missing_channels  selected channels not in df_fip (e.g. an ME channel from add_channel)
    dff            {channel: dF/F on the grid}   (float32)
    z              {channel: dF/F z-scored over the stored span; NaN on the lead}
    trials         df_trials[TRIAL_COLS present]; a missing VALUE_COLS column is all NaN
    licks          sorted lick times (s, session clock)
    lick_events    the lick rows of df_events (timestamps, event)
    me_status      "ok", or why there is no ME ("not requested", the screen's reason, ...)
    me             ME on the grid, scale ``me_norm`` (None without ME)
    me_raw         binned raw ME (None without ME)
    me_onsets      ME onset times, s (None without ME)

    n_lead         grid samples before the stored photometry (``window="stored"``: about
                   ``GRID_LEAD_S * fs`` - 20; 0 for a ``(pre_s, post_s)`` window)

Sample ``i`` sits at ``t0 + i / fs`` on the session clock (s from the first go cue).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from shared import config as cfg
from shared import motion_energy as me_mod
from shared import signal as su

__all__ = ["TRIAL_COLS", "VALUE_COLS", "LICK_EVENTS", "FIP_GAP_MAX_S", "GRID_LEAD_S", "session_paths",
           "load_sessions", "load_report", "missing_report", "cache_fingerprint", "stored_slice", "stored_mask",
           "n_lead", "crop_to_stored", "roll_stored"]

#: Trial columns read from ``df_trials`` (those present). ``goCue_start_time_raw`` places ME
#: on the session clock. ``Q_sum`` / ``RPE_earned`` weight the value events of
#: :func:`shared.task_model.task_events`.
TRIAL_COLS = [
    "trial", "goCue_start_time_in_session", "goCue_start_time_raw",
    "reward_outcome_time_in_session", "animal_response", "earned_reward",
    "Q_sum", "RPE_earned",
    # auto water and its time (review H-1 / TM-1: delivered auto water counts as a reward)
    "extra_reward", "reward_time_in_session",
    # the choice lick survives the lick refractory filter (review L-1)
    "choice_time_in_session",
]

#: Behavioural-model columns: read when asked for, and an all-NaN column when the session's
#: ``df_trials`` lacks them (the model was not fit), so the value events weight every trial 0
#: instead of failing. The asset's 10 ``poor_model_fit`` sessions have the columns, all NaN.
VALUE_COLS = ("Q_sum", "RPE_earned")

#: ``df_events['event']`` values that are licks.
LICK_EVENTS = ("left_lick_time", "right_lick_time")

Window = Union[str, Tuple[float, float]]

#: Longest gap (s) between consecutive finite FIP rows that the grid bridges by linear interpolation.
#: Grid samples inside a longer gap are NaN (review F-1, Matt 2026-12-18: no value is invented where
#: no data exist). The asset's normal row spacing is 0.05 s; 3 sessions have gaps of 74-452 s.
FIP_GAP_MAX_S = 1.0

#: ``window="stored"``: the grid starts this many s before the first go cue (Fig 6e first trial,
#: option (iii), Matt 2026-12-21). The stored photometry starts 0.95-1.00 s before the first go cue
#: (all 296 sessions), so the movement kernel (3.35 s of ME before each sample) had no value on the
#: first kept trial of 219 sessions. Photometry stays NaN before its first stored row; ME (cut by
#: :data:`shared.motion_energy.ME_TASK_PAD_S`, also 30 s) is measured there. 0 restores the old grid.
GRID_LEAD_S = 30.0


def n_lead(rec: dict) -> int:
    """Grid samples of ``rec`` before its stored photometry (0 for records without the field)."""
    return int(rec.get("n_lead", 0) or 0)


def stored_slice(rec: dict) -> slice:
    """The grid samples of ``rec`` from its first stored photometry row on: the span every session-wide
    statistic (z-score, ME scale, correlations, spectra, shift nulls) is taken over."""
    return slice(n_lead(rec), int(rec["n"]))


def crop_to_stored(rec: dict) -> dict:
    """A copy of ``rec`` cut to its stored span (:func:`stored_slice`): ``t0``, ``n``, every per-sample array
    (``dff``, ``z``, ``me``, ``me_raw``, ``me_raw_grid``) cut, ``n_lead`` 0. The record as it was before the grid's
    lead (2026-12-21), sample for sample, for sections that use no lag or window reaching before the stored
    photometry; ME onsets, licks and trials are times and stay as they are."""
    k = n_lead(rec)
    if not k:
        return rec
    out = dict(rec)
    sl = slice(k, int(rec["n"]))
    out["t0"] = float(rec["t0"]) + k / float(rec["fs"])
    out["n"] = int(rec["n"]) - k
    out["n_lead"] = 0
    for key in ("dff", "z", "me_raw_grid"):
        if isinstance(rec.get(key), dict):
            out[key] = {c: (None if v is None else v[sl]) for c, v in rec[key].items()}
    for key in ("me", "me_raw"):
        if rec.get(key) is not None:
            out[key] = rec[key][sl]
    return out


def roll_stored(x, sh: int, rec: dict) -> np.ndarray:
    """``x`` (a grid trace of ``rec``) circularly shifted by ``sh`` samples within the stored span
    (:func:`stored_slice`), for shift nulls (2026-12-21): the grid's lead keeps its own values (measured ME and
    licks, missing photometry) and never enters the shifted data; with no lead this is ``np.roll``."""
    out = np.array(x, float, copy=True)
    sl = stored_slice(rec)
    out[sl] = np.roll(out[sl], sh)
    return out


def stored_mask(rec: dict) -> np.ndarray:
    """Boolean grid mask of :func:`stored_slice` (False on the lead before the stored photometry)."""
    m = np.zeros(int(rec["n"]), bool)
    m[n_lead(rec):] = True
    return m


def cache_fingerprint() -> tuple:
    """Module constants a cache of records depends on beyond the reader's arguments (review F-3):
    :func:`shared.motion_energy.cache_fingerprint` plus :data:`FIP_GAP_MAX_S`, the missing-data rule and the default
    df_trials columns :data:`TRIAL_COLS` (H-1 / L-1 added columns a cached record must hold)."""
    return me_mod.cache_fingerprint() + (("FIP_GAP_MAX_S", FIP_GAP_MAX_S), ("fip_gaps", "nan"),
                                         ("TRIAL_COLS", tuple(TRIAL_COLS)),
                                         # option (iii), 2026-12-21: the lead and where scales are taken
                                         ("GRID_LEAD_S", GRID_LEAD_S), ("scale_span", "stored"))


# --------------------------------------------------------------------------------------
# folders
# --------------------------------------------------------------------------------------
def session_paths(selection: pd.DataFrame, roots: Union[str, Iterable[str]]) -> pd.DataFrame:
    """Folder of every session in ``selection``: ``ses_idx, subject_id, path``.

    ``roots`` is one asset root or several (e.g. two older builds). ``path`` is NaN for a
    session found under no root; a session found under more than one root raises.
    """
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    ses = selection[["ses_idx", "subject_id"]].drop_duplicates("ses_idx")
    paths = []
    for s, subj in zip(ses["ses_idx"], ses["subject_id"]):
        hits = [os.path.join(r, str(subj), s) for r in roots
                if os.path.exists(os.path.join(r, str(subj), s, "df_fip.parquet"))]
        if len(hits) > 1:
            raise ValueError(f"{s} is under more than one root: {hits}")
        paths.append(hits[0] if hits else np.nan)
    return ses.assign(path=paths).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# one session
# --------------------------------------------------------------------------------------
def _grid(traces: dict, cues: np.ndarray, fs: float, window: Window) -> Tuple[float, np.ndarray]:
    """``(t0, t)``: start and sample times of the session grid."""
    if isinstance(window, str):
        if window != "stored":
            raise ValueError(f"window must be 'stored' or (pre_s, post_s), not {window!r}")
        lo = max(t[0] for t, _ in traces.values())
        hi = min(t[-1] for t, _ in traces.values())
        c0 = float(cues.min())
        eps = 1e-6
        t0 = c0 + np.ceil((lo - c0) * fs - eps) / fs
        n = int(np.floor((hi - t0) * fs + eps)) + 1
        return float(t0), t0 + np.arange(n) / fs
    pre_s, post_s = window
    t0 = float(cues.min() - pre_s)
    # built as the notebooks built it, so the interpolated values match them exactly
    return t0, np.arange(t0, float(cues.max() + post_s), 1.0 / fs)


def _read_one(ses_idx, subject_id, path, channels, fs, window, trial_cols, me_root, camera,
              me_norm, onset_fs, me_ok) -> dict:
    fip = pd.read_parquet(os.path.join(path, "df_fip.parquet"),
                          columns=["timestamps", "data", "event"])
    trials_file = os.path.join(path, "df_trials.parquet")
    present = set(pq.ParquetFile(trials_file).schema_arrow.names)
    trials = pd.read_parquet(trials_file, columns=[c for c in trial_cols if c in present])
    for c in trial_cols:
        if c in VALUE_COLS and c not in present:
            trials[c] = np.nan
    events = pd.read_parquet(os.path.join(path, "df_events.parquet"),
                             columns=["timestamps", "event"])

    recorded = set(fip["event"].unique())
    found = [c for c in channels if c in recorded]
    traces = {}
    for ch in found:
        g = fip[fip["event"] == ch].sort_values("timestamps")
        g = g[np.isfinite(g["data"])]
        traces[ch] = (g["timestamps"].to_numpy(), g["data"].to_numpy())

    cues = trials["goCue_start_time_in_session"].dropna().to_numpy()
    t0s, t = _grid(traces, cues, fs, window)      # the stored span (the whole grid before 2026-12-21)
    n_st = len(t)
    dff = {}
    for ch, (tt, yy) in traces.items():
        x = np.interp(t, tt, yy).astype(np.float32)
        # review F-1 (Matt 2026-12-18): grid samples inside a timestamp gap > FIP_GAP_MAX_S are missing,
        # not a straight line; shorter gaps (dropped frames) are still interpolated
        x[su.in_gaps(t, tt, FIP_GAP_MAX_S)] = np.nan
        dff[ch] = x
    z = {ch: su.zscore(x) for ch, x in dff.items()}   # over the stored span only
    # option (iii) (Matt 2026-12-21): the grid starts GRID_LEAD_S before the first go cue; photometry is NaN
    # on the lead (prepended after the z-score, so z is the same number as on the stored grid)
    lead = 0
    if isinstance(window, str) and GRID_LEAD_S > 0:
        c0 = float(cues.min())
        m = int(round((t0s - c0) * fs))                # samples from the first go cue to the stored start
        lead = max(0, m + int(round(GRID_LEAD_S * fs)))
    t0 = float(c0 + (m - lead) / fs) if lead else t0s
    n = n_st + lead
    if lead:
        pad = np.full(lead, np.nan, np.float32)
        dff = {ch: np.concatenate([pad, x]) for ch, x in dff.items()}
        z = {ch: np.concatenate([pad.astype(float), x]) for ch, x in z.items()}

    lick_events = events[events["event"].isin(LICK_EVENTS)]
    rec = dict(
        ses_idx=ses_idx, subject_id=str(subject_id), path=path, fs=fs, t0=t0, n=n, n_lead=lead,
        window=window, channels=found, missing_channels=[c for c in channels if c not in recorded],
        dff=dff, z=z,
        trials=trials.reset_index(drop=True),
        licks=np.sort(lick_events["timestamps"].to_numpy()), lick_events=lick_events,
        me_status="not requested", me=None, me_raw=None, me_onsets=None,
    )
    if me_root is None:
        return rec
    if ses_idx not in me_ok:
        rec["me_status"] = _me_reason(ses_idx, me_root, camera)
        return rec
    t_me, y, _ = me_mod.motion_energy_to_session(ses_idx, trials, me_root, camera=camera)
    rec["me"], rec["me_raw"] = me_mod.me_on_grid(t_me, y, t0, fs, n, me_norm, n_lead=lead)
    if onset_fs is not None:
        # onsets on the stored span only (as before 2026-12-21): the lead is not data for event detection
        rec["me_onsets"] = me_mod.me_onsets(t_me, y, t0s, fs, n_st, onset_fs)
    rec["me_status"] = "ok"
    return rec


def _me_reason(ses_idx: str, me_root: str, camera: str) -> str:
    index = me_mod.load_me_index(me_root)
    rows = index[(index["ses_idx"] == ses_idx) & (index["camera"] == camera)]
    if rows.empty:
        return "no row in the ME table"
    r = rows.iloc[0]
    return f"{r['status']}: {r['error']}"


# --------------------------------------------------------------------------------------
# many sessions
# --------------------------------------------------------------------------------------
def load_sessions(
    selection: pd.DataFrame,
    roots: Union[str, Iterable[str]],
    fs: float = 20.0,
    window: Window = "stored",
    me_root: Optional[str] = None,
    camera: str = "BottomCamera",
    me_norm: str = "floor_sd",
    onset_fs: Optional[float] = 100.0,
    trial_cols: Sequence[str] = tuple(TRIAL_COLS),
    cache_path: Optional[str] = None,
    on_missing: str = "raise",
    verbose: bool = True,
) -> List[dict]:
    """Read every session in ``selection`` onto its grid (see the module docstring).

    Parameters
    ----------
    selection : pandas.DataFrame
        Rows of the session table (``ses_idx, subject_id, channel``); each session reads the
        channels it has rows for.
    roots : str or iterable of str
        Asset root(s) laid out as ``<root>/<subject>/<ses_idx>/``.
    fs : float
        Grid rate, Hz.
    window : ``"stored"`` or ``(pre_s, post_s)``
        Grid and z-score window (module docstring).
    me_root : str, optional
        The ME table folder. ``None`` reads no ME.
    camera, me_norm, onset_fs
        ME camera, scale (:func:`shared.motion_energy.normalise_me`) and onset grid rate
        (``None``: no onsets). Sessions whose camera fails the ME screen keep ``me=None`` and
        the reason in ``me_status``.
    trial_cols : sequence of str
        ``df_trials`` columns to read (those present; a repeat is read once, at its last
        place). A :data:`VALUE_COLS` column the session lacks is all NaN.
    cache_path : str, optional
        Pickle cache, keyed on the sessions, their channels, every setting above and the module
        constants (:func:`cache_fingerprint`, review F-3).
    on_missing : ``"raise"`` or ``"skip"``
        A session with no folder under ``roots`` raises, or is skipped and reported.
    verbose : bool
        Print N at each step.
    """
    # a column asked for twice (callers that add Q_sum / RPE_earned to TRIAL_COLS) is read once,
    # at its last place, so their column order and cache key stay what they were
    trial_cols = list(dict.fromkeys(list(trial_cols)[::-1]))[::-1]
    selection = selection.copy()
    selection["channel"] = selection["channel"].map(cfg.fip_key)
    channels_of = selection.groupby("ses_idx")["channel"].apply(lambda c: list(dict.fromkeys(c)))
    paths = session_paths(selection, roots)
    missing = paths[paths["path"].isna()]
    if len(missing):
        msg = f"{len(missing)} of {len(paths)} sessions have no folder: {missing['ses_idx'].tolist()}"
        if on_missing == "raise":
            raise FileNotFoundError(msg)
        if verbose:
            print("skip:", msg)
    paths = paths.dropna(subset=["path"]).sort_values("ses_idx").reset_index(drop=True)

    me_ok = set(me_mod.me_sessions(me_root, camera)) if me_root is not None else set()
    key = (
        tuple((s, p, tuple(channels_of[s])) for s, p in zip(paths["ses_idx"], paths["path"])),
        fs, tuple(window) if not isinstance(window, str) else window,
        me_root, camera, me_norm, onset_fs, tuple(trial_cols), cache_fingerprint(),
    )
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as fh:
            cached = pickle.load(fh)
        if cached.get("key") == key:
            if verbose:
                print(f"loaded {len(cached['records'])} sessions from cache {cache_path}")
            return cached["records"]

    records = []
    for i, r in enumerate(paths.itertuples()):
        records.append(_read_one(r.ses_idx, r.subject_id, r.path, channels_of[r.ses_idx], fs,
                                 window, list(trial_cols), me_root, camera, me_norm, onset_fs,
                                 me_ok))
        if verbose and (i + 1) % 50 == 0:
            print(f"  read {i + 1} / {len(paths)}")
    if verbose:
        print(load_report(records).to_string())
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(dict(key=key, records=records), fh)
    return records


def missing_report(records: Sequence[dict]) -> pd.DataFrame:
    """Per session and trace: grid samples, missing (NaN) samples, and the seconds missing, for every FIP
    channel (``z``) and ME (``me``) of the records; only rows with a missing sample. Review F-1 / M-1:
    the count of what the missing-data rule removes. Counted over the stored span (:func:`stored_slice`):
    the lead before the stored photometry is not a gap."""
    rows = []
    for r in records:
        sl = stored_slice(r)
        traces = [(c, x[sl]) for c, x in r.get("z", {}).items()]
        if r.get("me") is not None:
            traces.append(("ME", r["me"][sl]))
        for name, x in traces:
            bad = int((~np.isfinite(np.asarray(x, float))).sum())
            if bad:
                rows.append(dict(ses_idx=r["ses_idx"], subject_id=str(r.get("subject_id", r.get("subject"))),
                                 trace=name, n_grid=len(x), n_missing=bad, s_missing=bad / r["fs"]))
    return pd.DataFrame(rows, columns=["ses_idx", "subject_id", "trace", "n_grid", "n_missing", "s_missing"])


def load_report(records: Sequence[dict]) -> pd.Series:
    """Counts over loaded records: sessions, sessions with ME, channels found and missing."""
    out = {"sessions": len(records),
           "sessions with ME": sum(r["me_status"] == "ok" for r in records)}
    status_of = pd.Series([r["me_status"].split(":")[0] for r in records], dtype=object)
    for status, k in status_of.value_counts().items():
        if status != "ok":
            out[f"no ME ({status})"] = int(k)
    found = pd.Series([c for r in records for c in r["channels"]]).value_counts()
    for ch, k in found.sort_index().items():
        out[f"channel {ch}"] = int(k)
    lost = pd.Series([c for r in records for c in r["missing_channels"]]).value_counts()
    for ch, k in lost.sort_index().items():
        out[f"not in df_fip: {ch}"] = int(k)
    return pd.Series(out, name="n")
