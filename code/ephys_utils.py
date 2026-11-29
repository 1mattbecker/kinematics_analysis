"""
Shared ephys analysis utilities for kinematics × ephys notebooks.

Layering: this module sits *on top of* the library's
``ephys.tongue_ephys`` (session lookup, intermediate loading, event tables,
raster/PSTH primitives). What lives here is specific to the LC-NE
RT-encoding question and free to churn: ``AnalysisConfig``, spike counting
into windows, per-trial feature tables, session bundles and
``all_counts_df``. The bout helpers (``annotate_movement_bouts``,
``classify_bout_times``, ``get_session_bout_times``) moved to ``behavior_utils``
when ``men_00`` became their second user. See CLAUDE.md, "Library vs repo
boundary".

Depends on:
  aind_dynamic_foraging_behavior_video_analysis.ephys.tongue_ephys
    (find_session_dir, load_intermediate_data, get_events_dict, build_event_df), which read the
    library's per-session tables (movements, trials, licks, events, kinematics; library >= 0.5.0)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from aind_dynamic_foraging_behavior_video_analysis.ephys.tongue_ephys import (
    build_event_df,
    find_session_dir,
    get_events_dict,
    load_intermediate_data,
)


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class AnalysisConfig:
    align_key: str = "goCue"
    count_window_s: Tuple[float, float] = (0.0, 0.100)
    min_trials_per_group: int = 8
    only_cue_response_trials: bool = True
    latency_window_s: Optional[Tuple[float, float]] = None
    baseline_window_s: Optional[Tuple[float, float]] = None


# ── Spike-time utilities ──────────────────────────────────────────────────────

def count_spikes(
    spike_times_sorted: np.ndarray,
    event_times,
    window: Tuple[float, float],
) -> np.ndarray:
    """Spikes in ``[event + window[0], event + window[1])`` for each event (0 for NaN events)."""
    t = np.asarray(event_times, dtype=float)
    ok = np.isfinite(t)
    out = np.zeros(len(t), dtype=np.int64)
    out[ok] = (np.searchsorted(spike_times_sorted, t[ok] + window[1], side="left")
               - np.searchsorted(spike_times_sorted, t[ok] + window[0], side="left"))
    return out


def count_spikes_in_window(
    spike_times_sorted: np.ndarray,
    t0: float,
    window: Tuple[float, float],
) -> int:
    """:func:`count_spikes` for a single event time."""
    return int(count_spikes(spike_times_sorted, [t0], window)[0])


def first_spike_latency_in_window(
    spike_times_sorted: np.ndarray,
    t0: float,
    window: Tuple[float, float],
) -> Tuple[float, bool]:
    """Return (first_spike_latency_s, had_spike). Latency is np.nan if no spike."""
    a, b = t0 + window[0], t0 + window[1]
    if not np.isfinite(a) or not np.isfinite(b):
        return np.nan, False
    i0 = np.searchsorted(spike_times_sorted, a, side="left")
    i1 = np.searchsorted(spike_times_sorted, b, side="left")
    if i0 < i1:
        return float(spike_times_sorted[i0] - t0), True
    return np.nan, False


def mannwhitney_summary(x: np.ndarray, y: np.ndarray) -> dict:
    if len(x) == 0 or len(y) == 0:
        return dict(p=np.nan, U=np.nan, effect=np.nan)
    stat = mannwhitneyu(x, y, alternative="two-sided")
    return dict(p=float(stat.pvalue), U=float(stat.statistic),
                effect=float(np.mean(x) - np.mean(y)))


# ── Trial feature construction ────────────────────────────────────────────────

def build_trial_features(
    movs: pd.DataFrame,
    licks: pd.DataFrame,
    df_trials: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return per-trial kinematics features joined from the movements table.

    ``movs`` and ``df_trials`` are a session's ``movements.parquet`` and ``trials.parquet``
    (library >= 0.5.0). ``cue_response_movement_number`` is a trial column there and is
    merged onto the movements here. One row per trial that has a movement; movements
    without a trial (before the first go cue, spanning a go cue, after the last trial)
    are left out.
    """
    tm = movs.merge(
        df_trials[["trial", "cue_response_movement_number"]],
        on="trial", how="left", validate="many_to_one",
    )

    required_cols = {
        "cue_response_movement_number",
        "latency_from_go",
        "number_in_trial",
        "cue_response",
    }
    missing = required_cols - set(tm.columns)
    if missing:
        raise ValueError(
            f"movs is missing required columns {missing}; expected the library's movements.parquet."
        )

    crmn = tm.groupby("trial")["cue_response_movement_number"].first().astype("Int64")
    rt_first = tm.groupby("trial")["latency_from_go"].min()

    rt_cr = (
        tm.loc[tm["cue_response"] == True]
          .groupby("trial")["latency_from_go"]
          .first()
    )

    out = pd.DataFrame({
        "cue_response_movement_number": crmn,
        "reaction_time_firstmove": rt_first,
        "reaction_time_cueresponse": rt_cr,
    })

    # Library 0.5.0 names (before: peak_velocity, excursion_angle_deg, endpoint_x/y [absolute
    # pixels; end_x/y are relative to the jaw], out_peak_velocity, out_mean_velocity,
    # out_total_distance).
    kcols = [
        "peak_speed", "duration", "angle_deg",
        "end_x", "end_y",
        "out_duration", "out_peak_speed", "out_mean_speed", "out_path_length",
    ]

    first_moves = (
        tm.loc[tm["number_in_trial"] == 1, ["trial", *kcols]]
          .drop_duplicates("trial", keep="first")
          .set_index("trial")
          .rename(columns={c: f"first_move_{c}" for c in kcols})
    )
    cue_resp_moves = (
        tm.loc[tm["cue_response"] == True, ["trial", *kcols]]
          .drop_duplicates("trial", keep="first")
          .set_index("trial")
          .rename(columns={c: f"cue_response_{c}" for c in kcols})
    )

    return out.join(first_moves, how="left").join(cue_resp_moves, how="left").sort_index()


# ── Session bundle ────────────────────────────────────────────────────────────

def session_offset(events: pd.DataFrame) -> float:
    """Raw (Harp) time of the session's first go cue: spike time minus this is session time."""
    return float(events.loc[events["event"] == "goCue_start_time", "raw_timestamps"].iloc[0])


def load_example_session_and_unit(
    units_with_spikes: pd.DataFrame,
    base_dirs: List[Path],
    idx: int = 0,
) -> dict:
    """One unit's spike times on the session clock, with its session's intermediate tables.

    Picks row ``idx`` of ``units_with_spikes``, loads the session's intermediates
    (``load_intermediate_data``) and subtracts :func:`session_offset` from the spike times.

    Returns
    -------
    dict
        ``session, unit_id, spikes_session_time, movs, kins, trials, licks, events``.
    """
    row = units_with_spikes.iloc[idx]
    data = load_intermediate_data(find_session_dir(row.session, roots=base_dirs))
    return {
        "session": row.session,
        "unit_id": row.unit_id,
        "spikes_session_time": np.asarray(row.spike_times, dtype=float) - session_offset(data["events"]),
        "movs": data["movs"], "kins": data["kins"], "trials": data["trials"],
        "licks": data["licks"], "events": data["events"],
    }


def make_session_bundle(
    session: str,
    cfg: AnalysisConfig,
    base_dirs: List[Path],
) -> dict:
    """
    Load all intermediate data for a session and return an alignment bundle.

    Returns dict with keys:
        session, Ev, align_times, trial_features, session_offset
    """
    sdir = find_session_dir(session, roots=base_dirs)
    movs, trials, licks, evnts = (
        pd.read_parquet(sdir / f"{name}.parquet")
        for name in ("movements", "trials", "licks", "events")
    )

    offset = session_offset(evnts)

    events_dict = get_events_dict(trials, licks, movs)
    E = build_event_df(events_dict)
    if cfg.align_key not in E.columns:
        raise KeyError(f"align_key '{cfg.align_key}' not in events: {list(E.columns)}")

    Ev = E.dropna(subset=[cfg.align_key])
    align_times = Ev[cfg.align_key].astype(float)
    trial_features = build_trial_features(movs, licks, trials)

    if cfg.only_cue_response_trials:
        cr_trials = trial_features.index[trial_features["cue_response_movement_number"].notna()]
        keep = align_times.index.intersection(cr_trials)
        align_times = align_times.loc[keep]
        Ev = Ev.loc[keep]
        trial_features = trial_features.loc[keep]

    return {
        "session": session,
        "Ev": Ev,
        "align_times": align_times,
        "trial_features": trial_features,
        "session_offset": offset,
    }


# ── All-counts table ──────────────────────────────────────────────────────────

def build_all_counts_df(
    units_with_spikes: pd.DataFrame,
    cfg: "AnalysisConfig",
    base_dirs: List[Path],
    *,
    verbose: bool = True,
) -> pd.DataFrame:
    """Build the trial × unit spike counts + kinematics table.

    This is the primary intermediate used by encoding analyses.
    Loops over every session × unit in units_with_spikes, builds
    a session bundle (alignment times + trial features), then extracts
    spike counts for each trial.

    Parameters
    ----------
    units_with_spikes : DataFrame from data_loading.load_units_with_spike_times
    cfg : AnalysisConfig — controls spike-count window, alignment key, etc.
    base_dirs : list of Path — roots to search for session intermediate data
    verbose : print per-session progress

    Returns
    -------
    DataFrame sorted by (session, unit_id, trial) with columns:
        session, unit_id, trial, spike_count, spike_rate_hz,
        first_spike_latency_s, baseline_spike_count, baseline_spike_rate_hz,
        delta_spike_count, reaction_time_firstmove, reaction_time_cueresponse,
        first_move_* and cue_response_* kinematics columns.
    """
    bundle_cache: dict = {}
    all_counts: list = []
    n_ok = n_skip = 0

    for u in units_with_spikes.itertuples(index=False):
        session = u.session
        if session not in bundle_cache:
            try:
                bundle_cache[session] = make_session_bundle(session, cfg, base_dirs=base_dirs)
            except Exception as e:
                if verbose:
                    print(f"[skip session] {session}: {e}")
                n_skip += 1
                continue

        try:
            unit_counts = analyze_unit_for_session(
                pd.Series(u._asdict()), bundle_cache[session], cfg
            )
            all_counts.append(unit_counts)
            n_ok += 1
        except Exception as e:
            if verbose:
                print(f"[skip unit] {getattr(u, 'unit_id', '?')} in {session}: {e}")
            n_skip += 1

    if verbose:
        print(f"build_all_counts_df: {n_ok} units OK, {n_skip} skipped")

    if not all_counts:
        return pd.DataFrame()

    return (
        pd.concat(all_counts, ignore_index=True)
        .sort_values(["session", "unit_id", "trial"])
        .reset_index(drop=True)
    )


def binned_counts(
    spike_times_sorted: np.ndarray,
    align_times: np.ndarray,
    bin_edges_s: np.ndarray,
) -> np.ndarray:
    """Spike counts in consecutive bins around each event.

    Parameters
    ----------
    spike_times_sorted : ndarray
        One unit's spike times, sorted, on the same clock as ``align_times``.
    align_times : ndarray
        Event times (NaN rows give zeros).
    bin_edges_s : ndarray
        Bin edges relative to the event, increasing; bins are ``[edge_i, edge_i+1)``.

    Returns
    -------
    ndarray, shape (n_events, n_bins)
    """
    edges = np.asarray(bin_edges_s, dtype=float)
    cum = np.column_stack([count_spikes(spike_times_sorted, align_times, (edges[0], e)) for e in edges[1:]])
    return np.diff(np.column_stack([np.zeros(len(cum), dtype=np.int64), cum]), axis=1)


def build_binned_counts_df(
    units_with_spikes: pd.DataFrame,
    cfg: "AnalysisConfig",
    base_dirs: List[Path],
    bin_edges_s,
    *,
    verbose: bool = True,
) -> pd.DataFrame:
    """Trial × unit × bin spike counts around ``cfg.align_key``, for time-resolved encoding.

    Same sessions, trials (``cfg.only_cue_response_trials``) and session bundles as
    :func:`build_all_counts_df`; ``cfg.count_window_s`` is not used.

    Parameters
    ----------
    units_with_spikes : DataFrame from data_loading.load_units_with_spike_times
    cfg : AnalysisConfig — alignment key and trial selection
    base_dirs : list of Path — roots to search for session intermediate data
    bin_edges_s : array-like — bin edges relative to the alignment event (s)
    verbose : print skipped sessions and units

    Returns
    -------
    DataFrame with columns session, unit_id, trial, bin_start_s, bin_stop_s, spike_count,
    go_cue_time, first_move_time (session clock) and reaction_time_firstmove.
    """
    edges = np.asarray(bin_edges_s, dtype=float)
    bundle_cache: dict = {}
    out: list = []
    for u in units_with_spikes.itertuples(index=False):
        session = u.session
        if session not in bundle_cache:
            try:
                bundle_cache[session] = make_session_bundle(session, cfg, base_dirs=base_dirs)
            except Exception as e:
                if verbose:
                    print(f"[skip session] {session}: {e}")
                continue
        b = bundle_cache[session]
        spikes = np.sort(np.asarray(u.spike_times, dtype=float) - b["session_offset"])
        counts = binned_counts(spikes, b["align_times"].to_numpy(), edges)
        n_trials, n_bins = counts.shape
        out.append(pd.DataFrame({
            "session": session,
            "unit_id": u.unit_id,
            "trial": np.repeat(b["align_times"].index.to_numpy(), n_bins),
            "bin_start_s": np.tile(edges[:-1], n_trials),
            "bin_stop_s": np.tile(edges[1:], n_trials),
            "spike_count": counts.ravel(),
            "go_cue_time": np.repeat(b["Ev"]["goCue"].to_numpy(), n_bins),
            "first_move_time": np.repeat(b["Ev"]["firstMove"].to_numpy(), n_bins),
            "reaction_time_firstmove": np.repeat(
                b["trial_features"]["reaction_time_firstmove"].reindex(b["align_times"].index).to_numpy(), n_bins),
        }))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ── Per-unit analysis ─────────────────────────────────────────────────────────

def analyze_unit_for_session(
    unit_row: pd.Series,
    bundle: dict,
    cfg: AnalysisConfig,
) -> pd.DataFrame:
    """
    Count spikes and extract first-spike latency for every trial in bundle.
    Returns a trial-level DataFrame with spike counts joined to trial_features.
    """
    session = bundle["session"]
    unit_id = unit_row["unit_id"]
    spikes = np.asarray(unit_row["spike_times"], dtype=float) - bundle["session_offset"]

    t0_map = bundle["align_times"].to_dict()
    win_count = cfg.count_window_s
    win_base = cfg.baseline_window_s
    win_lat = cfg.latency_window_s if cfg.latency_window_s is not None else cfg.count_window_s
    if not (np.isfinite(win_lat[0]) and np.isfinite(win_lat[1]) and win_lat[0] < win_lat[1]):
        win_lat = win_count

    dur = win_count[1] - win_count[0]
    dur_b = win_base[1] - win_base[0] if win_base is not None else np.nan

    recs = []
    for tr in bundle["align_times"].index:
        t0 = t0_map.get(tr, np.nan)
        if not np.isfinite(t0):
            continue
        n = count_spikes_in_window(spikes, t0, win_count)
        n_base = count_spikes_in_window(spikes, t0, win_base) if win_base is not None else np.nan
        fsl, had = first_spike_latency_in_window(spikes, t0, win_lat)
        recs.append({
            "unit_id": unit_id,
            "session": session,
            "trial": int(tr),
            "align_key": cfg.align_key,
            "win_start_s": win_count[0],
            "win_stop_s": win_count[1],
            "spike_count": int(n),
            "spike_rate_hz": (n / dur) if dur > 0 else np.nan,
            "baseline_spike_count": n_base,
            "baseline_spike_rate_hz": (n_base / dur_b) if np.isfinite(dur_b) else np.nan,
            "delta_spike_count": (n - n_base) if np.isfinite(n_base) else np.nan,
            "lat_win_start_s": win_lat[0],
            "lat_win_stop_s": win_lat[1],
            "first_spike_latency_s": fsl,
            "had_spike_in_latency_win": had,
        })

    unit_counts = pd.DataFrame(recs).set_index("trial")
    unit_counts = unit_counts.join(bundle["trial_features"], how="left")
    return unit_counts.reset_index()
