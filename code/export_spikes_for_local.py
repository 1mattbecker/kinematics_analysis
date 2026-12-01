"""
export_spikes_for_local.py — spike times of the filtered LC units, on the session clock, for local runs.

Run on Code Ocean. Loads the units as ``eph_11`` does (``filter_ephys_units`` on the tongue-QC sessions,
``load_units_with_spike_times``), moves each unit's spikes to the session clock (spike time minus
``ephys_utils.session_offset``, the clock of ``go_cue_time`` in the trial tables) and writes to
``/root/capsule/scratch/for_local/eph_spikes/``:

- ``spikes.parquet``: ``session``, ``unit_id``, ``t`` (s, session clock), one row per spike
- ``sessions.parquet``: per ephys session, the kinematics batch folder it was matched to
  (``session_dir``; the names differ by a few seconds), the offset subtracted, units and spikes
- ``filtered_ephys.pkl``: the filtered unit table (opto-tag, firing rate, CCF position, ...)

Download that folder into ``data/for_local/eph_spikes/``.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from aind_dynamic_foraging_behavior_video_analysis.ephys.tongue_ephys import find_session_dir
from data_loading import filter_ephys_units, load_session_quality_filter, load_units_with_spike_times
from ephys_utils import session_offset
from kin_utils import KINEMATICS_ROOT

SCRATCH = Path("/root/capsule/scratch")
DATA_ROOT = Path("/root/capsule/data")
OUT_ROOT = SCRATCH / "for_local" / "eph_spikes"


def main():
    base_dirs = [KINEMATICS_ROOT]
    with open(SCRATCH / "combined_unit_tbl.pkl", "rb") as f:
        combined_ephys_data = pickle.load(f)
    filtered_ephys = filter_ephys_units(combined_ephys_data, load_session_quality_filter(base_dirs))
    units_with_spikes = load_units_with_spike_times(filtered_ephys, str(DATA_ROOT / "LC-NE_scratch_data_1"))

    spikes, sessions = [], []
    for session, g in units_with_spikes.groupby("session"):
        session_dir = find_session_dir(session, roots=base_dirs)
        offset = session_offset(pd.read_parquet(session_dir / "events.parquet"))
        n_spikes = 0
        for u in g.itertuples(index=False):
            t = np.sort(np.asarray(u.spike_times, float) - offset)
            spikes.append(pd.DataFrame({"session": session, "unit_id": u.unit_id, "t": t}))
            n_spikes += len(t)
        sessions.append({"session": session, "session_dir": session_dir.name, "offset": offset,
                         "units": len(g), "spikes": n_spikes})

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    spikes = pd.concat(spikes, ignore_index=True)
    spikes["session"] = spikes["session"].astype("category")
    spikes.to_parquet(OUT_ROOT / "spikes.parquet", index=False)
    sessions = pd.DataFrame(sessions)
    sessions.to_parquet(OUT_ROOT / "sessions.parquet", index=False)
    filtered_ephys.to_pickle(OUT_ROOT / "filtered_ephys.pkl")

    print(f"{len(units_with_spikes)} units, {len(sessions)} sessions, {len(spikes):,} spikes -> {OUT_ROOT}")
    for path in sorted(OUT_ROOT.iterdir()):
        print(f"  {path.name}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
