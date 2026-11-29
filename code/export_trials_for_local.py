"""
export_trials_for_local.py — copy each pooled session's ``trials.parquet`` for local runs.

Run on Code Ocean. Writes ``/root/capsule/scratch/for_local/kinematics_tongue_v053/<session>/trials.parquet``
for every session in the pooled movements table; download that folder into ``data/for_local/``
(``kin_utils.LOCAL_SESSION_ROOT``). ``kin_09`` reads the trial tables from there locally.
"""

import shutil
from pathlib import Path

import pandas as pd

from kin_utils import KINEMATICS_ROOT, POOLED_MOVEMENTS, pooled_path

OUT_ROOT = Path("/root/capsule/scratch/for_local") / KINEMATICS_ROOT.name


def main():
    sessions = sorted(pd.read_parquet(pooled_path(POOLED_MOVEMENTS), columns=["session"])["session"].unique())
    missing = []
    for session in sessions:
        src = KINEMATICS_ROOT / session / "trials.parquet"
        if not src.exists():
            missing.append(session)
            continue
        dst = OUT_ROOT / session / "trials.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print(f"copied {len(sessions) - len(missing)} of {len(sessions)} trial tables to {OUT_ROOT}")
    for session in missing:
        print("  no trials.parquet:", session)


if __name__ == "__main__":
    main()
