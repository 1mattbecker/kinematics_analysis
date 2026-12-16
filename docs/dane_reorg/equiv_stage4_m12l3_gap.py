"""The omission-floor section's time-since-reward traces (``outcome_coding_supp._gap_session`` + ``gap_tables``) run on
``docs/dane_ports/m12l3_*``'s own rows, to reproduce ``m12l3_reward_time_traces.py``'s mouse traces.

Rows: m12l3's ``rows.parquet`` (M-12's site rule, sessions with and without ME, its impulse-model tail
``tail_data_A``); groups by its ``GAPS``; sessions read without ME (``shared.stage4_trials.read_record`` with
``me_root=None``, as m12l3); site-trials of a mouse pooled (``pooling="pooled"``, m12l3's rule), >= 30 trials.
Writes ``<NEW>/m12l3_equiv/gap_traces_m12l3_rows.parquet`` and ``gap_windows_m12l3_rows.csv``; the comparison is in
``equiv_stage4_wip.py``.

Run from ``code/dane``:  /opt/conda/bin/python ../../docs/dane_reorg/equiv_stage4_m12l3_gap.py [NEW] [N_JOBS]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code", "dane"))
from analysis import outcome_coding_supp as ocs  # noqa: E402
from shared import stage4_trials as s4t  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

W = "/root/capsule/scratch/dane"
NEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(W, "r_stage4_supp")
N_JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ROWS = f"{W}/m12/leftovers3/response_by_reward_time/rows.parquet"
GAPS = [4.5, 8.5, 21, 44, 600]
S = ocs.Settings()
SD = dict(gap_lags=S.gap_lags, gap_tail_col="tail_data_A")


def one(args):
    sel, rows = args
    rec = s4t.read_record((sel, s4t.DATA_DIR, None))
    return ocs._gap_session(rec, rows, SD, "tail_data_A")


if __name__ == "__main__":
    R = pd.read_parquet(ROWS, columns=["subject", "ses_idx", "trial", "signal", "region", "site", "cur", "s_lastR",
                                       "tail_data_A"])
    R["gap"] = pd.cut(R["s_lastR"], GAPS, labels=False, include_lowest=True)
    print("site-trials:", len(R), "| beyond 600 s (dropped):", int(R["gap"].isna().sum()))
    R = R.dropna(subset=["gap"])
    R["gap"] = R["gap"].astype(int)
    table = session_table_from_asset(s4t.DATA_DIR)
    table = table[table["ses_idx"].isin(set(R["ses_idx"]))]
    by = dict(tuple(R.groupby("ses_idx")))
    jobs = [(g[["ses_idx", "subject_id", "channel"]], by[s]) for s, g in table.groupby("ses_idx")]
    with ProcessPoolExecutor(N_JOBS) as ex:
        res = list(ex.map(one, jobs, chunksize=2))
    T = ocs.gap_tables(res, R.assign(subject=R["subject"].astype(str)), S, "pooled")
    out = os.path.join(NEW, "m12l3_equiv")
    os.makedirs(out, exist_ok=True)
    T["gap_traces"].to_parquet(os.path.join(out, "gap_traces_m12l3_rows.parquet"))
    T["gap_windows"].to_csv(os.path.join(out, "gap_windows_m12l3_rows.csv"), index=False)
    w = T["gap_windows"]
    print(w[w["kind"] == "raw"].groupby(["region", "cur", "gap"])[["dip_mean", "pre_outcome"]].mean().round(3))
