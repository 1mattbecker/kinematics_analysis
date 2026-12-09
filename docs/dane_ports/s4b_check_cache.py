"""S-4b check: the per-trial trace cache reproduces the S-4 table (window values, traces.pkl, method A).

Run from ``code/dane``: ``python ../../docs/dane_ports/s4b_check_cache.py``.
"""
import numpy as np
import pandas as pd

from shared import trial_table as s4, heldout_windows as hw

trials, signals = s4.load(hw.S4_DIR)
keys, M = hw.load_trial_traces(hw.S4B_DIR)
print("rows: cache", len(keys), "signals.parquet", len(signals))
sg = keys.merge(signals, on=["ses_idx", "trial", "signal"], how="left", validate="1:1")
groups = keys["signal"].map(hw.group_of).to_numpy()
win = s4.load_windows(hw.S4_DIR)
for w, (a, b) in s4.WINDOWS.items():
    v = hw.window_values(M, groups, {g: (a, b) for g in np.unique(groups)})
    d = np.abs(v - sg[w].to_numpy())
    nan_mis = (np.isnan(v) != sg[w].isna().to_numpy()).sum()
    print(f"{w:16s} max|diff| {np.nanmax(d):.2e}  NaN mismatches {nan_mis}")
lookA = {r.group: (r.start_s, r.end_s) for r in win[win.window == "data_A"].itertuples()}
v = hw.window_values(M, groups, lookA)
print(f"{'data_A':16s} max|diff| {np.nanmax(np.abs(v - sg['data_A'].to_numpy())):.2e}  NaN mismatches "
      f"{(np.isnan(v) != sg['data_A'].isna().to_numpy()).sum()}")
meta = hw._meta(keys, trials)
tr = hw.half_traces(meta, M, np.ones(len(meta), bool))
ref = pd.read_pickle(f"{hw.S4_DIR}/traces.pkl")
ref = ref[ref.n > 0]
j = ref.merge(tr, on=["ses_idx", "signal", "cond"], suffixes=("", "_c"))
print("trace rows: ref (n>0)", len(ref), "cache", len(tr), "joined", len(j),
      "n equal", bool((j.n == j.n_c).all()),
      "max|diff|", max(np.nanmax(np.abs(a - b)) for a, b in zip(j.trace, j.trace_c)))
print(hw.choose_windows(tr).to_string(index=False))
