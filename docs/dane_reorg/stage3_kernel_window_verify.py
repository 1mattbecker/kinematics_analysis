"""Compare the kernel section's tables of a new run against the stored stage-3 outputs (max abs difference)."""
import sys

import numpy as np
import pandas as pd

old_dir = "/root/capsule/scratch/dane/reorg/encoding_model"
new_dir = sys.argv[1]
rows = []
for name, keys in (("kernel_fits.csv", ["variant", "session", "site"]),
                   ("kernel_summary.csv", ["variant", "region", "measure"]),
                   ("kernel_fit_sets.csv", ["fit_set", "variant", "region", "measure"]),
                   ("kernel_fit_sets_sessions.csv", ["fit_set", "variant", "session", "site"]),
                   ("kernel_mouse.csv", ["variant", "region", "subject"]),
                   ("fitset_mouse.csv", ["fit_set", "variant", "region", "subject"]),
                   ("kernel_iti_counts.csv", ["session"]),
                   ("iti_licks_sessions.csv", ["session"]),
                   ("missing_samples.csv", ["session"])):
    a = pd.read_csv(f"{old_dir}/{name}").set_index(keys).sort_index()
    b = pd.read_csv(f"{new_dir}/{name}").set_index(keys).sort_index()
    num = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])]
    same_rows = a.index.equals(b.index)
    d = (a[num] - b.loc[a.index, num]).abs().max().max() if same_rows else np.nan
    rows.append(dict(table=name, rows_old=len(a), rows_new=len(b), same_rows=same_rows, columns=len(num),
                     max_abs_diff=d))
# A-4's between -> between cell against the stored held-out R² of the default variant
k = pd.read_csv(f"{old_dir}/kernel_fits.csv")
k = k[k["variant"] == "me_lick_iti"].set_index(["session", "site"])
w = pd.read_csv(f"{new_dir}/kernel_window_sessions.csv")
w = w[(w["fit"] == "between") & (w["test"] == "between")].set_index(["session", "site"])
rows.append(dict(table="kernel_window between->between r2 vs stored me_lick_iti r2_fit_cv", rows_old=len(k),
                 rows_new=len(w), same_rows=k.index.sort_values().equals(w.index.sort_values()), columns=1,
                 max_abs_diff=(k["r2_fit_cv"] - w.loc[k.index, "r2"]).abs().max()))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(f"{new_dir}/verify_kernel_vs_stored.csv", index=False)
