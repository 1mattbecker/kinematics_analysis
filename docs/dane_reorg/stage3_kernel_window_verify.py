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
if "between_set" in w:
    w = w[w["between_set"] == "default"]
w = w[(w["fit"] == "between") & (w["test"] == "between")].set_index(["session", "site"])
rows.append(dict(table="kernel_window between->between r2 vs stored me_lick_iti r2_fit_cv", rows_old=len(k),
                 rows_new=len(w), same_rows=k.index.sort_values().equals(w.index.sort_values()), columns=1,
                 max_abs_diff=(k["r2_fit_cv"] - w.loc[k.index, "r2"]).abs().max()))
# optional third argument: an earlier run of this branch (first A-3 / A-4 run); the default-set rows of the
# A-4 / A-3 tables and the reverse model's non-null columns must be unchanged
if len(sys.argv) > 2:
    v1 = sys.argv[2]
    for name, keys in (("kernel_window_sessions.csv", ["session", "site", "fit", "test"]),
                       ("kernel_window.csv", ["region", "fit", "test", "measure"]),
                       ("reverse_window_sessions.csv", ["session", "target", "fit", "test", "model"]),
                       ("reverse_window.csv", ["target", "fit", "test", "measure"]),
                       ("reverse_sessions.csv", ["session", "unit", "site", "target"]),
                       ("reverse_summary.csv", ["unit", "region", "target", "measure"])):
        try:
            a = pd.read_csv(f"{v1}/{name}")
            b = pd.read_csv(f"{new_dir}/{name}")
        except FileNotFoundError:
            continue
        if "between_set" in b and "between_set" not in a:
            b = b[b["between_set"] == "default"]
        keys = [k for k in keys if k in a and k in b]
        a, b = a.set_index(keys).sort_index(), b.set_index(keys).sort_index()
        num = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])
               and pd.api.types.is_numeric_dtype(b[c])]
        null_cols = [c for c in num if c.endswith((" null", " vs null", " p"))]
        same_rows = a.index.equals(b.index)
        for lab, cols in (("", [c for c in num if c not in null_cols]), (" (null columns)", null_cols)):
            if cols:
                d = (a[cols] - b.loc[a.index, cols]).abs().max().max() if same_rows else np.nan
                rows.append(dict(table=f"{name} vs first run{lab}", rows_old=len(a), rows_new=len(b),
                                 same_rows=same_rows, columns=len(cols), max_abs_diff=d))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(f"{new_dir}/verify_kernel_vs_stored.csv", index=False)
