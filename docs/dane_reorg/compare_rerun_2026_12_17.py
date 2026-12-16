"""I-5: compare the rerun of the six stages (2026-12-17 label, run 2026-12-16/17) with the stored outputs.

Part 1, snapshot vs rerun: every table (CSV / parquet) in the snapshot of the stored outputs
(``scratch/dane/reorg_snapshot_2026-12-13``) against the same path in the rerun (``scratch/dane/reorg``):
whether the rerun wrote it (mtime differs from the snapshot's copy), row count, columns added / removed, the
largest absolute and relative difference over numeric columns (cells finite in both), NaN and inf pattern
mismatches, unequal non-numeric cells. Rows are compared in stored order. Where the row count changed, every old row is
looked up among the new rows (floats to 10 digits; a "run time" row is ignored): "extended" means every old row is
present unchanged and the new rows are additions. Every table the rerun wrote that the
snapshot does not hold is listed as new.

Part 2, builders vs rerun: every table of each builder's own output folder against the same table in the rerun.

Folders outside the stage outputs (equivalence runs, dev and test folders, caches) are listed as
``out_of_scope``: the rerun does not write them.

Run (any Python with pandas and pyarrow):

    python docs/dane_reorg/compare_rerun_2026_12_17.py

Writes ``docs/dane_reorg/compare_rerun_2026_12_17.csv`` next to this file and prints a summary per stage.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

SCRATCH = "/root/capsule/scratch/dane"
SNAP = os.path.join(SCRATCH, "reorg_snapshot_2026-12-13")
RERUN = os.path.join(SCRATCH, "reorg")
OUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_rerun_2026_12_17.csv")

# rerun output folders (relative to reorg/) and the stage each belongs to; first match wins
STAGE_DIRS = [
    ("signals_overview/supp", "1 signals_overview_supp"),
    ("signals_overview", "1 signals_overview"),
    ("signal_relations/supp", "2 signal_relations_supp"),
    ("signal_relations", "2 signal_relations"),
    ("encoding_model", "3 encoding_model"),
    ("outcome_coding/supp", "4 outcome_coding_supp"),
    ("outcome_coding", "4 outcome_coding"),
    ("trial_coupling", "5 trial_coupling"),
    ("precue_state/supp_tail", "6 precue_state_supp (tail)"),
    ("precue_state/supp", "6 precue_state_supp (fip19)"),
    ("precue_state", "6 precue_state"),
    ("iso_control", "A-1 iso_control"),
]

BUILDERS = [
    ("r_no_movement/signals_overview", "signals_overview"),
    ("r_reverse_model/encoding_model", "encoding_model"),
    ("r_stage4_supp/outcome_coding/supp", "outcome_coding/supp"),
    ("r_stage6_supp/precue_state/supp_tail", "precue_state/supp_tail"),
    ("r_stage6_wording/precue_state/supp_tail", "precue_state/supp_tail"),
    ("r_iso_control", "iso_control"),
]
TABLE_EXT = (".csv", ".parquet")


def stage_of(rel: str) -> str | None:
    """Stage label of a path relative to reorg/, or None when a standard run does not write it (equivalence, dev
    and test folders, caches: any deeper sub-folder of a stage folder)."""
    folder = os.path.dirname(rel)
    for d, label in STAGE_DIRS:
        if folder == d:
            return label
    return None


def tables(root: str) -> list[str]:
    out = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(TABLE_EXT):
                out.append(os.path.relpath(os.path.join(dp, f), root))
    return sorted(out)


def read(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def _as_float(s: pd.Series) -> np.ndarray | None:
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float).to_numpy()
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype(float).to_numpy()
    return None


def _cell_array(v) -> np.ndarray | None:
    """Array-valued cells (parquet list columns) as one flat float array, else None."""
    if isinstance(v, (list, tuple, np.ndarray)):
        try:
            return np.asarray(v, dtype=float).ravel()
        except (TypeError, ValueError):
            return None
    return None


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Column-wise comparison of two tables in stored row order (b = the new one)."""
    r = dict(n_rows_old=len(a), n_rows_new=len(b), n_cols_old=a.shape[1], n_cols_new=b.shape[1],
             cols_removed=";".join(map(str, [c for c in a.columns if c not in b.columns])),
             cols_added=";".join(map(str, [c for c in b.columns if c not in a.columns])),
             max_abs_diff=0.0, max_rel_diff=0.0, nan_mismatch=0, inf_mismatch=0, nonnum_mismatch=0, worst_column="")
    if len(a) != len(b):
        r["max_abs_diff"] = np.nan
        r["max_rel_diff"] = np.nan
        return r
    a = a.reset_index(drop=True)
    b = b.reset_index(drop=True)
    for c in [c for c in a.columns if c in b.columns]:
        x, y = _as_float(a[c]), _as_float(b[c])
        if x is None or y is None:
            sx, sy = a[c], b[c]
            arr = [_cell_array(v) for v in sx.iloc[:1]]
            if arr and arr[0] is not None:          # array-valued column
                for vx, vy in zip(sx, sy):
                    ax_, ay_ = _cell_array(vx), _cell_array(vy)
                    if ax_ is None or ay_ is None or ax_.shape != ay_.shape:
                        r["nonnum_mismatch"] += int(not (ax_ is None and ay_ is None))
                        continue
                    _num(ax_, ay_, r, c)
                continue
            # object column that may hold numbers written as text on one side
            nx, ny = pd.to_numeric(sx, errors="coerce"), pd.to_numeric(sy, errors="coerce")
            both_num = nx.notna() & ny.notna()
            if both_num.any():
                _num(nx[both_num].to_numpy(float), ny[both_num].to_numpy(float), r, c)
            rest = ~both_num
            ex = sx[rest].astype(str).where(sx[rest].notna(), "<NA>")
            ey = sy[rest].astype(str).where(sy[rest].notna(), "<NA>")
            n = int((ex.to_numpy() != ey.to_numpy()).sum())
            if n:
                r["nonnum_mismatch"] += n
                r["worst_column"] = r["worst_column"] or str(c)
            continue
        _num(x, y, r, c)
    return r


def _num(x: np.ndarray, y: np.ndarray, r: dict, c) -> None:
    nan_x, nan_y = np.isnan(x), np.isnan(y)
    inf_x, inf_y = np.isinf(x), np.isinf(y)
    r["nan_mismatch"] += int((nan_x != nan_y).sum())
    r["inf_mismatch"] += int(((inf_x != inf_y) | (inf_x & inf_y & (np.sign(x) != np.sign(y)))).sum())
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.any():
        d = np.abs(x[ok] - y[ok])
        m = float(d.max())
        rel = float((d / np.maximum(np.abs(x[ok]), 1e-300)).max()) if m > 0 else 0.0
        if m > r["max_abs_diff"]:
            r["max_abs_diff"] = m
            r["worst_column"] = str(c)
        r["max_rel_diff"] = max(r["max_rel_diff"], rel)


def rows_missing(a: pd.DataFrame, b: pd.DataFrame) -> tuple[int, str]:
    """Rows of the old table a that are not rows of the new table b (floats to 10 digits), ignoring a run-time row
    (``step`` starting "run time"), and the list of such rows (first 3)."""
    cols = [c for c in a.columns if c in b.columns]

    def norm(d):
        d = d[cols].copy()
        for c in cols:
            if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
                d[c] = d[c].astype(float).round(10)          # int vs float columns (all-NaN rows) print alike
        return d.astype(str)
    A, B = norm(a), norm(b).drop_duplicates()
    if "step" in A.columns:
        A = A[~A["step"].str.startswith("run time")]
    m = A.merge(B, how="left", indicator=True)
    miss = m[m["_merge"] == "left_only"].drop(columns="_merge")
    return len(miss), "; ".join(" | ".join(r) for r in miss.head(3).to_numpy().tolist())[:300]


def status(r: dict, tol: float = 1e-12) -> str:
    if r["n_rows_old"] != r["n_rows_new"]:
        if r.get("old_rows_missing") == 0 and not r["cols_removed"]:
            return "extended (every old row present, identical)"
        return "changed_rows"
    bad = (r["nan_mismatch"] or r["inf_mismatch"] or r["nonnum_mismatch"] or r["cols_removed"] or r["cols_added"])
    if bad or not (r["max_abs_diff"] <= tol or r["max_rel_diff"] <= tol):
        return "changed"
    return "identical"


def main() -> pd.DataFrame:
    rows = []
    snap_tabs = tables(SNAP)
    new_tabs = set(tables(RERUN))
    # part 1: snapshot vs rerun
    for rel in snap_tabs:
        st = stage_of(rel)
        base = dict(comparison="snapshot_vs_rerun", stage=st or "", table=rel)
        if st is None:
            rows.append(dict(base, status="out_of_scope"))
            continue
        p_old, p_new = os.path.join(SNAP, rel), os.path.join(RERUN, rel)
        if not os.path.exists(p_new):
            rows.append(dict(base, status="missing_in_rerun"))
            continue
        written = os.path.getmtime(p_new) != os.path.getmtime(p_old)
        try:
            a_, b_ = read(p_old), read(p_new)
            r = compare(a_, b_)
            if r["n_rows_old"] != r["n_rows_new"]:
                r["old_rows_missing"], r["old_rows_missing_examples"] = rows_missing(a_, b_)
        except Exception as e:                                       # noqa: BLE001 (report, not hide)
            rows.append(dict(base, status=f"read_error: {e!r}"[:200], rewritten=written))
            continue
        s = status(r)
        if not written:
            s = "not_rewritten"
        rows.append(dict(base, status=s, rewritten=written, **r))
    # new tables the rerun wrote
    for rel in sorted(new_tabs - set(snap_tabs)):
        st = stage_of(rel)
        if st is None:
            continue
        try:
            n = len(read(os.path.join(RERUN, rel)))
        except Exception:                                            # noqa: BLE001
            n = np.nan
        rows.append(dict(comparison="snapshot_vs_rerun", stage=st, table=rel, status="new", n_rows_new=n,
                         rewritten=True))
    # part 2: builders' outputs vs rerun
    for bdir, rdir in BUILDERS:
        broot = os.path.join(SCRATCH, bdir)
        for rel in tables(broot):
            if "/" in rel:                                           # only the folder's own tables
                continue
            p_new = os.path.join(RERUN, rdir, rel)
            base = dict(comparison=f"builder:{bdir}", stage=stage_of(os.path.join(rdir, rel)) or "",
                        table=os.path.join(rdir, rel))
            if not os.path.exists(p_new):
                rows.append(dict(base, status="missing_in_rerun"))
                continue
            try:
                a_, b_ = read(os.path.join(broot, rel)), read(p_new)
                r = compare(a_, b_)
                if r["n_rows_old"] != r["n_rows_new"]:
                    r["old_rows_missing"], r["old_rows_missing_examples"] = rows_missing(a_, b_)
            except Exception as e:                                   # noqa: BLE001
                rows.append(dict(base, status=f"read_error: {e!r}"[:200]))
                continue
            rows.append(dict(base, status=status(r), **r))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(df.groupby(["comparison", "stage", "status"]).size().to_string())
        bad = df[~df["status"].isin(["identical", "out_of_scope", "new"])]
        if "old_rows_missing" not in bad:
            bad = bad.assign(old_rows_missing=np.nan)
        if len(bad):
            print("\nnot identical:")
            print(bad[["comparison", "table", "status", "n_rows_old", "n_rows_new", "max_abs_diff", "max_rel_diff",
                       "nan_mismatch", "nonnum_mismatch", "old_rows_missing", "worst_column"]]
                  .to_string(index=False))
    print(f"wrote {OUT_CSV}")
    return df


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
