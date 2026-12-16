"""I-5: systematic pass over the numbers in the results documents against the rerun's tables.

The results documents are written by hand from the stage tables (none is generated). This script takes every number
printed with a decimal point (and every count written with a thousands separator) in each document and looks for it
among the values of that document's tables, at the precision printed: a value v matches a printed x with d decimals
if round(v, d) == x or round(|v|, d) == |x| (signs are often written in the text), or round(100 v, d) == x for
percentages. Counts match integers in the tables. A number is reported as unmatched when no table value matches; an
unmatched number is not wrong by itself (arithmetic in the text, values quoted from check reports, constants such as
window bounds), but every number that matched in the stored tables (snapshot) and does not match in the rerun is a
change and is listed separately.

Run:  python docs/dane_reorg/check_doc_numbers_2026_12_17.py
Writes docs/dane_reorg/check_doc_numbers_2026_12_17.csv (one row per number) and prints a summary per document.
"""
from __future__ import annotations

import functools
import os
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(os.path.dirname(HERE), "dane_results")
SCRATCH = "/root/capsule/scratch/dane"
ROOTS = {"rerun": os.path.join(SCRATCH, "reorg"), "snapshot": os.path.join(SCRATCH, "reorg_snapshot_2026-12-13")}
ISO_OLD = os.path.join(SCRATCH, "r_iso_control")          # the snapshot holds no iso_control: the builder's run

# document -> table folders (relative to the root); iso_control is reorg/iso_control in the rerun
DOC_DIRS = {
    "stage1_signals_overview.md": ["signals_overview", "signals_overview/supp", "signals_overview/contexts"],
    "stage2_signal_relations.md": ["signal_relations", "signal_relations/supp"],
    "stage3_encoding_model.md": ["encoding_model"],
    "stage4_outcome_coding.md": ["outcome_coding", "outcome_coding/supp"],
    "stage5_trial_coupling.md": ["trial_coupling"],
    "stage6_precue_state.md": ["precue_state", "precue_state/supp", "precue_state/supp_tail"],
    "iso_control.md": ["iso_control"],
}
ALL_DIRS = sorted({d for v in DOC_DIRS.values() for d in v})
DOC_DIRS["README.md"] = ALL_DIRS
DOC_DIRS["figure_plan_draft.md"] = ALL_DIRS                  # section 9 only (see SECTION)
SECTION = {"figure_plan_draft.md": ("## 9.", "## 10.")}
MAX_ROWS = 20_000                                            # trace tables: dense values match anything; rarely quoted

NUM = re.compile(r"(?<![\w.])([−\-+]?)(\d{1,3}(?:,\d{3})+|\d*\.\d+)(?:e([−\-+]?\d+))?(\s*%)?")


@functools.lru_cache(maxsize=None)
def folder_values(folder: str) -> tuple[np.ndarray, frozenset]:
    """Every finite numeric cell of the folder's own tables (small tables only, see MAX_ROWS), sorted, and the
    integers among them."""
    vals, ints = [], set()
    if not os.path.isdir(folder):
        return np.array([]), frozenset()
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if not f.endswith((".csv", ".parquet")) or not os.path.isfile(p):
            continue
        try:
            if f.endswith(".parquet"):
                if pq.ParquetFile(p).metadata.num_rows > MAX_ROWS:
                    continue
                t = pd.read_parquet(p)
            else:
                if os.path.getsize(p) > 8e6:
                    continue
                t = pd.read_csv(p, low_memory=False)
        except Exception:                                    # noqa: BLE001
            continue
        if len(t) > MAX_ROWS:
            continue
        for c in t.columns:
            s = t[c]
            if pd.api.types.is_bool_dtype(s):
                continue
            if not pd.api.types.is_numeric_dtype(s):
                s = pd.to_numeric(s.astype(str).str.replace("\u2212", "-")
                                  .str.extract(r"([-+]?\d*\.?\d+(?:e[-+]?\d+)?)")[0], errors="coerce")
            try:
                x = s.to_numpy(dtype=float, na_value=np.nan)
            except (TypeError, ValueError):
                continue
            x = x[np.isfinite(x)]
            vals.append(x)
            ints.update(np.round(x[np.abs(x - np.round(x)) < 1e-9]).astype(np.int64).tolist())
    v = np.unique(np.concatenate(vals)) if vals else np.array([])
    return v, frozenset(ints)


def table_values(root: str, dirs: list[str]) -> tuple[np.ndarray, set]:
    parts = [folder_values(ISO_OLD if (d == "iso_control" and root == ISO_OLD) else os.path.join(root, d))
             for d in dirs]
    v = np.unique(np.concatenate([p[0] for p in parts])) if parts else np.array([])
    return v, set().union(*[p[1] for p in parts]) if parts else set()


def matches(x: float, dec: int, pct: bool, v: np.ndarray) -> bool:
    """Is there a table value that prints as x at dec decimals (also |v|, and 100 v for percentages)?"""
    tol = 0.5 * 10 ** (-dec) + 1e-12
    for c in (np.sort(np.abs(v)), np.sort(np.abs(100 * v))):
        i = np.searchsorted(c, abs(x) - tol)
        if i < len(c) and c[i] <= abs(x) + tol:
            return True
    return False


def doc_numbers(path: str, section=None):
    text = open(path, encoding="utf-8").read()
    if section:
        a, b = section
        text = text[text.index(a):text.index(b)]
    for ln, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith(("```", "    python", "python ")):
            continue
        for m in NUM.finditer(line):
            sign, body, exp, pct = m.groups()
            if "_" in line[max(0, m.start() - 1):m.start()]:
                continue
            yield ln, m.group(0).strip(), sign, body, exp, bool(pct), line.strip()[:160]


def parse(sign, body, exp):
    if "," in body and "." not in body:
        return float(body.replace(",", "")), None, True
    x = float(body)
    if exp:
        x *= 10 ** int(exp.replace("−", "-"))
        return (-x if sign in ("−", "-") else x), None, False
    dec = len(body.split(".")[1])
    return (-x if sign in ("−", "-") else x), dec, False


def main() -> pd.DataFrame:
    rows = []
    for doc, dirs in DOC_DIRS.items():
        tv = {k: table_values(r, dirs) for k, r in ROOTS.items()}
        if "iso_control" in dirs:                            # the snapshot holds no iso_control: the builder's run
            v, i = tv["snapshot"]
            vo, io = folder_values(ISO_OLD)
            tv["snapshot"] = (np.unique(np.concatenate([v, vo])), i | set(io))
        for ln, raw, sign, body, exp, pct, ctx in doc_numbers(os.path.join(DOCS, doc), SECTION.get(doc)):
            x, dec, is_count = parse(sign, body, exp)
            row = dict(document=doc, line=ln, printed=raw, context=ctx)
            for k, (v, ints) in tv.items():
                if is_count:
                    row[f"in_{k}"] = int(x) in ints
                elif dec is None:                                    # 1e-4 style p values: order of magnitude
                    row[f"in_{k}"] = bool(np.any((np.abs(v) > 0) & (np.abs(np.log10(np.abs(v) + 1e-300)
                                                                         - np.log10(abs(x))) < 0.5)))
                else:
                    row[f"in_{k}"] = matches(x, dec, pct, v)
            rows.append(row)
    df = pd.DataFrame(rows)
    df[["in_rerun", "in_snapshot"]] = df[["in_rerun", "in_snapshot"]].astype(bool)
    df["status"] = np.select([df.in_rerun, df.in_snapshot & ~df.in_rerun, ~df.in_snapshot & ~df.in_rerun],
                             ["matched", "CHANGED (matched before, not now)", "unmatched (both)"], default="")
    df.to_csv(os.path.join(HERE, "check_doc_numbers_2026_12_17.csv"), index=False)
    print(df.groupby(["document", "status"]).size().unstack(fill_value=0).to_string())
    ch = df[df.status.str.startswith("CHANGED")]
    if len(ch):
        print("\nchanged:")
        print(ch[["document", "line", "printed", "context"]].to_string(index=False))
    return df


if __name__ == "__main__":
    main()
