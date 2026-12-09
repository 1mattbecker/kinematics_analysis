"""S-3 open item: ``Q_sum`` / ``RPE_earned`` in ``shared.fip_sessions.TRIAL_COLS``. Before / after check.

``dump`` reads sessions with the ``code/dane`` tree given and pickles the records:

* A: the 3ch pairs (``DANE_3channels_curated``), default ``trial_cols``, stored grid, bottom ME + onsets;
* B: every ``DANE_bilateral`` session, default ``trial_cols``, no ME;
* C: four ``DANE_bilateral`` sessions (two ``poor_model_fit``) with the ``TRIAL_COLS`` lists of
  ``task_regression``, ``rpe_coding`` and ``trial_table`` (which add the two columns themselves).

``compare`` checks that every record field but ``trials`` is identical, that ``trials`` is
identical on the old columns (and in the same order), and lists the added columns.

Usage (``OLD`` = a checkout of the branch point, e.g. ``git worktree add --detach OLD e29d895``)::

    python docs/dane_ports/s3_value_cols_check.py dump OLD/code/dane /tmp/old.pkl
    python docs/dane_ports/s3_value_cols_check.py dump code/dane /tmp/new.pkl
    python docs/dane_ports/s3_value_cols_check.py compare /tmp/old.pkl /tmp/new.pkl
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
DATA = "/root/capsule/data"
ROOT3, BIL, ME = f"{DATA}/DANE_3channels_curated", f"{DATA}/DANE_bilateral", f"{DATA}/fip_motion_energy_aligned"


def dump(code, out_path):
    code, out_path = os.path.abspath(code), os.path.abspath(out_path)
    sys.path.insert(0, code)
    os.chdir(code)
    from shared import selection, fip_sessions as fsn, trial_table as tt
    from shared.pairs import pair_filter
    from analysis import task_regression as trg, rpe_coding as rc
    out = {}
    table = selection.session_table_from_asset(ROOT3)
    kept, _ = pair_filter(table, 3)
    sel = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")])
    out["A_default_3ch"] = fsn.load_sessions(sel, [ROOT3], me_root=ME, verbose=False)
    tb = selection.session_table_from_asset(BIL)
    out["B_default_bilateral"] = fsn.load_sessions(tb, [BIL], verbose=False)
    ses = ["808057_2025-09-08", "815334_2025-10-21"] + sorted(tb["ses_idx"].unique())[:2]
    s = tb[tb["ses_idx"].isin(ses)]
    for name, cols in [("task_regression", trg.TRIAL_COLS), ("rpe_coding", rc.TRIAL_COLS),
                       ("trial_table", tt.TRIAL_COLS)]:
        out[f"C_{name}"] = fsn.load_sessions(s, [BIL], trial_cols=cols, verbose=False)
    with open(out_path, "wb") as fh:
        pickle.dump(out, fh)
    print("done", {k: len(v) for k, v in out.items()})


def _eq(a, b):
    if isinstance(a, pd.DataFrame):
        return isinstance(b, pd.DataFrame) and a.equals(b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return (isinstance(b, np.ndarray) and a.shape == b.shape
                and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
    if a is None or b is None:
        return a is b
    return bool(a == b) or (isinstance(a, float) and np.isnan(a) and np.isnan(b))


def compare(old_path, new_path):
    old, new = (pickle.load(open(p, "rb")) for p in (old_path, new_path))
    for key in old:
        o, n = old[key], new[key]
        other, same, order, added = [], 0, 0, {}
        for ro, rn in zip(o, n):
            assert ro["ses_idx"] == rn["ses_idx"]
            other += [(ro["ses_idx"], k) for k in ro if k != "trials" and not _eq(ro[k], rn[k])]
            to, tn = ro["trials"], rn["trials"]
            assert set(to) <= set(tn)
            extra = tuple(c for c in tn if c not in to)
            added[extra] = added.get(extra, 0) + 1
            order += list(to.columns) != [c for c in tn.columns if c in to]
            same += to.equals(tn[list(to.columns)])
        print(f"{key}: sessions {len(o)} / {len(n)}; other fields differing {len(other)}; trials equal on "
              f"the old columns {same}/{len(o)}; column order changed {order}; added columns {added}")
    rows = [(int(np.isfinite(r["trials"]["Q_sum"]).sum()), int(np.isfinite(r["trials"]["RPE_earned"]).sum()),
             len(r["trials"])) for r in new["B_default_bilateral"]]
    d = pd.DataFrame(rows, columns=["q", "rpe", "n"])
    print(f"DANE_bilateral, new default load: {len(d)} sessions, any finite Q_sum {(d.q > 0).sum()}, "
          f"any finite RPE_earned {(d.rpe > 0).sum()}; trials {d.n.sum()}, finite Q_sum {d.q.sum()}, "
          f"finite RPE_earned {d.rpe.sum()}")


if __name__ == "__main__":
    {"dump": dump, "compare": compare}[sys.argv[1]](*sys.argv[2:])
