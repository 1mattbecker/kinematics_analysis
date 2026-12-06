"""S-9 check: moving the duplicated helpers into ``code/dane/shared/`` changed no number.

Three parts, each printed and written to ``<out>/s9_check_*.csv``:

A. **Tables.** Every CSV / parquet a module run wrote under ``BEFORE`` (pre-S-9 code) is
   compared with the same file under ``AFTER`` (S-9 code): shape and columns, NaN pattern,
   non-numeric cells, and max |diff| over numeric cells (expected exactly 0).
B. **Functions.** The pre-S-9 copies (loaded from ``OLD`` by file path, so they run next to
   the new ones) against the shared versions, on real DA / NE / ME traces of 3ch sessions:
   ``norm_xcorr``, ``circular_xcorr``, ``_shifts`` / ``circular_shifts``,
   ``xcorr_shift_null``, ``coherence_shift_null`` (M-4), ``band_corr_with_null`` with drawn and
   pre-drawn shifts (M-6), ``shift_p`` / ``shift_z`` (M-4 and M-5 copies).
C. **Site selection.** The old ``select_sites`` of M-2 (``need_me`` True and False) and M-3
   against the new ones (``shared.sites.select_sites_with_me``) on ``DANE_bilateral`` and
   ``DANE_3channels_curated``: the site table, the rows to read, the channels per session and
   the log (``counts.csv``) must be equal.

Usage (from anywhere)::

    /opt/conda/bin/python docs/dane_ports/s9_consolidation_check.py \\
        --old /root/capsule/scratch/dane/s9/code_before \\
        --before /root/capsule/scratch/dane/s9/before --after /root/capsule/scratch/dane/s9/after

``--old`` is a copy of ``code/dane`` before S-9 (the branch point ``d6c3e9a``).
"""
import argparse
import glob
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.normpath(os.path.join(HERE, "..", "..", "code", "dane"))
DATA = "/root/capsule/data"
ME_ROOT = f"{DATA}/fip_motion_energy_aligned"
ROOT3 = f"{DATA}/DANE_3channels_curated"
ROOT_BI = f"{DATA}/DANE_bilateral"


# --------------------------------------------------------------------------------------
# A. tables
# --------------------------------------------------------------------------------------
def _read(path):
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def compare_frames(a, b):
    """(same shape and columns, NaN pattern equal, text cells equal, max |numeric diff|)."""
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False, False, False, np.nan
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])
           and pd.api.types.is_numeric_dtype(b[c]) and not pd.api.types.is_bool_dtype(a[c])]
    other = [c for c in a.columns if c not in num]
    x = a[num].to_numpy(float) if num else np.zeros((len(a), 0))
    y = b[num].to_numpy(float) if num else np.zeros((len(b), 0))
    nan_same = bool((np.isnan(x) == np.isnan(y)).all())
    d = np.abs(x - y)
    d = d[np.isfinite(d)]
    maxdiff = float(d.max()) if d.size else 0.0
    inf_same = bool((np.isinf(x) == np.isinf(y)).all() and (x[np.isinf(x)] == y[np.isinf(y)]).all())
    text_same = bool(a[other].astype(str).reset_index(drop=True)
                     .equals(b[other].astype(str).reset_index(drop=True)))
    return True, nan_same and inf_same, text_same, maxdiff


def check_tables(before, after):
    rows = []
    files = sorted(glob.glob(os.path.join(before, "**", "*.csv"), recursive=True)
                   + glob.glob(os.path.join(before, "**", "*.parquet"), recursive=True))
    for p in files:
        rel = os.path.relpath(p, before)
        q = os.path.join(after, rel)
        run, table = rel.split(os.sep, 1)
        if not os.path.exists(q):
            rows.append(dict(run=run, table=table, shape="", same_shape=False, nan_same=False,
                             text_same=False, max_abs_diff=np.nan))
            continue
        a, b = _read(p), _read(q)
        shape, nan_same, text_same, maxdiff = compare_frames(a, b)
        rows.append(dict(run=run, table=table, shape=f"{a.shape[0]}x{a.shape[1]}",
                         same_shape=shape, nan_same=nan_same, text_same=text_same,
                         max_abs_diff=maxdiff))
    extra = sorted(set(os.path.relpath(p, after) for p in
                       glob.glob(os.path.join(after, "**", "*.csv"), recursive=True)
                       + glob.glob(os.path.join(after, "**", "*.parquet"), recursive=True))
                   - set(os.path.relpath(p, before) for p in files))
    for rel in extra:
        run, table = rel.split(os.sep, 1)
        rows.append(dict(run=run, table=table + " (only after)", shape="", same_shape=False,
                         nan_same=False, text_same=False, max_abs_diff=np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# B. functions
# --------------------------------------------------------------------------------------
def load_old(old, name):
    """Load ``<old>/analysis/<name>.py`` as module ``old_<name>`` (its ``shared`` imports
    resolve to the new ``shared``, which still holds every function the old code used)."""
    spec = importlib.util.spec_from_file_location(f"old_{name}",
                                                  os.path.join(old, "analysis", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eq(a, b):
    """max |diff| of two (nested tuples of) arrays; inf if shapes or NaN patterns differ."""
    if isinstance(a, tuple):
        return max(_eq(x, y) for x, y in zip(a, b))
    if np.isscalar(a) or np.ndim(a) == 0:
        a, b = np.atleast_1d(a), np.atleast_1d(b)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not (np.isnan(a) == np.isnan(b)).all():
        return np.inf
    d = np.abs(a - b)
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else 0.0


def check_functions(old, n_sessions=4):
    from analysis import residual_coupling as rc
    from analysis import signal_correlation as sc
    from analysis import transients as tr
    from shared import signal as su
    from shared import stats as st
    from shared.selection import session_table_from_asset

    osc, orc, otr = load_old(old, "signal_correlation"), load_old(old, "residual_coupling"), \
        load_old(old, "transients")
    table = session_table_from_asset(ROOT3)
    kept, _ = sc.select_pairs(table)
    kept = kept.groupby("subject_id").head(2).head(n_sessions)
    recs, roles = sc.load(kept, ROOT3, ME_ROOT, sc.NOTEBOOK_WINDOW, verbose=False)
    rows = []

    def add(fn, session, old_out, new_out):
        rows.append(dict(function=fn, session=session, max_abs_diff=_eq(old_out, new_out)))

    for rec in recs:
        z = sc._signals(rec, roles)
        ses = rec["ses_idx"]
        # the band filters and FFT need finite input; the same filled input goes to both
        da = np.nan_to_num(z["da"]); ne = np.nan_to_num(z["ne"])
        me = np.nan_to_num(z["me"]) if "me" in z else None
        fs = sc.FS
        add("norm_xcorr (M-4)", ses, osc.norm_xcorr(z["ne"], z["da"], fs, 3.0),
            su.norm_xcorr(z["ne"], z["da"], fs, 3.0))
        add("norm_xcorr (M-6)", ses, orc.norm_xcorr(z["ne"], z["da"], fs, maxlag=3.0),
            rc.norm_xcorr(z["ne"], z["da"], fs, maxlag=3.0))
        add("norm_xcorr default maxlag (M-4)", ses, osc.norm_xcorr(z["ne"], z["da"], fs),
            sc.norm_xcorr(z["ne"], z["da"], fs))
        add("circular_xcorr (M-4)", ses, osc.circular_xcorr(ne, da), su.circular_xcorr(ne, da))
        add("circular_xcorr (M-6)", ses, orc.circular_xcorr(ne, da), rc.circular_xcorr(ne, da))
        for k, (name, fn) in enumerate((("_shifts (M-4)", osc._shifts),
                                        ("_shifts (M-6)", orc._shifts))):
            add(name, ses, fn(len(da), fs, 200, 60.0, np.random.default_rng(k)),
                su.circular_shifts(len(da), fs, 200, 60.0, np.random.default_rng(k)))
        add("_shifts rng=None (M-4)", ses, osc._shifts(len(da), fs, 50, 60.0, None),
            sc._shifts(len(da), fs, 50, 60.0, None))
        add("xcorr_shift_null (M-4)", ses,
            osc.xcorr_shift_null(ne, da, fs, rng=np.random.default_rng(1)),
            sc.xcorr_shift_null(ne, da, fs, rng=np.random.default_rng(1)))
        add("coherence_shift_null, 20 shifts (M-4)", ses,
            osc.coherence_shift_null(da, ne, fs, n_shift=20, rng=np.random.default_rng(2)),
            sc.coherence_shift_null(da, ne, fs, n_shift=20, rng=np.random.default_rng(2)))
        add("band_corr_with_null, rng (M-6)", ses,
            orc.band_corr_with_null(da, ne, fs, rc.BANDS, rng=np.random.default_rng(3)),
            su.band_corr_with_null(da, ne, fs, rc.BANDS, rng=np.random.default_rng(3)))
        sh = su.circular_shifts(len(da), fs, 200, 120.0, np.random.default_rng(4))
        add("band_corr_with_null, shifts= (M-6)", ses,
            orc.band_corr_with_null(da, ne, fs, rc.BANDS, shifts=sh),
            rc.band_corr_with_null(da, ne, fs, rc.BANDS, shifts=sh))
        add("band_corr_with_null, module defaults (M-6)", ses,
            orc.band_corr_with_null(da, ne, fs, rng=np.random.default_rng(5)),
            rc.band_corr_with_null(da, ne, fs, rng=np.random.default_rng(5)))
        flat = lambda draws: np.concatenate([np.ravel(x) for pair in draws for x in pair])
        add("draw_shifts band shifts (M-6)", ses, flat(orc.draw_shifts([len(da)], 0)[1]),
            flat(rc.draw_shifts([len(da)], 0)[1]))
        if me is not None:
            add("band_corr_with_null DA x ME (M-6 old vs shared)", ses,
                orc.band_corr_with_null(da, me, fs, rc.BANDS, rng=np.random.default_rng(6)),
                su.band_corr_with_null(da, me, fs, rc.BANDS, rng=np.random.default_rng(6)))
        _, cc, null = sc.xcorr_shift_null(ne, da, fs, rng=np.random.default_rng(7))
        obs, nul = float(np.abs(cc).max()), np.abs(null).max(axis=1)
        for name, o in (("M-4", osc), ("M-5", otr)):
            add(f"shift_p ({name})", ses, o.shift_p(obs, nul), st.shift_p(obs, nul))
            add(f"shift_z ({name})", ses, o.shift_z(obs, nul), st.shift_z(obs, nul))
    # edge cases of shift_z / shift_p
    for name, o in (("M-4", osc), ("M-5", otr)):
        for nul in ([], [1.0], [np.nan, 2.0, 2.0], [1.0, 2.0, np.nan, 3.0]):
            add(f"shift_p/z edge {nul} ({name})", "-",
                (o.shift_p(1.5, nul), o.shift_z(1.5, nul)),
                (st.shift_p(1.5, nul), st.shift_z(1.5, nul)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# C. site selection
# --------------------------------------------------------------------------------------
def _same_selection(old_out, new_out, old_log, new_log):
    s0, l0, c0 = old_out
    s1, l1, c1 = new_out
    return dict(
        sites_equal=s0.reset_index(drop=True).equals(s1.reset_index(drop=True)),
        load_rows_equal=l0.reset_index(drop=True).equals(l1.reset_index(drop=True)),
        chans_equal=c0 == c1,
        log_equal=pd.DataFrame(old_log).equals(pd.DataFrame(new_log)),
        n_sites=len(s1), n_animals=s1["subject_id"].nunique(),
        n_sessions_read=l1["ses_idx"].nunique(),
        sites_by_region="; ".join(f"{k} {v}" for k, v in s1["region"].value_counts()
                                  .sort_index().items()))


def check_sites(old):
    from analysis import movement_responses as mr
    from analysis import task_regression as trg
    from shared.motion_energy import me_sessions
    from shared.selection import session_table_from_asset

    omr, otrg = load_old(old, "movement_responses"), load_old(old, "task_regression")
    me_ok = me_sessions(ME_ROOT, mr.CAMERA)
    assert mr.CAMERA == trg.CAMERA
    rows, site_lists = [], []
    for asset, root in (("DANE_bilateral", ROOT_BI), ("DANE_3channels_curated", ROOT3)):
        table = session_table_from_asset(root)
        cases = (("M-2 select_sites need_me=True", omr.select_sites, mr.select_sites,
                  dict(need_me=True)),
                 ("M-2 select_sites need_me=False", omr.select_sites, mr.select_sites,
                  dict(need_me=False)),
                 ("M-3 select_sites", otrg.select_sites, trg.select_sites, {}),
                 ("M-2 select_sites, subjects + min_sessions=3", omr.select_sites,
                  mr.select_sites, dict(subjects=sorted(table["subject_id"].astype(str)
                                                        .unique())[:4], min_sessions=3)),
                 ("M-3 select_sites, subjects + min_sessions=3", otrg.select_sites,
                  trg.select_sites, dict(subjects=sorted(table["subject_id"].astype(str)
                                                         .unique())[:4], min_sessions=3)))
        for name, f_old, f_new, kw in cases:
            lo, ln = [], []
            out_old = f_old(table, me_ok, log=lo, **kw)
            out_new = f_new(table, me_ok, log=ln, **kw)
            rows.append(dict(asset=asset, selection=name,
                             **_same_selection(out_old, out_new, lo, ln)))
            if asset == "DANE_bilateral" and not kw.get("subjects"):
                site_lists.append(out_new[0].assign(selection=name))
    return pd.DataFrame(rows), pd.concat(site_lists, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--old", required=True, help="copy of code/dane before S-9")
    p.add_argument("--before", required=True, help="module outputs of the old code")
    p.add_argument("--after", required=True, help="module outputs of the new code")
    p.add_argument("--out", default=None, help="folder for the check CSVs (default --after/..)")
    a = p.parse_args()
    out = a.out or os.path.dirname(os.path.abspath(a.after))
    sys.path.insert(0, NEW)
    os.chdir(NEW)

    tables = check_tables(a.before, a.after)
    tables.to_csv(os.path.join(out, "s9_check_tables.csv"), index=False)
    print("A. tables\n", tables.to_string(index=False))

    funcs = check_functions(a.old)
    funcs.to_csv(os.path.join(out, "s9_check_functions.csv"), index=False)
    summ = funcs.groupby("function")["max_abs_diff"].agg(["count", "max"]).reset_index()
    print("\nB. functions (per function: sessions, max |diff|)\n", summ.to_string(index=False))

    sites, site_lists = check_sites(a.old)
    sites.to_csv(os.path.join(out, "s9_check_sites.csv"), index=False)
    site_lists.to_csv(os.path.join(out, "s9_site_lists_bilateral.csv"), index=False)
    print("\nC. site selection\n", sites.to_string(index=False))

    ok = (tables["same_shape"] & tables["nan_same"] & tables["text_same"]).all() \
        and (tables["max_abs_diff"] == 0).all() and (funcs["max_abs_diff"] == 0).all() \
        and sites[["sites_equal", "load_rows_equal", "chans_equal", "log_equal"]].all().all()
    print("\nVERDICT:", "IDENTICAL" if ok else "DIFFERENT")


if __name__ == "__main__":
    main()
