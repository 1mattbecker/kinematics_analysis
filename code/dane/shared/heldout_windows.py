"""S-4b: data-driven outcome windows chosen on held-out data (method B).

S-4's ``data_A`` window (:func:`shared.trial_table.data_driven_windows`, method A) is the span
around the peak of the animal-mean rewarded - unrewarded difference where it stays above half
the peak, chosen per group (DA latNAcc, DA medNAcc, NE PL; each ME trace) on all the data. A
value in that window is therefore selected on the same trials it is then tested on (circular).

Method A stays the default data-driven window (Matt, 2026-12-09). Method B is its control: a
standalone check that choosing the window on the same data does not inflate the effects.

Method B chooses the same window on one half of the data and takes window values only for the
other half. With two-fold cross-fitting every trial gets a value from the window chosen on the
half it is not in, so a module can use every trial, and the window is never chosen on the
trial it describes.

Splits (:func:`split_halves`), per mouse or per session, deterministic or seeded:

``session``  each mouse's sessions in date order, alternate sessions (``seed=None``) or a
             random half per mouse (``seed``); every channel of a session in the same half.
``trial``    alternate trials within each session (``seed=None``) or a random half of each
             session's trials (``seed``).

The input is the per-trial outcome-locked trace of every trial x signal (lags
:data:`shared.trial_table.LAGS`), which the S-4 cache does not keep (it keeps only the
session means by outcome, ``traces.pkl``). :func:`build_trial_traces` rebuilds it with the S-4
session reader (:func:`shared.trial_table._session`, unchanged) and writes it once;
:func:`load_trial_traces` reads it.

Build: ``python -m shared.heldout_windows [OUT_DIR] [N_JOBS]`` from ``code/dane`` (the trace
cache if missing, ~1 min on 12 workers, 325 MB; then the control split's ``windows_B.csv`` and
``data_B.parquet``). Read it with :func:`load_heldout`.

Use::

    keys, M = load_trial_traces(S4B_DIR)
    split = split_halves(trials, "session", seed=0)
    win, values = heldout_windows(keys, M, trials, signals, split)

``win`` has one row per half x group (the window chosen on that half); ``values`` one row per
trial x signal: ``data_B`` (raw) and ``data_B_bs`` (minus ``baseline_precue``), each from
the window chosen on the other half, plus ``half``.
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from shared import paths as _paths
from shared import trial_table as s4

__all__ = ["build_trial_traces", "load_trial_traces", "split_halves", "half_traces",
           "choose_windows", "window_values", "heldout_windows", "leave_one_mouse_out_windows",
           "group_of", "write_heldout", "load_heldout", "B_WINDOW", "CONTROL_SPLIT"]

S4_DIR = _paths.TABLE_DIR
S4B_DIR = os.path.join(_paths.SCRATCH, "s4b")
#: name of the method-B window column (``<name>`` raw, ``<name>_bs`` baseline-subtracted)
B_WINDOW = "data_B"
SPLIT_UNITS = ("session", "trial")


def group_of(signal: str) -> str:
    """Window group of a signal, as S-4 chooses them: the region for FIP, the trace for ME."""
    return signal if signal.startswith("ME_") else s4.region_of(signal)


# --------------------------------------------------------------------------------------
# per-trial traces
# --------------------------------------------------------------------------------------
def _session_traces(args) -> Tuple[pd.DataFrame, np.ndarray]:
    r = s4._session(args)
    keys, mats = [], []
    for d, m in r["signals"]:
        keys.append(pd.DataFrame(dict(ses_idx=r["ses_idx"], trial=d["trial"].to_numpy(),
                                      signal=d["signal"].to_numpy())))
        mats.append(m.astype(np.float32))
    return pd.concat(keys, ignore_index=True), np.concatenate(mats)


def build_trial_traces(data_dir: str = s4.DATA_DIR, me_root: str = s4.ME_ROOT,
                       out_dir: str = S4B_DIR, n_jobs: int = 6,
                       sessions: Optional[list] = None) -> Tuple[pd.DataFrame, np.ndarray]:
    """Outcome-locked trace (raw, on ``s4.LAGS``, cut at the next go cue) of every trial x
    signal, read exactly as S-4 reads them. Writes ``trial_traces_keys.parquet`` and
    ``trial_traces.npy`` (float32) to ``out_dir``."""
    from shared import motion_energy as me_mod
    from shared.selection import session_table_from_asset
    os.makedirs(out_dir, exist_ok=True)
    table = session_table_from_asset(data_dir)
    if sessions is not None:
        table = table[table["ses_idx"].isin(sessions)]
    me_ok = {cam: set(me_mod.me_sessions(me_root, cam)) for cam in ("BottomCamera", "SideCameraRight")}
    jobs = [(g[["ses_idx", "subject_id", "channel"]], data_dir, me_root, me_ok)
            for _, g in table.groupby("ses_idx")]
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_session_traces, jobs))
    keys = pd.concat([k for k, _ in res], ignore_index=True)
    M = np.concatenate([m for _, m in res])
    keys.to_parquet(f"{out_dir}/trial_traces_keys.parquet")
    np.save(f"{out_dir}/trial_traces.npy", M)
    return keys, M


def load_trial_traces(out_dir: str = S4B_DIR) -> Tuple[pd.DataFrame, np.ndarray]:
    """``(keys, M)``: ``keys`` (``ses_idx, trial, signal``) row-aligned with ``M`` (rows x lags)."""
    return (pd.read_parquet(f"{out_dir}/trial_traces_keys.parquet"),
            np.load(f"{out_dir}/trial_traces.npy", mmap_mode="r"))


# --------------------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------------------
def split_halves(trials: pd.DataFrame, unit: str = "session", seed: Optional[int] = None) -> pd.Series:
    """Half (0 or 1) of every trial, indexed by ``(ses_idx, trial)``.

    ``unit="session"``: within each mouse, sessions in ``ses_idx`` (date) order; ``seed=None``
    alternates them (0, 1, 0, ...), otherwise a seeded random permutation is alternated, so the
    halves differ in size by at most one session per mouse. ``unit="trial"``: within each
    session, trials in order, alternated the same way.
    """
    if unit not in SPLIT_UNITS:
        raise ValueError(f"unit must be one of {SPLIT_UNITS}")
    rng = None if seed is None else np.random.default_rng(seed)
    t = trials[["subject", "ses_idx", "trial"]].sort_values(["subject", "ses_idx", "trial"])

    def alternate(n):
        h = np.arange(n) % 2
        if rng is not None:
            h = h[rng.permutation(n)]
        return h

    if unit == "session":
        ses = t.drop_duplicates("ses_idx")[["subject", "ses_idx"]]
        half = np.concatenate([alternate(len(g)) for _, g in ses.groupby("subject", sort=True)])
        ses = ses.sort_values(["subject", "ses_idx"]).assign(half=half)
        h = t.merge(ses[["ses_idx", "half"]], on="ses_idx")["half"].to_numpy()
    else:
        h = np.concatenate([alternate(len(g)) for _, g in t.groupby("ses_idx", sort=True)])
        t = t.sort_values(["ses_idx", "trial"])
    return pd.Series(h, index=pd.MultiIndex.from_frame(t[["ses_idx", "trial"]]), name="half")


# --------------------------------------------------------------------------------------
# method B
# --------------------------------------------------------------------------------------
def _meta(keys: pd.DataFrame, trials: pd.DataFrame) -> pd.DataFrame:
    m = keys.merge(trials[["ses_idx", "trial", "subject", "kept", "rewarded", "outcome", "next_cue"]],
                   on=["ses_idx", "trial"], how="left")
    m["region"] = m["signal"].map(s4.region_of)
    m["site"] = [s4.site_of(s, g) for s, g in zip(m["subject"], m["signal"])]
    return m


def half_traces(meta: pd.DataFrame, M: np.ndarray, mask: np.ndarray) -> pd.DataFrame:
    """Session-mean trace per outcome over the kept trials in ``mask``: the same table as S-4's
    ``traces.pkl`` (``ses_idx, subject, signal, cond, n, trace, region, site``), restricted."""
    sel = mask & meta["kept"].fillna(False).to_numpy(bool)
    idx = np.flatnonzero(sel)
    g = meta.iloc[idx][["ses_idx", "subject", "signal", "region", "site", "rewarded"]].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df = pd.DataFrame(np.asarray(M[idx], dtype=float))
        keys = ["ses_idx", "subject", "signal", "region", "site", "rewarded"]
        mean = df.groupby([g[k] for k in keys]).mean()
        n = g.groupby(keys).size()
    out = mean.index.to_frame(index=False)
    out["cond"] = np.where(out.pop("rewarded").astype(bool), "rewarded", "unrewarded")
    out["n"] = n.to_numpy()
    out["trace"] = list(mean.to_numpy())
    return out


def choose_windows(traces: pd.DataFrame) -> pd.DataFrame:
    """Method A on ``traces`` (S-4's grouping: region for FIP, trace for ME)."""
    fip = s4.data_driven_windows(traces[traces.region != "ME"], "region")
    me = s4.data_driven_windows(traces[traces.region == "ME"], "signal")
    return pd.concat([fip, me], ignore_index=True)


def window_values(M: np.ndarray, groups: np.ndarray, lookup: dict, rows: Optional[np.ndarray] = None,
                  intended: Optional[np.ndarray] = None) -> np.ndarray:
    """Mean of each row of ``M`` over its group's window ``lookup[group] = (start, end)``; with ``intended``
    (:func:`shared.trial_table.window_intended`, rows of ``M``) the coverage rule applies."""
    rows = np.arange(len(M)) if rows is None else rows
    out = np.full(len(rows), np.nan)
    for grp, (a, b) in lookup.items():
        k = np.flatnonzero(groups[rows] == grp)
        if len(k):
            out[k] = s4._window_mean(np.asarray(M[rows[k]], dtype=float), s4.LAGS, a, b,
                                     intended=None if intended is None else intended[rows[k]])
    return out


def heldout_windows(keys: pd.DataFrame, M: np.ndarray, trials: pd.DataFrame, signals: pd.DataFrame,
                    split: pd.Series, name: str = B_WINDOW) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Two-fold cross-fitted method-B windows and values.

    Parameters
    ----------
    keys, M : from :func:`load_trial_traces`.
    trials, signals : the S-4 tables (:func:`shared.trial_table.load`).
    split : from :func:`split_halves`.
    name : column name of the values.

    Returns
    -------
    windows : one row per (``half`` the window was chosen on) x group: ``group, start_s, end_s,
        peak_s, peak_diff, n_animals, half``.
    values : ``ses_idx, trial, signal, half`` (the trial's own half), ``<name>`` (raw mean over
        the window chosen on the other half) and ``<name>_bs`` (minus ``baseline_precue``).
    """
    meta = _meta(keys, trials)
    intended = s4.window_intended(meta["outcome"].to_numpy(float), meta["next_cue"].to_numpy(float))  # coverage rule
    half = split.reindex(pd.MultiIndex.from_frame(meta[["ses_idx", "trial"]])).to_numpy()
    groups = meta["signal"].map(group_of).to_numpy()
    wins, val = [], np.full(len(meta), np.nan)
    for h in (0, 1):
        w = choose_windows(half_traces(meta, M, half == h)).assign(half=h, window=name)
        wins.append(w)
        lookup = {r.group: (r.start_s, r.end_s) for r in w.itertuples()}
        test = np.flatnonzero(half == 1 - h)
        val[test] = window_values(M, groups, lookup, test, intended)
    out = keys[["ses_idx", "trial", "signal"]].copy()
    out["half"] = half
    out[name] = val
    bl = signals[["ses_idx", "trial", "signal", "baseline_precue"]]
    out = out.merge(bl, on=["ses_idx", "trial", "signal"], how="left")
    out[f"{name}_bs"] = out[name] - out.pop("baseline_precue")
    return pd.concat(wins, ignore_index=True), out


def leave_one_mouse_out_windows(keys: pd.DataFrame, M: np.ndarray, trials: pd.DataFrame,
                                signals: pd.DataFrame, name: str = "data_LOMO"
                                ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Method A chosen on every mouse but one, applied to that mouse's trials (all its trials).

    The window is an across-mouse quantity and the tests are across mice, so this asks whether
    a mouse's own data pulled the window toward its own response. Same returns as
    :func:`heldout_windows`, with ``subject`` (the mouse left out) in place of ``half``.
    """
    meta = _meta(keys, trials)
    intended = s4.window_intended(meta["outcome"].to_numpy(float), meta["next_cue"].to_numpy(float))  # coverage rule
    groups = meta["signal"].map(group_of).to_numpy()
    tr_all = half_traces(meta, M, np.ones(len(meta), bool))
    subj = meta["subject"].astype(str).to_numpy()
    wins, val = [], np.full(len(meta), np.nan)
    for s in sorted(set(subj)):
        w = choose_windows(tr_all[tr_all["subject"].astype(str) != s]).assign(subject=s, window=name)
        mine = set(tr_all.loc[tr_all["subject"].astype(str) == s, "signal"].map(group_of))
        wins.append(w[w.group.isin(mine)])
        lookup = {r.group: (r.start_s, r.end_s) for r in w.itertuples()}
        rows = np.flatnonzero(subj == s)
        val[rows] = window_values(M, groups, lookup, rows, intended)
    out = keys[["ses_idx", "trial", "signal"]].copy()
    out[name] = val
    bl = signals[["ses_idx", "trial", "signal", "baseline_precue"]]
    out = out.merge(bl, on=["ses_idx", "trial", "signal"], how="left")
    out[f"{name}_bs"] = out[name] - out.pop("baseline_precue")
    return pd.concat(wins, ignore_index=True), out


#: the split for the method-B control (docs/dane_ports/s4b_heldout_windows.md; method A is the default)
CONTROL_SPLIT = ("session", None)


def write_heldout(s4_dir: str = S4_DIR, out_dir: str = S4B_DIR, unit: str = CONTROL_SPLIT[0],
                  seed: Optional[int] = CONTROL_SPLIT[1]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Method-B windows and values for one split, written as ``windows_B.csv`` and
    ``data_B.parquet`` (``ses_idx, trial, signal, half, data_B, data_B_bs``; merge onto the S-4
    ``signals`` on ``ses_idx, trial, signal``)."""
    trials, signals = s4.load(s4_dir)
    keys, M = load_trial_traces(out_dir)
    win, val = heldout_windows(keys, M, trials, signals, split_halves(trials, unit, seed))
    win = win.assign(split=unit, seed=seed)
    win.to_csv(f"{out_dir}/windows_B.csv", index=False)
    val.to_parquet(f"{out_dir}/data_B.parquet")
    return win, val


def load_heldout(out_dir: str = S4B_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(windows, values)`` written by :func:`write_heldout`."""
    return pd.read_csv(f"{out_dir}/windows_B.csv"), pd.read_parquet(f"{out_dir}/data_B.parquet")


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else S4B_DIR
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if not os.path.exists(f"{out}/trial_traces.npy"):
        k, m = build_trial_traces(out_dir=out, n_jobs=n)
        print(len(k), m.shape)
    w, v = write_heldout(out_dir=out)
    print(w.to_string(index=False))
    print(len(v), "rows;", int(v[B_WINDOW].notna().sum()), "with a value")
