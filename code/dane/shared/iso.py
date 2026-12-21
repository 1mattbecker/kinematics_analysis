"""Isosbestic (Iso) control traces from the processed NWBs, cached per session.

The curated asset (``DANE_bilateral``) stores one trace per sensor, ``dff-bright_mc-iso-IRLS``: bleach-corrected
dF/F of the sensor (G) minus ``beta`` x bleach-corrected Iso, low-passed at 3 Hz (2nd-order Butterworth,
zero-phase). The processed NWB that each session came from (``s3_location`` in ``df_sess_<mouse>.csv``, public
S3 ``aind-open-data``) holds every stage of every channel. This module reads, for every fibre of a session that
the asset uses:

``iso``    Iso, bleach-only stage (``Iso_<fiber>_dff-bright``), 3 Hz zero-phase low-pass
``g_unc``  G (the sensor), bleach-only stage (``G_<fiber>_dff-bright``), same filter: the trace before the iso
           correction
``g_cor``  G, motion-corrected stage (``G_<fiber>_dff-bright_mc-iso-IRLS``) as stored in the NWB (the NWB's
           corrected stage is already low-passed); must equal the asset's ``data``

and ``beta`` (the iso coefficient) from the pipeline's ``quality_control.json``. Because the pipeline's
correction is linear, ``g_cor = g_unc - beta * iso - c`` with a constant ``c`` (the fit intercept; checked per session in the index:
``recon_*`` after removing ``recon_offset``).

Cache layout (``cache_dir``): one ``<ses_idx>.npz`` per session holding, per asset channel ``ch`` (``df_fip``
event name, e.g. ``latNAcc(L)-DA``), ``ch|t`` (session clock, the asset's ``timestamps`` of that channel's rows),
``ch|iso``, ``ch|g_unc``, ``ch|g_cor``, ``ch|data`` (the asset's ``data``); and ``index.csv`` (one row per
session x channel: status, fibre, beta, the equality checks). Resumable: a session with an ``.npz`` is not read
again.

Ported from ``code/fip_utils.py`` (``load_nwb_stages``, ``load_pipeline_qc``, ``noise_lowpass``,
``s3_to_https``, ``fiber_of_events``) so that ``code/dane`` stays free of the flat modules; only what the cache
needs is kept.

On the stage grid (:func:`on_grid`) the traces are interpolated exactly as :mod:`shared.fip_sessions`
interpolates ``data``, so ``g_cor`` on the grid equals the record's ``dff`` and, z-scored, its ``z``.
:func:`signal_sds` expresses every trace in "signal SDs": minus its own grid mean, divided by the SD of that
session's corrected sensor trace on the grid, so an Iso deflection reads on the axis of the stage figures.
"""

from __future__ import annotations

import glob
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterable, Optional

from shared import paths as _paths
import numpy as np
import pandas as pd

__all__ = ["CACHE_DIR", "NOISE_LOWPASS_HZ", "TRACES", "nwb_locations", "fibers_of_session", "build_session",
           "build_cache", "read_index", "load_session", "on_grid", "signal_sds", "self_z"]

CACHE_DIR = _paths.ISO_CACHE
NOISE_LOWPASS_HZ = 3.0                 #: the pipeline's noise filter (``cutoff_freq_noise``)
BLEACH = "dff-bright"                  #: bleach-only stage
CORRECTED = "dff-bright_mc-iso-IRLS"   #: the asset's stage
TRACES = ("iso", "g_unc", "g_cor")
_UA = {"User-Agent": "python-urllib"}


# --------------------------------------------------------------------------------------
# locations
# --------------------------------------------------------------------------------------
def nwb_locations(data_dir: str) -> pd.DataFrame:
    """``ses_idx, subject_id, s3_location`` from every ``df_sess_*.csv`` of the asset (one row per session; the
    asset repeats sessions in ``df_sess_agg.csv``)."""
    files = sorted(glob.glob(os.path.join(data_dir, "**", "df_sess_*.csv"), recursive=True))
    tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "subject_id", "s3_location")) for f in files]
    d = pd.concat([t for t in tabs if "s3_location" in t], ignore_index=True)
    d = d.dropna(subset=["s3_location"]).drop_duplicates("ses_idx").reset_index(drop=True)
    d["subject_id"] = d["subject_id"].astype(str)
    return d


def s3_to_https(s3_location: str) -> str:
    """``s3://bucket/key`` -> ``https://bucket.s3.amazonaws.com/key``."""
    bucket, key = s3_location[len("s3://"):].split("/", 1)
    return f"https://{bucket}.s3.amazonaws.com/{key}"


def fibers_of_session(path: str) -> Dict[str, int]:
    """Asset channel -> fibre (ROI) number, from ``df_fip['patch_cord']`` (``G_1`` -> 1)."""
    d = pd.read_parquet(os.path.join(path, "df_fip.parquet"), columns=["event", "patch_cord"]).drop_duplicates("event")
    return {e: int(str(pc).split("_")[1]) for e, pc in zip(d["event"], d["patch_cord"])}


def lowpass(x: np.ndarray, fs: float, cutoff_hz: float = NOISE_LOWPASS_HZ) -> np.ndarray:
    """The pipeline's noise filter: 2nd-order Butterworth low-pass, zero-phase (``sosfiltfilt``)."""
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(2, cutoff_hz, fs=fs, output="sos"), x)


def _read_json(url: str, tries: int = 4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=60) as fh:
                return json.loads(fh.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 ** k)
        except Exception:  # noqa: BLE001 (network: retried)
            time.sleep(2 ** k)
    return None


def pipeline_beta(s3_location: str, method: str = "bright") -> Dict[int, float]:
    """Fibre -> iso coefficient of G (``Motion correction`` metric of the ``method`` evaluation in
    ``quality_control.json``); empty if the file or the metric is missing."""
    url = s3_to_https(s3_location.rsplit("/nwb/", 1)[0] + "/quality_control.json")
    qc = _read_json(url)
    if qc is None:
        return {}
    ev = [e for e in qc.get("evaluations", []) if e.get("name") == f"Preprocessing using method '{method}'"]
    out = {}
    for m in (ev[0]["metrics"] if ev else []):
        roi = re.search(r"ROI (\d+)", m.get("name", ""))
        v = m.get("value")
        if roi is None or not isinstance(v, dict) or "index" not in v or not m["name"].startswith("Motion correction"):
            continue
        for i, ch in enumerate(v["index"]):
            if ch == "G":
                out[int(roi.group(1))] = float(v["coefficient"][i]) if v["coefficient"][i] is not None else np.nan
    return out


# --------------------------------------------------------------------------------------
# one session
# --------------------------------------------------------------------------------------
def _fill_nan(x: np.ndarray) -> (np.ndarray, int):
    bad = ~np.isfinite(x)
    if not bad.any():
        return x, 0
    i = np.arange(len(x))
    return np.interp(i, i[~bad], x[~bad]), int(bad.sum())


def build_session(ses_idx: str, subject_id: str, path: str, s3_location: str, cache_dir: str = CACHE_DIR,
                  tries: int = 3, lowpass_hz: float = NOISE_LOWPASS_HZ, bleach_stage: str = BLEACH) -> list:
    """Read one session's fibres from its NWB, write ``<ses_idx>.npz``; return the index rows (one per channel)."""
    import fsspec
    import zarr
    fib = fibers_of_session(path)
    fip = pd.read_parquet(os.path.join(path, "df_fip.parquet"), columns=["timestamps", "raw_timestamps", "data", "event"])
    last = None
    for k in range(tries):
        try:
            g = zarr.open_consolidated(fsspec.get_mapper(s3_to_https(s3_location)), mode="r")
            series = {}
            t_nwb = None
            for f in sorted(set(fib.values())):
                for c, s in (("G", bleach_stage), ("Iso", bleach_stage), ("G", CORRECTED)):
                    name = f"processing/fiber_photometry/{c}_{f}_{s}"
                    if t_nwb is None:
                        t_nwb = g[f"{name}/timestamps"][:]
                    series[(f, c, s)] = np.asarray(g[f"{name}/data"][:], float)
            break
        except Exception as e:  # noqa: BLE001 (network: retried, then reported)
            last = e
            time.sleep(2 ** k)
    else:
        raise RuntimeError(f"{ses_idx}: {last!r}")
    fs = 1.0 / np.median(np.diff(t_nwb))
    beta = pipeline_beta(s3_location)
    arrays, rows = {}, []
    for ch, f in fib.items():
        a = fip[fip["event"] == ch].sort_values("timestamps")
        a = a[np.isfinite(a["data"])]
        j = np.searchsorted(t_nwb, a["raw_timestamps"].to_numpy())
        j = np.clip(j, 0, len(t_nwb) - 1)
        jl = np.clip(j - 1, 0, len(t_nwb) - 1)
        j = np.where(np.abs(t_nwb[jl] - a["raw_timestamps"].to_numpy()) < np.abs(t_nwb[j] - a["raw_timestamps"].to_numpy()), jl, j)
        dt = np.abs(t_nwb[j] - a["raw_timestamps"].to_numpy())
        gb, n_nan_g = _fill_nan(series[(f, "G", bleach_stage)])
        ib, n_nan_i = _fill_nan(series[(f, "Iso", bleach_stage)])
        g_unc = lowpass(gb, fs, lowpass_hz)
        iso = lowpass(ib, fs, lowpass_hz)
        g_cor = series[(f, "G", CORRECTED)]
        data = a["data"].to_numpy(float)
        b = beta.get(f, np.nan)
        recon = g_unc - b * iso
        d_cor = data - g_cor[j]
        d_rec = data - recon[j]
        offset = float(np.nanmedian(d_rec))   # the pipeline's fit intercept: a constant, irrelevant after centring
        d_rec = d_rec - offset
        arrays[f"{ch}|t"] = a["timestamps"].to_numpy(float)
        arrays[f"{ch}|iso"] = iso[j]
        arrays[f"{ch}|g_unc"] = g_unc[j]
        arrays[f"{ch}|g_cor"] = g_cor[j]
        arrays[f"{ch}|data"] = data
        sd = float(np.std(data))
        rows.append(dict(
            ses_idx=ses_idx, subject_id=str(subject_id), channel=ch, fiber=f, status="ok", beta=b, fs_nwb=fs,
            lowpass_hz=lowpass_hz, bleach_stage=bleach_stage,
            n_nwb=len(t_nwb), n_asset=len(a), max_dt_match_s=float(dt.max()),
            nan_g_bright=n_nan_g, nan_iso_bright=n_nan_i,
            sd_data=sd, sd_g_unc=float(np.std(g_unc[j])), sd_iso=float(np.std(iso[j])),
            cor_r=float(np.corrcoef(data, g_cor[j])[0, 1]), cor_maxabs=float(np.nanmax(np.abs(d_cor))),
            recon_r=float(np.corrcoef(data, recon[j])[0, 1]) if np.isfinite(b) else np.nan, recon_offset=offset,
            recon_maxabs=float(np.nanmax(np.abs(d_rec))) if np.isfinite(b) else np.nan,
            recon_p999_rel=float(np.nanquantile(np.abs(d_rec), 0.999) / sd) if np.isfinite(b) else np.nan,
            r_iso_g_unc=float(np.corrcoef(iso[j], g_unc[j])[0, 1]), s3_location=s3_location))
    os.makedirs(cache_dir, exist_ok=True)
    tmp = os.path.join(cache_dir, f".{ses_idx}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, os.path.join(cache_dir, f"{ses_idx}.npz"))
    with open(os.path.join(cache_dir, f"{ses_idx}.json"), "w") as fh:
        json.dump(rows, fh)
    return rows


def build_cache(data_dir: str, cache_dir: str = CACHE_DIR, sessions: Optional[Iterable[str]] = None,
                n_workers: int = 10, verbose: bool = True, lowpass_hz: float = NOISE_LOWPASS_HZ,
                bleach_stage: str = BLEACH) -> pd.DataFrame:
    """Build (or complete) the cache for every session folder of the asset (or ``sessions``); returns the index.

    Sessions with no ``s3_location`` are ``missing``; sessions whose read fails twice are ``failed`` (with the
    error). Already cached sessions are read from their ``.json``."""
    loc = nwb_locations(data_dir).set_index("ses_idx")
    folders = {os.path.basename(p): p for p in glob.glob(os.path.join(data_dir, "*", "*"))
               if os.path.exists(os.path.join(p, "df_fip.parquet"))}
    todo = sorted(folders if sessions is None else set(sessions) & set(folders))
    rows, jobs = [], []
    for s in todo:
        js = os.path.join(cache_dir, f"{s}.json")
        if os.path.exists(js) and os.path.exists(os.path.join(cache_dir, f"{s}.npz")):
            with open(js) as fh:
                rows += json.load(fh)
        elif s not in loc.index or not str(loc.at[s, "s3_location"]).startswith("s3://aind-open-data/"):
            rows.append(dict(ses_idx=s, subject_id=s.split("_")[0], status="missing",
                             error="no public s3_location in df_sess"))
        else:
            jobs.append(s)
    if verbose:
        print(f"{len(todo)} sessions: {len(todo) - len(jobs)} cached or missing, {len(jobs)} to read")
    t_start = time.time()
    with ThreadPoolExecutor(n_workers) as ex:
        fut = {ex.submit(build_session, s, s.split("_")[0], folders[s], loc.at[s, "s3_location"], cache_dir, 3,
                         lowpass_hz, bleach_stage): s
               for s in jobs}
        for k, f in enumerate(as_completed(fut)):
            s = fut[f]
            try:
                rows += f.result()
            except Exception as e:  # noqa: BLE001 (reported in the index)
                rows.append(dict(ses_idx=s, subject_id=s.split("_")[0], status="failed", error=repr(e)[:300]))
            if verbose and (k + 1) % 25 == 0:
                print(f"  {k + 1} / {len(jobs)} read, {time.time() - t_start:.0f} s")
    idx = pd.DataFrame(rows).sort_values(["ses_idx", "channel"], na_position="last").reset_index(drop=True)
    # sessions cached before these columns existed were built with the module defaults (2026-12-15 build)
    for col, default in (("lowpass_hz", NOISE_LOWPASS_HZ), ("bleach_stage", BLEACH)):
        if col not in idx:
            idx[col] = default
        idx.loc[idx["status"].eq("ok") & idx[col].isna(), col] = default
    mixed = idx.loc[idx["status"].eq("ok"), ["lowpass_hz", "bleach_stage"]].drop_duplicates()
    if len(mixed) > 1:
        raise ValueError(f"cache {cache_dir} mixes filter / stage settings: {mixed.to_dict('records')}")
    idx.to_csv(os.path.join(cache_dir, "index.csv"), index=False)
    return idx


def read_index(cache_dir: str = CACHE_DIR) -> pd.DataFrame:
    return pd.read_csv(os.path.join(cache_dir, "index.csv"), dtype={"subject_id": str})


# --------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------
def load_session(ses_idx: str, cache_dir: str = CACHE_DIR) -> Optional[Dict[str, Dict[str, np.ndarray]]]:
    """``{channel: {t, iso, g_unc, g_cor, data}}`` at the asset's sample times, or None if not cached."""
    p = os.path.join(cache_dir, f"{ses_idx}.npz")
    if not os.path.exists(p):
        return None
    out: Dict[str, Dict[str, np.ndarray]] = {}
    with np.load(p) as z:
        for k in z.files:
            ch, what = k.rsplit("|", 1)
            out.setdefault(ch, {})[what] = z[k]
    return out


def on_grid(rec: dict, cache_dir: str = CACHE_DIR, channels: Optional[Iterable[str]] = None
            ) -> Dict[str, Dict[str, np.ndarray]]:
    """The cached traces of a :mod:`shared.fip_sessions` record on its grid (``t0 + i / fs``), interpolated as the
    reader interpolates ``data`` (``np.interp`` from the asset's finite rows); ``{channel: {iso, g_unc, g_cor}}``
    in dF/F. Channels not cached are left out. Grid samples inside a gap of more than
    :data:`shared.fip_sessions.FIP_GAP_MAX_S` between the rows are NaN, as in the reader (review IMP-3, F-1), and so are the
    grid's lead samples before the stored photometry (``rec["n_lead"]``, 2026-12-21; never held at the first value)."""
    from shared.fip_sessions import FIP_GAP_MAX_S
    from shared.signal import in_gaps
    cached = load_session(rec["ses_idx"], cache_dir) or {}
    t = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    out = {}
    for ch in (channels if channels is not None else rec.get("channels", list(cached))):
        if ch not in cached:
            continue
        c = cached[ch]
        gap = in_gaps(t, c["t"], FIP_GAP_MAX_S)
        gap[:int(rec.get("n_lead", 0) or 0)] = True   # the grid's lead before the stored photometry (2026-12-21): missing
        out[ch] = {k: np.where(gap, np.nan, np.interp(t, c["t"], c[k]).astype(np.float32).astype(float))
                   for k in TRACES}
    return out


def signal_sds(traces: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Each trace minus its mean, divided by the SD of ``g_cor`` (ddof=1, as ``signal.zscore``): the
    corrected trace becomes the stage's z, Iso and the uncorrected trace are on the same axis."""
    sd = float(np.nanstd(traces["g_cor"], ddof=1))
    return {k: (v - np.nanmean(v)) / sd for k, v in traces.items()}


def self_z(x: np.ndarray) -> np.ndarray:
    """``x`` z-scored by its own SD (secondary display only: Iso's own SD is mostly noise)."""
    return (x - np.nanmean(x)) / np.nanstd(x, ddof=1)
