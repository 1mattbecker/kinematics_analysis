"""Equivalence check for ``analysis.signal_relations`` (+ ``_supp``): old modules vs LEGACY settings.

Run from ``code/dane``::

    python ../../docs/dane_reorg/equiv_signal_relations.py old       # run the old code (cached)
    python ../../docs/dane_reorg/equiv_signal_relations.py new       # the new entry point, LEGACY
    python ../../docs/dane_reorg/equiv_signal_relations.py compare   # writes equiv_signal_relations.csv
    python ../../docs/dane_reorg/equiv_signal_relations.py defaults  # old default vs new default

Old code, each run unchanged on ``DANE_bilateral`` + ``fip_motion_energy_aligned`` with its own defaults:

* M-4  ``analysis.signal_correlation.main`` (pair rule, stored rows, seed 0)
* M-5  ``analysis.transients.main`` (pair rule, stored rows, seed 0)
* M-14 ``docs/dane_ports/m14_effectors_raw.py`` (its ``OUT`` / ``CACHE`` pointed at a fresh folder here)
* M-14 go-cue check ``docs/dane_ports/m14_gocue_check.py`` (reads that cache)
* M-17 ``docs/dane_ports/m17_contralateral_raw.py`` (``OUT`` pointed here, ``--recompute``)

Everything is written under ``/root/capsule/scratch/dane/reorg/signal_relations/equiv/``.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", "..", "code", "dane"))
PORTS = os.path.abspath(os.path.join(HERE, "..", "dane_ports"))
sys.path.insert(0, CODE)
sys.path.insert(0, PORTS)

DATA = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
EQ = "/root/capsule/scratch/dane/reorg/signal_relations/equiv"
OLD = f"{EQ}/old"
NEW = f"{EQ}/new"
DEF = f"{EQ}/default"
N_JOBS = 4


# ----------------------------------------------------------------------------------------
# old code
# ----------------------------------------------------------------------------------------
def run_old(which=("m4", "m5", "m14", "gocue", "m17")):
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(OLD, exist_ok=True)
    times = {}
    if "m5" in which:
        from analysis import transients as tr
        t = time.time()
        tr.main(DATA, ME_ROOT, OLD, verbose=False)
        times["m5"] = time.time() - t
    if "m14" in which or "gocue" in which:
        import m14_effectors_raw as m14
        m14.OUT = f"{OLD}/m14"
        m14.CACHE = f"{OLD}/m14/cache"
        os.makedirs(m14.CACHE, exist_ok=True)
        if "m14" in which:
            t = time.time()
            m14.main(N_JOBS)
            times["m14"] = time.time() - t
        if "gocue" in which:
            import m14_gocue_check as gc
            gc.OUT = f"{OLD}/m14/gocue_check"
            t = time.time()
            gc.main(N_JOBS)
            times["gocue"] = time.time() - t
    if "m17" in which:
        import m17_contralateral_raw as m17
        m17.OUT = f"{OLD}/m17"
        m17.N_JOBS = N_JOBS
        os.makedirs(m17.OUT, exist_ok=True)
        sys.argv = [sys.argv[0], "--recompute"]
        t = time.time()
        m17.main()
        times["m17"] = time.time() - t
    if "m4" in which:
        from analysis import signal_correlation as sc
        t = time.time()
        sc.main(DATA, OLD, me_root=ME_ROOT, verbose=False, n_jobs=N_JOBS)
        times["m4"] = time.time() - t
    pd.Series(times, name="seconds").to_csv(f"{OLD}/run_times_{'_'.join(which)}.csv")
    print(times)


# ----------------------------------------------------------------------------------------
# new code, LEGACY settings
# ----------------------------------------------------------------------------------------
def run_new(which=("main", "supp")):
    from analysis import signal_relations as sr
    from analysis import signal_relations_supp as sp
    os.makedirs(NEW, exist_ok=True)
    times = {}
    if "main" in which:
        t = time.time()
        sr.main(NEW, DATA, ME_ROOT, sr.LEGACY, n_jobs=N_JOBS, name="main", verbose=False)
        times["main"] = time.time() - t
    if "supp" in which:
        t = time.time()
        sp.main(NEW, DATA, ME_ROOT, sp.LEGACY, n_jobs=N_JOBS, name="supp", verbose=False)
        times["supp"] = time.time() - t
    pd.Series(times, name="seconds").to_csv(f"{NEW}/run_times_{'_'.join(which)}.csv")
    print(times)


# ----------------------------------------------------------------------------------------
# comparison
# ----------------------------------------------------------------------------------------
TOL = 1e-10
ROWS = []


def _num(x):
    if x.dtype == bool or x.dtype == object and set(x.dropna().unique()) <= {True, False}:
        x = x.astype(float)
    return pd.to_numeric(x, errors="coerce")


def compare(module, table, old, new, keys, cols=None, rename=None, note=""):
    """Merge ``old`` and ``new`` on ``keys``; one result row per compared column."""
    new = new.rename(columns=rename or {})
    cols = cols or [c for c in old.columns if c not in keys and c in new.columns]
    o = old.copy()
    n = new.copy()
    for k in keys:
        if o[k].dtype.kind == "f" or n[k].dtype.kind == "f":
            o[k], n[k] = o[k].astype(float).round(6), n[k].astype(float).round(6)
        else:
            o[k], n[k] = o[k].astype(str), n[k].astype(str)
    m = o[keys + cols].merge(n[keys + [c for c in cols if c in n]], on=keys, how="outer",
                             suffixes=("_old", "_new"), indicator=True)
    unmatched = int((m["_merge"] == "left_only").sum())      # old rows with no new row
    new_only = int((m["_merge"] == "right_only").sum())      # extra rows the new code adds
    if new_only:
        note = (note + f" new adds {new_only} rows").strip()
    m = m[m["_merge"] == "both"]
    for c in cols:
        if f"{c}_new" not in m:
            ROWS.append(dict(module=module, table=table, column=c, n_rows=len(m), max_abs_diff=np.nan,
                             unmatched_rows=unmatched, passed=False, note="missing in new"))
            continue
        a, b = m[f"{c}_old"], m[f"{c}_new"]
        an, bn = _num(a), _num(b)
        if an.notna().any() or bn.notna().any():
            same_nan = bool((an.isna() == bn.isna()).all())
            d = (an - bn).abs()
            md = float(d.max()) if d.notna().any() else 0.0
            ok = same_nan and md <= TOL and unmatched == 0
            ROWS.append(dict(module=module, table=table, column=c, n_rows=len(m), max_abs_diff=md,
                             unmatched_rows=unmatched, passed=ok,
                             note=note + ("" if same_nan else " NaN pattern differs")))
        else:
            eq = (a.astype(str) == b.astype(str))
            ROWS.append(dict(module=module, table=table, column=c, n_rows=len(m),
                             max_abs_diff=0.0 if eq.all() else np.nan, unmatched_rows=unmatched,
                             passed=bool(eq.all()) and unmatched == 0, note=note + " (text)"))


def compare_m4():
    o, n = f"{OLD}/signal_correlation", f"{NEW}/main"
    cs = pd.read_parquet(f"{n}/corr_sessions.parquet")
    ren = {"peak_effect": "peak_r_effect", "p_peak": "p_xc", "z_peak": "z_xc"}
    allm = cs[cs["mask"] == "all"].rename(columns=ren)
    compare("M-4", "sessions_da_ne", pd.read_csv(f"{o}/sessions_da_ne.csv"),
            allm[allm["set"] == "dane"], ["session"])
    compare("M-4", "sessions_pairs", pd.read_csv(f"{o}/sessions_pairs.csv"),
            allm[allm["set"] == "movement"], ["session", "pair"])
    # coh_null is float32 in both (M-4 keeps the coherence null as float32); the old CSV holds it as
    # float32 text (8 significant digits), the new parquet holds the float32 exactly. Same value once
    # the new float32 is written as text the same way:
    f32 = allm.assign(coh_null=[float(str(np.float32(v))) for v in allm["coh_null"]])
    for tab, sel, keys in (("sessions_da_ne", "dane", ["session"]), ("sessions_pairs", "movement",
                                                                      ["session", "pair"])):
        compare("M-4", f"{tab} (coh_null as float32 text)", pd.read_csv(f"{o}/{tab}.csv"),
                f32[f32["set"] == sel], keys, ["coh_null"], note="float32 → CSV text in both")
    ca = pd.read_csv(f"{n}/corr_animals.csv").rename(columns=ren)
    ca = ca[ca["mask"] == "all"]
    compare("M-4", "animals_da_ne", pd.read_csv(f"{o}/animals_da_ne.csv"),
            ca[ca["set"] == "dane"], ["subject"])
    mv = ca[ca["set"] == "movement"]
    cols = [c for c in mv.columns if c not in ("set", "region", "pair", "mask", "subject")]
    wide = mv.pivot_table(index="subject", columns="pair", values=cols, dropna=False)
    wide.columns = [f"{m}_{p}" for m, p in wide.columns]
    wide = wide.reset_index()
    compare("M-4", "animals_pairs", pd.read_csv(f"{o}/animals_pairs.csv"), wide, ["subject"])
    compare("M-4", "animals_bands", pd.read_csv(f"{o}/animals_bands.csv"), wide, ["subject"])
    # numbers
    summ = pd.read_csv(f"{n}/corr_summary.csv")
    summ = summ[summ["mask"] == "all"]
    lab = {"ne_da": "DA–NE", "da_me": "DA–ME", "ne_me": "NE–ME"}
    names = {}
    names[("1", "DA–NE peak r")] = ("dane", "ne_da", "peak_r")
    names[("1", "DA–NE peak |r| minus shift-null median")] = ("dane", "ne_da", "peak_effect")
    names[("1", "DA–NE peak lag (s, + = NE later)")] = ("dane", "ne_da", "peak_lag")
    names[("1", "DA–NE zero-lag r")] = ("dane", "ne_da", "r0")
    names[("1", "DA–NE coherence 0.02–2 Hz")] = ("dane", "ne_da", "coh_band")
    names[("1", "DA–NE coherence 0.02–2 Hz minus shift-null median")] = ("dane", "ne_da", "coh_effect")
    for p, L in lab.items():
        for meas, col in (("peak r", "peak_r"), ("peak lag (s)", "peak_lag"), ("zero-lag r", "r0"),
                          ("peak |r| minus shift-null median", "peak_effect"),
                          ("coherence 0.02–2 Hz", "coh_band"), ("coherence 0.02–2 Hz minus null", "coh_effect")):
            names[("2", f"{L} {meas}")] = ("movement", p, col)
        for b in ("0.02–0.1 Hz", "0.1–0.5 Hz", "0.5–2 Hz"):
            names[("2", f"{L} coherence minus null, {b}")] = ("movement", p, f"coh_effect[{b}]")
    old_num = pd.read_csv(f"{o}/numbers.csv", dtype={"section": str})
    old_num["key"] = [str(names[(s_, m_)]) for s_, m_ in zip(old_num["section"], old_num["measure"])]
    summ["key"] = [str((a, b, c)) for a, b, c in zip(summ["set"], summ["pair"], summ["measure"])]
    summ = summ.rename(columns={"mice_positive": "animals_positive", "n_mice": "n_animals",
                                "n_units": "n_sessions"})
    compare("M-4", "numbers", old_num, summ, ["key"], ["mean", "sem", "p", "n_animals", "n_sessions",
                                                       "animals_positive"])
    withp = old_num[old_num["sessions_p_lt_05"].notna()]
    compare("M-4", "numbers (sessions above null)", withp,
            summ.rename(columns={"units_p_lt_05": "sessions_p_lt_05"}), ["key"], ["sessions_p_lt_05"])
    # comparisons
    cmp_ = pd.read_csv(f"{n}/corr_comparisons.csv")
    cmp_ = cmp_[cmp_["set"] == "movement"]
    compare("M-4", "pair_comparisons", pd.read_csv(f"{o}/pair_comparisons.csv"), cmp_,
            ["measure", "comparison"])
    bc = pd.read_csv(f"{o}/band_comparisons.csv")
    bc["measure"] = "coh_effect[" + bc["band"] + "]"
    compare("M-4", "band_comparisons", bc, cmp_, ["measure", "comparison"])
    # curves
    for tab, x in (("xcorr_curves", "lag_s"), ("coherence_curves", "freq_hz")):
        oc = pd.read_csv(f"{o}/{tab}.csv", dtype={"section": str, "subject": str})
        nc = pd.read_parquet(f"{n}/{tab}.parquet")
        nc = nc[nc["mask"] == "all"].copy()
        nc["section"] = nc["set"].map({"dane": "1", "movement": "2"})
        nc["pair"] = nc["pair"].map(lab)
        nc["subject"] = nc["subject"].astype(str)
        # M-4 labels null rows by subject ("null 2.5%", ...) and leaves their kind "animal" (section 1)
        # or empty (section 2), so kind is not a key here.
        compare("M-4", tab, oc, nc, ["section", "pair", "subject", x], ["value"])
    # pair rule
    pr = pd.read_csv(f"{o}/pair_rule.csv", dtype={"subject_id": str})
    npr = pd.read_csv(f"{n}/pair_rule.csv", dtype={"subject_id": str})
    compare("M-4", "pair_rule", pr, npr, ["subject_id"])


def compare_m14():
    o, n = f"{OLD}/m14", f"{NEW}/main"
    compare("M-14", "sessions", pd.read_csv(f"{o}/sessions.csv", dtype={"subject_id": str}),
            pd.read_csv(f"{n}/effector_sessions.csv", dtype={"subject_id": str}), ["ses_idx"])
    compare("M-14", "movement_pairs", pd.read_csv(f"{o}/movement_pairs.csv"),
            pd.read_csv(f"{n}/movement_pairs.csv"), ["ses_idx", "pair"])
    compare("M-14", "movement_in_out", pd.read_csv(f"{o}/movement_in_out.csv"),
            pd.read_csv(f"{n}/movement_in_out.csv"), ["ses_idx", "trace"])
    compare("M-14", "signal_movement", pd.read_csv(f"{o}/signal_movement.csv"),
            pd.read_parquet(f"{n}/signal_movement.parquet"), ["ses_idx", "channel", "trace", "mask"])
    compare("M-14", "sites", pd.read_csv(f"{o}/sites.csv"), pd.read_csv(f"{n}/effector_sites.csv"),
            ["site"])
    o2, n2 = f"{OLD}/m14/gocue_check", f"{NEW}/supp"
    compare("M-14 go-cue", "session_site", pd.read_csv(f"{o2}/session_site.csv"),
            pd.read_parquet(f"{n2}/cue_session_site.parquet"), ["ses_idx", "channel", "trace", "mask"])
    compare("M-14 go-cue", "animal", pd.read_csv(f"{o2}/animal.csv", dtype={"subject_id": str}),
            pd.read_csv(f"{n2}/cue_animal.csv", dtype={"subject_id": str}),
            ["region", "trace", "mask", "subject_id"])


def compare_m17():
    o, n = f"{OLD}/m17", f"{NEW}/supp"
    d = {"subject": str}
    compare("M-17", "pair_measures_sessions", pd.read_csv(f"{o}/pair_measures_sessions.csv", dtype=d),
            pd.read_csv(f"{n}/opp_pair_measures.csv", dtype=d), ["session", "ne_side", "pair"])
    compare("M-17", "task_residual_sessions", pd.read_csv(f"{o}/task_residual_sessions.csv", dtype=d),
            pd.read_csv(f"{n}/opp_task_residual.csv", dtype=d), ["session", "ne_side"])
    compare("M-17", "per_session", pd.read_csv(f"{o}/per_session.csv", dtype=d),
            pd.read_csv(f"{n}/opp_per_session.csv", dtype=d), ["session"])
    compare("M-17", "per_animal", pd.read_csv(f"{o}/per_animal.csv", dtype=d),
            pd.read_csv(f"{n}/opp_per_animal.csv", dtype=d), ["subject"])
    compare("M-17", "same_vs_opposite", pd.read_csv(f"{o}/same_vs_opposite.csv"),
            pd.read_csv(f"{n}/opp_same_vs_opposite.csv"), ["measure"])
    compare("M-17", "ne_both_sides_units", pd.read_csv(f"{o}/ne_both_sides_units.csv", dtype=d),
            pd.read_csv(f"{n}/opp_ne_both_sides.csv", dtype=d), ["session", "ne_side"])
    compare("M-17", "inventory_per_mouse", pd.read_csv(f"{o}/inventory_per_mouse.csv", dtype={"mouse": str}),
            pd.read_csv(f"{n}/opp_inventory.csv", dtype={"mouse": str}), ["mouse"])


def compare_m5():
    o, n = f"{OLD}/transients", f"{NEW}/supp"
    d = {"subject": str}
    num = pd.read_csv(f"{o}/numbers.csv", dtype={"section": str})
    compare("M-5", "numbers", num, pd.read_csv(f"{n}/tr_numbers.csv", dtype={"section": str}),
            ["section", "measure"])
    compare("M-5", "sessions", pd.read_csv(f"{o}/sessions.csv", dtype=d),
            pd.read_csv(f"{n}/tr_sessions.csv", dtype=d), ["session", "sig"])
    for old_name, new_name, keys in (("animals", "tr_animals", ["subject"]),
                                     ("per_animal_sessions", "tr_per_animal_sessions", ["subject", "sig"]),
                                     ("solo_by_size", "tr_solo_by_size", ["subject", "sig"]),
                                     ("solo_by_context_animal", "tr_solo_by_context_animal", ["subject", "sig"]),
                                     ("solo_by_context", "tr_solo_by_context", ["sig"]),
                                     ("lag_by_animal", "tr_lag_by_animal", ["subject"]),
                                     ("size_rho_by_animal", "tr_size_rho_by_animal", ["subject"]),
                                     ("me_sessions", "tr_me_sessions", ["session"]),
                                     ("me_by_animal", "tr_me_by_animal", ["subject"]),
                                     ("me_peak_by_animal", "tr_me_peak_by_animal", ["subject"]),
                                     ("me_peak_time_by_animal", "tr_me_peak_time_by_animal", ["subject"]),
                                     ("me_peak_comparisons", "tr_me_peak_comparisons", ["comparison"])):
        compare("M-5", old_name, pd.read_csv(f"{o}/{old_name}.csv", dtype=d),
                pd.read_csv(f"{n}/{new_name}.csv", dtype=d), keys)
    sw = pd.read_csv(f"{o}/threshold_sweep.csv", header=[0, 1], index_col=[0, 1])
    sw.columns = ["_".join(c) for c in sw.columns]
    sw = sw.reset_index()
    sw.columns = ["thr", "sig"] + list(sw.columns[2:])
    compare("M-5", "threshold_sweep", sw, pd.read_csv(f"{n}/tr_threshold_sweep.csv"), ["thr", "sig"])
    lt_o = pd.read_parquet(f"{o}/large_transients.parquet")
    lt_n = pd.read_parquet(f"{n}/tr_large_transients.parquet")
    lt_o["k"] = lt_o.groupby(["session", "sig"]).cumcount()
    lt_n["k"] = lt_n.groupby(["session", "sig"]).cumcount()
    compare("M-5", "large_transients", lt_o, lt_n, ["session", "sig", "k"])


def run_compare():
    for fn in (compare_m4, compare_m14, compare_m17, compare_m5):
        try:
            fn()
        except Exception as e:  # report and go on
            ROWS.append(dict(module=fn.__name__, table="(error)", column=repr(e)[:200], n_rows=0,
                             max_abs_diff=np.nan, unmatched_rows=np.nan, passed=False, note="error"))
    out = pd.DataFrame(ROWS)
    f32 = (out["column"] == "coh_null") & out["table"].isin(["sessions_da_ne", "sessions_pairs"])
    out.loc[f32, "note"] = ("explained, not a code difference: M-4 keeps the coherence null as float32 and "
                            "its CSV holds that value as 8-digit text; the new parquet holds the float32 "
                            "exactly. Equal once written the same way (next row); coh_effect, p_coh, z_coh "
                            "pass at 1e-10")
    out.to_csv(os.path.join(HERE, "equiv_signal_relations.csv"), index=False)
    pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_colwidth", 50)
    print(out.groupby(["module", "table"]).agg(cols=("column", "size"), max_abs_diff=("max_abs_diff", "max"),
                                               passed=("passed", "all")).to_string())
    print(out[~out["passed"]].to_string())


# ----------------------------------------------------------------------------------------
# old default vs new default (headline numbers)
# ----------------------------------------------------------------------------------------
FINAL = "/root/capsule/scratch/dane/reorg/signal_relations"   # the clean default run


def _row(what, old, new, note=""):
    def g(r):
        if r is None or len(r) == 0:
            return dict(mean=np.nan, p=np.nan, mice=np.nan, n=np.nan)
        r = r.iloc[0]
        return dict(mean=r["mean"], p=r["p"], mice=r.get("n_animals", r.get("n_mice")),
                    n=r.get("n_sessions", r.get("n_units")))
    o, n = g(old), g(new)
    return dict(headline=what, old_mean=o["mean"], old_p=o["p"], old_mice=o["mice"], old_n=o["n"],
                new_mean=n["mean"], new_p=n["p"], new_mice=n["mice"], new_n=n["n"], note=note)


def run_defaults():
    rows = []
    num = pd.read_csv(f"{OLD}/signal_correlation/numbers.csv", dtype={"section": str})
    cs = pd.read_csv(f"{FINAL}/corr_summary.csv")

    def old_m4(sec, meas):
        return num[(num["section"] == sec) & (num["measure"] == meas)]

    def new_c(set_, pair, mask, meas):
        return cs[(cs["set"] == set_) & (cs["pair"] == pair) & (cs["mask"] == mask) & (cs["measure"] == meas)]

    note_m4 = "old: M-4 (pair rule, ME gaps filled, serial RNG); new: site rule, ME cropped"
    for meas_old, meas in (("zero-lag r", "r0"), ("peak r", "peak_r"),
                           ("coherence 0.02–2 Hz minus shift-null median", "coh_effect")):
        rows.append(_row(f"DA–NE {meas}", old_m4("1", f"DA–NE {meas_old}"), new_c("dane", "ne_da", "all", meas),
                         note_m4))
    for p, L in (("da_me", "DA–ME"), ("ne_me", "NE–ME")):
        for meas_old, meas in (("zero-lag r", "r0"), ("peak r", "peak_r"),
                               ("coherence 0.02–2 Hz minus null", "coh_effect")):
            rows.append(_row(f"{L} {meas}", old_m4("2", f"{L} {meas_old}"), new_c("movement", p, "all", meas),
                             note_m4))
        for mk in ("in", "out"):
            rows.append(_row(f"{L} r0, {mk} lick bouts", None, new_c("movement", p, mk, "r0"),
                             "new only (M-4 had no bout masks; M-14 has them per site)"))
    # M-14: legacy run (= old code, see compare) vs default
    eo = pd.read_csv(f"{NEW}/main/effector_summary.csv")
    en = pd.read_csv(f"{FINAL}/effector_summary.csv")
    for rg, sig in (("latNAcc", "DA"), ("PL", "NE")):
        for tr_ in ("lick", "bottom"):
            for mk in ("all", "in", "out") if tr_ != "lick" else ("all", "in"):   # lick rate is 0 outside
                sel = lambda d: d[(d["region"] == rg) & (d["trace"] == tr_) & (d["mask"] == mk)  # noqa: E731
                                  & (d["measure"] == "r0")]
                rows.append(_row(f"{sig} ({rg}) × {tr_} r0, {mk}", sel(eo), sel(en),
                                 "M-14 effector set; old traces float32"))
    # supp: M-17 and M-5 headlines (legacy run = old code)
    so = pd.read_csv(f"{NEW}/supp/opp_same_vs_opposite.csv")
    sn = pd.read_csv(f"{FINAL}/supp/opp_same_vs_opposite.csv")
    for meas in ("DA×NE zero-lag r", "DA×NE coherence 0.02–2 Hz − null"):
        o_, n_ = so[so["measure"] == meas], sn[sn["measure"] == meas]
        rows.append(dict(headline=f"M-17 same − opposite: {meas}",
                         old_mean=o_["same − opp"].iloc[0] if len(o_) else np.nan,
                         old_p=o_["Wilcoxon p (mice)"].iloc[0] if len(o_) else np.nan,
                         new_mean=n_["same − opp"].iloc[0] if len(n_) else np.nan,
                         new_p=n_["Wilcoxon p (mice)"].iloc[0] if len(n_) else np.nan,
                         note="M-17; RNG per session in new"))
    to = pd.read_csv(f"{NEW}/supp/tr_numbers.csv", dtype={"section": str})
    tn = pd.read_csv(f"{FINAL}/supp/tr_numbers.csv", dtype={"section": str})
    for meas in ("DA solo fraction", "NE solo fraction", "DA chance solo fraction", "NE chance solo fraction",
                 "transient lag, centre of excess (s, + = NE later)"):
        o_, n_ = to[to["measure"] == meas], tn[tn["measure"] == meas]
        rows.append(dict(headline=f"M-5 {meas}", old_mean=o_["mean"].iloc[0] if len(o_) else np.nan,
                         old_p=o_["p"].iloc[0] if len(o_) else np.nan,
                         new_mean=n_["mean"].iloc[0] if len(n_) else np.nan,
                         new_p=n_["p"].iloc[0] if len(n_) else np.nan,
                         note="M-5; grid of all channels, RNG per session in new"))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, "equiv_signal_relations_defaults.csv"), index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    print(out.round(4).to_string())


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "defaults":
        run_defaults()
    if stage == "old":
        run_old(tuple(sys.argv[2:]) or ("m4", "m5", "m14", "gocue", "m17"))
    elif stage == "new":
        run_new(tuple(sys.argv[2:]) or ("main", "supp"))
    elif stage == "compare":
        run_compare()
