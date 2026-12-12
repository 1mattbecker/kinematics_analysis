"""Checker's scratch script for the two open points of stage 1 (inherited from the old M-2 module).

Run from ``code/dane``:  ``python ../../docs/dane_reorg/check_stage1_open_points.py [OUT_DIR] [N_JOBS]``

Does NOT edit or call the entry point's ``main``; it reuses its loaders (site rule, 40 ms refractory) and
event definition (``signals_overview.movement_events``) and recomputes the four movement-kind responses
(mean 0-1 s after onset minus a baseline; per session -> site -> mouse, Wilcoxon over mice) with:

  default    baseline = -1 to -0.2 s before the bout (the entry point's choice)
  cue_base   instructed kinds only: baseline = -1 to -0.2 s before the go cue of the bout's trial
             (the other two kinds have no go cue in or near their baseline by construction)
  no_auto    default baseline, instructed bouts on auto-water trials (extra_reward > 0) removed
  no_auto_cue_base  both changes

Point (a): fraction of instructed bouts, and of kept trials, whose -1..-0.2 s baseline contains the go cue
(bout starts 0.2-1 s after the cue). Point (b): instructed bouts on auto-water trials, by rewarded / unrewarded.
Writes ``open_points_*.csv`` under OUT_DIR (default /root/capsule/scratch/dane/reorg_check/open_points).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import signals_overview as so  # noqa: E402
from shared import behavior as bu  # noqa: E402
from shared import config as cfg  # noqa: E402
from shared import signal as su  # noqa: E402
from shared import stats as st  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/reorg_check/open_points"
NJOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
os.makedirs(OUT, exist_ok=True)
# the 2026-12-11 defaults (bout baseline, auto water kept); the script builds its own variants from these.
# Since 2026-12-12 the entry point's defaults are its "no_auto_cue_base" variant.
S = so.Settings(instructed_baseline="bout", instructed_drop_auto_water=False)


def instructed_with_trials(rec):
    """Instructed bouts of one session with their trial's cue time, rewarded flag and auto-water flag."""
    tr = rec["trials"]
    cues = tr["goCue_start_time_in_session"].to_numpy(float)
    rewarded = (tr["earned_reward"].fillna(0).astype(bool) & (tr["animal_response"] < 2)).to_numpy()
    auto = tr["extra_reward"].fillna(0).astype(float).to_numpy() > 0
    span = (np.nanmin(cues), np.nanmax(cues) + S.span_post_s)
    span = (max(span[0], rec["t0"]), min(span[1], rec["t0"] + (rec["n"] - 1) / rec["fs"]))
    le = rec["lick_events"]
    bouts = bu.lick_bouts(le[(le.timestamps >= span[0]) & (le.timestamps < span[1])])
    instr, uninstr = bu.classify_bout_times(bouts["onset"], cues[np.isfinite(cues)],
                                            go_response_window_s=S.instructed_s,
                                            iti_min_post_cue_s=S.instructed_s, iti_min_pre_next_s=0.0)
    order = np.argsort(cues)
    k = order[np.searchsorted(cues[order], instr, side="right") - 1]
    return tr, instr, uninstr, k, cues[k], rewarded[k], auto[k]


def main():
    table = pd.concat([session_table_from_asset(r) for r in so._roots(so.DATA_DIR)], ignore_index=True)
    sites, load_rows, chans = so.select_sites(table, S, so.ME_ROOT)
    recs = so.load_fip(load_rows, so.DATA_DIR, S, so.ME_ROOT, NJOBS)
    for r in recs:
        so.apply_refractory(r, S.lick_refractory_s)
    use = [r for r in recs if r["me_status"] == "ok"]
    print("sessions read", len(recs), "with ME", len(use), flush=True)
    region_of = {cfg.fip_key(k): v for k, v in so.SITE_REGION_MAP.items()}

    frac_rows, resp_rows = [], []
    for rec in use:
        tr, instr, uninstr, k, cue, rew, auto = instructed_with_trials(rec)
        ev = so.movement_events(rec, S)
        # sanity: same instructed set as the entry point
        assert np.array_equal(np.r_[ev["instructed, rewarded"], ev["instructed, unrewarded"]].size, instr.size)
        lag = instr - cue
        in_base = (lag >= 0.2) & (lag <= 1.0)           # go cue falls inside [bout - 1, bout - 0.2]
        kept = (tr["animal_response"] < 2).to_numpy() & ~(tr["extra_reward"].fillna(0).astype(float).to_numpy() > 0)
        kept = kept & ~np.r_[False, (tr["extra_reward"].fillna(0).astype(float).to_numpy() > 0)[:-1]]
        n_kept = int(kept.sum())
        # kept trials (as the S-4 flag) that have an instructed bout whose baseline holds the cue
        order = np.argsort(tr["goCue_start_time_in_session"].to_numpy(float))
        trial_has = np.zeros(len(tr), bool)
        idx = np.searchsorted(np.sort(tr["goCue_start_time_in_session"].to_numpy(float)), cue)  # not used further
        # map bout -> trial row via cue match
        cues_all = tr["goCue_start_time_in_session"].to_numpy(float)
        for c, flag in zip(cue, in_base):
            if flag:
                trial_has[np.where(cues_all == c)[0][0]] = True
        frac_rows.append(dict(session=rec["ses_idx"], subject=rec["subject_id"], n_instr=len(instr),
                              n_instr_cue_in_base=int(in_base.sum()), n_instr_auto=int(auto.sum()),
                              n_instr_rew=int(rew.sum()), n_instr_unrew=int((~rew).sum()),
                              n_instr_auto_rew=int((auto & rew).sum()), n_instr_auto_unrew=int((auto & ~rew).sum()),
                              n_kept=n_kept, n_kept_with_instr_cue_in_base=int((trial_has & kept).sum()),
                              n_kept_with_instr=int(np.isin(cues_all[kept], cue).sum()),
                              n_trials=len(tr)))
        for ch in chans[rec["ses_idx"]]:
            x = rec["me"] if ch == so.ME_CHANNEL else rec["z"][ch]
            site = cfg.site_id(rec["subject_id"], ch)
            base = dict(region=region_of[ch], subject=rec["subject_id"], site=site, session=rec["ses_idx"])
            resp_win = su.window_mean_grid(x, rec["t0"], S.fs, instr, *S.resp_win)
            pre = su.window_mean_grid(x, rec["t0"], S.fs, instr, *S.pre_win)
            pre_cue = su.window_mean_grid(x, rec["t0"], S.fs, cue, -1.0, -0.2)
            for kind, sel in (("instructed, rewarded", rew), ("instructed, unrewarded", ~rew)):
                for variant, mask, b in (("default", np.ones(len(instr), bool), pre),
                                         ("cue_base", np.ones(len(instr), bool), pre_cue),
                                         ("no_auto", ~auto, pre), ("no_auto_cue_base", ~auto, pre_cue)):
                    m = sel & mask
                    if m.sum() >= S.min_events:
                        resp_rows.append(dict(base, kind=kind, variant=variant,
                                              value=float(np.nanmean(resp_win[m] - b[m])), n_events=int(m.sum())))
            # the two kinds that do not depend on the cue: identical under every variant
            for kind, t in (("uninstructed lick bout", ev["uninstructed lick bout"]),
                            ("movement, no lick", ev["movement, no lick"])):
                if kind == "movement, no lick" and rec["me_status"] != "ok":
                    continue
                if len(t) >= S.min_events:
                    resp_rows.append(dict(base, kind=kind, variant="default", n_events=len(t),
                                          value=so._response(x, rec, t, S)))
    fr = pd.DataFrame(frac_rows)
    rr = pd.DataFrame(resp_rows)
    fr.to_csv(f"{OUT}/open_points_sessions.csv", index=False)
    rr.to_csv(f"{OUT}/open_points_responses.csv", index=False)

    tot = fr[[c for c in fr if c.startswith("n_")]].sum()
    print(tot.to_string())
    print("share of instructed bouts with the cue in the baseline:", tot.n_instr_cue_in_base / tot.n_instr)
    print("share of kept trials with such a bout:", tot.n_kept_with_instr_cue_in_base / tot.n_kept)
    print("share of kept trials with an instructed bout:", tot.n_kept_with_instr / tot.n_kept)
    print("share of kept trials with such a bout, among those with an instructed bout:",
          tot.n_kept_with_instr_cue_in_base / tot.n_kept_with_instr)

    out = []
    for (reg, kind, variant), g in rr.groupby(["region", "kind", "variant"]):
        site = g.groupby(["subject", "site"])["value"].mean()
        animal = site.groupby(level="subject").mean()
        m, p, n = st.wilcoxon_animals(animal)
        sem = animal.std(ddof=1) / np.sqrt(len(animal)) if len(animal) > 1 else np.nan
        out.append(dict(region=reg, kind=kind, variant=variant, mean=m, sem=sem, p=p, n_mice=n,
                        mice_positive=int((animal > 0).sum()), n_events=int(g["n_events"].sum()),
                        n_session_sites=len(g)))
    o = pd.DataFrame(out)
    # the two cue-independent kinds only have "default"; show them in every column for the table
    o.to_csv(f"{OUT}/open_points_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(o[o.region.isin(["latNAcc", "PL", "ME"])].to_string(float_format=lambda v: f"{v:.4g}"))
    # outcome contrast under each variant (instructed rewarded - unrewarded), mouse level
    rows = []
    for variant in ("default", "cue_base", "no_auto", "no_auto_cue_base"):
        for reg in ("latNAcc", "PL", "ME"):
            a = rr[(rr.region == reg) & (rr.variant == variant)]
            pv = a.groupby(["subject", "site", "kind"])["value"].mean().groupby(level=["subject", "kind"]).mean()
            w = pv.unstack("kind")
            d = (w["instructed, rewarded"] - w["instructed, unrewarded"]).dropna()
            m, p, n = st.wilcoxon_animals(d)
            rows.append(dict(region=reg, variant=variant, rew_minus_unrew=m, p=p, n_mice=n,
                             mice_positive=int((d > 0).sum())))
    pd.DataFrame(rows).to_csv(f"{OUT}/open_points_contrast.csv", index=False)
    print(pd.DataFrame(rows).to_string(float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
