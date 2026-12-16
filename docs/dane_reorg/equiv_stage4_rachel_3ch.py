"""Rachel's recipe in stage 4 (``outcome_coding_supp``, section ``rachel_psth``) against Rachel's own pipeline
(``analysis.psth_by_subject_and_group.compute_psth_panels``) on the 3-channel mice. Approximate by construction.

A = ``compute_psth_panels`` on ``DANE_3channels_curated``: her NWBs, her site inventory, her stored
    ``RPE-binned3`` (the RPE-only cut, as before fe60110), ``data_z_norm`` (per-trial baseline removed), choice
    aligned, (session, group) cells >= 5 trials, session -> site mean.
B = ``rachel_traces_site`` (kind ``baselined``) of the run with ``--legacy-rpe-groups`` (the same cut), from
    ``<NEW>/outcome_coding/supp_legacy_groups/``, on stage 4's trial set (DANE_bilateral; kept trials; poor-fit
    sessions out; sites by stage 4's site rule) -- so the trials differ where stage 4 drops them.

Per site x group: Pearson r of the two mean traces over -1..4 s, the largest absolute difference, the mean
difference, sessions on each side. Writes ``<NEW>/rachel_3ch/compare.csv`` and the summary rows of
``equiv_stage4_rachel_3ch.csv`` next to this file.

Run from ``code/dane``:  /opt/conda/bin/python ../../docs/dane_reorg/equiv_stage4_rachel_3ch.py [NEW]
"""
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code", "dane"))
from analysis import psth_by_subject_and_group as pg  # noqa: E402
from shared import config as cfg  # noqa: E402
from shared import fip_summary as fs  # noqa: E402
from shared import selection  # noqa: E402

ROOT3 = "/root/capsule/data/DANE_3channels_curated"
NEW = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/r_stage4_supp"
OUT = os.path.join(NEW, "rachel_3ch")
os.makedirs(OUT, exist_ok=True)

if __name__ == "__main__":
    from rachel_analysis_utils import nwb_utils as r_utils
    nwbs, *_ = r_utils.load_nwb_list(ROOT3, load_fip=True)
    by_subject = r_utils.split_nwbs_by_subject(nwbs)
    all_nwbs = [n for v in by_subject.values() for n in v]
    inv = selection.build_site_inventory(all_nwbs, cfg.REGION_MAP, min_sessions=cfg.MIN_SESSIONS,
                                         group_col=pg.RPE_GROUP_COL, channel_order=cfg.CHANNEL_ORDER)
    inv = inv[inv["region"].isin(["latNAcc", "PL"])]
    labels = fs.bin_labels_from(all_nwbs, pg.RPE_GROUP_COL)
    ps = pg.compute_psth_panels(by_subject, inv, labels, verbose=False).per_session
    ps.to_parquet(os.path.join(OUT, "rachel_per_session.parquet"))
    order = {g: i for i, g in enumerate(labels)}
    ps["bin"] = ps["group"].astype(str).map(order)
    ps["lag_s"] = np.round(ps["time"].astype(float), 2)
    A = (ps.groupby(["subject_id", "channel", "bin", "lag_s"])
         .agg(value=("value", "mean"), sessions=("ses_idx", "nunique")).reset_index())
    A["subject"] = A["subject_id"].astype(str)
    B = pd.read_parquet(os.path.join(NEW, "outcome_coding", "supp_legacy_groups", "rachel_traces_site.parquet"))
    B = B[(B["kind"] == "baselined") & B["region"].isin(["latNAcc", "PL"])].copy()
    B["subject"] = B["subject"].astype(str)
    B["channel"] = B["site"].str.split("|").str[1]
    B["lag_s"] = np.round(B["lag_s"].astype(float), 2)
    rows = []
    for (subj, ch, b), a in A.groupby(["subject", "channel", "bin"]):
        bb = B[(B["subject"] == subj) & (B["channel"] == ch) & (B["bin"] == b)]
        if bb.empty:
            continue
        m = a.merge(bb[["lag_s", "value", "region"]], on="lag_s", suffixes=("_rachel", "_stage4"))
        m = m[np.isfinite(m["value_rachel"]) & np.isfinite(m["value_stage4"])]
        if len(m) < 10:
            continue
        d = m["value_stage4"] - m["value_rachel"]
        rows.append(dict(subject=subj, channel=ch, region=m["region"].iloc[0], bin=int(b), lags=len(m),
                         r=np.corrcoef(m["value_rachel"], m["value_stage4"])[0, 1], max_abs_diff=d.abs().max(),
                         mean_diff=d.mean(), sessions_rachel=int(a["sessions"].max())))
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(OUT, "compare.csv"), index=False)
    S = C.groupby("region").agg(site_group_cells=("channel", "size"), r_median=("r", "median"), r_min=("r", "min"),
                                max_abs_diff_median=("max_abs_diff", "median"),
                                max_abs_diff_max=("max_abs_diff", "max")).reset_index()
    S.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "equiv_stage4_rachel_3ch.csv"), index=False)
    print("Rachel inventory:", len(inv), "sites;", ps["ses_idx"].nunique(), "sessions")
    print(S.to_string(index=False))
