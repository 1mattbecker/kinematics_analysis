"""M-12 step 2: could the S-4 trial table (``shared.trial_table``) replace precue_state's own
per-trial computation? Compares, on DANE_bilateral (both on the stored grid, 20 Hz):

* pre-cue level per site and trial: precue_state ``pre`` vs the table's ``baseline_precue``
* pre-cue ME: ``me_pre`` vs the table's ``ME_bottom`` ``baseline_precue``
* go cue; RT: ``rt`` (df_trials ``response_time``) vs the table's ``rt`` (choice - go cue)
* time since the last outcome: ``since_outcome`` vs the same rebuilt from the table's
  ``outcome`` column
* flags: fip_19's ``responded`` / outcome rules vs the table's ``responded`` / ``kept``

Reads the module's written ``trials.parquet`` / ``site_trials.parquet`` (run the module
first) and the table at ``/root/capsule/scratch/dane/s4/trial_table``. The table's ``rt_me``
is not used (not valid, under investigation). Writes ``m12_trial_table_compare.csv``.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code", "dane"))
from shared import trial_table  # noqa: E402

M12 = "/root/capsule/scratch/dane/m12/precue_state"
S4 = "/root/capsule/scratch/dane/s4/trial_table"
OUT = os.path.join(HERE, "m12_trial_table_compare.csv")

tr_m = pd.read_parquet(f"{M12}/trials.parquet")
st_m = pd.read_parquet(f"{M12}/site_trials.parquet")
tr_s, sg_s = trial_table.load(S4)
rows = []


def cmp(name, a, b, note=""):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isfinite(a) & np.isfinite(b)
    rows.append(dict(quantity=name, n_both_finite=int(both.sum()),
                     only_module=int((np.isfinite(a) & ~np.isfinite(b)).sum()),
                     only_table=int((~np.isfinite(a) & np.isfinite(b)).sum()),
                     max_abs_diff=float(np.max(np.abs(a[both] - b[both]))) if both.any() else np.nan,
                     median_abs_diff=float(np.median(np.abs(a[both] - b[both]))) if both.any() else np.nan,
                     note=note))


# signals
sig = sg_s.rename(columns={"ses_idx": "session", "signal": "channel"})
m = st_m.merge(sig[["session", "trial", "channel", "baseline_precue"]], on=["session", "trial", "channel"],
               how="left")
cmp("pre-cue level, all trials", m["pre"], m["baseline_precue"])
cmp("pre-cue level, included trials", m.loc[m["include"], "pre"], m.loc[m["include"], "baseline_precue"])
me = sig[sig["channel"] == "ME_bottom"][["session", "trial", "baseline_precue"]]
t = tr_m.merge(me, on=["session", "trial"], how="left")
cmp("pre-cue ME (bottom camera), all trials", t["me_pre"], t["baseline_precue"])
cmp("pre-cue ME, included trials", t.loc[t["include"], "me_pre"], t.loc[t["include"], "baseline_precue"])

# trials
s = tr_s.rename(columns={"ses_idx": "session"})
s = s.sort_values(["session", "trial"])
last = s.groupby("session")["outcome"].transform(lambda x: x.ffill().shift(1))
s["since_outcome_tbl"] = s["go_cue"] - last
t = tr_m.merge(s[["session", "trial", "go_cue", "rt", "responded", "kept", "auto_water",
                  "since_outcome_tbl"]].rename(columns={"rt": "rt_tbl", "responded": "responded_tbl"}),
               on=["session", "trial"], how="left")
cmp("go cue (s)", t["go_cue_time"], t["go_cue"])
cmp("RT: response_time vs choice − go cue, all responded", t["rt"], t["rt_tbl"])
cmp("RT, included trials", t.loc[t["include"], "rt"], t.loc[t["include"], "rt_tbl"])
cmp("time since last outcome", t["since_outcome"], t["since_outcome_tbl"])
flags = pd.DataFrame([
    dict(quantity="responded: fip_19 vs table", n_both_finite=len(t),
         only_module=int((t["responded"] & ~t["responded_tbl"].astype(bool)).sum()),
         only_table=int((~t["responded"] & t["responded_tbl"].astype(bool)).sum())),
    dict(quantity="fip_19 outcome-usable & previous usable & responded vs table kept",
         n_both_finite=len(t),
         only_module=int((t["responded"] & ~t["outcome_unusable"] & ~t["after_unusable"]
                          & ~t["kept"].astype(bool)).sum()),
         only_table=int((~(t["responded"] & ~t["outcome_unusable"] & ~t["after_unusable"])
                         & t["kept"].astype(bool)).sum()),
         note="table: auto water = extra_reward > 0 on responded trials; fip_19 adds reward "
              "before choice and drops the trial after any unusable outcome"),
])
res = pd.concat([pd.DataFrame(rows), flags], ignore_index=True)
res.to_csv(OUT, index=False)
pd.set_option("display.width", 220)
print(res.to_string(index=False))
