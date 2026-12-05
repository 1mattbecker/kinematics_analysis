"""Shuffled-value designs, same seed: flat fip_utils vs shared.task_model, every 3ch session with ME.
fip_14's superset (go cue, outcomes, lick, both RPE events; no Q_sum), the value events alone, and
all seven; 10 consecutive draws from one generator per session, as fip_14's loop."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, "/root/capsule/code"); import fip_utils as fu
sys.path.insert(0, "/root/capsule/code/dane")
from shared import selection, fip_sessions as fsn, task_model as tm
from shared.pairs import pair_filter
ROOT3="/root/capsule/data/DANE_3channels_curated"; DATA="/root/capsule/data"; K=(-1.0,4.0)
inv=fu.inventory_pairs({"3ch":ROOT3}); kf,_=fu.choose_side(inv,3)
pairs=fu.add_motion_energy(fu.load_pairs(kf,fs=20.0,verbose=False),kf,"BottomCamera",DATA,onset_fs=None,me_norm="floor_sd")
t=selection.session_table_from_asset(ROOT3); k,_=pair_filter(t,3)
sel=pd.concat([k[["ses_idx","subject_id"]].assign(channel=k[c]) for c in ("da","ne")])
recs=fsn.load_sessions(sel,[ROOT3],fs=20.0,window=(5.0,10.0),me_root=f"{DATA}/fip_motion_energy_aligned",me_norm="floor_sd",onset_fs=None,verbose=False,trial_cols=list(fsn.TRIAL_COLS)+["Q_sum","RPE_earned"])
roles=k.set_index("ses_idx")[["da","ne"]]
pb_by={r["ses_idx"]:tm.as_pair(r,roles.loc[r["ses_idx"]].to_dict()) for r in recs}
SETS={"fip_14 superset":["go cue","rewarded outcome","unrewarded outcome","lick","rewarded outcome × RPE","unrewarded outcome × RPE"],
      "RPE events only":["rewarded outcome × RPE","unrewarded outcome × RPE"], "all seven":list(fu.TASK_EVENTS)}
rows=[]
for pf in pairs:
    ses=next(s for s in pb_by if s in str(pf["session"])); pb=pb_by[ses]
    for name,evs in SETS.items():
        ga,gb=np.random.default_rng(0),np.random.default_rng(0); worst=0.0
        for _ in range(10):
            A=fu.event_design(pf,K,fu.task_events(pf,evs,rng=ga)); B=tm.event_design(pb,K,tm.task_events(pb,evs,rng=gb))
            d=A-B; worst=max(worst,0.0 if d.nnz==0 else float(np.abs(d.data).max()))
        rows.append(dict(session=ses,set=name,max_diff_10_draws=worst))
import os; os.makedirs("/root/capsule/scratch/dane/task_model", exist_ok=True)
df=pd.DataFrame(rows); df.to_csv("/root/capsule/scratch/dane/task_model/shuffle_check.csv",index=False)
print(df.groupby("set").max_diff_10_draws.agg(["count","max"]).to_string())
