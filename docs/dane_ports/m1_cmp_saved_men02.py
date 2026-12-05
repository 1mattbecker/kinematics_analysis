"""Module numbers (a run folder) against men_02's saved numbers table, at the notebook's rounding."""
import json
import sys

import numpy as np
import pandas as pd

run_dir = sys.argv[1]
nb = json.load(open("/root/capsule/code/men_02_value_from_video.ipynb"))
txt = "".join(nb["cells"][13]["outputs"][0]["data"]["text/plain"]).splitlines()[1:]
rows = []
for line in txt:
    parts = line.split()
    cam = " ".join(parts[1:3])
    sess, anim, p, mean = parts[-1], parts[-2], float(parts[-3]), float(parts[-4])
    measure = " ".join(parts[3:-4])
    rows.append(dict(camera={"Bottom camera": "BottomCamera", "Side camera": "SideCameraRight"}[cam],
                     measure=measure, nb_mean=mean, nb_p=p, nb_animals=anim, nb_sessions=sess))
saved = pd.DataFrame(rows)
mod = pd.read_csv(f"{run_dir}/numbers.csv")
mod = mod[mod.section == "3 Q_chosen"]
m = saved.merge(mod, on=["camera", "measure"], how="left")
m["mean_r"] = m["mean"].round(3)
m["p_r"] = m["p"].round(4)
m["match"] = ((m.mean_r == m.nb_mean) & (m.p_r == m.nb_p) & (m.animals_above_0 == m.nb_animals)
              & (m.sessions_above_0 == m.nb_sessions))
pd.set_option("display.width", 250)
print(m[["camera", "measure", "nb_mean", "mean_r", "nb_p", "p_r", "nb_animals", "animals_above_0",
         "nb_sessions", "sessions_above_0", "match"]].to_string())
print("all match:", m.match.all(), f"{m.match.sum()}/{len(m)}")
