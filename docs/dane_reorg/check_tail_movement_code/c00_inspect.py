import sys, os
sys.path.insert(0, '/root/capsule/.claude/worktrees/agent-a03c998ffb0e257df/code/dane')
os.environ['OMP_NUM_THREADS'] = '1'
from analysis import precue_state_supp as ps
from shared import trial_table as s4
import pandas as pd
r = ps.load_record_cache()
print(len(r)); k = next(iter(r)); rec = r[k]
print({a: (type(b).__name__, getattr(b, 'shape', None)) for a, b in rec.items()})
print(rec['trials'].columns.tolist())
t, _ = s4.load(s4.TABLE_DIR); print(t.columns.tolist()); print(len(t))
site = pd.read_parquet('/root/capsule/scratch/dane/reorg/precue_state/site_trials.parquet'); print(site.columns.tolist(), len(site))
print(s4.trial_flags(rec['trials']).columns.tolist())
print(ps.RECORDS_PATH, ps.DATA_DIR)
