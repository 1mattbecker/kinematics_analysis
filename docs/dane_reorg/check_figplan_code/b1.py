import pandas as pd
B='/root/capsule/scratch/dane/r_figplan/stages/outcome_coding/supp/'
c=pd.read_csv(B+'switch_control_summary.csv'); o=pd.read_csv(B+'switch_outcome_summary.csv')
x=pd.concat([o,c]); x=x[(x.region=='latNAcc')&(x.window=='full_0_2')&x.term.isin(['rpe_rew','swr' if False else 'switch_x_reward','switch','tail_cue','prev_rewarded'])]
print(x.pivot_table(index=['covset','convention'],columns='term',values='mean').round(3).to_string())
print(x[x.term=='switch_x_reward'][['covset','convention','mean','n_pos','p']].round(5).to_string())
