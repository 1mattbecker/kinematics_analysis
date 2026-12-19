# Paper panels, rerun 2: headline rows (2026-12-19)

One row per headline test of each paper panel (`docs/dane_review/panel_map.md`); every test row of every panel table: `panel_table_rerun2_all_rows.csv`. Cell = estimate / p / mice positive / mice. "Base code" = the base commit's panel code on the stored inputs, where the stored panel copy predates the panel code. Flags: "p crosses 0.05", "sign". "Items r1 → r2": the review items whose code reaches the panel between rerun 1 and rerun 2 and that move it, by a targeted test where named (see `compare_review_fixes_rerun2_summary.md`), otherwise by reach.

Fig 3 statistic: Fig 3e fit sets (`fitset_mouse`, `kernel_fit_sets`) session MEDIAN per site (FIG3-1); Fig 3b–d session MEAN per site; then site → mouse mean and Wilcoxon over mice.

| Panel | Quantity | Row | Stored | Base code | Rerun 1 | Rerun 2 | Stored/base → r1 | r1 → r2 | Items r1 → r2 |
|---|---|---|---|---|---|---|---|---|---|
| Fig 1 | go cue, rewarded − unrewarded, 0–2 s | task_traces | primary | go_cue: rewarded − unrewarded, mean 0–2 s | ME | 0.828 / p 6.1e-05 / 15/15 |  | 0.828 / p 6.1e-05 / 15/15 | 0.828 / p 6.1e-05 / 15/15 |  |  | P-2 stage 1 (NE 9 → 10 mice), H-1 (contexts) |
| Fig 1 | go cue, rewarded − unrewarded, 0–2 s | task_traces | primary | go_cue: rewarded − unrewarded, mean 0–2 s | PL | 0.379 / p 0.0039 / 9/9 |  | 0.379 / p 0.0039 / 9/9 | 0.361 / p 0.002 / 10/10 |  |  | P-2 stage 1 (NE 9 → 10 mice), H-1 (contexts) |
| Fig 1 | go cue, rewarded − unrewarded, 0–2 s | task_traces | primary | go_cue: rewarded − unrewarded, mean 0–2 s | latNAcc | 1.23 / p 6.1e-05 / 15/15 |  | 1.23 / p 6.1e-05 / 15/15 | 1.23 / p 6.1e-05 / 15/15 |  |  | P-2 stage 1 (NE 9 → 10 mice), H-1 (contexts) |
| Fig 2d | NE × DA zero-lag r | dane | pair | ne_da | all | r0 | 0.209 / p 0.002 / 10/10 |  | 0.208 / p 0.002 / 10/10 | 0.208 / p 0.002 / 10/10 |  |  | L-1 (targeted test: smoothing) |
| Fig 2d | NE × DA zero-lag r | dane | pair | ne_da | out | r0 | 0.0332 / p 0.28 / 7/10 |  | 0.0315 / p 0.32 / 7/10 | 0.0315 / p 0.32 / 7/10 |  |  | L-1 (targeted test: smoothing) |
| Fig 2d | signal × lick zero-lag r | movement | latNAcc | da_lick | all | r0 | 0.505 / p 6.1e-05 / 15/15 |  | 0.505 / p 6.1e-05 / 15/15 | 0.254 / p 6.1e-05 / 15/15 |  |  | L-1 (targeted test: smoothing) |
| Fig 2d | signal × lick zero-lag r | movement | latNAcc | da_lick | in | r0 | 0.311 / p 6.1e-05 / 15/15 |  | 0.311 / p 6.1e-05 / 15/15 | 0.0109 / p 0.055 / 11/15 |  | p crosses 0.05 | L-1 (targeted test: smoothing) |
| Fig 2d | signal × lick zero-lag r | movement | ME | me_lick | all | r0 | 0.548 / p 6.1e-05 / 15/15 |  | 0.548 / p 6.1e-05 / 15/15 | 0.281 / p 6.1e-05 / 15/15 |  |  | L-1 (targeted test: smoothing) |
| Fig 2d | signal × lick zero-lag r | movement | ME | me_lick | in | r0 | 0.249 / p 6.1e-05 / 15/15 |  | 0.249 / p 6.1e-05 / 15/15 | 0.0716 / p 0.00085 / 14/15 |  |  | L-1 (targeted test: smoothing) |
| Fig 2d | signal × lick zero-lag r | movement | PL | ne_lick | all | r0 | 0.318 / p 0.0039 / 9/9 |  | 0.318 / p 0.0039 / 9/9 | 0.157 / p 0.0039 / 9/9 |  |  | L-1 (targeted test: smoothing) |
| Fig 2d | signal × lick zero-lag r | movement | PL | ne_lick | in | r0 | 0.0768 / p 0.039 / 7/9 |  | 0.0768 / p 0.039 / 7/9 | 0.00489 / p 0.65 / 4/9 |  | p crosses 0.05 | L-1 (targeted test: smoothing) |
| Fig 3b | R²cv part | PL | R2cv: all three | 0.425 / p 0.0039 / 9/9 |  | 0.424 / p 0.0039 / 9/9 | 0.424 / p 0.0039 / 9/9 |  |  | H-1/TM-1 then CHK-5 (targeted test: rpe_missing='zero') |
| Fig 3b | R²cv part | PL | R2cv: E added last | 0.00926 / p 0.0039 / 9/9 |  | 0.00924 / p 0.0039 / 9/9 | 0.00939 / p 0.0039 / 9/9 |  |  | H-1/TM-1 then CHK-5 (targeted test: rpe_missing='zero') |
| Fig 3b | R²cv part | PL | R2cv: L added last | 0.00842 / p 0.0039 / 9/9 |  | 0.00841 / p 0.0039 / 9/9 | 0.00858 / p 0.0039 / 9/9 |  |  | H-1/TM-1 then CHK-5 (targeted test: rpe_missing='zero') |
| Fig 3b | R²cv part | PL | R2cv: M added last | 0.241 / p 0.0039 / 9/9 |  | 0.241 / p 0.0039 / 9/9 | 0.241 / p 0.0039 / 9/9 |  |  | H-1/TM-1 then CHK-5 (targeted test: rpe_missing='zero') |
| Fig 3b | R²cv part | latNAcc | R2cv: all three | 0.47 / p 6.1e-05 / 15/15 |  | 0.472 / p 6.1e-05 / 15/15 | 0.475 / p 6.1e-05 / 15/15 |  |  | H-1/TM-1 then CHK-5 (targeted test: rpe_missing='zero') |
| Fig 3b | R²cv part | latNAcc | R2cv: E added last | 0.11 / p 6.1e-05 / 15/15 |  | 0.11 / p 6.1e-05 / 15/15 | 0.115 / p 6.1e-05 / 15/15 |  |  | H-1/TM-1 then CHK-5 (targeted test: rpe_missing='zero') |
| Fig 3b | R²cv part | latNAcc | R2cv: L added last | 0.0435 / p 6.1e-05 / 15/15 |  | 0.0437 / p 6.1e-05 / 15/15 | 0.0405 / p 6.1e-05 / 15/15 |  |  | H-1/TM-1 then CHK-5 (targeted test: rpe_missing='zero') |
| Fig 3b | R²cv part | latNAcc | R2cv: M added last | 0.0145 / p 6.1e-05 / 15/15 |  | 0.0147 / p 6.1e-05 / 15/15 | 0.0154 / p 6.1e-05 / 15/15 |  |  | H-1/TM-1 then CHK-5 (targeted test: rpe_missing='zero') |
| Fig 3c,e | fit-set R² (session median per site) | clean | me_lick_iti | PL | r2_transfer | 0.0784 / p 0.25 / 6/9 |  | 0.0784 / p 0.25 / 6/9 | 0.277 / p 0.0039 / 9/9 |  | p crosses 0.05 | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | clean | me_lick_iti | PL | r2_task | 0.192 / p 0.16 / 7/9 |  | 0.192 / p 0.16 / 7/9 | 0.326 / p 0.0039 / 9/9 |  | p crosses 0.05 | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | clean | me_lick_iti | latNAcc | r2_transfer | 0.0101 / p 0.39 / 10/15 |  | 0.0107 / p 0.36 / 10/15 | 0.032 / p 0.19 / 10/15 |  |  | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | clean | me_lick_iti | latNAcc | r2_task | 0.0182 / p 0.25 / 11/15 |  | 0.0189 / p 0.25 / 11/15 | 0.0263 / p 0.39 / 10/15 |  |  | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | default | me_lick_iti | PL | r2_transfer | 0.325 / p 0.0039 / 9/9 |  | 0.325 / p 0.0039 / 9/9 | 0.335 / p 0.0039 / 9/9 |  |  | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | default | me_lick_iti | PL | r2_task | 0.384 / p 0.0039 / 9/9 |  | 0.384 / p 0.0039 / 9/9 | 0.383 / p 0.0039 / 9/9 |  |  | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | default | me_lick_iti | latNAcc | r2_transfer | 0.116 / p 0.0026 / 11/15 |  | 0.117 / p 0.0026 / 11/15 | 0.127 / p 0.00043 / 14/15 |  |  | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | default | me_lick_iti | latNAcc | r2_task | 0.127 / p 0.00043 / 13/15 |  | 0.127 / p 0.00043 / 13/15 | 0.137 / p 0.00018 / 14/15 |  |  | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | less_data | me_lick_iti | PL | r2_transfer | 0.294 / p 0.0039 / 9/9 |  | 0.294 / p 0.0039 / 9/9 | 0.324 / p 0.0039 / 9/9 |  |  | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | less_data | me_lick_iti | PL | r2_task | 0.362 / p 0.0039 / 9/9 |  | 0.362 / p 0.0039 / 9/9 | 0.376 / p 0.0039 / 9/9 |  |  | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | less_data | me_lick_iti | latNAcc | r2_transfer | 0.0686 / p 0.041 / 9/15 |  | 0.0685 / p 0.041 / 9/15 | 0.117 / p 0.002 / 12/15 |  |  | FIG3-1 (session values identical) |
| Fig 3c,e | fit-set R² (session median per site) | less_data | me_lick_iti | latNAcc | r2_task | 0.0844 / p 0.0026 / 13/15 |  | 0.0844 / p 0.0026 / 13/15 | 0.128 / p 0.00018 / 14/15 |  |  | FIG3-1 (session values identical) |
| Fig 3d | observed − predicted, 0–2 s | DA | pooled | 0-2 s after go cue | observed minus predicted, mouse mean | 0.557 / p 6.1e-05 / 15/15 | 0.557 / p 6.1e-05 / 15/15 | 0.552 / p 6.1e-05 / 15/15 | 0.552 / p 6.1e-05 / 15/15 |  |  | none |
| Fig 3d | observed − predicted, 0–2 s | NE | pooled | 0-2 s after go cue | observed minus predicted, mouse mean | 0.111 / p 0.012 / 8/9 | 0.111 / p 0.012 / 8/9 | 0.111 / p 0.012 / 8/9 | 0.111 / p 0.012 / 8/9 |  |  | none |
| Fig 4b | rewarded − unrewarded | DA | 0-2 s | rewarded minus unrewarded | window mean | 1.28 / p 6.1e-05 / 15/15 | 1.28 / p 6.1e-05 / 15/15 | 1.28 / p 6.1e-05 / 15/15 | 1.28 / p 6.1e-05 / 15/15 |  |  | none |
| Fig 4b | rewarded − unrewarded | DA | 2-5 s | rewarded minus unrewarded | window mean | 0.45 / p 6.1e-05 / 15/15 | 0.45 / p 6.1e-05 / 15/15 | 0.45 / p 6.1e-05 / 15/15 | 0.45 / p 6.1e-05 / 15/15 |  |  | none |
| Fig 4b | rewarded − unrewarded | ME | 0-2 s | rewarded minus unrewarded | window mean | 0.929 / p 6.1e-05 / 15/15 | 0.929 / p 6.1e-05 / 15/15 | 0.929 / p 6.1e-05 / 15/15 | 0.929 / p 6.1e-05 / 15/15 |  |  | none |
| Fig 4b | rewarded − unrewarded | ME | 2-5 s | rewarded minus unrewarded | window mean | 0.458 / p 6.1e-05 / 15/15 | 0.458 / p 6.1e-05 / 15/15 | 0.458 / p 6.1e-05 / 15/15 | 0.458 / p 6.1e-05 / 15/15 |  |  | none |
| Fig 4b | rewarded − unrewarded | NE | 0-2 s | rewarded minus unrewarded | window mean | 0.438 / p 0.0039 / 9/9 | 0.438 / p 0.0039 / 9/9 | 0.438 / p 0.0039 / 9/9 | 0.438 / p 0.0039 / 9/9 |  |  | none |
| Fig 4b | rewarded − unrewarded | NE | 2-5 s | rewarded minus unrewarded | window mean | 0.242 / p 0.039 / 7/9 | 0.242 / p 0.039 / 7/9 | 0.242 / p 0.039 / 7/9 | 0.242 / p 0.039 / 7/9 |  |  | none |
| Fig 4c-f | RPE_unrew slope | change rpe_unrew slope (rt+trial_frac) | PL | 0.165 / p 0.012 / 8/9 |  | 0.165 / p 0.012 / 8/9 | 0.165 / p 0.012 / 8/9 |  |  | H-1 (reward lags), IMP-7/CHK2-8 (kick), CHK-3 |
| Fig 4c-f | RPE_unrew slope | change_tc rpe_unrew slope (rt+trial_frac) | PL | 0.137 / p 0.02 / 8/9 |  | 0.137 / p 0.02 / 8/9 | 0.137 / p 0.02 / 8/9 |  |  | H-1 (reward lags), IMP-7/CHK2-8 (kick), CHK-3 |
| Fig 4c-f | RPE_unrew slope | change rpe_unrew slope (rt+trial_frac) | latNAcc | 0.356 / p 6.1e-05 / 15/15 |  | 0.356 / p 6.1e-05 / 15/15 | 0.356 / p 6.1e-05 / 15/15 |  |  | H-1 (reward lags), IMP-7/CHK2-8 (kick), CHK-3 |
| Fig 4c-f | RPE_unrew slope | change_tc rpe_unrew slope (rt+trial_frac) | latNAcc | 0.282 / p 6.1e-05 / 15/15 |  | 0.282 / p 6.1e-05 / 15/15 | 0.282 / p 6.1e-05 / 15/15 |  |  | H-1 (reward lags), IMP-7/CHK2-8 (kick), CHK-3 |
| Fig 4c-f | pre-cue RPE_unrew slope with tail covariates | pre-cue rpe_unrew slope, covariates tail + lags + elapsed (rt+trial_frac) | ME | -0.00316 / p 0.98 / 9/15 |  | -0.00319 / p 0.98 / 9/15 | 0.00159 / p 0.85 / 9/15 |  | sign | H-1 (reward lags), IMP-7/CHK2-8 (kick), CHK-3 |
| Fig 4c-f | pre-cue RPE_unrew slope with tail covariates | pre-cue rpe_unrew slope, covariates tail + lags + elapsed (rt+trial_frac) | PL | -0.172 / p 0.0039 / 0/9 |  | -0.173 / p 0.0039 / 0/9 | -0.163 / p 0.0039 / 0/9 |  |  | H-1 (reward lags), IMP-7/CHK2-8 (kick), CHK-3 |
| Fig 4c-f | pre-cue RPE_unrew slope with tail covariates | pre-cue rpe_unrew slope, covariates tail + lags + elapsed (rt+trial_frac) | latNAcc | -0.138 / p 0.00085 / 3/15 |  | -0.138 / p 0.00085 / 3/15 | -0.123 / p 0.002 / 3/15 |  |  | H-1 (reward lags), IMP-7/CHK2-8 (kick), CHK-3 |
| Fig 5c | held-out reward-trace CV | ME sessions | base | 0.19/15 |  | 0.19/15 | 0.189/15 |  |  | CHK-3 (ME lag bins) |
| Fig 5c | held-out reward-trace CV | ME sessions | +lick | 0.216 / p 6.1e-05 / 15/15 |  | 0.216 / p 6.1e-05 / 15/15 | 0.216 / p 6.1e-05 / 15/15 |  |  | CHK-3 (ME lag bins) |
| Fig 5c | held-out reward-trace CV | ME sessions | +lick+me | 0.238 / p 6.1e-05 / 15/15 |  | 0.237 / p 6.1e-05 / 15/15 | 0.237 / p 6.1e-05 / 15/15 |  |  | CHK-3 (ME lag bins) |
| Fig 5c | held-out reward-trace CV | all sessions | base | 0.191/15 |  | 0.191/15 | 0.191/15 |  |  | CHK-3 (ME lag bins) |
| Fig 5c | held-out reward-trace CV | all sessions | +lick | 0.216 / p 6.1e-05 / 15/15 |  | 0.216 / p 6.1e-05 / 15/15 | 0.216 / p 6.1e-05 / 15/15 |  |  | CHK-3 (ME lag bins) |
| Fig 5d | Q slope by covariate set | PL | none | 0.107 / p 0.16 / 5/9 |  | 0.107 / p 0.16 / 5/9 | 0.107 / p 0.16 / 5/9 |  |  | CHK-3 |
| Fig 5d | Q slope by covariate set | PL | reward tail (refit on these rows) | 0.05 / p 0.0039 / 9/9 |  | 0.05 / p 0.0039 / 9/9 | 0.05 / p 0.0039 / 9/9 |  |  | CHK-3 |
| Fig 5d | Q slope by covariate set | PL | reward tail + every lick + ME onset (the movement tail) | 0.0353 / p 0.0078 / 8/9 |  | 0.0353 / p 0.0078 / 8/9 | 0.0353 / p 0.0078 / 8/9 |  |  | CHK-3 |
| Fig 5d | Q slope by covariate set | latNAcc | none | 0.536 / p 6.1e-05 / 15/15 |  | 0.536 / p 6.1e-05 / 15/15 | 0.536 / p 6.1e-05 / 15/15 |  |  | CHK-3 |
| Fig 5d | Q slope by covariate set | latNAcc | reward tail (refit on these rows) | 0.0957 / p 0.00012 / 14/15 |  | 0.0957 / p 0.00012 / 14/15 | 0.0957 / p 0.00012 / 14/15 |  |  | CHK-3 |
| Fig 5d | Q slope by covariate set | latNAcc | reward tail + every lick + ME onset (the movement tail) | 0.0966 / p 0.00018 / 14/15 |  | 0.0968 / p 0.00018 / 14/15 | 0.0968 / p 0.00018 / 14/15 |  |  | CHK-3 |
| Fig 6c | bin mean | ME | 0 | unrewarded | 1.24 / 9/9 | 1.24 / 9/9 | 1.24 / 9/9 | 1.24 / 9/9 |  |  | none (stored copy stale: base code) |
| Fig 6c | bin mean | ME | 5 | rewarded | 2.16 / 9/9 | 2.16 / 9/9 | 2.16 / 9/9 | 2.16 / 9/9 |  |  | none (stored copy stale: base code) |
| Fig 6c | bin mean | lick rate | 0 | unrewarded | 1.3 / 9/9 | 1.54 / 9/9 | 1.54 / 9/9 | 1.54 / 9/9 |  |  | none (stored copy stale: base code) |
| Fig 6c | bin mean | lick rate | 5 | rewarded | 4.24 / 9/9 | 4.52 / 9/9 | 4.52 / 9/9 | 4.52 / 9/9 |  |  | none (stored copy stale: base code) |
| Fig 6d | high − low RPE bin | rewarded | observed | high minus low | 0-2 s mean after choice | 0.194 / p 0.0039 / 9/9 | 0.194 / p 0.0039 / 9/9 | 0.194 / p 0.0039 / 9/9 | 0.194 / p 0.0039 / 9/9 |  |  | none |
| Fig 6d | high − low RPE bin | rewarded | remainder | high minus low | 0-2 s mean after choice | 0.125 / p 0.02 / 8/9 | 0.125 / p 0.02 / 8/9 | 0.123 / p 0.02 / 8/9 | 0.123 / p 0.02 / 8/9 |  |  | none |
| Fig 6d | high − low RPE bin | unrewarded | observed | high minus low | 0-2 s mean after choice | 0.0964 / p 0.0039 / 9/9 | 0.0964 / p 0.0039 / 9/9 | 0.0964 / p 0.0039 / 9/9 | 0.0964 / p 0.0039 / 9/9 |  |  | none |
| Fig 6d | high − low RPE bin | unrewarded | remainder | high minus low | 0-2 s mean after choice | 0.0529 / p 0.02 / 7/9 | 0.0529 / p 0.02 / 7/9 | 0.0516 / p 0.02 / 7/9 | 0.0516 / p 0.02 / 7/9 |  |  | none |
| Fig 6e | RPE slope | PL | covariates: none | rt+trial_frac | post | rpe_rew | 0.262 / p 0.0039 / 9/9 |  | 0.257 / p 0.0039 / 9/9 | 0.257 / p 0.0039 / 9/9 |  |  | none r1 → r2; stored → r1: IMP-1 first trial |
| Fig 6e | RPE slope | PL | covariates: none | rt+trial_frac | post | rpe_unrew | 0.089 / p 0.02 / 8/9 |  | 0.0801 / p 0.055 / 7/9 | 0.0801 / p 0.055 / 7/9 | p crosses 0.05 |  | none r1 → r2; stored → r1: IMP-1 first trial |
| Fig 6e | RPE slope | PL | kernel: ITI, ME + licks (default) | rt+trial_frac | post | rpe_rew | 0.198 / p 0.0039 / 9/9 |  | 0.195 / p 0.0039 / 9/9 | 0.195 / p 0.0039 / 9/9 |  |  | none r1 → r2; stored → r1: IMP-1 first trial |
| Fig 6e | RPE slope | PL | kernel: ITI, ME + licks (default) | rt+trial_frac | post | rpe_unrew | 0.0742 / p 0.027 / 7/9 |  | 0.0704 / p 0.039 / 7/9 | 0.0704 / p 0.039 / 7/9 |  |  | none r1 → r2; stored → r1: IMP-1 first trial |
| Fig 6e | RPE slope | latNAcc | covariates: none | rt+trial_frac | post | rpe_rew | -0.359 / p 0.015 / 5/15 |  | -0.369 / p 0.015 / 5/15 | -0.369 / p 0.015 / 5/15 |  |  | none r1 → r2; stored → r1: IMP-1 first trial |
| Fig 6e | RPE slope | latNAcc | covariates: none | rt+trial_frac | post | rpe_unrew | -0.119 / p 0.022 / 4/15 |  | -0.137 / p 0.0054 / 4/15 | -0.137 / p 0.0054 / 4/15 |  |  | none r1 → r2; stored → r1: IMP-1 first trial |
| Fig 6e | RPE slope | latNAcc | kernel: ITI, ME + licks (default) | rt+trial_frac | post | rpe_rew | -0.244 / p 0.095 / 6/15 |  | -0.256 / p 0.095 / 6/15 | -0.256 / p 0.095 / 6/15 |  |  | none r1 → r2; stored → r1: IMP-1 first trial |
| Fig 6e | RPE slope | latNAcc | kernel: ITI, ME + licks (default) | rt+trial_frac | post | rpe_unrew | -0.0481 / p 0.56 / 6/15 |  | -0.0656 / p 0.28 / 5/15 | -0.0656 / p 0.28 / 5/15 |  |  | none r1 → r2; stored → r1: IMP-1 first trial |
| Fig 6f | first lag cluster | PL | choice | all | rt+trial_frac | post | unrewarded | 7.91 / p 0.25/9 |  | 7.91 / p 0.25/9 | 7.91 / p 0.25/9 |  |  | none |
| Fig 6f | first lag cluster | latNAcc | choice | all | rt+trial_frac | post | unrewarded | -63.6 / p 0.021/15 |  | -63.6 / p 0.021/15 | -63.6 / p 0.021/15 |  |  | none |
| Fig 7c | high − low RPE bin, pre-cue | DA | rewarded | 5 minus 3 | precue | -0.353 / p 6.1e-05 / 0/15 | -0.353 / p 6.1e-05 / 0/15 | -0.353 / p 6.1e-05 / 0/15 | -0.353 / p 6.1e-05 / 0/15 |  |  | none |
| Fig 7c | high − low RPE bin, pre-cue | DA | unrewarded | 2 minus 0 | precue | -0.379 / p 6.1e-05 / 0/15 | -0.379 / p 6.1e-05 / 0/15 | -0.379 / p 6.1e-05 / 0/15 | -0.379 / p 6.1e-05 / 0/15 |  |  | none |
| Fig 7c | high − low RPE bin, pre-cue | NE | rewarded | 5 minus 3 | precue | -0.0487 / p 0.16 / 3/9 | -0.0487 / p 0.16 / 3/9 | -0.0487 / p 0.16 / 3/9 | -0.0487 / p 0.16 / 3/9 |  |  | none |
| Fig 7c | high − low RPE bin, pre-cue | NE | unrewarded | 2 minus 0 | precue | -0.0648 / p 0.039 / 1/9 | -0.0648 / p 0.039 / 1/9 | -0.0648 / p 0.039 / 1/9 | -0.0648 / p 0.039 / 1/9 |  |  | none |
| Fig 7d | RPE_unrew slope | PL | rt+trial_frac | change | rpe_unrew | 0.165 / p 0.012 / 8/9 |  | 0.165 / p 0.012 / 8/9 | 0.165 / p 0.012 / 8/9 |  |  | CHK-3 |
| Fig 7d | RPE_unrew slope | PL | rt+trial_frac | post | rpe_unrew | 0.0721 / p 0.16 / 7/9 |  | 0.0721 / p 0.16 / 7/9 | 0.0721 / p 0.16 / 7/9 |  |  | CHK-3 |
| Fig 7d | RPE_unrew slope | latNAcc | rt+trial_frac | change | rpe_unrew | 0.356 / p 6.1e-05 / 15/15 |  | 0.356 / p 6.1e-05 / 15/15 | 0.356 / p 6.1e-05 / 15/15 |  |  | CHK-3 |
| Fig 7d | RPE_unrew slope | latNAcc | rt+trial_frac | post | rpe_unrew | -0.152 / p 0.0026 / 3/15 |  | -0.152 / p 0.0026 / 3/15 | -0.152 / p 0.0026 / 3/15 |  |  | CHK-3 |
| Fig 7e | tail quintile 4 − 0 | tail quintiles | DA | 4 minus 0 | tail | 0.44 / p 6.1e-05 / 15/15 | 0.44 / p 6.1e-05 / 15/15 | 0.44 / p 6.1e-05 / 15/15 | 0.44 / p 6.1e-05 / 15/15 |  |  | none |
| Fig 7e | tail quintile 4 − 0 | tail quintiles | DA | 4 minus 0 | response | 0.0399 / p 0.083 / 9/15 | 0.0399 / p 0.083 / 9/15 | 0.0399 / p 0.083 / 9/15 | 0.0399 / p 0.083 / 9/15 |  |  | none |
| Supp laterality | left-right r | A | latNAcc | whole-session trace | left-right correlation | — | 0.932 / p 0.0039 / 9/9 | 0.932 / p 0.0039 / 9/9 | 0.932 / p 0.0039 / 9/9 |  |  | none |
| Supp Su | RT switch − stay | PL | reaction time (s) | median, switch minus stay | rt_switch_minus_stay | — | 0.117 / p 0.0039 / 9/9 | 0.117 / p 0.0039 / 9/9 | 0.117 / p 0.0039 / 9/9 |  |  | none |
| Supp Su | RT switch − stay | latNAcc | reaction time (s) | median, switch minus stay | rt_switch_minus_stay | — | 0.0928 / p 6.1e-05 / 15/15 | 0.0928 / p 6.1e-05 / 15/15 | 0.0928 / p 6.1e-05 / 15/15 |  |  | none |
| Supp switch | RPE / switch terms | PL | full_0_2 | post | movement + switch by outcome | rpe_unrew | — | 0.0864 / p 0.012 / 8/9 | 0.0864 / p 0.012 / 8/9 | 0.0864 / p 0.012 / 8/9 |  |  | none |
| Supp switch | RPE / switch terms | PL | full_0_2 | post | movement + switch by outcome | switch | — | -0.0352 / p 0.36 / 3/9 | -0.0352 / p 0.36 / 3/9 | -0.0352 / p 0.36 / 3/9 |  |  | none |
| Supp switch | RPE / switch terms | latNAcc | full_0_2 | post | movement + switch by outcome | rpe_unrew | — | -0.127 / p 0.018 / 3/15 | -0.127 / p 0.018 / 3/15 | -0.127 / p 0.018 / 3/15 |  |  | none |
| Supp switch | RPE / switch terms | latNAcc | full_0_2 | post | movement + switch by outcome | switch | — | -0.0125 / p 0.45 / 6/15 | -0.0125 / p 0.45 / 6/15 | -0.0125 / p 0.45 / 6/15 |  |  | none |
| Supp joint | slope on past-reward level | slope of DA on the past-reward level | unrewarded | dip (0.5 to 1.5 s) | — | 0.181 / p 0.022 / 11/15 | 0.181 / p 0.022 / 11/15 | 0.181 / p 0.022 / 11/15 |  |  | none (H-1 already by hand) |
| Supp joint | slope on past-reward level | slope of DA on the past-reward level | rewarded | dip (0.5 to 1.5 s) | — | 0.828 / p 0.0043 / 13/15 | 0.828 / p 0.0043 / 13/15 | 0.828 / p 0.0043 / 13/15 |  |  | none (H-1 already by hand) |
| Supp NE partition | NE variance partition | rewarded | shared | — | 0.0186 / p 0.074 / 8/9 | 0.0182 / p 0.074 / 8/9 | 0.0182 / p 0.074 / 8/9 |  |  | CHK-3 rows |
| Supp NE partition | NE variance partition | rewarded | only_rpe | — | 0.0175 / p 0.0039 / 9/9 | 0.0174 / p 0.0039 / 9/9 | 0.0173 / p 0.0039 / 9/9 |  |  | CHK-3 rows |
| Supp NE partition | NE variance partition | unrewarded | shared | — | 0.00613 / p 0.098 / 6/9 | 0.00573 / p 0.098 / 6/9 | 0.00565 / p 0.074 / 7/9 |  |  | CHK-3 rows |
| Supp NE partition | NE variance partition | unrewarded | only_rpe | — | 0.00214 / p 0.0039 / 9/9 | 0.00208 / p 0.0039 / 9/9 | 0.00204 / p 0.0039 / 9/9 |  |  | CHK-3 rows |
