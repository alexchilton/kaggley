# S6E12 queue (all open ideas + status)

## Board
- Day-1 blend (LGB/XGB/Cat, CV 0.836025): public LB 0.83727 (2026-12-01).

## Measured
- 2026-12-01 Original data (uditjain13, 5,000 rows, same 27 columns, pos 0.179 vs 0.1779) appended to each training fold, LightGBM 5-fold seed 42: OOF 0.835278 vs 0.835234 base (+0.00004; 4 of 5 folds up by <= 0.00011). Null at this size (5k vs 560k rows per fold). scratch/arm_orig.py, logs/arm_orig.log.

## Open
- v2 (running locally): per-value TE LightGBM 3 leaves OOF 0.836417, CatBoost all-categorical 0.836337, their 50/50 rank blend 0.836671.
- Orig-LR score as a feature/member (forum 763600: 0.816 on train).
- Logistic-regression stack on logits instead of hill-climb (Deotte S6E9).
- Wellbeing composite / role-relative overtime (forum 763637) - expected redundant with TE.
- Original as features (per-value target mean from the original, for each column).
- Numeric columns that look categorical (EDA 2.6) as categories in CatBoost.
- Tuned CatBoost / more seeds; public notebooks as they appear.

## 2026-12-01 idea arms (scratch/ideas_arms.py, logs/ideas_arms.log; same 5 folds, base 3-leaf TE LightGBM OOF 0.836417)
- NULL orig_lr 0.836370 (-0.00005); NULL fe_well 0.836409 (-0.00001); NOISE inc_chunk 0.836477 (+0.00006); NULL leaves2 0.835890 (-0.00053); NOISE leaves4 0.836441 (+0.00002); NULL gam_init 0.835941 (-0.00048).
- Seed spread: seed1 0.836504, seed2 0.836527 (base seed 0.836417): about +-0.0001, so single-arm gains under ~0.0001 are noise.
- STACK (scratch/stack_lr.py, logs/stack_lr.log, all 10 members): rank 50/50 lgb_te_l3+cat_allcat 0.836671; equal ranks 0.836703; hill-climb 0.836804 (in-sample); LR on logits CV 0.836759 (out-of-sample, C 0.01 and 1.0 alike). CatBoost takes the largest weight (0.36-0.38), the LightGBM variants share the rest.
- Crux: the members are nine LightGBM variants and one CatBoost; diversity, not single-model tweaks, moves the stack. RUNNING: cat_allcat_s1 (seed 1) and cat_allcat_d6 (depth 6), scratch/arm_te.py, logs/arm_cat2.log, ~100 min each.
- NEXT for v3: LR stack on logits over all members + the CatBoost draws; then a different family (RealMLP or a per-value one-hot logistic GAM) if CatBoost draws add little.
- 2026-12-01 ~08:20Z: NULL cat_allcat_s1 0.836244, cat_allcat_d6 0.836098; LR stack 0.836759 -> 0.836761 (more CatBoost draws only split its weight). logs/arm_cat2.log, logs/stack_lr2.log.
- WIN (stack) glm = sparse staircase GLM as its own member (monya1 idea; scratch/ideas_arms.py glm, 16 s per fold): alone 0.835216; LR stack on logits 0.836761 -> 0.836849 (+0.00009), largest weight 0.235. NOISE flags (rule caps as tree features) 0.836467 (+0.00005). logs/arms_glm_flags.log, logs/stack_lr3.log.
- Stack over v2 (50/50 rank 0.836671): +0.00018. Lesson: a different family moves the stack; LightGBM/CatBoost variants do not.
- NEXT: v3 notebook = v2 members + GLM member + LR stack on logits (CPU), after the v2 LB is in. Then more families: token ResMLP on MPS (monya1), GLM with pairwise score tokens, kNN/graph member (dennis6886).
- NULL glm2 (glm + 15 pairwise crosses of the six scores' integer parts) alone 0.835113 vs glm 0.835216; LR stack 0.836849 -> 0.836870 (+0.00002, noise). logs/arm_glm2.log, logs/stack_lr4.log.
- Token network member (scratch/nn_tokens.py, our build of monya1's idea; 52 token columns, vocab 2,960, embeddings + linear-per-token + 2 residual blocks, MPS, ~40 s per 5 folds): lr 2e-3 0.834727 (overfits after epoch 0-2); sweep b (lr 5e-4, wd 1e-4, dropout 0.2) 0.835214, c (b + dim 16) 0.834526, d (lr 2e-4, dropout 0.3, dim 16) 0.835136; b with 3 seeds 0.835680 (best single non-tree member). Stack: 0.836870 -> 0.836901 (one seed) -> 0.836902 (3 seeds): +0.00003, NOISE. Early stopping picks the best epoch on the scored fold, so these single-member numbers are slightly optimistic.
- READING: the LR stack saturates near 0.8369 OOF with GBDT + GLM + NN members. v1 LB ran 0.0012 above OOF; at the same offset the stack would be ~0.8381 (ESTIMATE; top 0.83843). Next lever is not another member of these families; check the OOF->LB offset with v2 first.
- BOARD 2026-12-01 09:2xZ: v2 (sub 59199117, from the notebook, version 2) LB 0.83796, OOF 0.836678 (offset +0.0013; v1 +0.0012; the other playground agent's 'agent2 te' OOF 0.836374 -> 0.83791, +0.0015). New best (v1 0.83727). Top 0.83843.
- v3 candidates, LR stack on logits over the notebook's own members (outer seed 7): v2 members 0.836685; + glm 0.836750 (+0.00007, noise); + glm + nn 0.836766; + glm + fe_well + inc_chunk 0.836780; all 15 arms 0.836902 (+0.00022 vs v2; ESTIMATE LB ~0.8382). The gain needs many members, not one.
- Slots: 0 left on 2026-12-01 (the old playground agent made 3 of 5). v3 waits for the 2026-12-02 slots.
- v3 local run 2026-12-01 (scratch/v3test, logs/v3_run.log, 71.7 min, EXIT 0): stack OOF 0.836827 (offline 0.836842). Pushed to Kaggle as version 3 ~10:40Z; waiter (logs/v3_submit.log) submits from the notebook after 2026-12-02 00:05Z (no slots left on 12-01). Retitle with its LB after it scores.
- 2026-12-01 ~17:30Z (logs/arms_ctr2_counts.log): NOISE counts (log value count per numeric column, megayak) 0.836493 (+0.00008); NULL cat_ctr2 (value-token CatBoost depth 6, max_ctr_complexity 2, jindata) 0.836263 alone; LR stack of all 18 arms 0.836902 -> 0.836910 (+0.00001). Our own-model ceiling holds near 0.8369 OOF; the public top's extra ~0.0005 LB comes from pools of other authors' OOF members (decision for Alex: add a credited public pool to v4, as in S6E11).

- 2026-12-02 01:14Z: v3 (13-member LR stack, OOF 0.836827) public LB **0.83812** (ref 59230748), v2 0.83796 -> +0.00016; OOF->LB offset +0.0013 again. Notebook retitled "S6E12 Attrition: GBDT + GLM Stack (LB 0.83812)", pushed as v4; slug is now s6e12-attrition-gbdt-glm-stack-lb-0-83812 (cron matches by prefix s6e12-attrition).
- 2026-12-02 ~20:55Z NULL O2 original data as teacher (scratch/arm_origteach.py, logs/arm_origteach.log): features from the 5,000 real rows only (LightGBM teacher, alone 0.8170 on comp train = forum's 0.816; label of the nearest real row 0.5680, mean of 10 / 50 nearest 0.7196 / 0.7909; distance) added to the arm_orig LightGBM: OOF 0.834794 vs base 0.835234 (-0.00044). The generator did not copy real rows (nearest-row label ~ chance); the teacher repeats what the trees already learn. Members saved (out/arms/origteach_*) for the stack check only.
- 2026-12-02 RUNNING RealMLP (pytabkit RealMLP_TD, S6E11 settings, 12 epochs, 4 ensembles, MPS; scratch/arm_realmlp.py, logs/arm_realmlp.log). Public pool pulled to data/pub/ (najiama 3 blends on our folds, + 7 public sources; logs/pub_pull.log).
- 2026-12-02 ~20:00Z PUBLIC POOL (decision 3; scratch/stack_pub.py, logs/stack_pub.log): LR stack on logits over our 23 arms + 18 credited public members (najiama 3 blends, yekenot RealMLP, monya1 x8, jinusun CatBoost tokens, georgymamarin pairs, asteriospanoras x3, chovyxu GraphSAGE; all on our folds, AUC checked on our labels; raw-score files kept as scores). CV ours 0.836909 / public 0.837371 / both 0.837363. Caution: najiama_03 alone reads 0.837536, above the stack: its blend weights look fitted in-sample. LB probe submitted 2026-12-02 (out/sub_stack_pub.csv).
- 2026-12-02 NULL our RealMLP on raw columns (scratch/arm_realmlp.py, 12 epochs, 4 ens, MPS, 29 min): OOF 0.834495 vs yekenot's 0.836801; stack 0.837353 (no gain). Cause (read in his notebook): his inputs, not the net: every numeric column also as a category, monthly_income 400 quantile bins, inner-fold TE of 35 columns. His OOF is already in the stack.
- 2026-12-02 RUNNING TabM (tabm-mini k 32) on yekenot's inputs (scratch/arm_tabm.py, logs/arm_tabm.log): a second NN family for the stack.
- 2026-12-02 BOARD probe 59269041 (out/sub_stack_pub.csv, our 23 arms + 18 public members, CV 0.837363): public LB **0.83866** vs v3 0.83812 (+0.00054; offset LB-CV +0.0013 again). About 51st of 402 on the 12-02 ~19:30Z board (50 teams above). Next: the same stack as our public notebook v5 (public OOF datasets as inputs, credited), so the score shows on the notebook; TabM joins if it lifts the stack.
- 2026-12-02 NULL TabM on yekenot's inputs (scratch/arm_tabm.py, 112 min MPS): OOF 0.835844; stack ours 0.836909 -> 0.836948, ours + public 0.837363 -> 0.837361. FINDING: public members alone stack to 0.837371 and our 25 arms add nothing on top: the public pool covers our families. v5 plan: LR stack on the public members (+ our v3 output as one member), credited.
