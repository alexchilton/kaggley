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
