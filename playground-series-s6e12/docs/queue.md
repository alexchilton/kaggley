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
