# What failed (rental)

Read before proposing. One line per measured null. OOF RMSE, LightGBM log1p target, folds KFold(5,True,42), unless stated.

- 2027-01-01 exp1: original rows appended to a raw-target model: 104.609 vs 103.053 without (worse). On a log1p target they help: 102.695 vs 103.129.
- 2027-01-01 exp2: nearest-original-listing log prices (k=1,5,20, all and same room type) as features: 103.327 vs 103.129 base (worse). 30% of rows share an exact original lat/lng, but the neighbour price does not carry over.
- 2027-01-01 exp2: plus nested outlier-classifier P(price > q99) as a feature (s4e9 rank-1 mechanism): 103.669 (worse again).
- 2027-01-01 stack2: NNLS over 15 public bank + 3 day-1 + 3 exp2 members: nested CV 101.705 vs 101.710 bank only. nn_gamma takes weight 0.40; the NN is where the diversity is.
- 2027-01-01 stack3: NNLS over 52 members (asteriospanoras bank, day-1, exp2, helloromiro oof_blend + oof_kfold42): nested CV 101.0675 vs rm_v9 alone 101.0582. v9 is already a blend of Roman's members; stacking on it adds nothing.
- 2027-01-01 mdn1: mixture density network (3 lognormal components, NLL + mean MSE, original-listing priors, 3 seeds, 14 epochs): OOF 102.760; nested NNLS with rm_v9 101.0609 vs v9 alone 101.0582 (corr 0.9948). Top-1% price rows: RMSE 665.7 MDN vs 657.9 v9; neither model predicts the tail.
