# Ideas ledger

One line per public mechanism: what it does, the number, and "could we have derived it, from what".

## 2027-01-01 (day 1)

- asteriospanoras/rental-prices-10-cities-what-changed-oof-bank + dataset asteriospanoras/rental-price-starter-assets: an OOF bank (oof_/test_ .npy per model, folds = KFold(5, shuffle=True, random_state=42)) and an experiments log; best blend CV 101.667, public 93.79. Could we have derived it: yes, it is the s6e12 public-OOF-stack recipe; the value is the shared folds.
- Same author's logged nulls (fold 0, LightGBM 700 rounds, base 101.037): real listings as extra training rows 105.675 (worse); train on real listings only 129.141; a column with a real-listings model prediction 102.249 (worse); 20-nearest-flats mean price column 102.366 vs 101.888 on fold 1 (worse). log(price) 98.588 on fold 0 but 103.078 on all 5 folds (worse than raw).
- Omralinov Tamerlan (omralinovtllama/rental-price-deep-eda-simple-strong-baselines): LightGBM with gamma loss, CV 102.054 (raw squared error about 102.9 on ours). Could we have derived it: yes, a standard loss for a positive heavy-tailed target.
- goodpjw2008/s7e1-power-loss-gbdt-two-domain-nn-lb-93-42: Tweedie power ladder for XGBoost with the Fisher Hessian (p 1.5 to 1.8 best, about 0.07 ahead of gamma, one seed); an NN with the real listings as a second task with its own output head (102.318 vs 102.458 competition-only, 4 of 5 folds better); blend 50/50 with Roman M's V4 gives CV 101.218, public 93.42. Could we have derived it: the loss ladder yes; the two-head NN is the new idea (real data helps only as a separate task).
- kozykappa/happy-new-year-2027-lb-93-28-neural-blend: 64-32 ReLU net, 3 seeds per fold, last-4-epoch average, group log prices smoothed toward city means, scaling fit on train+test features; public 93.28. Could we have derived it: yes.
- saficengiz/rental-price-eda-1-of-rows-half-the-error: the top 1% of prices carries about half the squared error. Could we have derived it: yes, from our own OOF.
