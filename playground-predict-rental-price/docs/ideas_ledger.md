# Ideas ledger

One line per public mechanism: what it does, the number, and "could we have derived it, from what".

## 2027-01-01 (day 1)

- asteriospanoras/rental-prices-10-cities-what-changed-oof-bank + dataset asteriospanoras/rental-price-starter-assets: an OOF bank (oof_/test_ .npy per model, folds = KFold(5, shuffle=True, random_state=42)) and an experiments log; best blend CV 101.667, public 93.79. Could we have derived it: yes, it is the s6e12 public-OOF-stack recipe; the value is the shared folds.
- Same author's logged nulls (fold 0, LightGBM 700 rounds, base 101.037): real listings as extra training rows 105.675 (worse); train on real listings only 129.141; a column with a real-listings model prediction 102.249 (worse); 20-nearest-flats mean price column 102.366 vs 101.888 on fold 1 (worse). log(price) 98.588 on fold 0 but 103.078 on all 5 folds (worse than raw).
- Omralinov Tamerlan (omralinovtllama/rental-price-deep-eda-simple-strong-baselines): LightGBM with gamma loss, CV 102.054 (raw squared error about 102.9 on ours). Could we have derived it: yes, a standard loss for a positive heavy-tailed target.
- goodpjw2008/s7e1-power-loss-gbdt-two-domain-nn-lb-93-42: Tweedie power ladder for XGBoost with the Fisher Hessian (p 1.5 to 1.8 best, about 0.07 ahead of gamma, one seed); an NN with the real listings as a second task with its own output head (102.318 vs 102.458 competition-only, 4 of 5 folds better); blend 50/50 with Roman M's V4 gives CV 101.218, public 93.42. Could we have derived it: the loss ladder yes; the two-head NN is the new idea (real data helps only as a separate task).
- kozykappa/happy-new-year-2027-lb-93-28-neural-blend: 64-32 ReLU net, 3 seeds per fold, last-4-epoch average, group log prices smoothed toward city means, scaling fit on train+test features; public 93.28. Could we have derived it: yes.
- saficengiz/rental-price-eda-1-of-rows-half-the-error: the top 1% of prices carries about half the squared error. Could we have derived it: yes, from our own OOF.

## Our measurements

- 2027-01-01 exp1 (scratch/exp1.py, logs/exp1_2027-01-01.log; LightGBM lr 0.03, 63 leaves, early stop 200, KFold(5, True, 42), one seed, score on competition rows only): raw 103.053; raw + original rows 104.609 (worse, agrees with asteriospanoras); log1p 103.129; **log1p + original rows 102.695** (best of the four, -0.36 vs raw). The original rows hurt a raw-price model but help a log-price model. HYPOTHESIS: in log space the real listings' larger tail (max 18,546 vs 5,598) no longer dominates the fit. Top 1% of prices = 41.2% of the squared error (raw model).
- 2027-01-01 stack1 (scratch/stack1.py): non-negative linear stack over the 15 public bank members, nested CV on the bank folds: 101.710 (best single lgb_gamma 102.054, mean of all 101.914).

## 2027-01-01 evening: the sub-93 public scores
- helloromiro V9 (CV 101.058): mixture density network (3 lognormal components, mean tied to a price head) as a weak but different member; "groups" and "decimals" ratio corrections reused without retraining. Could we have derived it: the MDN, from our 41%-of-error-in-top-1% measurement, yes in principle.
- helloromiro section 7, public 92.40: mixes 15 public files using their public scores. Not measurable on train. Public-LB fit; we do not copy it.
- kozykappa 92.33: roman + 1.65*(sefa - roman), weight extrapolated from two public scores. Public-LB fit; not copied.
- sefacicek46 92.35: nested Ridge residual on y - V9 from 5 OOF sources absent from V9, weights 1/max(pred,50). Its clean file (no LB fit) claims OOF 101.02. Copied privately (rental-copy-sefa-clean) and submitted that file. Could we have derived it: yes, a residual stack on the best member is what stack3 should have been.
- The public/CV gap (about 93 vs 101) is split luck on the top 1% of prices; Sefa and asteriospanoras both simulate it. Pick finals by CV.
