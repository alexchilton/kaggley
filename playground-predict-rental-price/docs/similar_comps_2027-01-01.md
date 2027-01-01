# Similar past playground comps: what won, what failed

Date: 2027-01-01.
Source: write-ups in /Users/alexchilton/DataspellProjects/getKaggle_comp_writeups/writeups/playground/.
Scope: body text of the top write-ups I could find for each comp, not the comment threads, except where stated.
I did not open the notebooks behind the links, so every mechanism below is as the author described it.
Our comp: playground-predict-rental-price, RMSE on raw `price`, synthetic from the Airbnb European cities data.
Our state: day-1 GBDT blend CV 102.5, public LB 95.26, top 92.97.

Coverage note: the library holds only some ranks per comp.
s4e9 has ranks 1-5, s5e2 has 1,2,3,5, s3e6 has 3,5,8,9,43, s3e8 has 2,3,6,7,8, s3e1 has 1,2,24, s4e12 has 1,2,9.
No rank 4 for s5e2, no rank 1 for s3e6 or s3e8.

## 1. s4e9 Used Car Prices (RMSE on heavy-tailed price). Most similar.

Scores for scale: winner CV 72300 (ensemble) and 72468 (NN stack), private about 62958 for the notebook version.
Public LB was about 71800 to 72200 for the top ranks and private was about 63000.
The gap came from outlier density differing between public and private splits (AutoML Grandmasters, rank 5).

- Rank 1 (Mart Preusse): 20-fold Ridge stack over diverse models, then a second final submission that was an NN (DeepTables) fed with OOF predictions of SVR, LGBM, CatBoost classifier and XGB as numeric features.
  NN stack CV 72468 beat the Ridge stack CV 72300 on the leaderboard.
  Original data: added to some models, "even two times in LGBM".
  Heavy tail: a CatBoost CLASSIFIER predicts "price above Q3 + 1.5 IQR" (outlier bin).
  Its OOF probability is used only as a feature in LGBM or the NN, never as an ensemble member.
  Target encoding with the MEDIAN, recomputed inside each fold.
  RBF-kernel SVR (better than linear SVR) as a diverse base model.
  Did NOT work: XGB (no reason known), and the big feature set from Chris Deotte's post.
- Rank 2 (Gerlando Re): feature engineering plus AutoGluon weighted ensemble, plus the original dataset.
  The FE: luxury-brand flag, engine parsing (horsepower, cylinders), feature crosses (brand_model, brand_int_col), rare categories marked as noise by quantile, mileage per year.
  Tilii (rank 4) was surprised FE helped and said the original data was "definitely helpful".
- Rank 3 (Optimistix): "Gather, Ridge, Repeat".
  77 OOFs from own models and public OOF sets (LAMA, roberthatch, own).
  Ridge was the best ensembler.
  With 30 OOFs: Ridge CV 72018, AutoGluon ensembler 72311 to 72334, hill climbing 72297, positive-weight hill climbing 72321.
  Private: Ridge 63001, AG about 63029, HC 63007, HC positive 62991.
  Trick: add OOFs that are themselves ensembles (AG on 30 OOFs, HC on 33 OOFs) back into the pool.
  Noted that this can overfit.
- Rank 4 (Tilii): hill climbing over 32 models, own models only beat own plus public by 8 RMSE.
  Diversity list: Keras factorization machines, xLearn FMs, Lasso, CatBoost, LAMA NNs, AutoGluon, RF, ET, XGB, LGBM, FastAI NN.
  Models that treated all features as categorical "generally worked the best".
  FE gave slightly better CV but not LB, so he dropped it.
  Regret: added the original data two days before the end, and it pushed the ensembles by about 20 points.
- Rank 5 (AutoML Grandmasters): their first day-1 AutoGluon submission, chosen on CV despite public rank 626.
  L2 stackers used stack features only (`use_orig_features: False`).
  Stratified CV on the numeric label, to spread outliers evenly across folds.
  Did NOT use extra data ("did not seem to help in CV, too risky").
  Lesson stated: trust CV, public LB correlation was low because of outlier density.

Reading for us: a tail classifier feature, stratified folds on the target, Ridge over many OOFs, and the original data were the repeated themes.
Rank 5 disagrees on original data, so test it by CV.
I found no mention of a log target in these five write-ups (a grep of the s4e9 files for log1p and np.log returned nothing).

## 2. s5e2 Backpack price (RMSE, very weak signal)

Scores: CV about 38.6, top private about 38.62 to 38.63.
The dataset was odd (target sampled at random from the original), so FE that exploited it does not transfer directly.
The transferable tools are the encodings and the stack.

- Rank 1 (Chris Deotte): one XGBoost with 500 features (138 features on a T4 also wins).
  Groupby(col1)[col2].agg(stat) with nested folds when col2 is the target.
  Groupby(col)[price] histogram-bin counts and quantiles (5,10,40,45,55,60,90,95) as new columns.
  Numeric column as string, rounding at several precisions, and digit extraction.
  All 28 pairwise categorical combinations.
  Original data: used as a lookup, `orig.groupby(key).Price.mean()` merged as `orig_price` feature (treat original as MSRP, competition as store price).
  Division features between aggregates (count per nunique, std per count).
  Over 300 XGB runs, thousands of FE ideas, fast loop on cuDF.
- Rank 2 (Ravi): 1600+ features in 9 sets, 65 boosted trees (CV 38.646 to 38.759), 35 NN stackers (38.635 to 38.650), Ridge on top of 100 models.
  Final CV 38.6286, private 38.62947.
  20-fold KFold everywhere.
  Rounding predictions to integers: CV worse, LB better, private slightly worse (38.63039).
  Did NOT work: sample weights, appending original data, std and variance aggregators in target encoding, copying targets of duplicated rows, any L3 model other than Ridge.
- Rank 3 (Sebastian): original data as aggregates (`orig_price_mean/std/min/max/median` plus a missing flag), categorical x numeric combo, cuDF aggregates, a supervised autoencoder latent vector as features, 4 GBDTs into BayesianRidge, 10 folds.
  Lesson noted: a function amplifying deviation from the median prediction helped mid-comp then stopped helping as the model improved.
- Rank 5 (Optimistix): 25 models, AutoGluon ensembler CV 38.5927 but LB 38.853, so he chose Ridge CV 38.639, LB 38.839 instead.
  Rule of thumb he used: LB minus CV of about 0.2 is normal, 0.26 signals overfit.

## 3. s3e6 Paris housing price (RMSE, one dominant feature)

- Rank 3 (Viktor Taran): original data, 5x10 repeated CV, permutation importance per model, CAT+XGB+RF into an LGBM meta-model.
- Rank 5 (George Papa): removed 20 IQR outlier rows (helped CV stability more than score), piece-wise models by `made` period (4 periods best), multi-seed stratified CV, few estimators to avoid fitting noise, original data helped, no extra features helped.
- Rank 8 (Kirderf): original data plus manual removal of a few extreme rows, then FE and XGB HPO.
- Rank 9 (Brendan Moore): AutoGluon with original data inside training loops but not in CV.
  Did NOT help: multiclass classification on price-per-sqm groups, oversampling or undersampling classes, FE.
- Rank 43 (AmbrosM): duplicate matching.
  With KFold, predicting the mean price of rows with identical key columns beat ML.
  With GroupKFold on the key, linear regression beat trees.
  Lesson for us: check how test rows relate to train rows (exact duplicates or near-duplicates) before choosing the CV scheme.

## 4. s3e8 Gemstone price (RMSE)

- Rank 2 (Craig Thomas): 2-level stack, 60 first-level GBDTs, Ridge.
  Picked the models by stepping a CV cutoff down in steps of 0.1 (best cutoff 572.6) and rebuilding Ridge each time.
  1816 models in total.
  Ordinal numeric encoding of cut, clarity, color (treated as numbers, not categories): CV lift about 1.5.
  Original data: CV lift about 1.6.
  Did NOT work: overwriting test predictions with original-data prices for duplicates.
  Public LB improved by 0.05 and private got worse by 0.1.
  Did NOT work: second-level NNs and non-Ridge blenders. NN stacker had better CV but "hard rebound" on public LB.
- Rank 3 (Tevfik Erkut): drop-one-feature loop with many seeds, accepting a drop only if fold STD also stays low (RMSE tolerance 0.015), three feature sets, 10-seed averaging, Optuna then lr 0.01 with 10000 rounds.
- Rank 6 (Kirderf): AutoGluon 8-fold stacked plus a pseudo-label AG run plus AutoXGB, using original and generated data, about 13 h plus about 24 h of HPO.
- Rank 7 (John Mitchell): test predictions of public models fed as features after a "reverse" fit.
  It made under a quarter of his ensemble.
- Rank 8 (Sergey Saharovskiy): clipping outliers in train gave extreme CV boost but poor LB, because models had already squashed those rows.
  A post-process clip of prediction maxima per carat bin and clarity gave LB +0.011 (and +0.2 with tuned alpha, as he labelled it).

## 5. s3e1 California housing (lat/lng, RMSE)

- Rank 1 (Kirderf): AutoGluon, 8-fold, 3-level stack, CV 0.5006, with the public "coordinates key to victory" features.
- Rank 2 (jcerpent): boosting on coordinate-distance features, CV split on the supplied data only (original data added to training folds afterwards, never to validation), plus a Keras-tuner NN (CV 0.59, but added diversity in the blend).
- Rank 24 (ryan): XGB, LGBM, CatBoost, 10 folds.
  Geo features listed: distance to every city above 500k population, distance to coastline, PCA of coordinates, rotated coordinates at 15, 30 and 45 degrees, polar coordinates.
  CV was an 80/20 split of train only, with original data excluded from validation.
  He trusted CV over the public LB and gained 24 places.
- Lesson: when the competition data is an "adaptation" of the original, validate on competition rows only.

## 6. s4e12 Insurance (RMSLE) and other regression comps

- s4e12 rank 1 (Deotte): one XGBoost, 611 features.
  Target encoding of mean, median, min, max, nunique plus count encoding for each column.
  Numeric columns also treated as categories.
  20 new pair-combination columns found by a GPU search over thousands of random combinations (170 useful of about 145,000 possible).
  CV 1.016 (full), 1.019 (simple, 229 features, 2 h on a T4).
- s4e12 rank 2 (scriptchef): 118 OOFs, Ridge, hill climbing reached the same score with 73 models.
  Used TabNet as a non-linear ensembler and fed its output back as another OOF.
  A CatBoost on the raw (non-log) target gave a small boost as a stack feature.
  A CatBoost multiclass model on target magnitude classes was tried as a stack feature (his write-up text cuts off before the result).
  The original dataset was "ruled out" by many early, yet improved his tuned models from CV 1.031 to 1.027.
- s4e12 rank 9 (Optimistix): best single CatBoost 30 folds.
  Ensemblers ranked AG > Ridge > Lasso on CV, but he noted Lasso had often done better on private.
  He never got to try a classifier for outliers.
- s3e11 rank 1 (AmbrosM, media cost, RMSE): predicts log1p(cost) and submits expm1, because "most regression algorithms optimise RMSE".
  I did not verify the scoring metric of that comp, so the log choice is unchecked for raw RMSE.
  Other points: one numeric feature with 20 unique values was categorical, duplicates grouped to speed training 100x, original data helped, a zoo of 18 models with Ridge weights.
- s6e1 student scores (RMSE, 2026): rank 1 (Mahog) had 190 models and Ridge (CV 8.56634), best single RealMLP 8.587, XGB 8.595, TabM 8.597, CatBoost 8.600, LGBM 8.609.
  Ridge beat HC, AutoGluon and CatBoost as ensemblers.
  Isotonic regression post-processing was a bad bet: helped public, hurt private.
  Many tuned variants of the same best models, all OOFs kept, gave 8.5335 to 8.5309.
  Rank 2 used 60 TabM models out of 75 and said NNs beat GBMs in his hands.
  A discovered data-generating formula (a linear formula) became a feature.
- s5e4 podcast (RMSE): rank 2 used one LightGBM with 1552 target-encoding features over pairs of size 1 to 6 (plus mean/std/min/max of the encodings), lr 0.008, 12000 rounds, num_leaves 480, colsample 0.25, 5 seeds, 4 h on CPU.
  I did not read ranks 1, 3 to 5 in detail.

Other RMSE or price comps in the index that I did not read: s5e5 calories, s5e9 BPM, s5e10 road risk, s3e9 concrete, s3e16 crab age, s3e20 Rwanda CO2, s4e4 abalone, s4e5 flood.
No rental or Airbnb comp exists in the library.

## 7. Cross-comp patterns (what repeats)

1. Ridge on many OOFs is the default winner over hill climbing, AutoGluon, GBDT and NN ensemblers (s4e9, s5e2, s6e1, s3e8, s4e12 all say so).
   Exceptions: rank 1 in s4e9 won with an NN stack, and AutoGluon ensembler won on CV in s4e12 rank 9 but was not picked as the submission.
2. Original data helps in most price comps when used as extra training rows (s4e9 ranks 1,2,4; s3e6; s3e8; s4e12) and when used as a keyed aggregate feature (s5e2 ranks 1,3).
   It failed in s5e2 as appended rows (rank 2) and was rejected by rank 5 in s4e9.
3. Validate on competition rows only (s3e1 ranks 2 and 24, s3e6 rank 9).
4. Trust CV over public LB.
   Every comp with heavy tails had a public to private shift (s4e9: 72000 to 63000).
5. Many seeds, many folds (20 folds common), many tuned variants of the best few models.

## 8. Ranked ideas for our comp

All gains are ESTIMATE, in RMSE points on our CV 102.5.
They are guesses from the write-ups, not measured on our data.
Our heavy tail is like s4e9, so the tail ideas rank high.

1. Use the original Airbnb data (Gyódi & Nawaro) two ways: as extra training rows, and as keyed aggregates (mean, std, quantiles of the real price per city x room_type x bedrooms x capacity and per rounded lat/lng cell).
   Gate each by CV on competition rows only.
   ESTIMATE: 1 to 4 points; the largest single lever in s4e9 (about 20 of 72000 for Tilii late) and s3e8 (CV lift 1.6 of 574).
   Caveat: in s5e2 rank 2 appended rows did not help.
   Our synthetic data may be close to original, so check first with an adversarial test.
2. Outlier classifier feature: a CatBoost classifier for "price above Q3 + 1.5 IQR" (or a few price quantile bins), out-of-fold probability fed to the GBDTs and the NN.
   s4e9 rank 1 did this.
   ESTIMATE: 0.5 to 2 points.
3. Stratify folds on binned price (AutoML Grandmasters) and use 20 folds, so tail rows spread evenly and CV is less noisy.
   ESTIMATE: 0 to 0.5 points on score, but it makes CV and LB agree, which is what lets us choose correctly.
4. Target encoding and count encoding on many column pairs (s4e12 rank 1, s5e4 rank 2), with nested folds, including median TE (s4e9 rank 1) and numeric columns as categories.
   Includes rounded lat/lng grid cells as categories.
   ESTIMATE: 0.5 to 2 points; weaker here than in s5e2 because our data probably has real signal in the raw features.
5. Ridge over 50 to 150 OOFs from diverse models: GBDTs on several feature sets, RealMLP or TabM, SVR with RBF kernel, plus OOFs from models trained on raw, log and sqrt targets.
   Keep Ridge as the L2, add an NN stacker as a second candidate.
   ESTIMATE: 1 to 3 points over our current blend.
6. NN models (TabM, RealMLP, DeepTables) as base models and as the L2 stack with OOFs as extra numeric inputs (s4e9 rank 1, s6e1 ranks 1 and 2).
   ESTIMATE: 0.5 to 2 points, mostly via diversity.
7. Geo features: distance to city centre for each of the 10 cities (we likely have `dist` already, so test whether recomputing it from lng/lat adds anything), rotated coordinates at 15, 30 and 45 degrees, PCA and polar coordinates, distance to a few fixed landmarks per city, kNN mean price of the original-data neighbours.
   From s3e1 ranks 1, 2 and 24.
   ESTIMATE: 0.3 to 1.5 points.
8. Log1p and sqrt target variants as extra ensemble members, expm1 back to raw, and Ridge decides the weights on raw RMSE.
   s3e11 rank 1 used log; no s4e9 top write-up mentioned it.
   ESTIMATE: 0 to 1 point; its value is mainly diversity, not as a replacement.

Also worth trying if time: one big single XGBoost with groupby-histogram features (s5e2 rank 1), multi-seed averaging of the best model (s3e8 rank 3), feeding back an ensemble OOF into the pool (s4e9 rank 3).

## 9. Reported dead ends

- Clipping or removing train outliers to "fix" CV: CV got better, LB worse, because models had already squashed them (s3e8 rank 8).
  Removing about 20 IQR outliers helped CV stability only, not the score (s3e6 rank 5).
- Overwriting test predictions with original-data prices for duplicate rows: public gain, private loss (s3e8 rank 2), and no gain in s5e2 rank 2.
- Appending original data: no help in s5e2 rank 2, rejected as risky by s4e9 rank 5.
- Second-level NNs that overfit the public LB (s3e8 rank 2), although in s4e9 rank 1 the NN stack won.
  The difference: s4e9 used 20 folds and a proper OOF pipeline.
- Hill climbing and AutoGluon as L2 when Ridge was available: consistently a bit worse (s4e9 rank 3 table, s6e1 rank 1, s5e2 rank 2).
- Post-processing: rounding predictions (s5e2), isotonic regression (s6e1), deviation amplification (s5e2 rank 3) all helped public but not private.
- Big feature engineering in s4e9: Deotte's feature set did not help rank 1, rank 4 dropped his FE as overfit.
  Only rank 2 reported real FE gains.
- XGBoost gave rank 1 in s4e9 no gain, with no known reason.
- Multiclass price-group classification as the main model, over- and under-sampling (s3e6 rank 9).
- Sample weights, std and variance aggregators in target encoding (s5e2 rank 2).
- Chasing the public LB: s4e9 top-5 public ranks were mostly not the private top, and s5e2 rank 5 found LB minus CV above 0.26 marks overfit.

## 10. What I did not verify

- I did not check whether raw RMSE with log-target models beat raw-target models in these comps. The write-ups rarely say.
- I did not read comment threads, so details the authors gave only in replies are missing.
- I did not read ranks 4 and up for s5e2, ranks 1 and 2 for s3e6 and s3e8 (not in the library), or the other comps listed in section 6.
- All gain numbers in section 8 are ESTIMATE.
