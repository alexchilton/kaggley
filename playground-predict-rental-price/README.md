# playground-predict-rental-price

Kaggle Playground playground-predict-rental-price: https://www.kaggle.com/competitions/playground-predict-rental-price
Joined 2027-01-01; closes 2027-01-31 23:59 UTC. Metric RMSE on `price` (lower is better).
Data: European city short-let listings (city, weekday/weekend, room type, capacity, ratings, distances, lng/lat); 192,681 train, 82,578 test.

- Day-1 notebook `kernel/to-predict-rental-price-eda-gbdt-blend.ipynb` (playground-next make_nb.py), public Kaggle id `alexchilton/to-predict-rental-price-eda-gbdt-blend` v1.
- Day-1 CV (5-fold OOF RMSE): blend 102.495; LightGBM 102.904, XGBoost 102.817, CatBoost 102.903. Adversarial AUC 0.501 (train and test look alike).
- 60812874 (2027-01-01 10:59 UTC) public LB 95.26; board top 92.97 at that time.
- Pipeline run by `playground-next/scratch/run_rental.py` (log `playground-next/logs/rental_launch_2027-01-01.log`); the daily cron step was not run (its template expects an sXeY slug).

## Submissions

| Ref | Date (UTC) | What | CV (OOF RMSE) | Public |
|---|---|---|---|---|
| 60812874 | 01-01 10:59 | Day-1 LightGBM + XGBoost + CatBoost blend | 102.495 | 95.26 |
| 60813641 | 01-01 11:18 | Private verbatim copy of kozykappa's neural blend (Roman V6 + numpy gamma MLP) | 101.17 (from its log) | 93.28 |
| 60814581 | 01-01 11:45 | Agent v1 baseline (GBDT mean) | 103.068 | 96.77 |
| 60826562 | 01-01 16:56 | Private verbatim copy of sefacicek46, the clean file (V9 + nested residual, no public-LB fit) | 101.02 claimed, not in its log | 93.11 |

## Failures

Each line is one measured arm. Scores are OOF RMSE on competition rows, folds KFold(5, shuffle=True, random_state=42), lower is better.
Full list with dates: `docs/what_failed.md`.

| Arm | Result | Baseline | Why it should have won |
|---|---|---|---|
| Original Airbnb rows appended to each training fold, raw price target | 104.609 | 103.053 | More data from the source the synthetic rows came from |
| Nearest original listings' log prices as features (k = 1, 5, 20; all and same room type) | 103.327 | 103.129 | 30% of rows share an exact original lat/lng |
| Those plus a nested outlier probability P(price > q99) (s4e9 rank-1 mechanism) | 103.669 | 103.129 | 41% of squared error is in the top 1% of prices |
| NNLS stack: 15 public bank members + 3 day-1 + 3 own | 101.705 | 101.710 (bank only) | Our members add diversity |
| NNLS stack: 52 members incl. Roman's 31 OOF columns | 101.0675 | 101.0582 (Roman V9 alone) | More members, more diversity |
| Mixture density network (3 lognormal components, 3 seeds), blended with V9 | 101.0609 | 101.0582 | A different model family aimed at the price tail |

## Learned

- The target, not the model, limits the score. On the top 1% of prices, V9 has RMSE 657.9 and our MDN 665.7; those rows hold 41% of the squared error and no model predicts them. HYPOTHESIS: the tail is noise in the data generation.
- The original data helps only with a log target: 102.695 with original rows vs 103.129 without. On a raw target it hurts: 104.609 vs 103.053.
- The original listings do not carry their price over to the synthetic rows at the same location (neighbour features 103.327 vs 103.129).
- Stacking on a member that is already a blend adds nothing. Roman's V9 takes most of the weight in every stack we fit; what is left is below 0.01 RMSE.
- The public board is about 93 while CV is about 101. The public 20% happens to hold fewer extreme prices. Sefa's and asteriospanoras's notebooks both simulate this split luck.
- Every public score under 93 on 2027-01-01 comes from weights fitted to public scores (Roman section 7 at 92.40, kozykappa's 1.65 extrapolation at 92.33, Sefa's 92.35). We do not copy those. Finals are picked by CV.
- A copy scored on CV is the right stay-level move here: Sefa's clean file (no LB fit) still beat our earlier copy on public, 93.11 vs 93.28.
