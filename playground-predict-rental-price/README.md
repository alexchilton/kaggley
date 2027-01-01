# playground-predict-rental-price

Kaggle Playground playground-predict-rental-price: https://www.kaggle.com/competitions/playground-predict-rental-price
Joined 2027-01-01; closes 2027-01-31 23:59 UTC. Metric RMSE on `price` (lower is better).
Data: European city short-let listings (city, weekday/weekend, room type, capacity, ratings, distances, lng/lat); 192,681 train, 82,578 test.

- Day-1 notebook `kernel/to-predict-rental-price-eda-gbdt-blend.ipynb` (playground-next make_nb.py), public Kaggle id `alexchilton/to-predict-rental-price-eda-gbdt-blend` v1.
- Day-1 CV (5-fold OOF RMSE): blend 102.495; LightGBM 102.904, XGBoost 102.817, CatBoost 102.903. Adversarial AUC 0.501 (train and test look alike).
- 60812874 (2027-01-01 10:59 UTC) public LB 95.26; board top 92.97 at that time.
- Pipeline run by `playground-next/scratch/run_rental.py` (log `playground-next/logs/rental_launch_2027-01-01.log`); the daily cron step was not run (its template expects an sXeY slug).
