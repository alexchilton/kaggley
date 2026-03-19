# CIBMTR — Equity in Post-HCT Survival Predictions
**Kaggle Competition**

Predicting post-hematopoietic cell transplantation (HCT) survival outcomes with an explicit equity constraint: models are scored not just on predictive accuracy but on *fairness across racial demographic groups*.

**Competition:** [CIBMTR Equity in post-HCT Survival Predictions](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions)

---

## The Problem

HCT (stem cell transplant) is a high-risk procedure used to treat blood cancers. Predicting event-free survival (EFS) helps clinicians assess treatment options — but survival models trained on historical data can encode existing healthcare disparities, performing better for some racial groups than others.

**Task:** Predict time-to-event survival for 28,800 patients using 60 clinical and demographic features, optimised for equitable performance across racial groups.

---

## Evaluation Metric

A custom concordance index with an equity penalty:

```
Score = mean(C-Index per racial group) − std(C-Index per racial group)
```

This simultaneously rewards accuracy *and* punishes disparity — a model that performs well on average but poorly for specific groups is penalised by the standard deviation term.

**CV Score: 0.6766 ± 0.0086** (5-fold)

---

## Approach

### Data & Features

- 60 clinical features including disease risk index, Karnofsky performance score, HLA matching (15+ loci), conditioning intensity, comorbidities, donor age, graft type, GVHD prophylaxis
- Missing value imputation (median for numerical, mode for categorical)
- Kaplan-Meier survival probability transformation — converts censored survival data into regression targets suitable for tree-based models
- Race × clinical interaction features to capture group-specific patterns
- Features with >50% missing values removed

### Models

| Model | Role |
|-------|------|
| XGBoost | Primary — with custom equity metric during training |
| Random Survival Forest | Survival-specific baseline |
| Cox Proportional Hazards | Traditional survival analysis baseline |
| LightGBM | Explored, XGBoost outperformed |

### Hyperparameter Tuning

RandomizedSearchCV over 500+ evaluations. Best configuration:

```
n_estimators: 85 · max_depth: 5 · learning_rate: 0.034
subsample: 0.831 · colsample_bytree: 0.669
reg_alpha: 1.995 (L1) · reg_lambda: 1.793 (L2)
```

---

## Feature Importance

Top features by XGBoost gain — with ablation analysis confirming impact:

| Feature | Drop in score if removed |
|---------|------------------------|
| Primary disease indication | −0.0566 |
| Comorbidity score | −0.0562 |
| Conditioning intensity | −0.0561 |
| GVHD prophylaxis | High |
| Donor age | High |
| Disease Risk Index | High |

---

## Cross-Validation Results

| Fold | C-Index |
|------|---------|
| 1 | 0.6617 |
| 2 | 0.6816 |
| 3 | 0.6754 |
| 4 | 0.6750 |
| 5 | 0.6682 |
| **Mean** | **0.6766 ± 0.0086** |

---

## Key Learnings

- **Survival analysis requires special handling** — standard regression/classification ignores censored data; Kaplan-Meier transformation was critical for tree-based models
- **Equity-aware optimisation is non-trivial** — the mean−std metric creates tension between overall accuracy and group-level consistency
- **HLA matching features** had varying predictive power across racial groups, reflecting biological and demographic patterns in donor registries
- **Sparse outliers are surprisingly resistant to mean** — statistical finding echoed from data wrangling work

---

## Stack

`XGBoost` · `scikit-survival` · `lifelines` · `scikit-learn` · `pandas` · `matplotlib` · `seaborn`
