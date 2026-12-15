# Car Insurance Claim Classifier

Predicting whether a policyholder will file a car insurance claim, so an insurer can prepare funds for claims in advance.
A binary classification problem on imbalanced data (31% of customers claim), built as an end-to-end scikit-learn pipeline.

## Results (held-out test set, 2,000 policies)

| Model | F1 | Recall | Missed claims (FN) | False alarms (FP) | Estimated cost (IDR bn) |
|---|---|---|---|---|---|
| Baseline Gradient Boosting, threshold 0.5 | 0.773 | 0.767 | 146 | 136 | 186.8 |
| **Tuned Gradient Boosting, threshold 0.59** | **0.784** | **0.833** | **105** | 182 | **159.6** |

- **28% fewer missed claims** than the baseline (146 to 105).
- About **15% lower estimated cost**, assuming a missed claim costs IDR 1 bn and a false alarm IDR 300 m.
- Strongest predictors: driving experience, vehicle ownership, vehicle year and postal code.

## Method

1. **EDA:** class balance, missing values (about 10% in credit score and annual mileage), outliers and correlations.
2. **Preprocessing pipeline** (`ColumnTransformer`): median imputation and robust scaling for numeric features,
   one-hot, ordinal and binary encoding for categorical features.
3. **Model comparison:** 10 classifiers (logistic regression, KNN, decision tree, voting, stacking, bagging,
   random forest, AdaBoost, Gradient Boosting, XGBoost) compared with stratified 5-fold cross-validated F1.
   Gradient Boosting scored best (0.762).
4. **Tuning:** `RandomizedSearchCV` (100 candidates) over Gradient Boosting hyperparameters, with the resampling method
   (none, random over-sampling, random under-sampling, SMOTE, NearMiss) searched as a hyperparameter inside an
   `imblearn` pipeline so resampling only touches training folds. Best: random over-sampling, 200 trees, depth 3,
   learning rate 0.05 (CV F1 0.771).
5. **Threshold tuning without leakage:** the decision threshold is chosen on out-of-fold predictions from the training
   set, not on the test set. The test set is used once, for the final evaluation.

Metric: F1 on the claim class, because both missed claims and false alarms carry a cost.
A cost-based threshold is a natural next step, since the business case weights missed claims about 3x more.

## Data

"Car Insurance Data" by Sagnik Roy on [Kaggle](https://www.kaggle.com/search?q=car+insurance+data+sagnik)
(`Car_Insurance_Claim.csv`, 10,000 rows, 19 columns), included in `data/`.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook "Insurance Claim Classification Prediction.ipynb"
```

The full notebook runs in about 7 minutes on a 4-core laptop (most of it is the hyperparameter search).
