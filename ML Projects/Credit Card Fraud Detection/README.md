# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions in a highly imbalanced dataset, where only about 0.17% of transactions are fraud.

## Dataset

[Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions made by European cardholders over two days.

- `V1`–`V28`: anonymized features (PCA-transformed)
- `Time`: seconds since the first transaction
- `Amount`: transaction amount
- `Class`: target (1 = fraud, 0 = normal)

The dataset is not included in this repo because of its size. Download `creditcard.csv` from the link above and place it in the project folder.

## Approach

1. **Exploration:** checked for missing values and confirmed the severe class imbalance.
2. **Preprocessing:** scaled `Amount` and `Time` with `RobustScaler` (resistant to outliers).
3. **Train/test split first:** the data is split (stratified, 80/20) *before* any resampling, so the test set stays untouched and no synthetic data leaks into evaluation.
4. **Handling imbalance:** two different strategies were compared:
   - Logistic Regression with **SMOTE** oversampling, applied inside an `imblearn` pipeline so it only touches training data
   - Random Forest with **class weighting** (`class_weight='balanced'`), with no resampling
5. **Evaluation:** used precision, recall, F1, ROC-AUC and PR-AUC. Accuracy is deliberately not used, since a model that predicts "not fraud" every time would already score about 99.8%.
6. **Interpretation:** plotted Random Forest feature importances to see which features drive the predictions.

## Results

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression + SMOTE | | | | | |
| Random Forest (balanced) | | | | | |

## Tech Stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, matplotlib, seaborn


## Possible Improvements

- Tune the decision threshold using the precision-recall curve, based on the cost of a missed fraud versus a false alarm
- Try gradient boosting models such as XGBoost or LightGBM
- Engineer time-based features such as hour of day
- Monitor for data drift and retrain periodically in a real deployment