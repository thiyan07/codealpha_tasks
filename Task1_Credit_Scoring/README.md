# Task 1: Credit Scoring Model

## Objective
Predict an individual's creditworthiness (binary classification: 1 = Creditworthy, 0 = Non-creditworthy / High Risk) using past financial data and credit history.

## Dataset Description (`credit_data.csv`)
A synthetic dataset of 1,000 credit records was generated with the following features:
- `Age`: Age of the applicant.
- `Annual_Income`: Annual income in USD.
- `Total_Debt`: Outstanding debt.
- `Credit_Card_Utilization`: Ratio of credit used to total credit limit.
- `Payment_History_Late_Months`: Number of late payment months in the last 12 months.
- `Savings_Balance`: Current savings balance.
- `Credit_Score`: Baseline credit score (300 to 850).

## Feature Engineering
We engineered three new features representing the applicant's financial behavior:
1. **Debt-to-Income Ratio (`Debt_to_Income_Ratio`)**: `Total_Debt` / `Annual_Income`
2. **Savings-to-Income Ratio (`Savings_to_Income_Ratio`)**: `Savings_Balance` / `Annual_Income`
3. **Late Payment Ratio (`Late_Payment_Ratio`)**: `Payment_History_Late_Months` / 12.0

## Model Training & Results
We trained two classifiers using the virtual environment interpreter:
1. **Logistic Regression**
2. **Random Forest**

### Comparison Summary
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 88.0% | 88.5% | 88.5% | 88.5% | 0.974 |
| **Random Forest** | 88.5% | 90.9% | 86.5% | 88.7% | 0.968 |

Both models perform very well, achieving around 88% overall accuracy. Random Forest had slightly better precision (90.9%), while Logistic Regression had a slightly better ROC-AUC (0.974). 

The best-performing model based on F1-score (Random Forest) was saved to `artifacts/credit_scoring_model.joblib`.

## Saved Outputs in `artifacts/`
- `credit_scoring_model.joblib`: Best classifier model pipeline.
- `credit_scoring_scaler.joblib`: Pretrained StandardScaler.
- `confusion_matrix_logistic_regression.png`: Confusion Matrix for Logistic Regression.
- `confusion_matrix_random_forest.png`: Confusion Matrix for Random Forest.
- `roc_curve_comparison.png`: ROC curve comparison graph.
- `feature_importance_rf.png`: Feature importances calculated by the Random Forest model.

## How to Run
1. Generate the dataset:
   ```bash
   python generate_data.py
   ```
2. Train and evaluate the models:
   ```bash
   python credit_scoring.py
   ```
