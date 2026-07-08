# Task 4: Disease Prediction from Medical Data

## Objective
Predict whether a breast cancer tumor is malignant or benign based on diagnostic features extracted from medical scans.

## Dataset Description (`breast_cancer_data.csv`)
The Breast Cancer Wisconsin dataset contains 569 instances with 30 numerical features representing characteristics of tumor cell nuclei (e.g., radius, texture, perimeter, area, smoothness, compactness, concavity).
- **Target (Diagnosis)**: 0 = Malignant (212 cases), 1 = Benign (357 cases).

## Preprocessing
- Features were normalized using `StandardScaler` to ensure optimal performance for linear models and Support Vector Machines.

## Model Training & Results
We trained three classification algorithms:
1. **Support Vector Machine (SVM)** (linear kernel)
2. **Logistic Regression**
3. **Random Forest**

### Comparison Summary
| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Logistic Regression** | **98.2%** | **98.6%** | **98.6%** | **98.6%** |
| **Support Vector Machine (SVM)** | 97.4% | 98.6% | 97.2% | 97.9% |
| **Random Forest** | 95.6% | 95.9% | 97.2% | 96.6% |

- **Logistic Regression** was the top-performing model, achieving **98.2% accuracy** and a **98.6% F1-score**.
- **SVM** achieved strong results with **97.4% accuracy**.
- **Random Forest** followed closely with **95.6% accuracy**.

The best model (Logistic Regression) was saved to `artifacts/disease_prediction_model.joblib`.

## Saved Outputs in `artifacts/`
- `disease_prediction_model.joblib`: The best performing model pipeline.
- `disease_prediction_scaler.joblib`: The Standard Scaler object.
- `confusion_matrix_logistic_regression.png`: Confusion Matrix for Logistic Regression.
- `confusion_matrix_support_vector_machine_svm.png`: Confusion Matrix for SVM.
- `confusion_matrix_random_forest.png`: Confusion Matrix for Random Forest.
- `model_comparison.png`: A bar chart comparing Accuracy and F1-Score across all three models.
- `feature_importance_disease.png`: The top 15 most important features calculated by the Random Forest model (e.g., worst area, worst perimeter, worst radius).

## How to Run
1. Export the dataset:
   ```bash
   python prepare_data.py
   ```
2. Train and evaluate the models:
   ```bash
   python disease_prediction.py
   ```
