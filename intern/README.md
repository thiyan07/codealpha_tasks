# CodeAlpha Machine Learning Internship Projects

This repository contains my submissions for the **CodeAlpha Machine Learning Internship**. 
According to the internship guidelines, at least two or three tasks must be completed. I have completed **three tasks**:
1. **Task 1**: Credit Scoring Model
2. **Task 3**: Handwritten Character Recognition
3. **Task 4**: Disease Prediction from Medical Data

## Repository Structure
- **[Task1_Credit_Scoring](file:///home/thiyan/projects/intern/Task1_Credit_Scoring/)**: Predict creditworthiness from financial records.
- **[Task3_Handwritten_Character_Recognition](file:///home/thiyan/projects/intern/Task3_Handwritten_Character_Recognition/)**: Predict digits (0-9) from handwritten images using CNNs.
- **[Task4_Disease_Prediction](file:///home/thiyan/projects/intern/Task4_Disease_Prediction/)**: Predict breast cancer tumor classification (Malignant vs. Benign) from medical diagnostics.

---

## Task 1: Credit Scoring Model
Predicts an individual's creditworthiness (Creditworthy vs. High Risk) using financial history.

- **Dataset**: `credit_data.csv` (1,000 synthetic records with features: Age, Annual Income, Total Debt, Credit Card Utilization, Late Payments, Savings Balance, Credit Score).
- **Feature Engineering**: Engineered ratios including Debt-to-Income, Savings-to-Income, and Late Payment Ratio.
- **Models**: Trained **Logistic Regression** and **Random Forest**.
- **Results**:
  - **Random Forest**: **88.5% Accuracy**, 90.9% Precision, 88.7% F1-score.
  - **Logistic Regression**: 88.0% Accuracy, 88.5% Precision, 88.5% F1-score.
- **Saved Pipeline**: `Task1_Credit_Scoring/artifacts/credit_scoring_model.joblib`

For more details, see the [Task 1 README](file:///home/thiyan/projects/intern/Task1_Credit_Scoring/README.md).

---

## Task 3: Handwritten Character Recognition
Classifies handwritten digits (0 to 9) from image data.

- **Dataset**: `mnist_subset.csv` (10,000 samples extracted from the classic MNIST dataset).
- **Model**: Trained a custom **Convolutional Neural Network (CNN)** in PyTorch.
- **Results**:
  - **PyTorch CNN**: **96.7% Accuracy** on the validation set after 5 epochs of training.
- **Saved Weights**: `Task3_Handwritten_Character_Recognition/artifacts/digit_recognition_model.pth`

For more details, see the [Task 3 README](file:///home/thiyan/projects/intern/Task3_Handwritten_Character_Recognition/README.md).

---

## Task 4: Disease Prediction from Medical Data
Predicts the diagnosis of a breast tumor (Malignant vs. Benign) using cell nuclei features.

- **Dataset**: `breast_cancer_data.csv` (extracted from the breast cancer Wisconsin dataset with 569 instances and 30 numerical features).
- **Models**: Trained **Support Vector Machine (SVM)**, **Logistic Regression**, and **Random Forest**.
- **Results**:
  - **Logistic Regression**: **98.2% Accuracy**, 98.6% F1-score.
  - **SVM**: 97.4% Accuracy, 97.9% F1-score.
  - **Random Forest**: 95.6% Accuracy, 96.6% F1-score.
- **Saved Pipeline**: `Task4_Disease_Prediction/artifacts/disease_prediction_model.joblib`

For more details, see the [Task 4 README](file:///home/thiyan/projects/intern/Task4_Disease_Prediction/README.md).

---

## How to Set Up and Run

### 1. Set Up Environment
Ensure you have the required packages installed. Standard packages needed are `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, and `torch`.
If you are running in the virtual environment, these packages are already available.

### 2. Execute Task 1 (Credit Scoring)
Navigate to `Task1_Credit_Scoring/` directory:
```bash
# Generate the dataset
python generate_data.py

# Train and evaluate the models
python credit_scoring.py
```

### 3. Execute Task 3 (Digit Recognition)
Navigate to `Task3_Handwritten_Character_Recognition/` directory:
```bash
# Prepare dataset subset from OpenML
python prepare_data.py

# Train and evaluate the CNN
python digit_recognition.py
```

### 4. Execute Task 4 (Disease Prediction)
Navigate to `Task4_Disease_Prediction/` directory:
```bash
# Export the dataset to CSV
python prepare_data.py

# Train and evaluate the models
python disease_prediction.py
```
