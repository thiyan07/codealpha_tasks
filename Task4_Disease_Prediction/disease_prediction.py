import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

def main():
    # Setup directories
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    
    csv_path = "breast_cancer_data.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found! Please run prepare_data.py first.")
        
    print(f"Loading breast cancer dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Split features and target
    X = df.drop(columns=['Diagnosis'])
    y = df['Diagnosis']
    
    # Split into train/test (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale numerical features (important for SVM and Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Models to train
    models = {
        "Support Vector Machine (SVM)": SVC(kernel='linear', C=1.0, probability=True, random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100)
    }
    
    results = {}
    best_model_name = None
    best_accuracy = 0
    best_model = None
    
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1
        }
        
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))
        
        # Save best model based on overall accuracy
        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name
            best_model = model
            
        # Plot and save Confusion Matrix
        plt.figure(figsize=(5, 4))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'])
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(artifacts_dir / f"confusion_matrix_{name.replace(' ', '_').replace('(', '').replace(')', '').lower()}.png")
        plt.close()
        
    # Plot accuracy and F1 score comparison bar chart
    metrics_df = pd.DataFrame(results).T
    
    fig, ax = plt.subplots(figsize=(8, 5))
    metrics_df[['Accuracy', 'F1-Score']].plot(kind='bar', ax=ax, rot=0, color=['#4C72B0', '#55A868'])
    plt.title('Model Performance Comparison - Disease Prediction')
    plt.ylabel('Score')
    plt.ylim([0.8, 1.02])
    plt.legend(loc='lower right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(artifacts_dir / "model_comparison.png")
    plt.close()
    
    # Save Feature Importance for Random Forest
    rf_model = models["Random Forest"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x=importances[indices[:15]], y=[X.columns[i] for i in indices[:15]], palette='rocket')
    plt.title('Top 15 Feature Importances - Random Forest')
    plt.xlabel('Relative Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(artifacts_dir / "feature_importance_disease.png")
    plt.close()
    
    print("\n--- Model Evaluation Summary ---")
    print(metrics_df.to_string())
    
    # Save best model and standard scaler
    print(f"\nSaving best model ({best_model_name}) and scaler...")
    model_save_path = artifacts_dir / "disease_prediction_model.joblib"
    scaler_save_path = artifacts_dir / "disease_prediction_scaler.joblib"
    
    pipeline = {
        "model": best_model,
        "scaler": scaler,
        "features": list(X.columns),
        "model_name": best_model_name
    }
    joblib.dump(pipeline, model_save_path)
    joblib.dump(scaler, scaler_save_path)
    print(f"Saved model pipeline to {model_save_path}")
    print(f"Saved scaler to {scaler_save_path}")

if __name__ == "__main__":
    main()
