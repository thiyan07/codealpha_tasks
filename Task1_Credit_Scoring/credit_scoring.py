import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

def load_and_preprocess_data(csv_path):
    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # 1. Feature Engineering from financial history
    print("Performing feature engineering...")
    df['Debt_to_Income_Ratio'] = df['Total_Debt'] / (df['Annual_Income'] + 1e-5)
    df['Savings_to_Income_Ratio'] = df['Savings_Balance'] / (df['Annual_Income'] + 1e-5)
    df['Late_Payment_Ratio'] = df['Payment_History_Late_Months'] / 12.0
    
    # Define features and target
    feature_cols = [
        'Age', 'Annual_Income', 'Total_Debt', 'Credit_Card_Utilization',
        'Payment_History_Late_Months', 'Savings_Balance', 'Credit_Score',
        'Debt_to_Income_Ratio', 'Savings_to_Income_Ratio', 'Late_Payment_Ratio'
    ]
    X = df[feature_cols]
    y = df['Creditworthiness']
    
    return X, y, feature_cols

def train_and_evaluate():
    # Setup directories
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    
    csv_path = "credit_data.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found! Please run generate_data.py first.")
        
    X, y, feature_names = load_and_preprocess_data(csv_path)
    
    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Standardize numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Models to train
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100)
    }
    
    results = {}
    best_model_name = None
    best_f1 = 0
    best_model = None
    
    # Train and evaluate models
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": roc_auc
        }
        
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Keep track of the best model based on F1-Score
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model
            
        # 1. Plot and save Confusion Matrix
        plt.figure(figsize=(5, 4))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['High Risk', 'Creditworthy'], yticklabels=['High Risk', 'Creditworthy'])
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(artifacts_dir / f"confusion_matrix_{name.replace(' ', '_').lower()}.png")
        plt.close()
        
        # 2. ROC Curve details
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        results[name]["fpr"] = fpr
        results[name]["tpr"] = tpr
        results[name]["auc"] = auc(fpr, tpr)
        
    # Plot combined ROC Curves
    plt.figure(figsize=(7, 6))
    for name in models.keys():
        plt.plot(results[name]["fpr"], results[name]["tpr"], label=f'{name} (AUC = {results[name]["auc"]:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves comparison')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(artifacts_dir / "roc_curve_comparison.png")
    plt.close()
    
    # Save Feature Importance for Random Forest
    rf_model = models["Random Forest"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], palette='viridis')
    plt.title('Feature Importances - Random Forest')
    plt.xlabel('Relative Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(artifacts_dir / "feature_importance_rf.png")
    plt.close()
    
    # Print results summary table
    summary_df = pd.DataFrame(results).T.drop(columns=['fpr', 'tpr', 'auc'])
    print("\n--- Model Evaluation Summary ---")
    print(summary_df.to_string())
    
    # Save best model and standard scaler
    print(f"\nSaving best model ({best_model_name}) and scaler...")
    model_save_path = artifacts_dir / "credit_scoring_model.joblib"
    scaler_save_path = artifacts_dir / "credit_scoring_scaler.joblib"
    
    # We save as a dictionary containing both model and scaler for easy pipeline deployment
    pipeline = {
        "model": best_model,
        "scaler": scaler,
        "features": feature_names,
        "model_name": best_model_name
    }
    joblib.dump(pipeline, model_save_path)
    joblib.dump(scaler, scaler_save_path)
    print(f"Saved model pipeline to {model_save_path}")
    print(f"Saved scaler to {scaler_save_path}")
    
if __name__ == "__main__":
    train_and_evaluate()
