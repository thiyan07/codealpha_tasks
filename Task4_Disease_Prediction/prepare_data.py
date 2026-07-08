import pandas as pd
from sklearn.datasets import load_breast_cancer

def export_breast_cancer_dataset():
    print("Loading Breast Cancer Wisconsin dataset from scikit-learn...")
    data = load_breast_cancer()
    
    # Create pandas DataFrame
    df = pd.DataFrame(data.data, columns=data.feature_names)
    
    # Add target column (0 = Malignant, 1 = Benign)
    # We will rename the target to 'Target' or 'Diagnosis'
    # In load_breast_cancer, 0 is 'malignant' and 1 is 'benign'
    df['Diagnosis'] = data.target
    
    # Save to CSV
    output_path = "breast_cancer_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully saved to {output_path}")
    print(f"Total records: {len(df)}")
    print(f"Total features: {len(data.feature_names)}")
    print("\nClass distribution (0 = Malignant, 1 = Benign):")
    print(df['Diagnosis'].value_counts())
    print("\nFeatures preview:")
    print(df.head(2).to_string())

if __name__ == "__main__":
    export_breast_cancer_dataset()
