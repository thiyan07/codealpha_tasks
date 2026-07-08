import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml

def download_and_save_mnist():
    print("Fetching MNIST dataset from OpenML (this may take a few seconds)...")
    # Fetch data without converting to frame immediately to optimize memory/speed
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    
    X = mnist.data
    y = mnist.target.astype(int)
    
    print(f"Total MNIST shape: X={X.shape}, y={y.shape}")
    
    # Shuffle and select a subset of 10,000 samples to keep training fast
    print("Selecting a subset of 10,000 samples...")
    np.random.seed(42)
    indices = np.random.permutation(len(X))[:10000]
    
    X_subset = X[indices]
    y_subset = y[indices]
    
    # Create DataFrame: pixel0, pixel1, ..., pixel783, label
    columns = [f"pixel{i}" for i in range(784)]
    df = pd.DataFrame(X_subset, columns=columns)
    df['label'] = y_subset
    
    output_path = "mnist_subset.csv"
    print(f"Saving subset to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Subset successfully saved!")
    print("\nClass distribution in subset:")
    print(df['label'].value_counts().sort_index())

if __name__ == "__main__":
    download_and_save_mnist()
