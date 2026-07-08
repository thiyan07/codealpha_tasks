import numpy as np
import pandas as pd

def generate_credit_dataset(num_samples=1000, random_seed=42):
    np.random.seed(random_seed)
    
    # Generate random features
    age = np.random.randint(21, 70, size=num_samples)
    annual_income = np.random.uniform(20000, 150000, size=num_samples).round(2)
    
    # Debt is often correlated with income but can vary widely
    total_debt = (annual_income * np.random.uniform(0, 0.8, size=num_samples)).round(2)
    
    # Credit utilization between 0% and 100%
    credit_card_utilization = np.random.beta(a=2, b=5, size=num_samples).round(4)
    
    # Number of late payments in the last 12 months (0 to 5)
    payment_history = np.random.choice([0, 1, 2, 3, 4, 5], size=num_samples, p=[0.7, 0.15, 0.08, 0.04, 0.02, 0.01])
    
    # Savings balance
    savings_balance = (np.random.exponential(scale=10000, size=num_samples) + 100).round(2)
    
    # Credit score (generally correlated with other behaviors)
    # Start with a base, add features impact, plus some noise
    base_score = 600
    noise = np.random.normal(0, 40, size=num_samples)
    
    # Calculate an approximate credit score (between 300 and 850)
    income_factor = (annual_income - 20000) / 130000 * 50
    debt_factor = - (total_debt / (annual_income + 1.0)) * 100
    util_factor = - credit_card_utilization * 100
    late_factor = - payment_history * 40
    savings_factor = np.minimum(savings_balance, 30000) / 30000 * 80
    
    credit_score = (base_score + income_factor + debt_factor + util_factor + late_factor + savings_factor + noise).astype(int)
    credit_score = np.clip(credit_score, 300, 850)
    
    # Determine creditworthiness (0 = High Risk, 1 = Creditworthy)
    # Define a utility scoring system
    dti = total_debt / (annual_income + 1e-5)
    utility = (
        2.5 * (credit_score - 550) / 300.0  # High impact from credit score
        + 1.0 * (annual_income / 100000.0)  # Income impact
        + 1.2 * (savings_balance / 15000.0)  # Savings impact
        - 2.0 * dti                          # Debt-to-income ratio impact
        - 1.5 * credit_card_utilization      # Utilization impact
        - 2.0 * (payment_history / 2.0)      # Late payments impact
    )
    
    # Add noise to target assignment to make it realistic
    utility += np.random.normal(0, 0.4, size=num_samples)
    
    # Apply sigmoid function to get probabilities
    probs = 1 / (1 + np.exp(-utility))
    creditworthiness = (probs >= 0.5).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Age': age,
        'Annual_Income': annual_income,
        'Total_Debt': total_debt,
        'Credit_Card_Utilization': credit_card_utilization,
        'Payment_History_Late_Months': payment_history,
        'Savings_Balance': savings_balance,
        'Credit_Score': credit_score,
        'Creditworthiness': creditworthiness
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic credit scoring dataset...")
    df = generate_credit_dataset(num_samples=1000)
    df.to_csv("credit_data.csv", index=False)
    print("Dataset saved to credit_data.csv")
    print(df.head())
    print("\nTarget Class Distribution:")
    print(df['Creditworthiness'].value_counts(normalize=True))
