import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# URL to the raw data file from the Starr et al. paper's GitHub repo
DATA_URL = "https://media.githubusercontent.com/media/jbloomlab/SARS-CoV-2-RBD_DMS/refs/heads/master/results/single_mut_effects/single_mut_effects.csv"

# 1. Load the dataset
print("Loading data from source...")
try:
    df = pd.read_csv(DATA_URL)
    print("Data loaded successfully! Here are the first 5 rows:")
    print(df.head())
    print("\nDataFrame Info:")
    df.info()

    # 2. Clean the data (drop rows with missing key scores)
    print(f"\nMissing values in 'bind_avg' before cleaning: {df['bind_avg'].isnull().sum()}")
    df_cleaned = df.dropna(subset=['bind_avg', 'expr_avg']).copy()
    print(f"Shape of DataFrame after dropping NaNs: {df_cleaned.shape}")

    # 3. Normalize the functional scores
    scaler = MinMaxScaler()
    df_cleaned['bind_normalized'] = scaler.fit_transform(df_cleaned[['bind_avg']])
    df_cleaned['expr_normalized'] = scaler.fit_transform(df_cleaned[['expr_avg']])
    
    print("\nCleaned and normalized data (first 5 rows):")
    print(df_cleaned[['mutation', 'bind_avg', 'bind_normalized', 'expr_avg', 'expr_normalized']].head())

    # 4. Save the processed data
    OUTPUT_FILE = "processed_rbd_mutations.csv"
    df_cleaned.to_csv(OUTPUT_FILE, index=False)
    print(f"\nProcessed data saved to {OUTPUT_FILE}")

except Exception as e:
    print(f"An error occurred: {e}")
    print("Please check your internet connection and that the file URL is still valid.")