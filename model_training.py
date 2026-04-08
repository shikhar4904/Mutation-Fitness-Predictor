import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor as xgb_reg
from scipy.stats import spearmanr
import sys

# --- Configuration ---
INPUT_FILE = 'final_model_input.csv'
OUTPUT_FILE = 'model_rankings_output.csv'
TARGET_COLUMN = 'fitness_score'
ID_COLUMN = 'mutation'
TEST_SPLIT_SIZE = 0.2
RANDOM_STATE = 42


def load_and_prepare_data(filepath, target_col=TARGET_COLUMN, id_col=ID_COLUMN):
    """
    Loads the final input CSV and separates features (X), target (y),
    and mutation identifiers.
    
    Args:
        filepath: Path to the CSV file
        target_col: Name of the target column
        id_col: Name of the ID column
        
    Returns:
        X: Feature matrix (DataFrame)
        y: Target variable (Series)
        ids: Mutation identifiers (Series)
    """
    try:
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"--- ERROR ---")
        print(f"Input file '{filepath}' not found.")
        print("Please ensure the file from Phase 2 is in the same directory.")
        print("---------------")
        sys.exit(1)
        
    # Get feature columns (all columns starting with 'embed_')
    feature_columns = [col for col in df.columns if col.startswith('embed_')]
    
    if len(feature_columns) == 0:
        print(f"--- ERROR ---")
        print(f"No feature columns found. Script expected columns starting with 'embed_'.")
        print("Please check your CSV file's column names.")
        print("---------------")
        sys.exit(1)

    print(f"Found {len(feature_columns)} feature columns.")
    
    X = df[feature_columns]
    y = df[target_col]
    ids = df[id_col]
    
    return X, y, ids


def train_model(X_train, y_train, n_estimators=100, learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE):
    """
    Trains an XGBoost regression model.
    
    Args:
        X_train: Training features
        y_train: Training target
        n_estimators: Number of trees
        learning_rate: Step size
        max_depth: Maximum depth of trees
        random_state: Random seed
        
    Returns:
        Trained XGBoost model
    """
    print("Training XGBoost model...")
    model = xgb_reg(
        objective='reg:squarederror',
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("Model training complete.")
    return model


def evaluate_model(y_test, y_pred):
    """
    Evaluates the model using Spearman rank correlation.
    
    Args:
        y_test: Actual test values
        y_pred: Predicted values
        
    Returns:
        correlation: Spearman correlation coefficient
        p_value: P-value of the correlation
    """
    correlation, p_value = spearmanr(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Spearman Rank Correlation (rho): {correlation:.4f}")
    print(f"P-value: {p_value}")
    if correlation > 0.6:
        print("Result: Strong positive correlation. The model is effective at ranking mutations.")
    else:
        print("Result: Correlation is not as strong. Further tuning may be needed.")
    print("------------------------\n")
    
    return correlation, p_value


def create_ranked_results(ids_test, y_test, y_pred, id_col=ID_COLUMN):
    """
    Creates a ranked results DataFrame.
    
    Args:
        ids_test: Test set mutation IDs
        y_test: Actual test values
        y_pred: Predicted values
        id_col: Name of the ID column
        
    Returns:
        results_df: DataFrame with ranked predictions
    """
    results_df = pd.DataFrame({
        id_col: ids_test,
        'actual_fitness_score': y_test,
        'predicted_fitness_score': y_pred
    })
    
    # Add rank column (higher score = better rank)
    results_df['predicted_rank'] = results_df['predicted_fitness_score'].rank(
        ascending=False, method='first'
    ).astype(int)
    
    # Sort by rank
    results_df = results_df.sort_values(by='predicted_rank')
    
    return results_df


def save_results(results_df, output_file=OUTPUT_FILE):
    """
    Saves the results to a CSV file.
    
    Args:
        results_df: DataFrame with predictions
        output_file: Output file path
    """
    results_df.to_csv(output_file, index=False)
    print(f"\nSuccessfully saved ranked predictions to {output_file}.")


def run_full_pipeline(input_file=INPUT_FILE, output_file=OUTPUT_FILE, 
                      test_size=TEST_SPLIT_SIZE, n_estimators=100, 
                      learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE):
    """
    Runs the complete training and evaluation pipeline.
    
    Args:
        input_file: Path to input CSV
        output_file: Path to output CSV
        test_size: Proportion of test set
        n_estimators: Number of trees for XGBoost
        learning_rate: Learning rate for XGBoost
        max_depth: Max depth for XGBoost
        random_state: Random seed
        
    Returns:
        results_df: DataFrame with predictions
        correlation: Spearman correlation
        p_value: P-value
        model: Trained model
    """
    # 1. Load and prepare data
    X, y, mutation_ids = load_and_prepare_data(input_file)

    # 2. Split the data
    print(f"Splitting data: {100*(1-test_size)}% train, {100*test_size}% test...")
    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, mutation_ids, 
        test_size=test_size, 
        random_state=random_state
    )

    # 3. Train the model
    model = train_model(X_train, y_train, n_estimators, learning_rate, max_depth, random_state)

    # 4. Make predictions
    print("Generating predictions on the test set...")
    y_pred = model.predict(X_test)

    # 5. Evaluate model
    correlation, p_value = evaluate_model(y_test, y_pred)

    # 6. Create ranked results
    print(f"Generating ranked output file: {output_file}")
    results_df = create_ranked_results(ids_test, y_test, y_pred)

    # 7. Save results
    save_results(results_df, output_file)
    
    print("Project complete.")
    
    return results_df, correlation, p_value, model