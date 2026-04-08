import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import io
from sklearn.model_selection import train_test_split

# Import functions from the model training file
from model_training import (
    load_and_prepare_data,
    train_model,
    evaluate_model,
    create_ranked_results
)

# Page configuration
st.set_page_config(
    page_title="SARS-CoV-2 RBD Mutation Predictor",
    page_icon="🧬",
    layout="wide"
)

# Title
st.title("🧬 SARS-CoV-2 RBD Mutation Fitness Predictor")
st.markdown("**Machine Learning-Based Prediction of Viral Fitness Scores**")
st.markdown("---")

# Sidebar
st.sidebar.header("📁 Upload Input File")
st.sidebar.markdown("Upload the **final_model_input.csv** file generated from Phase 2")

uploaded_file = st.sidebar.file_uploader("Choose CSV file", type=['csv'])

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Model Settings")
test_size = st.sidebar.slider("Test Set Size (%)", 10, 40, 20) / 100
n_estimators = st.sidebar.slider("Number of Trees", 50, 300, 100, step=50)
max_depth = st.sidebar.slider("Max Depth", 3, 10, 5)
learning_rate = st.sidebar.selectbox("Learning Rate", [0.01, 0.05, 0.1, 0.2], index=2)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 About This App")
st.sidebar.info("""
This application trains an XGBoost model to predict SARS-CoV-2 mutation fitness scores.

**Pipeline:**
1. Upload feature data
2. Train model
3. Download predictions
4. View performance graphs
""")

# Main content
if uploaded_file is not None:
    # Save uploaded file temporarily
    try:
        # Read the uploaded file
        df = pd.read_csv(uploaded_file)
        
        # Save to temporary file for the functions to use
        temp_file = "temp_input.csv"
        df.to_csv(temp_file, index=False)
        
        st.success("✅ File uploaded successfully!")
        
        # Display data info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Mutations", len(df))
        with col2:
            feature_cols = [col for col in df.columns if col.startswith('embed_')]
            st.metric("Feature Columns", len(feature_cols))
        with col3:
            st.metric("Target Variable", "fitness_score")
        
        st.markdown("---")
        
        # Show sample data
        with st.expander("📋 View Sample Data (First 10 rows)"):
            st.dataframe(df.head(10))
        
        st.markdown("---")
        
        # Train model button
        if st.button("🚀 Train Model & Generate Predictions", type="primary"):
            with st.spinner("Training model... Please wait..."):
                
                try:
                    # 1. Load and prepare data using the imported function
                    X, y, mutation_ids = load_and_prepare_data(temp_file)
                    
                    # 2. Split data
                    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
                        X, y, mutation_ids, 
                        test_size=test_size, 
                        random_state=42
                    )
                    
                    # 3. Train model using the imported function
                    model = train_model(
                        X_train, y_train, 
                        n_estimators=n_estimators,
                        learning_rate=learning_rate,
                        max_depth=max_depth
                    )
                    
                    # 4. Make predictions
                    y_pred = model.predict(X_test)
                    
                    # 5. Evaluate model using the imported function
                    spearman_corr, p_value = evaluate_model(y_test, y_pred)
                    
                    # 6. Create ranked results using the imported function
                    results_df = create_ranked_results(ids_test, y_test, y_pred)
                    
                    st.success("✅ Model training complete!")
                    
                    # Display metrics
                    st.markdown("## 📊 Model Performance")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Spearman Correlation (ρ)", f"{spearman_corr:.4f}")
                    with col2:
                        st.metric("P-value", f"{p_value:.2e}")
                    with col3:
                        if spearman_corr > 0.6:
                            st.metric("Performance", "Strong ✅")
                        elif spearman_corr > 0.4:
                            st.metric("Performance", "Moderate ⚠️")
                        else:
                            st.metric("Performance", "Weak ❌")
                    
                    st.markdown("---")
                    
                    # Graphs
                    st.markdown("## 📈 Visualization")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("### Predicted vs Actual Scores")
                        fig1, ax1 = plt.subplots(figsize=(8, 6))
                        ax1.scatter(y_test, y_pred, alpha=0.6, s=30, color='steelblue')
                        
                        # Add diagonal line
                        min_val = min(y_test.min(), y_pred.min())
                        max_val = max(y_test.max(), y_pred.max())
                        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', 
                                linewidth=2, label='Perfect Prediction')
                        
                        ax1.set_xlabel('Actual Fitness Score', fontsize=12)
                        ax1.set_ylabel('Predicted Fitness Score', fontsize=12)
                        ax1.set_title(f'Spearman ρ = {spearman_corr:.4f}', fontsize=14, fontweight='bold')
                        ax1.legend()
                        ax1.grid(True, alpha=0.3)
                        st.pyplot(fig1)
                    
                    with col2:
                        st.markdown("### Prediction Error Distribution")
                        fig2, ax2 = plt.subplots(figsize=(8, 6))
                        residuals = y_test.values - y_pred
                        ax2.hist(residuals, bins=30, color='coral', edgecolor='black', alpha=0.7)
                        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
                        ax2.set_xlabel('Prediction Error (Actual - Predicted)', fontsize=12)
                        ax2.set_ylabel('Frequency', fontsize=12)
                        ax2.set_title('Residual Distribution', fontsize=14, fontweight='bold')
                        ax2.legend()
                        ax2.grid(True, alpha=0.3, axis='y')
                        st.pyplot(fig2)
                    
                    st.markdown("---")
                    
                    # Additional visualization - Score distribution
                    st.markdown("### 📊 Score Distribution Comparison")
                    fig3, (ax3, ax4) = plt.subplots(1, 2, figsize=(16, 5))
                    
                    ax3.hist(y_test, bins=30, color='green', alpha=0.7, edgecolor='black', label='Actual')
                    ax3.set_xlabel('Fitness Score', fontsize=12)
                    ax3.set_ylabel('Frequency', fontsize=12)
                    ax3.set_title('Actual Score Distribution', fontsize=14, fontweight='bold')
                    ax3.legend()
                    ax3.grid(True, alpha=0.3, axis='y')
                    
                    ax4.hist(y_pred, bins=30, color='purple', alpha=0.7, edgecolor='black', label='Predicted')
                    ax4.set_xlabel('Fitness Score', fontsize=12)
                    ax4.set_ylabel('Frequency', fontsize=12)
                    ax4.set_title('Predicted Score Distribution', fontsize=14, fontweight='bold')
                    ax4.legend()
                    ax4.grid(True, alpha=0.3, axis='y')
                    
                    st.pyplot(fig3)
                    
                    st.markdown("---")
                    
                    # Top predictions
                    st.markdown("## 🏆 Top Predictions")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("### Top 10 High-Fitness Mutations")
                        st.dataframe(results_df.head(10), use_container_width=True)
                    
                    with col2:
                        st.markdown("### Top 10 Low-Fitness Mutations")
                        st.dataframe(results_df.tail(10), use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Download section
                    st.markdown("## 💾 Download Results")
                    
                    # Convert dataframe to CSV
                    csv_buffer = io.StringIO()
                    results_df.to_csv(csv_buffer, index=False)
                    csv_data = csv_buffer.getvalue()
                    
                    col1, col2 = st.columns([1, 2])
                    with col1:
                        st.download_button(
                            label="📥 Download model_rankings_output.csv",
                            data=csv_data,
                            file_name="model_rankings_output.csv",
                            mime="text/csv",
                            type="primary"
                        )
                    with col2:
                        st.success("✅ Click the button to download your results!")
                    
                    # Full results table
                    with st.expander("📋 View All Predictions"):
                        st.dataframe(results_df, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ Error during model training: {str(e)}")
                    st.info("Please check that your data file has the correct format with 'mutation', 'fitness_score', and 'embed_' columns.")
        
    except Exception as e:
        st.error(f"❌ Error loading file: {str(e)}")
        st.info("Please make sure you uploaded the correct CSV file.")

else:
    # Instructions when no file is uploaded
    st.info("👆 Please upload the **final_model_input.csv** file from the sidebar to begin.")
    
    st.markdown("## 📖 How to Use This App")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### Step 1: Prepare Data
        - Run `1_data_curation.py`
        - Run `2_feature_engineering.py`
        - This generates `final_model_input.csv`
        """)
    
    with col2:
        st.markdown("""
        ### Step 2: Upload & Train
        - Upload `final_model_input.csv`
        - Adjust model settings in sidebar
        - Click "Train Model"
        """)
    
    with col3:
        st.markdown("""
        ### Step 3: Download Results
        - View performance metrics
        - Analyze visualizations
        - Download predictions CSV
        """)
    
    st.markdown("---")
    
    st.markdown("## 🧬 About This Project")
    st.markdown("""
    This application uses **machine learning** to predict the fitness scores of SARS-CoV-2 RBD mutations.
    
    **Key Components:**
    - **Data Source:** Deep Mutational Scanning data from Starr et al.
    - **Features:** ESM-2 protein language model embeddings (650M parameters)
    - **Model:** XGBoost Regressor
    - **Evaluation:** Spearman rank correlation
    
    **Expected Input File:** `final_model_input.csv` containing:
    - `mutation`: Mutation identifier (e.g., N501Y)
    - `fitness_score`: Target variable to predict
    - `embed_0` to `embed_1279`: ESM-2 embedding features (1280 total)
    """)
    
    st.markdown("---")
    
    # Project workflow diagram
    st.markdown("## 🔄 Project Pipeline")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        #### Phase 1: Data Curation
        - Load mutation data
        - Clean missing values
        - Normalize binding/expression scores
        """)
    
    with col2:
        st.markdown("""
        #### Phase 2: Feature Engineering
        - Apply mutations to wild-type sequence
        - Generate ESM-2 embeddings
        - Create feature matrix
        """)
    
    with col3:
        st.markdown("""
        #### Phase 3: Model Training
        - Train XGBoost regressor
        - Evaluate on test set
        - Rank mutations by predicted fitness
        """)
