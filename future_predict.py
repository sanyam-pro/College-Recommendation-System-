import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib
import re

# --- Configuration ---
CSV_FILE = 'yeardata.csv'
MODEL_ARTIFACTS_FILE = 'cutoff_model_artifacts.joblib'
# We will use the 3 previous years to predict the next year
N_LAG_FEATURES = 3 

def clean_year_col(col):
    """Cleans column names like '2025(Proj)' to '2025'."""
    match = re.search(r'(\d{4})', str(col))
    return int(match.group(1)) if match else None

def load_and_transform_data(filepath):
    """
    Loads the wide-format CSV and transforms it into a long-format
    DataFrame suitable for ML.
    """
    df = pd.read_csv(filepath)
    
    # Identify categorical and year columns
    categorical_cols = ['College_Name', 'State', 'Admission_Mode']
    
    # Clean year columns
    year_cols = [col for col in df.columns if re.search(r'^\d{4}', str(col))]
    cleaned_year_map = {col: clean_year_col(col) for col in year_cols}
    df.rename(columns=cleaned_year_map, inplace=True)
    
    int_year_cols = sorted([col for col in df.columns if isinstance(col, int)])

    # Melt the DataFrame from wide to long
    df_long = df.melt(
        id_vars=categorical_cols,
        value_vars=int_year_cols,
        var_name='Year',
        value_name='Cutoff'
    )
    
    # Ensure data is sorted for lag feature creation
    df_long.sort_values(by=['College_Name', 'Year'], inplace=True)
    
    return df_long, int_year_cols

def create_features_and_target(df, n_lags):
    """
    Creates lag features and encodes categorical data.
    """
    # --- Encode Categorical Features ---
    encoders = {}
    for col in ['College_Name', 'State', 'Admission_Mode']:
        le = LabelEncoder()
        df[f"{col}_Code"] = le.fit_transform(df[col])
        encoders[f"le_{col}"] = le
        
    # --- Create Lag Features ---
    # We group by college so lags don't "bleed over" from one college to the next
    for i in range(1, n_lags + 1):
        df[f'Cutoff_Lag_{i}'] = df.groupby('College_Name')['Cutoff'].shift(i)
        
    # Drop rows with NaN values (i.e., the first N years for each college)
    df.dropna(inplace=True)
    
    # --- Define Features (X) and Target (y) ---
    feature_cols = (
        ['College_Name_Code', 'State_Code', 'Admission_Mode_Code', 'Year'] + 
        [f'Cutoff_Lag_{i}' for i in range(1, n_lags + 1)]
    )
    
    X = df[feature_cols]
    y = df['Cutoff']
    
    return X, y, encoders, feature_cols

def train_model():
    """Main training pipeline."""
    
    print(f"Loading and transforming data from {CSV_FILE}...")
    df_long, year_cols = load_and_transform_data(CSV_FILE)
    
    print(f"Creating features with {N_LAG_FEATURES} lags...")
    X, y, encoders, feature_cols = create_features_and_target(df_long, N_LAG_FEATURES)
    
    if X.empty:
        print("Error: No data left after creating lag features. Check N_LAG_FEATURES and data.")
        return

    # --- Train/Test Split ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training RandomForestRegressor on {len(X_train)} samples...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # --- Evaluate Model ---
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"Model evaluation (RMSE): {rmse:.4f}")
    
    # --- Save Artifacts ---
    artifacts = {
        'model': model,
        'encoders': encoders,
        'n_lags': N_LAG_FEATURES,
        'feature_cols': feature_cols,
        'original_year_cols': year_cols # Save original years for context
    }
    
    joblib.dump(artifacts, MODEL_ARTIFACTS_FILE)
    print(f"Successfully trained and saved all artifacts to {MODEL_ARTIFACTS_FILE}")

if __name__ == "__main__":
    train_model()