import pandas as pd
import numpy as np
from io import StringIO
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib


df = pd.read_csv('data.csv')

# # 2. Preprocessing Functions
# def clean_numeric_range(value):
#     """
#     Converts string ranges like '1000 - 4000' to the average (2500).
#     Converts '95%+' to 95.0.
#     Handles 'N/A' by returning -1.
#     """
#     value = str(value).strip()
    
#     if value in ['N/A', 'nan', 'N/A (Rank based)', 'Strictly entrance based']:
#         return -1.0 # Sentinel value for "Not Applicable"
        
#     # Remove characters that aren't numbers or range separators
#     clean_val = value.replace('%', '').replace('+', '').replace(',', '').split('(')[0]
    
#     try:
#         if '-' in clean_val:
#             low, high = map(float, clean_val.split('-'))
#             return (low + high) / 2
#         else:
#             return float(clean_val)
#     except ValueError:
#         return -1.0

# # Apply cleaning
# df['Cleaned_12th'] = df['Avg_Class_12_Cutoff_Percent(CSE/Core)'].apply(clean_numeric_range)
# df['Cleaned_JEE'] = df['Avg_JEE_Mains_Rank_Cutoff(CSE/Core)'].apply(clean_numeric_range)

# # Encoders for categorical data
# le_state = LabelEncoder()
# df['State_Code'] = le_state.fit_transform(df['State'])

# le_mode = LabelEncoder()
# df['Mode_Code'] = le_mode.fit_transform(df['Admission_Mode'])

# # 3. Feature Selection
# # We use the cleaned numerical columns and encoded categorical columns
# X = df[['State_Code', 'Mode_Code', 'Cleaned_12th', 'Cleaned_JEE']]
# y = df['College_Name']

# # 4. Model Training
# # We use the whole dataset for training because the dataset is small (100 rows) 
# # and we want the model to memorize the rules for these specific colleges.
# model = RandomForestClassifier(n_estimators=100, random_state=42)
# model.fit(X, y)

# print("Model trained successfully!")

# # 5. Prediction Function
# def predict_college(state, admission_mode_keyword, marks_12th, jee_rank):
#     """
#     Wrapper to preprocess user input and predict.
#     """
#     # Handle State
#     try:
#         state_code = le_state.transform([state])[0]
#     except ValueError:
#         # Default to most common state or handle error. Here we pick 0 just to run.
#         print(f"Warning: State '{state}' not found in training data.")
#         state_code = 0 

#     # Handle Admission Mode (Simple keyword matching)
#     # Since user input won't match exact DB strings, we find the closest match or use 0
#     try:
#         # Find the admission mode string that contains the user keyword
#         match = next((m for m in le_mode.classes_ if admission_mode_keyword.lower() in m.lower()), le_mode.classes_[0])
#         mode_code = le_mode.transform([match])[0]
#     except:
#         mode_code = 0

#     # Handle Marks/Rank
#     # If user says 'N/A' or None, we use -1
#     p_12th = marks_12th if marks_12th is not None else -1
#     p_jee = jee_rank if jee_rank is not None else -1

#     # Predict
#     input_vector = pd.DataFrame([[state_code, mode_code, p_12th, p_jee]], 
#                                 columns=['State_Code', 'Mode_Code', 'Cleaned_12th', 'Cleaned_JEE'])
    
#     prediction = model.predict(input_vector)
#     probs = model.predict_proba(input_vector)
    
#     # Get top 3 predictions with probabilities
#     top_3_idx = np.argsort(probs[0])[-3:][::-1]
#     top_3_colleges = model.classes_[top_3_idx]
    
#     return prediction[0], top_3_colleges

# # --- Example Usage ---
# print("\n--- Prediction Examples ---")

# # Case 1: High Board Marks in Punjab
# pred, top3 = predict_college(state="Punjab", admission_mode_keyword="Boards", marks_12th=96.0, jee_rank=None)
# print(f"User: Punjab, 96% Boards -> Prediction: {pred}")

# # Case 2: Average JEE Rank in Uttar Pradesh
# pred, top3 = predict_college(state="Uttar Pradesh", admission_mode_keyword="JEE", marks_12th=None, jee_rank=80000)
# print(f"User: UP, 80k Rank -> Prediction: {pred}")

# # Case 3: Excellent JEE Rank in Telangana
# pred, top3 = predict_college(state="Telangana", admission_mode_keyword="JEE", marks_12th=None, jee_rank=2500)
# print(f"User: Telangana, 2.5k Rank -> Prediction: {pred}")



import pandas as pd
import numpy as np
from io import StringIO
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib  # Standard library for saving ML models


# 2. Clean Data
def clean_numeric_range(value):
    value = str(value).strip()
    if value in ['N/A', 'nan', 'N/A (Rank based)', 'Strictly entrance based']:
        return -1.0
    clean_val = value.replace('%', '').replace('+', '').replace(',', '').split('(')[0]
    try:
        if '-' in clean_val:
            low, high = map(float, clean_val.split('-'))
            return (low + high) / 2
        else:
            return float(clean_val)
    except ValueError:
        return -1.0

df['Cleaned_12th'] = df['Avg_Class_12_Cutoff_Percent(CSE/Core)'].apply(clean_numeric_range)
df['Cleaned_JEE'] = df['Avg_JEE_Mains_Rank_Cutoff(CSE/Core)'].apply(clean_numeric_range)

# 3. Encode Categorical Data
le_state = LabelEncoder()
df['State_Code'] = le_state.fit_transform(df['State'])

le_mode = LabelEncoder()
df['Mode_Code'] = le_mode.fit_transform(df['Admission_Mode'])

# 4. Train Model
X = df[['State_Code', 'Mode_Code', 'Cleaned_12th', 'Cleaned_JEE']]
y = df['College_Name']

# Note: Random Forest usually doesn't require a Scaler. 
# If you were using SVM or Neural Networks, you would include a StandardScaler here.
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 5. Save EVERYTHING (The Model + Encoders)
# We save a dictionary so we only have one file to manage.
artifacts = {
    "model": model,
    "le_state": le_state,
    "le_mode": le_mode,
    # "scaler": scaler  <-- If we had used a scaler, we would save it here.
}

filename = "college_model_artifacts.joblib"
joblib.dump(artifacts, filename)

print(f"Success! Model and Encoders saved to {filename}")