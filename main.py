# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# from fastapi.middleware.cors import CORSMiddleware
# import joblib
# import pandas as pd
# import numpy as np
# import re
# from typing import List

# # --- Configuration ---
# COLLEGE_ARTIFACTS_FILE = "college_model_artifacts.joblib"
# CUTOFF_ARTIFACTS_FILE = 'cutoff_model_artifacts.joblib'
# CUTOFF_DATA_FILE = 'yeardata.csv'

# # --- App and CORS Setup ---
# app = FastAPI()
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # Allows all origins
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # --- Global variables for loaded models & data ---
# model_college = None
# le_state_college = None
# le_mode_college = None

# model_cutoff = None
# encoders_cutoff = None
# n_lags = None
# feature_cols = None
# le_college_cutoff = None
# le_state_cutoff = None
# le_mode_cutoff = None
# cutoff_history_df = None
# latest_known_year = None

# # --- Helper function to load and clean CSV ---
# def load_historical_data(filepath):
#     """Loads and cleans the historical cutoff CSV."""
#     try:
#         df = pd.read_csv(filepath)
        
#         # Clean year columns (e.g., '2025(Proj)' -> 2025)
#         def clean_year_col(col):
#             match = re.search(r'(\d{4})', str(col))
#             return int(match.group(1)) if match else col
            
#         df.rename(columns=clean_year_col, inplace=True)
        
#         # Get all integer columns (years)
#         int_year_cols = sorted([col for col in df.columns if isinstance(col, int)])
        
#         if not int_year_cols:
#             print("Warning: No year columns found in CSV. Cutoff predictor will fail.")
#             return None, None
            
#         # Set index for easy lookup
#         df.set_index('College_Name', inplace=True)
#         return df, max(int_year_cols)
        
#     except Exception as e:
#         print(f"Error loading historical data from {filepath}: {e}")
#         return None, None

# # --- Startup: Load all models and data ---
# @app.on_event("startup")
# def load_models():
#     global model_college, le_state_college, le_mode_college
#     global model_cutoff, encoders_cutoff, n_lags, feature_cols
#     global le_college_cutoff, le_state_cutoff, le_mode_cutoff
#     global cutoff_history_df, latest_known_year

#     # --- Load Model 1: College Predictor ---
#     try:
#         artifacts_college = joblib.load(COLLEGE_ARTIFACTS_FILE)
#         model_college = artifacts_college["model"]
#         le_state_college = artifacts_college["le_state"]
#         le_mode_college = artifacts_college["le_mode"]
#         print("College Predictor model loaded successfully!")
#     except Exception as e:
#         print(f"Warning: Could not load '{COLLEGE_ARTIFACTS_FILE}'. College predictor will be offline. Error: {e}")

#     # --- Load Model 2: Cutoff Predictor ---
#     try:
#         artifacts_cutoff = joblib.load(CUTOFF_ARTIFACTS_FILE)
#         model_cutoff = artifacts_cutoff['model']
#         encoders_cutoff = artifacts_cutoff['encoders']
#         n_lags = artifacts_cutoff['n_lags']
#         feature_cols = artifacts_cutoff['feature_cols']
        
#         le_college_cutoff = encoders_cutoff['le_College_Name']
#         le_state_cutoff = encoders_cutoff['le_State']
#         le_mode_cutoff = encoders_cutoff['le_Admission_Mode']
        
#         print(f"Cutoff Predictor model loaded! Expecting {n_lags} lag features.")
        
#         # --- Load historical data for Model 2 ---
#         cutoff_history_df, latest_known_year = load_historical_data(CUTOFF_DATA_FILE)
#         if cutoff_history_df is not None:
#             print(f"Historical cutoff data loaded. Latest known year: {latest_known_year}")
#         else:
#             print(f"Warning: Could not load '{CUTOFF_DATA_FILE}'. Cutoff predictor will be offline.")

#     except Exception as e:
#         print(f"Warning: Could not load '{CUTOFF_ARTIFACTS_FILE}'. Cutoff predictor will be offline. Error: {e}")


# # --- API Schemas (Pydantic Models) ---

# # Schema for College Predictor
# class CollegeRequest(BaseModel):
#     state: str
#     admission_mode: str
#     marks_12th: float | None = None
#     jee_rank: float | None = None

# # NEW Schema for Cutoff Predictor
# class CutoffRequest(BaseModel):
#     college_name: str
#     admission_mode: str # User can specify (e.g., 'JEE Percentile')
#     start_year: int
#     end_year: int

# class PredictionResponse(BaseModel):
#     year: int
#     cutoff: float

# # --- === Endpoints for College Predictor (Model 1) === ---

# @app.get("/states")
# def get_states():
#     if not model_college:
#         raise HTTPException(status_code=500, detail="College Predictor model is not loaded.")
#     return {"states": list(le_state_college.classes_)}

# @app.post("/predict")
# def predict_college(data: CollegeRequest):
#     if not model_college:
#         raise HTTPException(status_code=500, detail="College Predictor model is not loaded.")
#     # ... (rest of the /predict logic is unchanged) ...
#     try:
#         clean_state = data.state.strip()
#         state_code = le_state_college.transform([clean_state])[0]
#     except ValueError:
#         state_code = 0 
    
#     user_mode = data.admission_mode.lower()
#     matched_mode_str = le_mode_college.classes_[0]
#     for known_mode in le_mode_college.classes_:
#         if user_mode in known_mode.lower():
#             matched_mode_str = known_mode
#             break
#     mode_code = le_mode_college.transform([matched_mode_str])[0]

#     val_12th = data.marks_12th if data.marks_12th is not None else -1.0
#     val_jee = data.jee_rank if data.jee_rank is not None else -1.0

#     input_df = pd.DataFrame([[state_code, mode_code, val_12th, val_jee]], 
#                             columns=['State_Code', 'Mode_Code', 'Cleaned_12th', 'Cleaned_JEE'])
#     try:
#         prediction = model_college.predict(input_df)[0]
#         probs = model_college.predict_proba(input_df)[0]
#         top_3_indices = np.argsort(probs)[-3:][::-1]
#         top_3_colleges = model_college.classes_[top_3_indices].tolist()
#         return {
#             "predicted_college": prediction,
#             "top_3_alternatives": top_3_colleges
#         }
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# # --- === Endpoints for Cutoff Predictor (Model 2) (REVISED) === ---

# @app.get("/init-data")
# def get_initialization_data():
#     """Provides the frontend with data for Cutoff Predictor dropdowns."""
#     if not model_cutoff or cutoff_history_df is None:
#         raise HTTPException(status_code=500, detail="Cutoff Predictor service is not ready.")
    
#     # We use the colleges from the CSV, as it's the source of truth
#     return {
#         "colleges": list(cutoff_history_df.index),
#         "states": list(le_state_cutoff.classes_),
#         "modes": list(le_mode_cutoff.classes_),
#     }

# @app.post("/predict-cutoff", response_model=list[PredictionResponse])
# def predict_future_cutoffs(request: CutoffRequest):
#     """Predicts future cutoffs by automatically finding historical data."""
    
#     if not model_cutoff or cutoff_history_df is None or latest_known_year is None or n_lags is None:
#         raise HTTPException(status_code=500, detail="Cutoff Predictor service is not initialized.")

#     if request.start_year > request.end_year:
#         raise HTTPException(status_code=422, detail="Start year must be less than or equal to end year.")

#     # 1. Find the college in the historical data
#     try:
#         college_data = cutoff_history_df.loc[request.college_name]
#     except KeyError:
#         raise HTTPException(status_code=404, detail=f"College '{request.college_name}' not found in historical data.")

#     # 2. Get the N most recent cutoffs to start the prediction
#     try:
#         current_lags = []
#         for i in range(n_lags, 0, -1):
#             year_to_find = latest_known_year - i + 1
#             current_lags.append(college_data[year_to_find])
        
#         print(f"Found initial lags for {request.college_name}: {current_lags}")
    
#     except KeyError as e:
#         raise HTTPException(status_code=404, detail=f"Missing historical data for {request.college_name}. Cannot find year {e}.")
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Error processing historical data: {e}")

#     # 3. Encode categorical features
#     try:
#         college_code = le_college_cutoff.transform([request.college_name])[0]
#         # We get state from the data, not the user, as it's more reliable
#         state_from_data = college_data['State']
#         state_code = le_state_cutoff.transform([state_from_data])[0]
        
#         # We can use the user's requested mode, or the one from data
#         # Let's use the one from data to be safe
#         mode_from_data = college_data['Admission_Mode']
#         mode_code = le_mode_cutoff.transform([mode_from_data])[0]

#     except ValueError as e:
#         raise HTTPException(status_code=404, detail=f"Data for '{request.college_name}' not in model encoders. Error: {e}")

#     # 4. Run autoregressive prediction
#     predictions = []
    
#     # Loop from the *next* year up to the user's requested end_year
#     for predict_year in range(latest_known_year + 1, request.end_year + 1):
        
#         # Prepare feature vector
#         lag_values = current_lags[::-1] # Lag_1 is most recent
#         features = [college_code, state_code, mode_code, predict_year] + lag_values
        
#         df_input = pd.DataFrame([features], columns=feature_cols)

#         # Get prediction
#         prediction = model_cutoff.predict(df_input)[0]
#         prediction = round(prediction, 2)
        
#         # Only save the prediction if it's in the user's requested range
#         if predict_year >= request.start_year:
#             predictions.append({"year": predict_year, "cutoff": prediction})
        
#         # Update lags for next iteration
#         current_lags.pop(0)
#         current_lags.append(prediction)

#     return predictions

# if __name__ == "__main__":
#     import uvicorn
#     print("Starting FastAPI server on http://127.0.0.1:8000")
#     print("Serving endpoints for BOTH College and Cutoff predictors.")
#     uvicorn.run(app, host="127.0.0.1", port=8000)


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import numpy as np
import re
from typing import List

# --- Configuration ---
COLLEGE_ARTIFACTS_FILE = "college_model_artifacts.joblib"
CUTOFF_ARTIFACTS_FILE = 'cutoff_model_artifacts.joblib'
CUTOFF_DATA_FILE = 'yeardata.csv' 

# --- App and CORS Setup ---
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Global variables ---
model_college = None
le_state_college = None
le_mode_college = None

model_cutoff = None
encoders_cutoff = None
n_lags = None
feature_cols = None
le_college_cutoff = None
le_state_cutoff = None
le_mode_cutoff = None
cutoff_history_df = None
latest_known_year = None

# --- Helper function to load CSV ---
def load_historical_data(filepath):
    try:
        df = pd.read_csv(filepath)
        def clean_year_col(col):
            match = re.search(r'(\d{4})', str(col))
            return int(match.group(1)) if match else col
        df.rename(columns=clean_year_col, inplace=True)
        int_year_cols = sorted([col for col in df.columns if isinstance(col, int)])
        if not int_year_cols: return None, None
        df.set_index('College_Name', inplace=True)
        return df, max(int_year_cols)
    except Exception as e:
        print(f"Error loading historical data: {e}")
        return None, None

# --- Startup ---
@app.on_event("startup")
def load_models():
    global model_college, le_state_college, le_mode_college
    global model_cutoff, encoders_cutoff, n_lags, feature_cols
    global le_college_cutoff, le_state_cutoff, le_mode_cutoff
    global cutoff_history_df, latest_known_year

    # Load College Model
    try:
        artifacts = joblib.load(COLLEGE_ARTIFACTS_FILE)
        model_college = artifacts["model"]
        le_state_college = artifacts["le_state"]
        le_mode_college = artifacts["le_mode"]
        print("College Predictor loaded.")
    except: print("Warning: College Predictor failed to load.")

    # Load Cutoff Model
    try:
        artifacts = joblib.load(CUTOFF_ARTIFACTS_FILE)
        model_cutoff = artifacts['model']
        encoders_cutoff = artifacts['encoders']
        n_lags = artifacts['n_lags']
        feature_cols = artifacts['feature_cols']
        le_college_cutoff = encoders_cutoff['le_College_Name']
        le_state_cutoff = encoders_cutoff['le_State']
        le_mode_cutoff = encoders_cutoff['le_Admission_Mode']
        
        cutoff_history_df, latest_known_year = load_historical_data(CUTOFF_DATA_FILE)
        print(f"Cutoff Predictor loaded. Data valid up to {latest_known_year}.")
    except: print("Warning: Cutoff Predictor failed to load.")

# --- Schemas ---
class CollegeRequest(BaseModel):
    state: str
    admission_mode: str
    marks_12th: float | None = None
    jee_rank: float | None = None

class CutoffRequest(BaseModel):
    college_name: str
    admission_mode: str 
    start_year: int
    end_year: int

class Point(BaseModel):
    year: int
    cutoff: float

class CutoffGraphResponse(BaseModel):
    historical: List[Point]
    predicted: List[Point]

# --- Endpoints ---

@app.get("/states")
def get_states():
    if not model_college: raise HTTPException(500, "Model not loaded")
    return {"states": list(le_state_college.classes_)}

@app.get("/init-data")
def get_init_data():
    if not model_cutoff or cutoff_history_df is None: raise HTTPException(500, "Model not loaded")
    return {
        "colleges": list(cutoff_history_df.index),
        "modes": list(le_mode_cutoff.classes_),
    }

@app.post("/predict")
def predict_college(data: CollegeRequest):
    if not model_college: raise HTTPException(500, "Model not loaded")
    try:
        state_code = le_state_college.transform([data.state.strip()])[0]
    except: state_code = 0
    
    # Fuzzy match mode
    user_mode = data.admission_mode.lower()
    matched_mode = next((m for m in le_mode_college.classes_ if user_mode in m.lower()), le_mode_college.classes_[0])
    mode_code = le_mode_college.transform([matched_mode])[0]

    val_12th = data.marks_12th if data.marks_12th is not None else -1.0
    val_jee = data.jee_rank if data.jee_rank is not None else -1.0

    input_df = pd.DataFrame([[state_code, mode_code, val_12th, val_jee]], 
                            columns=['State_Code', 'Mode_Code', 'Cleaned_12th', 'Cleaned_JEE'])
    
    pred = model_college.predict(input_df)[0]
    probs = model_college.predict_proba(input_df)[0]
    top3 = model_college.classes_[np.argsort(probs)[-3:][::-1]].tolist()
    return {"predicted_college": pred, "top_3_alternatives": top3}

@app.post("/predict-cutoff", response_model=CutoffGraphResponse)
def predict_cutoff(request: CutoffRequest):
    if not model_cutoff or cutoff_history_df is None: raise HTTPException(500, "Model not initialized")
    if request.start_year > request.end_year: raise HTTPException(422, "Start year must be before end year")

    # 1. Get Historical Data
    try:
        college_data = cutoff_history_df.loc[request.college_name]
    except KeyError: raise HTTPException(404, "College not found")

    historical_points = []
    current_lags = []
    
    # Collect lags for prediction AND history for graph
    # We take the last 'n_lags' years (e.g. 2023, 2024, 2025)
    for i in range(n_lags, 0, -1):
        y = latest_known_year - i + 1
        val = college_data[y]
        current_lags.append(val)
        historical_points.append({"year": y, "cutoff": val})

    # 2. Prepare Encoders
    try:
        c_code = le_college_cutoff.transform([request.college_name])[0]
        s_code = le_state_cutoff.transform([college_data['State']])[0]
        m_code = le_mode_cutoff.transform([college_data['Admission_Mode']])[0]
    except: raise HTTPException(500, "Encoding error")

    # 3. Predict Future
    predictions = []
    for yr in range(latest_known_year + 1, request.end_year + 1):
        features = [c_code, s_code, m_code, yr] + current_lags[::-1]
        pred = model_cutoff.predict(pd.DataFrame([features], columns=feature_cols))[0]
        pred = round(pred, 2)
        
        if yr >= request.start_year:
            predictions.append({"year": yr, "cutoff": pred})
        
        current_lags.pop(0)
        current_lags.append(pred)

    return {"historical": historical_points, "predicted": predictions}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)