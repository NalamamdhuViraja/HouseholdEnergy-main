from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import pickle
import os
from io import BytesIO
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

app = FastAPI(title="Energy Prediction API")

# Allow requests from any frontend (like Streamlit)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "energy_model.pkl"
df_global = None  # Store data temporarily

# ----------------------------- LOGIN -----------------------------
@app.post("/login")
def login(username: str = Form(...), password: str = Form(...)):
    if username == "Sravani" and password == "2629":
        return {"message": "✅ Login successful!"}
    raise HTTPException(status_code=401, detail="❌ Invalid credentials")

# ----------------------------- UPLOAD CSV -----------------------------
@app.post("/upload-csv/")
async def upload_csv(file: UploadFile = File(...)):
    global df_global
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files allowed.")

    content = await file.read()
    df = pd.read_csv(BytesIO(content), parse_dates=[['Date', 'Time']])
    df.set_index('Date_Time', inplace=True)
    df['hour'] = df.index.hour
    df_global = df.copy()

    return {
        "message": "📁 CSV uploaded and processed",
        "columns": df.columns.tolist(),
        "rows": df.shape[0]
    }

# ----------------------------- TRAIN MODEL -----------------------------
@app.post("/train-model/")
def train_model():
    global df_global
    if df_global is None:
        raise HTTPException(status_code=400, detail="Please upload data first.")

    df = df_global.copy()
    # Remove outliers
    q_low = df['Global_active_power'].quantile(0.01)
    q_hi = df['Global_active_power'].quantile(0.99)
    df = df[(df['Global_active_power'] > q_low) & (df['Global_active_power'] < q_hi)]

    target = 'Global_active_power'
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    return {
        "message": "✅ Model trained",
        "mse": round(mse, 4),
        "r2_score": round(r2, 4),
        "accuracy_percent": round(r2 * 100, 2)
    }

# ----------------------------- PREDICT -----------------------------
class PredictRequest(BaseModel):
    Global_reactive_power: float
    Voltage: float
    Global_intensity: float
    Sub_metering_1: int
    Sub_metering_2: int
    Sub_metering_3: int
    hour: int

@app.post("/predict/")
def predict(data: PredictRequest):
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=400, detail="Model not trained yet.")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    input_df = pd.DataFrame([data.dict()])
    prediction = model.predict(input_df)[0]

    return {"predicted_Global_active_power": round(prediction, 3)}


