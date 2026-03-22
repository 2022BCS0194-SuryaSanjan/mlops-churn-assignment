from fastapi import FastAPI
import joblib
import numpy as np
import os

from .schema import Customer

app = FastAPI()

# Get the path to the models directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

model = joblib.load(os.path.join(MODELS_DIR, 'model.joblib'))

scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))

features = joblib.load(os.path.join(MODELS_DIR, 'features.joblib'))

@app.get("/")

def home():

    return {

    "message":"Churn model running"

    }

@app.get("/health")

def health():

    return {

    "status":"ok"

    }

@app.post("/predict")

def predict(data:Customer):

    values = np.array([[
data.ticket_7d,
data.ticket_30d,
data.ticket_90d,
data.sentiment,
data.charge_change,
data.days_between_tickets,
data.billing_tickets,
data.technical_tickets,
data.MonthlyCharges,
data.tenure,
data.Contract
]])

    values = scaler.transform(values)

    pred = model.predict(values)

    prob = model.predict_proba(values)

    return {

"prediction":
int(pred[0]),

"churn_probability":
float(prob[0][1])

}