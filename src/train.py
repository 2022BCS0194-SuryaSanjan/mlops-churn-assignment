import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
f1_score,
roc_auc_score,
precision_score,
recall_score
)

print("Loading dataset")

df = pd.read_csv("C:\\Users\\asus\\Documents\\python\\MlOps_Assignment\\data\\telco.csv")

##########################
# Ticket Simulation
##########################

np.random.seed(42)

df['ticket_7d'] = np.random.randint(0,5,len(df))

df['ticket_30d'] = np.random.randint(0,10,len(df))

df['ticket_90d'] = np.random.randint(0,20,len(df))

df['sentiment'] = np.random.uniform(-1,1,len(df))

df['charge_change'] = np.random.uniform(-15,15,len(df))

df['days_between_tickets'] = np.random.randint(1,90,len(df))

df['billing_tickets'] = np.random.randint(0,6,len(df))

df['technical_tickets'] = np.random.randint(0,6,len(df))

##########################
# Cleaning
##########################

df['TotalCharges'] = pd.to_numeric(
df['TotalCharges'],
errors='coerce'
)

df = df.dropna()

##########################
# Encoding
##########################

cat_cols = [

'Contract',
'InternetService',
'PaymentMethod'

]

encoders = {}

for col in cat_cols:

    le = LabelEncoder()

    df[col] = le.fit_transform(df[col])

    encoders[col] = le

df['Churn'] = df['Churn'].map({

'Yes':1,
'No':0

})

##########################
# Features
##########################

features = [

'ticket_7d',
'ticket_30d',
'ticket_90d',
'sentiment',
'charge_change',
'days_between_tickets',
'billing_tickets',
'technical_tickets',
'MonthlyCharges',
'tenure',
'Contract'

]

X = df[features]

y = df['Churn']

##########################
# Split
##########################

X_train,X_test,y_train,y_test = train_test_split(

X,
y,

test_size=0.2,

random_state=42,

stratify=y

)

##########################
# Scaling
##########################

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

##########################
# Train model
##########################

model = RandomForestClassifier(

n_estimators=300,
max_depth=12,
random_state=42

)

model.fit(X_train,y_train)

##########################
# Evaluation
##########################

pred = model.predict(X_test)

prob = model.predict_proba(X_test)[:,1]

print("F1:",
f1_score(y_test,pred))

print("ROC:",
roc_auc_score(y_test,prob))

print("Precision:",
precision_score(y_test,pred))

print("Recall:",
recall_score(y_test,pred))

##########################
# Save artifacts
##########################

os.makedirs("../models",exist_ok=True)

joblib.dump(

model,

"../models/model.joblib"

)

joblib.dump(

scaler,

"../models/scaler.joblib"

)

joblib.dump(

encoders,

"../models/encoders.joblib"

)

joblib.dump(

features,

"../models/features.joblib"

)

print("Training complete")