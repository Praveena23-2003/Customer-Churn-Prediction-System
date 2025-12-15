# train_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import joblib
import warnings

# Ignore version and future warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

print("📥 Loading dataset...")

# Step 1: Load dataset safely
try:
    df = pd.read_csv("Telco-Customer-Churn.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    print(f"✅ Dataset loaded successfully with {len(df)} rows and {len(df.columns)} columns.")
except FileNotFoundError:
    print("❌ Dataset not found! Please make sure 'Telco-Customer-Churn.csv' is in the same folder.")
    exit()

print("\n🧹 Cleaning and preprocessing data...")

# Step 2: Encode categorical columns using LabelEncoder
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    if col != 'customerID':
        df[col] = le.fit_transform(df[col])

# Step 3: Split features and target
X = df.drop(['customerID', 'Churn'], axis=1)
y = df['Churn']

# Step 4: Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print("✅ Data split into training and testing sets.")

# Step 5: Standardize numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("✅ Features standardized successfully.")

# Step 6: Train Random Forest model
print("\n⚙️ Training Random Forest model (please wait)...")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)
model.fit(X_train, y_train)
print("✅ Model training complete!")

# Step 7: Predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]  # churn probabilities

# Step 8: Evaluate model performance
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n📊 Model Evaluation Results:")
print(classification_report(y_test, y_pred))
print(f"🎯 Accuracy: {acc:.3f} | Precision: {prec:.3f} | Recall: {rec:.3f} | F1-Score: {f1:.3f}")

# Step 9: Save model artifacts for Streamlit app
joblib.dump(model, "churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns.tolist(), "feature_names.pkl")  # save feature names

# Step 10: Save evaluation metrics
metrics = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1}
joblib.dump(metrics, "metrics.pkl")

# Step 11: Save test data + predictions for visualization (Confusion Matrix, ROC Curve)
joblib.dump((y_test, y_pred, y_proba), "metrics_data.pkl")

print("\n💾 Model, scaler, feature names, and metrics data saved successfully!")
print("🎉 Training process completed — ready to use in your Streamlit app.")
