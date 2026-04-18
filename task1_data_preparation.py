"""
Task 1: Data Preparation
------------------------
Load and preprocess the dataset, addressing missing values,
and encoding categorical variables for machine learning readiness.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

# ── Load Dataset ──────────────────────────────────────────────────────────────
print("=" * 60)
print("TASK 1: DATA PREPARATION")
print("=" * 60)

df = pd.read_excel("Telco_Customer_Churn_Dataset.xlsx")
print(f"\n✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ── Initial Exploration ───────────────────────────────────────────────────────
print("\n📊 Dataset Info:")
print(df.dtypes)
print(f"\n📊 Missing Values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\n📊 Churn Distribution:\n{df['Churn'].value_counts()}")

# ── Handle Missing Values ─────────────────────────────────────────────────────
# TotalCharges has 11 missing values — fill with median
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
median_total = df['TotalCharges'].median()
df['TotalCharges'] = df['TotalCharges'].fillna(median_total)
print(f"\n✅ Filled 11 missing TotalCharges with median: {median_total:.2f}")

# ── Drop Irrelevant Columns ───────────────────────────────────────────────────
df.drop(columns=['customerID'], inplace=True)
print("✅ Dropped 'customerID' column (not useful for ML)")

# ── Encode Target Variable ────────────────────────────────────────────────────
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
print("✅ Encoded 'Churn' → Yes=1, No=0")

# ── Encode Binary Categorical Columns ────────────────────────────────────────
binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
for col in binary_cols:
    unique_vals = df[col].unique()
    df[col] = LabelEncoder().fit_transform(df[col])
    print(f"✅ Label Encoded '{col}': {unique_vals} → [0, 1]")

# ── One-Hot Encode Multi-Class Categorical Columns ────────────────────────────
multi_cols = [
    'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'
]
df = pd.get_dummies(df, columns=multi_cols, drop_first=True)
print(f"✅ One-Hot Encoded {len(multi_cols)} multi-class columns")

# ── Save Preprocessed Data ───────────────────────────────────────────────────
df.to_csv("preprocessed_data.csv", index=False)
print(f"\n✅ Preprocessed dataset saved → preprocessed_data.csv")
print(f"📊 Final shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"📊 Columns:\n{list(df.columns)}")
print("\n✅ Task 1 Complete!")
