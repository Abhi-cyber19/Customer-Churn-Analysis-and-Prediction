"""
Task 2: Split Data for Training and Testing
--------------------------------------------
Divide the data into training (80%) and testing (20%) sets
for model training and evaluation, ensuring a representative split.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

print("=" * 60)
print("TASK 2: SPLIT DATA FOR TRAINING AND TESTING")
print("=" * 60)

# ── Load Preprocessed Data ────────────────────────────────────────────────────
df = pd.read_csv("preprocessed_data.csv")
print(f"\n✅ Loaded preprocessed data: {df.shape}")

# ── Separate Features and Target ─────────────────────────────────────────────
X = df.drop(columns=['Churn'])
y = df['Churn']
print(f"📊 Features (X): {X.shape}")
print(f"📊 Target  (y): {y.shape}")
print(f"📊 Churn distribution: {dict(y.value_counts())}")

# ── Train-Test Split (80/20) ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y          # preserves churn ratio in both splits
)

print(f"\n✅ Split: 80% Train / 20% Test (stratified)")
print(f"   Training set   : {X_train.shape[0]} samples")
print(f"   Testing set    : {X_test.shape[0]} samples")
print(f"   Train churn %  : {y_train.mean()*100:.1f}%")
print(f"   Test  churn %  : {y_test.mean()*100:.1f}%")

# ── Save Splits ───────────────────────────────────────────────────────────────
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("\n✅ Saved: X_train.csv, X_test.csv, y_train.csv, y_test.csv")
print("✅ Task 2 Complete!")
