"""
Task 3: Feature Selection
--------------------------
Identify and select relevant features influencing churn prediction,
such as contract type, monthly charges, and tenure.
Uses correlation analysis + feature importance from Random Forest.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

print("=" * 60)
print("TASK 3: FEATURE SELECTION")
print("=" * 60)

# ── Load Data ─────────────────────────────────────────────────────────────────
X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv").squeeze()

# ── Method 1: Correlation with Target ─────────────────────────────────────────
df_temp = X_train.copy()
df_temp['Churn'] = y_train.values
correlations = df_temp.corr()['Churn'].drop('Churn').abs().sort_values(ascending=False)
print("\n📊 Top 10 Features by Correlation with Churn:")
print(correlations.head(10).to_string())

# ── Method 2: Random Forest Feature Importance ────────────────────────────────
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
importances = pd.Series(rf.feature_importances_, index=X_train.columns)
importances = importances.sort_values(ascending=False)
print("\n📊 Top 10 Features by Random Forest Importance:")
print(importances.head(10).to_string())

# ── Select Top Features (union of both methods) ───────────────────────────────
top_corr = set(correlations.head(15).index)
top_rf   = set(importances.head(15).index)
selected_features = list(top_corr.union(top_rf))
print(f"\n✅ Selected {len(selected_features)} features (union of top-15 from both methods)")

# ── Save Selected Features ────────────────────────────────────────────────────
pd.DataFrame({'feature': selected_features}).to_csv("selected_features.csv", index=False)
print("✅ Saved: selected_features.csv")

# ── Plot Feature Importance ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Correlation plot
top15_corr = correlations.head(15)
axes[0].barh(top15_corr.index[::-1], top15_corr.values[::-1], color='steelblue')
axes[0].set_title("Top 15 Features – Correlation with Churn", fontsize=13, fontweight='bold')
axes[0].set_xlabel("Absolute Correlation")
axes[0].axvline(x=0.1, color='red', linestyle='--', linewidth=1, label='0.1 threshold')
axes[0].legend()

# RF Importance plot
top15_rf = importances.head(15)
axes[1].barh(top15_rf.index[::-1], top15_rf.values[::-1], color='darkorange')
axes[1].set_title("Top 15 Features – Random Forest Importance", fontsize=13, fontweight='bold')
axes[1].set_xlabel("Feature Importance Score")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: feature_importance.png")
print("✅ Task 3 Complete!")
