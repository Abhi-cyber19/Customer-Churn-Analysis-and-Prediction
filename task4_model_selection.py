"""
Task 4: Model Selection
------------------------
Compare Logistic Regression, Decision Tree, Random Forest,
and Gradient Boosting; select the best model for churn prediction.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("TASK 4: MODEL SELECTION")
print("=" * 60)

# Load Data
X_train = pd.read_csv("X_train.csv")
X_test  = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").squeeze()
y_test  = pd.read_csv("y_test.csv").squeeze()

# Handle NaN values via median imputation
imputer = SimpleImputer(strategy='median')
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
X_test_imp  = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

# Scaled versions for Logistic Regression
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_imp)
X_test_sc  = scaler.transform(X_test_imp)

# Define Candidate Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree"      : DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting"  : GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = []
print(f"\n{'Model':<25} {'Accuracy':>10} {'F1-Score':>10} {'ROC-AUC':>10}")
print("-" * 60)

for name, model in models.items():
    Xtr = X_train_sc if name == "Logistic Regression" else X_train_imp
    Xte = X_test_sc  if name == "Logistic Regression" else X_test_imp

    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]

    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)

    results.append({'Model': name, 'Accuracy': acc, 'F1': f1, 'ROC-AUC': auc})
    print(f"{name:<25} {acc:>10.4f} {f1:>10.4f} {auc:>10.4f}")

results_df = pd.DataFrame(results)
best_row = results_df.loc[results_df['ROC-AUC'].idxmax()]
best_model_name = best_row['Model']
print(f"\n Best Model (by ROC-AUC): {best_model_name}")
print(f"   Accuracy: {best_row['Accuracy']:.4f}")
print(f"   F1-Score: {best_row['F1']:.4f}")
print(f"   ROC-AUC : {best_row['ROC-AUC']:.4f}")

with open("best_model_name.txt", "w") as f:
    f.write(best_model_name)

# Bar Chart
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(results_df))
w = 0.25
ax.bar(x - w, results_df['Accuracy'], w, label='Accuracy',  color='steelblue')
ax.bar(x,     results_df['F1'],       w, label='F1-Score',  color='darkorange')
ax.bar(x + w, results_df['ROC-AUC'], w, label='ROC-AUC',   color='seagreen')
ax.set_xticks(x)
ax.set_xticklabels(results_df['Model'], rotation=10, fontsize=11)
ax.set_ylim(0.5, 1.0)
ax.set_title("Model Comparison", fontsize=14, fontweight='bold')
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: model_comparison.png")
print("Task 4 Complete!")
