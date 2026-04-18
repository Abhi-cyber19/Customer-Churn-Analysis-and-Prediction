"""
Task 6: Model Evaluation
-------------------------
Assess model performance on the test set using accuracy, precision,
recall, F1-score, and ROC-AUC. Generate all evaluation plots.
"""

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("TASK 6: MODEL EVALUATION")
print("=" * 60)

X_test  = pd.read_csv("X_test.csv")
y_test  = pd.read_csv("y_test.csv").squeeze()
model   = joblib.load("trained_model.pkl")
imputer = joblib.load("imputer.pkl")
selected = pd.read_csv("selected_features.csv")['feature'].tolist()
selected = [f for f in selected if f in X_test.columns]

X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)
X_test_sel = X_test_imp[selected]

if os.path.exists("scaler.pkl"):
    scaler = joblib.load("scaler.pkl")
    X_test_sel = scaler.transform(X_test_sel)

y_pred  = model.predict(X_test_sel)
y_proba = model.predict_proba(X_test_sel)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_proba)

print("\nEVALUATION METRICS:")
print(f"   Accuracy  : {accuracy*100:.2f}%")
print(f"   Precision : {precision*100:.2f}%")
print(f"   Recall    : {recall*100:.2f}%")
print(f"   F1-Score  : {f1*100:.2f}%")
print(f"   ROC-AUC   : {roc_auc:.4f}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=['Not Churn','Churn'])}")

pd.DataFrame([{
    'Accuracy': accuracy, 'Precision': precision,
    'Recall': recall, 'F1': f1, 'ROC_AUC': roc_auc
}]).to_csv("evaluation_metrics.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Model Evaluation – Customer Churn Prediction", fontsize=15, fontweight='bold')

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Not Churn', 'Churn'],
            yticklabels=['Not Churn', 'Churn'])
axes[0].set_title("Confusion Matrix", fontsize=13)
axes[0].set_ylabel("Actual")
axes[0].set_xlabel("Predicted")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[1].plot(fpr, tpr, color='steelblue', lw=2, label=f'ROC-AUC = {roc_auc:.4f}')
axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
axes[1].fill_between(fpr, tpr, alpha=0.1, color='steelblue')
axes[1].set_xlim([0, 1]); axes[1].set_ylim([0, 1.02])
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curve", fontsize=13)
axes[1].legend(loc='lower right')

# Metrics Bar Chart
metric_names  = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
metric_values = [accuracy, precision, recall, f1, roc_auc]
colors = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0', '#F44336']
bars = axes[2].bar(metric_names, metric_values, color=colors, edgecolor='white')
for bar, val in zip(bars, metric_values):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[2].set_ylim(0, 1.15)
axes[2].set_title("Performance Metrics", fontsize=13)
axes[2].set_ylabel("Score")
axes[2].grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig("evaluation_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: evaluation_results.png")
print("Saved: evaluation_metrics.csv")
print("\nAll tasks done!")
