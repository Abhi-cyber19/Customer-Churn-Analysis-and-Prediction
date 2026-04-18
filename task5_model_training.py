"""
Task 5: Model Training
-----------------------
Train the selected best model on the training dataset using selected features.
Save the trained model for evaluation.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("TASK 5: MODEL TRAINING")
print("=" * 60)

X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv").squeeze()
selected = pd.read_csv("selected_features.csv")['feature'].tolist()
selected = [f for f in selected if f in X_train.columns]

# Impute NaNs
imputer = SimpleImputer(strategy='median')
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
joblib.dump(imputer, "imputer.pkl")

X_train_sel = X_train_imp[selected]
print(f"Training with {len(selected)} selected features")
print(f"Training samples: {X_train_sel.shape[0]}")

with open("best_model_name.txt") as f:
    best_name = f.read().strip()
print(f"Best model: {best_name}")

model_map = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree"      : DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting"  : GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1,
        max_depth=4, subsample=0.8, random_state=42
    ),
}
model = model_map[best_name]

scaler = None
if best_name == "Logistic Regression":
    scaler = StandardScaler()
    X_train_fit = scaler.fit_transform(X_train_sel)
    joblib.dump(scaler, "scaler.pkl")
else:
    X_train_fit = X_train_sel

print("\nTraining model...")
model.fit(X_train_fit, y_train)
print("Model training complete!")

train_preds = model.predict(X_train_fit)
print(f"Training Accuracy: {accuracy_score(y_train, train_preds)*100:.2f}%")

joblib.dump(model, "trained_model.pkl")
pd.DataFrame({'feature': selected}).to_csv("selected_features.csv", index=False)
print("Saved: trained_model.pkl")

if hasattr(model, 'train_score_'):
    plt.figure(figsize=(8, 5))
    plt.plot(model.train_score_, color='steelblue', label='Training Loss')
    plt.title("Gradient Boosting – Training Deviance", fontsize=13, fontweight='bold')
    plt.xlabel("Boosting Iterations")
    plt.ylabel("Deviance")
    plt.legend()
    plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: training_curve.png")

print("Task 5 Complete!")
