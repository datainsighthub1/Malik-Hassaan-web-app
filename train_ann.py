"""
train_ann.py
============
ANN-Based Student Performance Evaluator
Task 1 → Task 8: Load, preprocess, train, evaluate, and save model.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report
)

# ─────────────────────────────────────────────
# TASK 1 – Understand the Dataset
# ─────────────────────────────────────────────
print("=" * 55)
print("  TASK 1 — Dataset Overview")
print("=" * 55)

df = pd.read_excel("dataset.xlsx")

print("\n📌 First 5 rows:")
print(df.head())

print(f"\n📐 Shape: {df.shape[0]} rows × {df.shape[1]} columns")

print("\n📋 Column names:", df.columns.tolist())

print("\n📊 Data types:")
print(df.dtypes)

print("\n📈 Target distribution (result):")
print(df["result"].value_counts())
print(f"  → 0 = Fail | 1 = Pass")

print("""
Column Descriptions:
  attendance   – % of classes attended (0–100)
  assignment   – assignment score (0–100)
  quiz         – quiz score (0–100)
  mid          – midterm exam score (0–100)
  study_hours  – weekly study hours
  result       – 0 = Fail, 1 = Pass  (TARGET)

Problem type: CLASSIFICATION
  Reason: target 'result' is binary (0 or 1), not continuous.
  We predict which class (Pass/Fail) a student belongs to.
""")

# ─────────────────────────────────────────────
# TASK 3 – Data Preprocessing
# ─────────────────────────────────────────────
print("=" * 55)
print("  TASK 3 — Data Preprocessing")
print("=" * 55)

X = df[["attendance", "assignment", "quiz", "mid", "study_hours"]]
y = df["result"]

print(f"\n✅ Features (X): {X.columns.tolist()}")
print(f"✅ Target  (y): result  (0=Fail, 1=Pass)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n🔀 Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("""
📌 Why scaling?
  ANN learns by adjusting weights using gradient descent.
  Features with large ranges (e.g. attendance 0–100) would
  dominate features with small ranges (e.g. study_hours 0–20).
  StandardScaler centres each feature to mean=0, std=1,
  so every feature contributes equally during training.
""")

# ─────────────────────────────────────────────
# TASK 4 – Build ANN Model
# ─────────────────────────────────────────────
print("=" * 55)
print("  TASK 4 — ANN Architecture")
print("=" * 55)

model = MLPClassifier(
    hidden_layer_sizes=(64, 32),   # Two hidden layers: 64 neurons, 32 neurons
    activation="relu",             # ReLU activation for hidden layers
    solver="adam",                 # Adam optimiser
    max_iter=500,
    random_state=42,
    verbose=False,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=15,
)

print("""
🧠 ANN Design:
  Input  layer : 5 neurons  (one per feature)
  Hidden layer1: 64 neurons + ReLU activation
  Hidden layer2: 32 neurons + ReLU activation
  Output layer : 2 neurons  (Fail / Pass) + Softmax

Concepts:
  • Neuron        – a mathematical unit that computes a
                    weighted sum and passes it through an
                    activation function.
  • Activation fn – ReLU = max(0,x); introduces non-linearity
                    so the network can learn complex patterns.
  • Hidden layers – intermediate layers that extract features
                    from the data automatically.
""")

# ─────────────────────────────────────────────
# TASK 5 – Train the Model
# ─────────────────────────────────────────────
print("=" * 55)
print("  TASK 5 — Training")
print("=" * 55)

model.fit(X_train_sc, y_train)

print(f"✅ Training complete!")
print(f"   Iterations ran : {model.n_iter_}")
print(f"   Converged      : {model.n_iter_ < model.max_iter}")
print(f"   Final loss     : {model.loss_:.4f}")

# ─────────────────────────────────────────────
# TASK 6 – Evaluate Model
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TASK 6 — Evaluation")
print("=" * 55)

y_pred = model.predict(X_test_sc)
acc    = accuracy_score(y_test, y_pred)

print(f"\n🎯 Accuracy : {acc * 100:.2f}%")
print("\n📊 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("""
  Rows = Actual class  |  Columns = Predicted class
  [TN  FP]
  [FN  TP]
""")

print("📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

print("""
💡 Interpretation:
  • Accuracy  – overall % of correct predictions.
  • Precision – of all predicted Pass, how many truly passed?
  • Recall    – of all actual Pass, how many did we catch?
  • F1-score  – harmonic mean of precision & recall.
  • Mistakes (FP) → student predicted Pass but actually Failed.
  • Mistakes (FN) → student predicted Fail but actually Passed.
""")

# Save confusion matrix heatmap (Bonus)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"],
            yticklabels=["Fail", "Pass"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("✅ Confusion matrix saved → confusion_matrix.png")

# ─────────────────────────────────────────────
# TASK 7 – Evaluation Function
# ─────────────────────────────────────────────
def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    """
    Predict whether a new student will Pass (1) or Fail (0).

    Parameters
    ----------
    attendance   : int/float  – attendance percentage (0–100)
    assignment   : int/float  – assignment marks (0–100)
    quiz         : int/float  – quiz marks (0–100)
    mid          : int/float  – midterm marks (0–100)
    study_hours  : int/float  – weekly study hours

    Returns
    -------
    dict with keys: predicted_class (int), label (str), probability (float)
    """
    features = np.array([[attendance, assignment, quiz, mid, study_hours]],
                        dtype=float)
    features_sc = scaler.transform(features)
    pred   = model.predict(features_sc)[0]
    proba  = model.predict_proba(features_sc)[0][pred]
    label  = "Pass ✅" if pred == 1 else "Fail ❌"
    return {"predicted_class": int(pred), "label": label, "probability": float(proba)}


# Quick smoke-test
print("\n" + "=" * 55)
print("  TASK 7 — evaluate_student() Demo")
print("=" * 55)
sample = evaluate_student(85, 90, 80, 75, 10)
print(f"  Sample student → {sample}")

# ─────────────────────────────────────────────
# TASK 8 – Save Model & Scaler
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TASK 8 — Saving Model & Scaler")
print("=" * 55)

joblib.dump(model,  "model.joblib")
joblib.dump(scaler, "scaler.joblib")

print("""
✅ model.joblib   – saved trained ANN weights & architecture
✅ scaler.joblib  – saved scaler (mean & std per feature)

Why save both?
  The scaler was fit on training data. Any new student's
  features MUST be scaled with the SAME mean & std before
  the model can make a valid prediction. Saving both ensures
  the prediction pipeline is self-contained and reproducible.
""")

print("=" * 55)
print("  Training pipeline complete! ✅")
print("=" * 55)
