"""
predict.py – Reusable prediction module.
Load saved model + scaler and expose evaluate_student().
"""

import pandas as pd
import joblib

FEATURE_COLS = ["attendance", "assignment", "quiz", "mid", "study_hours"]
model  = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")


def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    row    = pd.DataFrame([[attendance, assignment, quiz, mid, study_hours]], columns=FEATURE_COLS)
    row_sc = scaler.transform(row)
    pred   = model.predict(row_sc)[0]
    proba  = model.predict_proba(row_sc)[0][pred]
    label  = "Pass ✅" if pred == 1 else "Fail ❌"
    avg    = (attendance + assignment + quiz + mid) / 4
    perf   = "🏆 High" if avg >= 75 else ("📘 Medium" if avg >= 50 else "⚠️  Low")
    return {"predicted_class": int(pred), "label": label,
            "probability": round(float(proba), 4), "performance": perf}


if __name__ == "__main__":
    print("\n── predict.py demo ──\n")
    for att, asg, qz, mid, sh, desc in [
        (90, 95, 88, 80, 12, "High-performing student"),
        (55, 50, 45, 40,  3, "Average student"),
        (30, 25, 20, 18,  1, "At-risk student"),
    ]:
        r = evaluate_student(att, asg, qz, mid, sh)
        print(f"  {desc}")
        print(f"    → {r['label']}  ({r['probability']*100:.1f}% confidence)  Tier: {r['performance']}\n")
