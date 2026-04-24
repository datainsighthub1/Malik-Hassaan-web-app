"""
app.py
======
Streamlit User Interface for the ANN Student Performance Evaluator.

Run with:
    streamlit run app.py
"""

import streamlit as st
from predict import evaluate_student

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Evaluator",
    page_icon="🎓",
    layout="centered",
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🎓 ANN Student Performance Evaluator")
st.markdown(
    """
    Enter a student's academic features below.  
    The trained **Artificial Neural Network** will predict whether the student
    will **Pass** or **Fail**, along with a performance tier.
    """
)

st.divider()

# ── Input form ────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    attendance  = st.slider("📅 Attendance (%)",      0, 100, 75)
    assignment  = st.slider("📝 Assignment Score",     0, 100, 70)
    quiz        = st.slider("❓ Quiz Score",           0, 100, 65)

with col2:
    mid         = st.slider("📄 Midterm Score",        0, 100, 60)
    study_hours = st.slider("⏱️ Weekly Study Hours",   0,  20,  6)

st.divider()

# ── Predict button ────────────────────────────────────────────────────────────
if st.button("🔍 Evaluate Student", use_container_width=True, type="primary"):
    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    # Result card
    st.markdown("### 📊 Prediction Result")

    res_col1, res_col2, res_col3 = st.columns(3)

    with res_col1:
        st.metric(
            label="Predicted Outcome",
            value=result["label"],
        )
    with res_col2:
        st.metric(
            label="Confidence",
            value=f"{result['probability'] * 100:.1f}%",
        )
    with res_col3:
        st.metric(
            label="Performance Tier",
            value=result["performance"],
        )

    st.divider()

    # Interpretation
    st.markdown("#### 💡 Interpretation")
    if result["predicted_class"] == 1:
        st.success(
            f"This student is **predicted to PASS** with "
            f"**{result['probability']*100:.1f}%** confidence.\n\n"
            f"Performance tier: **{result['performance']}**"
        )
    else:
        st.error(
            f"This student is **predicted to FAIL** with "
            f"**{result['probability']*100:.1f}%** confidence.\n\n"
            f"Performance tier: **{result['performance']}**\n\n"
            f"💡 Recommendation: Increase study hours and attendance."
        )

    # Feature summary
    st.markdown("#### 📋 Input Summary")
    st.table(
        {
            "Feature":       ["Attendance", "Assignment", "Quiz", "Midterm", "Study Hours"],
            "Entered Value": [attendance, assignment, quiz, mid, study_hours],
        }
    )

# ── Footer / explanation ──────────────────────────────────────────────────────
st.divider()
with st.expander("🧠 About this model"):
    st.markdown(
        """
        **Model:** MLPClassifier (Multi-Layer Perceptron) from scikit-learn  
        **Architecture:** 5 inputs → 64 → 32 → 2 output neurons  
        **Activation:** ReLU (hidden), Softmax (output)  
        **Dataset:** 600 synthetic student records (80% train / 20% test)  

        The model approximates the function **f(x) → y** where  
        x = [attendance, assignment, quiz, mid, study_hours] and  
        y = Pass / Fail.

        **Limitations:**
        - Trained on synthetic data; real-world accuracy may differ.
        - Does not consider student background, socioeconomic factors, etc.
        - Predictions are probabilistic, not guaranteed.
        """
    )
