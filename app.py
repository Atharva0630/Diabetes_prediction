from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.joblib"

st.set_page_config(page_title="Diabetes Risk Estimator", page_icon="🩺")
st.title("🩺 Diabetes Risk Estimator")
st.caption("Educational machine learning project - not a medical diagnostic tool.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python diabetes_analysis.py` first to train and save it.")
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
model = bundle["model"]
columns = bundle["columns"]
optional = bundle["zero_as_missing"]

st.write(f"**Model in use:** {bundle['name']} (test ROC-AUC {bundle['test_roc_auc']:.3f})")
st.subheader("Patient details")

left, right = st.columns(2)
values = {}

with left:
    values["Pregnancies"] = st.number_input("Pregnancies", 0, 20, 1, step=1)
    values["Age"] = st.number_input("Age", 1, 120, 30, step=1)
    values["DiabetesPedigreeFunction"] = st.number_input(
        "Diabetes Pedigree Function", 0.0, 3.0, 0.5, step=0.01)

defaults = {"Glucose": 120.0, "BloodPressure": 70.0, "SkinThickness": 20.0,
            "Insulin": 80.0, "BMI": 28.0}
limits = {"Glucose": (1.0, 300.0), "BloodPressure": (1.0, 200.0),
          "SkinThickness": (1.0, 100.0), "Insulin": (1.0, 1000.0), "BMI": (1.0, 80.0)}

with right:
    for col in optional:
        unknown = st.checkbox(f"{col} not available", key=f"na_{col}")
        low, high = limits[col]
        value = st.number_input(col, low, high, defaults[col], disabled=unknown, key=col)
        values[col] = np.nan if unknown else value

if st.button("Estimate risk", type="primary"):
    sample = pd.DataFrame([values])[columns]
    probability = model.predict_proba(sample)[0][1]
    prediction = model.predict(sample)[0]

    st.subheader("Result")
    st.metric("Estimated probability of diabetes (class 1)", f"{probability * 100:.1f}%")
    st.progress(float(probability))
    if prediction == 1:
        st.warning("The model predicts: Positive (Class 1)")
    else:
        st.success("The model predicts: Negative (Class 0)")
    st.caption("Unavailable measurements are filled with the training-set median.")

st.divider()
st.caption("Predictions must not be used to diagnose diabetes or make medical decisions.")
