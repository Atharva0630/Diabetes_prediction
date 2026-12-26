"""Streamlit app: estimates diabetes risk with the saved model and explains the score."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).resolve().parent
MODEL_PATH = FOLDER / "models" / "best_model.joblib"
THRESHOLD_PATH = FOLDER / "outputs" / "tables" / "threshold_analysis.csv"

# Chosen in the threshold analysis: finds 45 of the 54 test patients with diabetes,
# against 36 at the default 0.50, with almost the same precision.
CUTOFF = 0.40

# Dark theme. PAGE must match backgroundColor in .streamlit/config.toml.
PAGE = "#0E1716"
HEADER = "#115E57"
TEAL = "#2DD4BF"
ORANGE = "#FB923C"
INK = "#E6EFED"
MUTED = "#9DB1AE"
LINE = "#2A3B39"
AXIS = "#5A716E"

LABELS = {
    "Pregnancies": "Pregnancies",
    "Glucose": "Glucose",
    "BloodPressure": "Blood pressure",
    "SkinThickness": "Skin thickness",
    "Insulin": "Insulin",
    "BMI": "BMI",
    "DiabetesPedigreeFunction": "Family history score",
    "Age": "Age",
}

# Input label, lowest value, highest value, starting value
MEASUREMENTS = {
    "Glucose": ("Glucose (mg/dL)", 1.0, 300.0, 120.0),
    "BMI": ("BMI (kg/m²)", 1.0, 80.0, 28.0),
    "BloodPressure": ("Diastolic blood pressure (mm Hg)", 1.0, 200.0, 70.0),
    "SkinThickness": ("Skin thickness (mm)", 1.0, 100.0, 20.0),
    "Insulin": ("Insulin (mu U/ml)", 1.0, 1000.0, 80.0),
}


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def recall_at_cutoff():
    """Share of test patients with diabetes that the model finds at the cut-off."""
    if not THRESHOLD_PATH.exists():
        return None
    table = pd.read_csv(THRESHOLD_PATH)
    row = table[np.isclose(table["Threshold"], CUTOFF)]
    return None if row.empty else float(row["Recall"].iloc[0])


def get_effects(model, sample):
    """How far each value moves the score, compared with an average patient.

    Works for Logistic Regression only. Other models return an empty list.
    """
    final_step = model[-1]
    if not hasattr(final_step, "coef_"):
        return []
    prepared = np.asarray(model[:-1].transform(sample))[0]
    effects = prepared * final_step.coef_[0]
    pairs = [
        (column, float(effect))
        for column, effect in zip(sample.columns, effects)
        if not pd.isna(sample[column].iloc[0])
    ]
    return sorted(pairs, key=lambda pair: abs(pair[1]), reverse=True)


def header_html(bundle):
    facts = [("Model", bundle["name"]), ("Test ROC-AUC", f"{bundle['test_roc_auc']:.2f}")]
    recall = recall_at_cutoff()
    if recall is not None:
        facts.append(("Diabetes cases found", f"{recall:.0%}"))
    facts.append(("Cut-off", f"{CUTOFF:.2f}"))
    boxes = "".join(
        f'<div style="flex:1 1 130px;">'
        f'<div style="font-size:13px;color:#CFE6E3;">{name}</div>'
        f'<div style="font-size:19px;font-weight:600;color:#FFFFFF;">{value}</div></div>'
        for name, value in facts
    )
    return (
        f'<div style="background:{HEADER};border-radius:12px;padding:24px 28px;margin-bottom:8px;">'
        '<div style="font-size:30px;font-weight:700;color:#FFFFFF;line-height:1.2;">'
        'Diabetes Risk Estimator</div>'
        '<div style="font-size:15px;color:#E3F1EF;margin:6px 0 18px;">'
        'Enter a patient\'s measurements to see the model\'s score and the reasons behind it.</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:16px;">{boxes}</div></div>'
    )


def result_html(score):
    flagged = score >= CUTOFF
    color = ORANGE if flagged else TEAL
    title = "Higher risk" if flagged else "Lower risk"
    side = "above" if flagged else "below"
    percent = score * 100
    return (
        '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:24px;padding:4px 0 8px;">'
        '<div style="width:150px;height:150px;border-radius:50%;display:flex;'
        'align-items:center;justify-content:center;flex:none;'
        f'background:conic-gradient({color} {percent:.1f}%, {LINE} 0);">'
        f'<div style="width:114px;height:114px;border-radius:50%;background:{PAGE};'
        'display:flex;flex-direction:column;align-items:center;justify-content:center;">'
        f'<div style="font-size:32px;font-weight:700;color:{INK};line-height:1.1;">{int(percent)}</div>'
        f'<div style="font-size:12px;color:{MUTED};">out of 100</div></div></div>'
        '<div style="flex:1 1 200px;">'
        f'<div style="font-size:24px;font-weight:700;color:{color};">{title}</div>'
        f'<div style="font-size:15px;color:{INK};margin-top:4px;">'
        f'The score is {side} the cut-off of {CUTOFF * 100:.0f}.</div></div></div>'
    )


def reasons_html(effects):
    largest = max(max(abs(effect) for _, effect in effects), 0.5)
    rows = []
    for column, effect in effects:
        width = abs(effect) / largest * 50
        if effect >= 0:
            place, color, corners = "left:50%;", ORANGE, "0 4px 4px 0"
        else:
            place, color, corners = "right:50%;", TEAL, "4px 0 0 4px"
        rows.append(
            '<div style="display:flex;align-items:center;gap:12px;margin:7px 0;">'
            f'<div style="width:140px;flex:none;font-size:14px;color:{INK};">{LABELS[column]}</div>'
            '<div style="position:relative;flex:1;height:16px;">'
            f'<div style="position:absolute;left:50%;top:-4px;bottom:-4px;width:1px;background:{AXIS};"></div>'
            f'<div style="position:absolute;{place}top:0;height:16px;width:{width:.1f}%;'
            f'background:{color};border-radius:{corners};"></div></div></div>'
        )
    return (
        '<div style="display:flex;gap:12px;font-size:13px;font-weight:600;margin-bottom:6px;">'
        '<div style="width:140px;flex:none;"></div>'
        '<div style="flex:1;display:flex;justify-content:space-between;">'
        f'<span style="color:{TEAL};">Lowers the score</span>'
        f'<span style="color:{ORANGE};">Raises the score</span></div></div>'
        + "".join(rows)
    )


def show_html(html):
    st.markdown(html, unsafe_allow_html=True)


st.set_page_config(page_title="Diabetes Risk Estimator", page_icon="🩺", layout="wide")
show_html("<style>.block-container{max-width:1180px;padding-top:3.5rem;}</style>")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python diabetes_analysis.py` first to train and save it.")
    st.stop()

bundle = load_bundle()
model = bundle["model"]
values = {}

show_html(header_html(bundle))
form_side, result_side = st.columns([1, 1], gap="medium")

with form_side:
    with st.container(border=True):
        st.subheader("About the patient")
        first, second, third = st.columns(3)
        values["Age"] = first.number_input("Age (years)", 21, 120, 30, step=1)
        values["Pregnancies"] = second.number_input("Pregnancies", 0, 20, 1, step=1)
        values["DiabetesPedigreeFunction"] = third.number_input(
            "Family history score", 0.0, 3.0, 0.5, step=0.05,
            help="Called Diabetes Pedigree Function in the dataset. "
                 "A higher number means more diabetes in the family.")

    with st.container(border=True):
        st.subheader("Measurements")
        missing = st.multiselect(
            "Not measured (optional)", list(MEASUREMENTS), format_func=LABELS.get,
            help="These are filled with the middle value (median) of the training patients.")
        boxes = st.columns(2)
        for number, (column, (label, low, high, start)) in enumerate(MEASUREMENTS.items()):
            value = boxes[number % 2].number_input(
                label, low, high, start, step=1.0, format="%.1f",
                disabled=column in missing, key=column)
            values[column] = np.nan if column in missing else value

sample = pd.DataFrame([values])[bundle["columns"]].astype(float)
score = float(model.predict_proba(sample)[0][1])
effects = get_effects(model, sample)

with result_side:
    with st.container(border=True):
        st.subheader("Result")
        show_html(result_html(score))
        st.caption("This is the model's score, not the patient's exact chance of having diabetes.")

    if effects:
        with st.container(border=True):
            st.subheader("Why this score")
            show_html(reasons_html(effects))
            st.caption("Each bar compares the patient with an average patient in the training data.")

st.caption(
    "Educational project, not a medical tool. Do not use it to diagnose diabetes or make "
    "medical decisions. The data covers only women aged 21 or older of Pima Indian heritage.")