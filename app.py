import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="India Diabetes Risk Screener", page_icon="🩺", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("xgb_diabetes_pipeline.joblib")

model = load_model()

st.title("🩺 Non-Invasive Diabetes Risk Screener (NFHS-5 AI)")
st.caption("Research prototype for community screening triage under NP-NCD. Not a medical diagnosis.")

with st.form("risk_form"):
    st.subheader("1. Basic Details")
    col1, col2 = st.columns(2)
    age = col1.slider("Age (years)", 18, 49, 35)
    sex = col2.selectbox("Sex", ["Female", "Male"])
    residence = col1.selectbox("Area of Residence", ["Rural", "Urban"])
    marital = col2.selectbox("Marital Status", ["Married", "Never married", "Widowed/Divorced"])
    education = col1.selectbox("Education", ["No education", "Primary", "Secondary", "Higher"])
    wealth = col2.selectbox("Household Economic Tier", ["Poorest", "Poorer", "Middle", "Richer", "Richest"])
    religion_cat = col1.selectbox("Religion", ["Hindu", "Muslim", "Christian", "Sikh", "Other"])
    state = col2.number_input("NFHS State Code (e.g., 27 = Maharashtra, 33 = Tamil Nadu)", min_value=1, max_value=37, value=27)

    st.subheader("2. Body Measurements")
    c3, c4 = st.columns(2)
    height_cm = c3.number_input("Height (cm)", 120.0, 210.0, 160.0)
    weight_kg = c4.number_input("Weight (kg)", 30.0, 150.0, 62.0)
    waist = c3.number_input("Waist Circumference (cm)", 50.0, 150.0, 84.0)
    hip = c4.number_input("Hip Circumference (cm)", 60.0, 160.0, 95.0)

    st.subheader("3. Health & Habits")
    c5, c6 = st.columns(2)
    hypertension = c5.selectbox("High Blood Pressure (>=140/90)?", ["No", "Yes"])
    any_comorbidity = c6.selectbox("Asthma, Thyroid, Heart, or Kidney Disease?", ["No", "Yes"])
    tobacco = c5.selectbox("Uses Tobacco?", ["No", "Yes"])
    alcohol = c6.selectbox("Consumes Alcohol?", ["No", "Yes"])
    media_exposure = st.selectbox("Regular TV / Radio / Newspaper Exposure?", ["Yes", "No"])

    submitted = st.form_submit_button("Check Diabetes Risk")

if submitted:
    bmi = round(weight_kg / ((height_cm / 100) ** 2), 2)
    whr = round(waist / hip, 3)

    input_df = pd.DataFrame([{
        'age': age, 'bmi': bmi, 'waist': waist, 'whr': whr,
        'sex': sex, 'residence': residence, 'state': str(int(state)),
        'marital': marital, 'education': education, 'wealth': wealth,
        'religion_cat': religion_cat, 'hypertension': hypertension,
        'any_comorbidity': any_comorbidity, 'tobacco': tobacco,
        'alcohol': alcohol, 'media_exposure': media_exposure
    }])

    prob = float(model.predict_proba(input_df)[0, 1])

    if wealth == "Poorest":
        cutoff, rule = 0.32, "Equity-adjusted cutoff (Poorest: 0.32)"
    elif residence == "Rural":
        cutoff, rule = 0.38, "Equity-adjusted cutoff (Rural: 0.38)"
    else:
        cutoff, rule = 0.50, "Standard cutoff (0.50)"

    st.divider()
    st.metric("Calculated BMI", f"{bmi} kg/m²")
    st.metric("Estimated Diabetes Risk Score", f"{prob*100:.1f}%")
    st.caption(f"Threshold applied: {rule}")

    if prob >= cutoff:
        st.error("⚠️ Higher Risk Detected: Recommend a confirmatory finger-prick blood glucose test at the nearest Ayushman Arogya Mandir (SHC-HWC) or PHC.")
    else:
        st.success("✅ Lower Risk: Maintain a healthy diet and regular physical activity. Follow routine NP-NCD annual screening after age 30.")

    st.info("Disclaimer: This is an AI-based awareness and screening triage tool trained on NFHS-5 survey data. It does not diagnose diabetes. Always consult a qualified doctor or Community Health Officer (CHO).")
