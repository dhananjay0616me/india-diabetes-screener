import os
import urllib.parse
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="India Diabetes Risk Check", page_icon="🩺", layout="centered")

# Hide default Streamlit menu/footer for a cleaner mobile app feel
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.trust-strip {
    background-color: #CCFBF1; color: #115E59; padding: 8px 12px;
    border-radius: 8px; font-size: 0.85rem; text-align: center; margin-bottom: 1rem;
}
.whatsapp-btn {
    display: inline-block; width: 100%; text-align: center;
    background-color: #25D366; color: white !important; padding: 12px;
    border-radius: 8px; text-decoration: none; font-weight: 600; margin-top: 8px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if os.path.exists("xgb_diabetes_pipeline.joblib"):
        return joblib.load("xgb_diabetes_pipeline.joblib")
    elif os.path.exists("viva_models_bundle.joblib"):
        return joblib.load("viva_models_bundle.joblib")["XGBoost"]
    raise FileNotFoundError("Model file not found in repository.")

model = load_model()

# Official NFHS-5 State/UT code mapping
STATES = {
    "Andhra Pradesh": 28, "Arunachal Pradesh": 12, "Assam": 18, "Bihar": 10,
    "Chandigarh": 4, "Chhattisgarh": 22, "Dadra & Nagar Haveli and Daman & Diu": 25,
    "Delhi": 7, "Goa": 30, "Gujarat": 24, "Haryana": 6, "Himachal Pradesh": 2,
    "Jammu & Kashmir": 1, "Jharkhand": 20, "Karnataka": 29, "Kerala": 32,
    "Ladakh": 37, "Lakshadweep": 31, "Madhya Pradesh": 23, "Maharashtra": 27,
    "Manipur": 14, "Meghalaya": 17, "Mizoram": 15, "Nagaland": 13, "Odisha": 21,
    "Puducherry": 34, "Punjab": 3, "Rajasthan": 8, "Sikkim": 11, "Tamil Nadu": 33,
    "Telangana": 36, "Tripura": 16, "Uttar Pradesh": 9, "Uttarakhand": 5,
    "West Bengal": 19, "Andaman & Nicobar Islands": 35
}

# Bilingual Text Dictionary (English / Hindi)
T = {
    "English": {
        "title": "🩺 Free Diabetes Risk Check",
        "trust": "Based on 6.8 Lakh Indian Adults (NFHS-5) • 100% Free • Zero Data Saved",
        "step1": "Step 1 of 3: About You",
        "step2": "Step 2 of 3: Body Measurements",
        "step3": "Step 3 of 3: Health & Habits",
        "next": "Next →", "back": "← Back", "submit": "Check My Risk", "reset": "Check Another Person",
        "high_title": "⚠️ Higher Risk Detected — Get Tested",
        "high_msg": "Your risk is elevated for your age and body profile. Please visit your nearest Ayushman Arogya Mandir (SHC-HWC) or PHC for a free 2-minute finger-prick blood sugar test.",
        "low_title": "✅ Lower Risk",
        "low_msg": "Your current risk appears lower. Maintain a balanced diet, stay active for 30 minutes daily, and get routine annual screening after age 30.",
        "share": "📲 Share This Free Checkup on WhatsApp",
        "disclaimer": "Disclaimer: This AI screening tool is for awareness and triage only. It does not diagnose diabetes. Always consult a doctor or Community Health Officer (CHO)."
    },
    "हिंदी": {
        "title": "🩺 निःशुल्क डायबिटीज (शुगर) जोखिम जांच",
        "trust": "6.8 लाख भारतीय वयस्कों के डेटा (NFHS-5) पर आधारित • 100% निःशुल्क • कोई डेटा सेव नहीं होता",
        "step1": "चरण 1 / 3: आपकी जानकारी",
        "step2": "चरण 2 / 3: शारीरिक माप",
        "step3": "चरण 3 / 3: स्वास्थ्य और आदतें",
        "next": "आगे बढ़ें →", "back": "← पीछे जाएं", "submit": "मेरा जोखिम जांचें", "reset": "किसी और की जांच करें",
        "high_title": "⚠️ अधिक जोखिम — शुगर की जांच कराएं",
        "high_msg": "आपकी उम्र और शारीरिक माप के अनुसार जोखिम अधिक है। कृपया नजदीकी आयुष्मान आरोग्य मंदिर (HWC) या PHC में जाकर 2 मिनट की निःशुल्क ब्लड शुगर जांच कराएं।",
        "low_title": "✅ कम जोखिम",
        "low_msg": "वर्तमान में आपका जोखिम कम है। संतुलित आहार लें, रोज़ाना 30 मिनट व्यायाम करें और 30 वर्ष के बाद हर साल नियमित जांच कराएं।",
        "share": "📲 व्हाट्सएप (WhatsApp) पर यह निःशुल्क जांच शेयर करें",
        "disclaimer": "अस्वीकरण: यह AI टूल केवल जागरूकता और प्रारंभिक जांच के लिए है। यह मेडिकल डायग्नोसिस नहीं है। हमेशा डॉक्टर या CHO से सलाह लें।"
    }
}

# Language Toggle
lang = st.radio("Language / भाषा", ["English", "हिंदी"], horizontal=True, label_visibility="collapsed")
txt = T[lang]

st.title(txt["title"])
st.markdown(f'<div class="trust-strip">{txt["trust"]}</div>', unsafe_allow_html=True)

# Session state for 3-step wizard
if "step" not in st.session_state:
    st.session_state.step = 1
if "data" not in st.session_state:
    st.session_state.data = {}

st.progress(st.session_state.step / 3 if st.session_state.step <= 3 else 1.0)

# ==============================================================================
# STEP 1: ABOUT YOU
# ==============================================================================
if st.session_state.step == 1:
    st.subheader(txt["step1"])
    age = st.slider("Age (Years) / उम्र (वर्ष)", 18, 49, 35)
    c1, c2 = st.columns(2)
    sex = c1.selectbox("Sex / लिंग", ["Female", "Male"])
    residence = c2.selectbox("Area / क्षेत्र", ["Rural", "Urban"])
    state_name = st.selectbox("State / राज्य", sorted(STATES.keys()), index=sorted(STATES.keys()).index("Maharashtra"))

    c3, c4 = st.columns(2)
    marital = c3.selectbox("Marital Status / वैवाहिक स्थिति", ["Married", "Never married", "Widowed/Divorced"])
    education = c4.selectbox("Education / शिक्षा", ["No education", "Primary", "Secondary", "Higher"])

    # Citizen-friendly wealth proxy
    ration = st.selectbox(
        "Household Profile / परिवार की आर्थिक स्थिति",
        [
            "Antyodaya / BPL Ration Card (Low Income)",
            "Standard Household (No Car / AC)",
            "Middle Class (Two-Wheeler / Pucca House)",
            "Upper Middle Class (Car / AC / Own House)"
        ],
        index=2
    )
    wealth_map = {
        "Antyodaya / BPL Ration Card (Low Income)": "Poorest",
        "Standard Household (No Car / AC)": "Poorer",
        "Middle Class (Two-Wheeler / Pucca House)": "Middle",
        "Upper Middle Class (Car / AC / Own House)": "Richer"
    }

    if st.button(txt["next"], type="primary", use_container_width=True):
        st.session_state.data.update({
            "age": age, "sex": sex, "residence": residence,
            "state": str(STATES[state_name]), "marital": marital,
            "education": education, "wealth": wealth_map[ration],
            "religion_cat": "Hindu"  # Default baseline to keep form short
        })
        st.session_state.step = 2
        st.rerun()

# ==============================================================================
# STEP 2: BODY MEASUREMENTS (FEET/INCHES FRIENDLY)
# ==============================================================================
elif st.session_state.step == 2:
    st.subheader(txt["step2"])
    unit = st.radio("Measurement Units / माप की इकाई", ["Feet & Inches (सामान्य)", "Centimeters (cm)"], horizontal=True)

    if unit.startswith("Feet"):
        c1, c2 = st.columns(2)
        ft = c1.number_input("Height — Feet / ऊंचाई (फीट)", 4, 7, 5)
        inch = c2.number_input("Height — Inches / इंच", 0, 11, 4)
        height_cm = round((ft * 12 + inch) * 2.54, 1)

        weight_kg = st.number_input("Weight (kg) / वजन (किलो)", 30.0, 150.0, 62.0)
        c3, c4 = st.columns(2)
        waist_in = c3.number_input("Waist (Inches) / कमर (इंच)", 20.0, 60.0, 33.0)
        hip_in = c4.number_input("Hip (Inches) / कूल्हा (इंच)", 24.0, 64.0, 37.0)
        waist_cm = round(waist_in * 2.54, 1)
        hip_cm = round(hip_in * 2.54, 1)
    else:
        c1, c2 = st.columns(2)
        height_cm = c1.number_input("Height (cm) / ऊंचाई (सेमी)", 120.0, 210.0, 162.0)
        weight_kg = c2.number_input("Weight (kg) / वजन (किलो)", 30.0, 150.0, 62.0)
        c3, c4 = st.columns(2)
        waist_cm = c3.number_input("Waist (cm) / कमर (सेमी)", 50.0, 150.0, 84.0)
        hip_cm = c4.number_input("Hip (cm) / कूल्हा (सेमी)", 60.0, 160.0, 95.0)

    b1, b2 = st.columns(2)
    if b1.button(txt["back"], use_container_width=True):
        st.session_state.step = 1
        st.rerun()
    if b2.button(txt["next"], type="primary", use_container_width=True):
        bmi = round(weight_kg / ((height_cm / 100) ** 2), 2)
        whr = round(waist_cm / hip_cm, 3)
        st.session_state.data.update({"bmi": bmi, "waist": waist_cm, "whr": whr})
        st.session_state.step = 3
        st.rerun()

# ==============================================================================
# STEP 3: HEALTH & HABITS
# ==============================================================================
elif st.session_state.step == 3:
    st.subheader(txt["step3"])
    hypertension = st.radio("High Blood Pressure (>=140/90)? / क्या आपको हाई बीपी है?", ["No", "Yes"], horizontal=True)
    any_comorbidity = st.radio("Asthma, Thyroid, Heart, or Kidney condition? / कोई अन्य पुरानी बीमारी?", ["No", "Yes"], horizontal=True)
    tobacco = st.radio("Uses Tobacco (gutkha, bidi, cigarette)? / तंबाकू का सेवन?", ["No", "Yes"], horizontal=True)
    alcohol = st.radio("Consumes Alcohol? / शराब का सेवन?", ["No", "Yes"], horizontal=True)

    b1, b2 = st.columns(2)
    if b1.button(txt["back"], use_container_width=True):
        st.session_state.step = 2
        st.rerun()
    if b2.button(txt["submit"], type="primary", use_container_width=True):
        st.session_state.data.update({
            "hypertension": hypertension, "any_comorbidity": any_comorbidity,
            "tobacco": tobacco, "alcohol": alcohol, "media_exposure": "Yes"
        })
        st.session_state.step = 4
        st.rerun()

# ==============================================================================
# STEP 4: RESULT SCREEN
# ==============================================================================
elif st.session_state.step == 4:
    d = st.session_state.data
    input_df = pd.DataFrame([d])
    prob = float(model.predict_proba(input_df)[0, 1])

    # Equity-Adjusted Screening Cutoffs
    if d["wealth"] == "Poorest":
        cutoff, rule = 0.32, "Equity-Adjusted Rural/BPL Cutoff (32%)"
    elif d["residence"] == "Rural":
        cutoff, rule = 0.38, "Equity-Adjusted Rural Cutoff (38%)"
    else:
        cutoff, rule = 0.50, "Standard Urban Cutoff (50%)"

    is_high = prob >= cutoff
    bar_color = "#DC2626" if is_high else "#0D9488"

    # Visual Risk Gauge Bar
    st.markdown(f"""
    <div style="background:#FFFFFF; padding:20px; border-radius:12px; border:1px solid #E2E8F0; margin-bottom:16px;">
        <div style="font-size:0.9rem; color:#64748B;">Estimated Risk Score / अनुमानित जोखिम</div>
        <div style="font-size:2.4rem; font-weight:700; color:{bar_color};">{prob*100:.1f}%</div>
        <div style="background:#E2E8F0; border-radius:8px; height:12px; width:100%; margin:8px 0;">
            <div style="background:{bar_color}; width:{min(int(prob*100), 100)}%; height:12px; border-radius:8px;"></div>
        </div>
        <div style="font-size:0.8rem; color:#64748B;">BMI: {d['bmi']} kg/m² • {rule}</div>
    </div>
    """, unsafe_allow_html=True)

    if is_high:
        st.error(f"**{txt['high_title']}**\n\n{txt['high_msg']}")
    else:
        st.success(f"**{txt['low_title']}**\n\n{txt['low_msg']}")

    # Highlight Top Key Risk Drivers
    drivers = []
    if d["age"] >= 35: drivers.append("Age (≥35 years)")
    if d["bmi"] >= 23: drivers.append(f"BMI ({d['bmi']} kg/m² — Indian overweight cutoff is 23)")
    if (d["sex"] == "Female" and d["waist"] >= 80) or (d["sex"] == "Male" and d["waist"] >= 90):
        drivers.append("Elevated waist circumference (abdominal adiposity)")
    if d["hypertension"] == "Yes": drivers.append("High Blood Pressure")
    if d["any_comorbidity"] == "Yes": drivers.append("Existing chronic condition")

    if drivers:
        st.markdown("**Key Factors Noted:** " + " • ".join(drivers[:3]))

    # WhatsApp Share Button (Replace URL below with your exact live Streamlit link)
    share_msg = urllib.parse.quote(
        "Check your diabetes risk in 60 seconds with this free AI tool built on Indian NFHS-5 data: https://india-diabetes-screener.streamlit.app"
    )
    st.markdown(f'<a href="https://wa.me/?text={share_msg}" target="_blank" class="whatsapp-btn">{txt["share"]}</a>', unsafe_allow_html=True)

    st.caption(txt["disclaimer"])
    if st.button(txt["reset"], use_container_width=True):
        st.session_state.step = 1
        st.rerun()
