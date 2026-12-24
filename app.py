import os
import urllib.parse
import streamlit as st
import pandas as pd
import joblib

# ==============================================================================
# CUSTOMIZE THESE 3 LINKS WHENEVER YOU ARE READY TO MONETIZE
# ==============================================================================
APP_URL = "https://india-diabetes-screener.streamlit.app"
LAB_AFFILIATE_URL = "https://www.1mg.com/labs"  # Replace with your lab affiliate link (Thyrocare/Redcliffe/1mg)
CONSULT_WHATSAPP = "919999999999"               # Replace with your 12-digit WhatsApp Business number (91 + 10 digits)

st.set_page_config(page_title="India Diabetes Risk Check", page_icon="🩺", layout="centered")

st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.trust-strip {
    background-color: #CCFBF1; color: #115E59; padding: 8px 12px;
    border-radius: 8px; font-size: 0.85rem; text-align: center; margin-bottom: 1rem;
}
.action-btn {
    display: block; width: 100%; text-align: center; padding: 12px;
    border-radius: 8px; text-decoration: none; font-weight: 600; margin-top: 8px;
}
.btn-whatsapp { background-color: #25D366; color: white !important; }
.btn-lab      { background-color: #0D9488; color: white !important; }
.btn-phc      { background-color: #1E293B; color: white !important; }
.btn-consult  { background-color: #F59E0B; color: #1E293B !important; }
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

T = {
    "English": {
        "title": "🩺 Free Diabetes Risk Check",
        "trust": "Based on 6.8 Lakh Indian Adults (NFHS-5) • No Login Needed • Zero Data Saved",
        "step1": "Step 1 of 3: About You",
        "step2": "Step 2 of 3: Body Measurements",
        "step3": "Step 3 of 3: Health & Habits",
        "next": "Next →", "back": "← Back", "submit": "Check My Risk", "reset": "Check Another Person",
        "high_title": "⚠️ Higher Risk Detected — Get Tested",
        "high_msg": "Your risk is elevated for your age and body profile. A quick 2-minute blood sugar or HbA1c test is recommended.",
        "low_title": "✅ Lower Risk",
        "low_msg": "Your current risk appears lower. Maintain a balanced Indian diet, walk 30 minutes daily, and re-check once a year after age 30.",
        "share": "👨‍👩‍👧 Check Your Parents' Risk — Share on WhatsApp",
        "phc": "🏥 Find Nearest Free PHC / Ayushman Arogya Mandir",
        "lab": "🩸 Book Home Blood Sugar / HbA1c Test",
        "consult": "🥗 Book Diet & Risk Review on WhatsApp",
        "disclaimer": "Disclaimer: AI screening tool for awareness and triage only. Not a medical diagnosis. Always consult a qualified doctor or CHO."
    },
    "हिंदी": {
        "title": "🩺 निःशुल्क डायबिटीज (शुगर) जोखिम जांच",
        "trust": "6.8 लाख भारतीय वयस्कों के डेटा (NFHS-5) पर आधारित • कोई लॉगिन नहीं • कोई डेटा सेव नहीं",
        "step1": "चरण 1 / 3: आपकी जानकारी",
        "step2": "चरण 2 / 3: शारीरिक माप",
        "step3": "चरण 3 / 3: स्वास्थ्य और आदतें",
        "next": "आगे बढ़ें →", "back": "← पीछे जाएं", "submit": "मेरा जोखिम जांचें", "reset": "किसी और की जांच करें",
        "high_title": "⚠️ अधिक जोखिम — शुगर की जांच कराएं",
        "high_msg": "आपकी उम्र और शारीरिक माप के अनुसार जोखिम अधिक है। कृपया 2 मिनट की ब्लड शुगर या HbA1c जांच कराएं।",
        "low_title": "✅ कम जोखिम",
        "low_msg": "वर्तमान में आपका जोखिम कम है। संतुलित आहार लें, रोज़ाना 30 मिनट टहलें और 30 वर्ष के बाद हर साल जांच कराएं।",
        "share": "👨‍👩‍👧 अपने माता-पिता की जांच करें — WhatsApp पर शेयर करें",
        "phc": "🏥 नजदीकी निःशुल्क PHC / आयुष्मान आरोग्य मंदिर खोजें",
        "lab": "🩸 घर बैठे ब्लड शुगर / HbA1c टेस्ट बुक करें",
        "consult": "🥗 WhatsApp पर डाइट और रिपोर्ट सलाह लें",
        "disclaimer": "अस्वीकरण: यह AI टूल केवल जागरूकता और प्रारंभिक जांच के लिए है। यह मेडिकल डायग्नोसिस नहीं है। हमेशा डॉक्टर या CHO से सलाह लें।"
    }
}

lang = st.radio("Language / भाषा", ["English", "हिंदी"], horizontal=True, label_visibility="collapsed")
txt = T[lang]

st.title(txt["title"])
st.markdown(f'<div class="trust-strip">{txt["trust"]}</div>', unsafe_allow_html=True)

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
            "state": str(STATES[state_name]), "state_name": state_name,
            "marital": marital, "education": education,
            "wealth": wealth_map[ration], "religion_cat": "Hindu"
        })
        st.session_state.step = 2
        st.rerun()

# ==============================================================================
# STEP 2: BODY MEASUREMENTS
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
# STEP 4: RESULT, PERSONALIZED TIPS, MONETIZATION & VIRAL SHARE
# ==============================================================================
elif st.session_state.step == 4:
    d = st.session_state.data
    model_cols = [
        'age', 'bmi', 'waist', 'whr', 'sex', 'residence', 'state', 'marital',
        'education', 'wealth', 'religion_cat', 'hypertension',
        'any_comorbidity', 'tobacco', 'alcohol', 'media_exposure'
    ]
    input_df = pd.DataFrame([{k: d[k] for k in model_cols}])
    prob = float(model.predict_proba(input_df)[0, 1])

    if d["wealth"] == "Poorest":
        cutoff, rule = 0.32, "Equity-Adjusted Rural/BPL Cutoff (32%)"
    elif d["residence"] == "Rural":
        cutoff, rule = 0.38, "Equity-Adjusted Rural Cutoff (38%)"
    else:
        cutoff, rule = 0.50, "Standard Urban Cutoff (50%)"

    is_high = prob >= cutoff
    bar_color = "#DC2626" if is_high else "#0D9488"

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

    # Personalized Indian Lifestyle Tips
    tips = []
    if d["bmi"] >= 23 or (d["sex"] == "Female" and d["waist"] >= 80) or (d["sex"] == "Male" and d["waist"] >= 90):
        tips.append("Walk 15 minutes right after dinner and swap refined evening snacks (biscuits/namkeen) for roasted chana, sprouts, or fruit.")
    if d["hypertension"] == "Yes":
        tips.append("High blood pressure and diabetes often occur together—check both BP and blood sugar together during clinic visits.")
    if d["tobacco"] == "Yes":
        tips.append("Cutting down tobacco significantly lowers insulin resistance and heart risk.")
    if not tips:
        tips.append("Keep up 30 minutes of daily brisk walking and limit sugary tea/cold drinks to keep risk low.")

    st.markdown("#### 💡 Actionable Next Steps")
    for t in tips[:3]:
        st.markdown(f"- {t}")

    # Dual-Action Next Steps (Free Public Health + Commercial Affiliate / Consult)
    if is_high:
        phc_url = "https://www.google.com/maps/search/Ayushman+Arogya+Mandir+OR+Primary+Health+Centre+near+me"
        consult_msg = urllib.parse.quote(
            f"Hi, I just completed the Diabetes Risk Check (Score: {prob*100:.1f}%, BMI: {d['bmi']}). I would like to book a diet/risk review."
        )
        consult_url = f"https://wa.me/{CONSULT_WHATSAPP}?text={consult_msg}"

        st.markdown(f'<a href="{phc_url}" target="_blank" class="action-btn btn-phc">{txt["phc"]}</a>', unsafe_allow_html=True)
        st.markdown(f'<a href="{LAB_AFFILIATE_URL}" target="_blank" class="action-btn btn-lab">{txt["lab"]}</a>', unsafe_allow_html=True)
        st.markdown(f'<a href="{consult_url}" target="_blank" class="action-btn btn-consult">{txt["consult"]}</a>', unsafe_allow_html=True)

    # Viral "Check Your Parents" WhatsApp Share
    share_msg = urllib.parse.quote(
        f"Check your parents' silent diabetes risk in 60 seconds — 100% free, no blood test or login needed (built on Indian NFHS-5 data): {APP_URL}"
    )
    st.markdown(f'<a href="https://wa.me/?text={share_msg}" target="_blank" class="action-btn btn-whatsapp">{txt["share"]}</a>', unsafe_allow_html=True)

    # Downloadable Result Summary Card (Free, Privacy-Safe)
    summary_text = (
        f"INDIA DIABETES RISK CHECK SUMMARY\n"
        f"---------------------------------\n"
        f"Risk Score: {prob*100:.1f}% ({'Higher Risk - Get Tested' if is_high else 'Lower Risk'})\n"
        f"Threshold Applied: {rule}\n"
        f"Age: {d['age']} yrs | Sex: {d['sex']} | State: {d['state_name']}\n"
        f"BMI: {d['bmi']} kg/m2 | Waist: {d['waist']} cm\n"
        f"Next Step: Show this summary at your nearest Ayushman Arogya Mandir (PHC) or lab for a confirmatory blood sugar test.\n"
        f"Tool Link: {APP_URL}\n"
    )
    st.download_button("📄 Download Result Summary (Show Doctor / CHO)", summary_text, file_name="diabetes_risk_summary.txt", use_container_width=True)

    st.caption(txt["disclaimer"])
    if st.button(txt["reset"], use_container_width=True):
        st.session_state.step = 1
        st.rerun()
