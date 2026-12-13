
import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="CardioCheck | Heart Health",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F3F7FC;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #102A43;
}

[data-testid="stSidebar"] * {
    color: white !important;
}


/* Headings */
h1, h2, h3,
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
div[data-testid="stMarkdownContainer"] h1,
div[data-testid="stMarkdownContainer"] h2,
div[data-testid="stMarkdownContainer"] h3 {
    color: #123B63 !important;
    font-weight: 700;
}

/* Keep hero heading white */
.hero h1 {
    color: #FFFFFF !important;
}

/* Main text */
.stMarkdown p {
    color: #334E68 !important;
}


/* Paragraphs and labels */
p, label {
    color: #334E68;
}

/* Input fields */
div[data-baseweb="input"] input {
    background-color: white;
    border-radius: 8px;
}

div[data-baseweb="select"] > div {
    background-color: white;
    border-radius: 8px;
}

/* Buttons */
.stButton > button {
    background-color: #1479C9;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
    transition: 0.3s;
}

.stButton > button:hover {
    background-color: #0B4F83;
    color: white;
}

/* Cards */
.info-card {
    background-color: white;
    padding: 22px;
    border-radius: 14px;
    border-left: 5px solid #1479C9;
    box-shadow: 0 3px 12px rgba(16, 42, 67, 0.07);
    margin-bottom: 15px;
}

.result-card {
    background-color: white;
    padding: 25px;
    border-radius: 14px;
    border: 1px solid #D9E6F2;
    box-shadow: 0 3px 12px rgba(16, 42, 67, 0.07);
    margin-top: 15px;
    margin-bottom: 15px;
}

.hero {
    background: linear-gradient(120deg, #123B63, #1479C9);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
}

.hero p {
    color: #EAF4FF;
    font-size: 16px;
}

.footer {
    text-align: center;
    color: #627D98;
    font-size: 13px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

# ---------------- LOAD MODEL ----------------

model_path = "random_forest_model.pkl"
imputer_path = "imputer.pkl"
scaler_path = "scaler.pkl"

st.sidebar.markdown("# ❤️ CardioCheck")
st.sidebar.markdown("### Heart Health Assistant")
st.sidebar.divider()

st.sidebar.markdown("**Navigation**")
st.sidebar.markdown("🏠 Home")
st.sidebar.markdown("🩺 Risk Assessment")
st.sidebar.markdown("📊 Prediction Results")

st.sidebar.divider()

st.sidebar.info(
    "Educational machine learning project. "
    "Not a substitute for professional medical advice."
)

if not all(os.path.exists(p) for p in [
    model_path, imputer_path, scaler_path
]):
    st.error("Model files not found. Please check GitHub files.")
    st.stop()

try:
    model = joblib.load(model_path)
    imputer = joblib.load(imputer_path)
    scaler = joblib.load(scaler_path)

except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()




# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">
    <h1>❤️ CardioCheck</h1>
    <p>Smart Heart Disease Risk Screening Assistant</p>
    <p>
        A machine learning based educational tool
        for heart health risk assessment.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- INTRODUCTION ----------------

st.markdown("## Welcome to CardioCheck")

st.markdown("""
<div class="info-card">
    <h3>🩺 Patient Health Assessment</h3>
    <p>
        Enter the patient's health information below.
        Our trained Random Forest model will generate
        an educational heart disease risk prediction.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("### Enter Patient Information")

st.caption(
    "Please enter all 13 health features using the available controls."
)


# ---------------- INPUT FORM ----------------

with st.form("patient_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### 👤 Personal Information")

        age = st.number_input(
            "Age (years)", 1, 100, 45
        )

        sex = st.selectbox(
            "Sex",
            [0, 1],
            format_func=lambda x: "Female (0)" if x == 0 else "Male (1)"
        )

        st.markdown("#### ❤️ Heart Measurements")

        cp = st.selectbox(
            "Chest Pain Type (cp)",
            [1, 2, 3, 4]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            80, 250, 120
        )

        chol = st.number_input(
            "Serum Cholesterol (mg/dl)",
            100, 600, 200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [0, 1],
            format_func=lambda x: "No (0)" if x == 0 else "Yes (1)"
        )

        restecg = st.selectbox(
            "Resting ECG Result",
            [0, 1, 2]
        )

    with col2:

        st.markdown("#### 🏥 Exercise & Heart Function")

        thalach = st.number_input(
            "Maximum Heart Rate Achieved",
            60, 250, 150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1],
            format_func=lambda x: "No (0)" if x == 0 else "Yes (1)"
        )

        oldpeak = st.number_input(
            "ST Depression (oldpeak)",
            0.0, 10.0, 1.0, step=0.1
        )

        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            [1, 2, 3]
        )

        ca = st.selectbox(
            "Number of Major Vessels (ca)",
            [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Thal",
            [3, 6, 7]
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🔍 Predict Heart Disease Risk"
    )


# ---------------- PREDICTION ----------------

if submitted:

    feature_names = [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal"
    ]

    patient_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalach, exang,
        oldpeak, slope, ca, thal
    ]], columns=feature_names)

    try:

        # Apply saved preprocessing
        processed_data = imputer.transform(patient_data)
        processed_data = scaler.transform(processed_data)

        # Model prediction
        prediction = model.predict(processed_data)[0]

        probability = model.predict_proba(
            processed_data
        )[0][1]

        st.markdown("---")
        st.markdown("## 📊 Prediction Results")

       
        result_col1, result_col2 = st.columns(2)

        with result_col1:
            with st.container(border=True):
                st.subheader("Prediction")

                if prediction == 1:
                    st.error("Higher Risk Indicated")
                else:
                    st.success("Lower Risk Indicated")

        with result_col2:
            with st.container(border=True):
                st.subheader("Estimated Probability")
                st.metric(
                    "Model Estimated Probability",
                    f"{probability * 100:.2f}%"
                )

        st.subheader("Risk Probability Indicator")
        st.progress(float(probability))


        with result_col1:

            st.markdown(
                '<div class="result-card">'
                '<h3>Prediction</h3>',
                unsafe_allow_html=True
            )

            if prediction == 1:
                st.error("Higher Risk Indicated")
            else:
                st.success("Lower Risk Indicated")

            st.markdown("</div>", unsafe_allow_html=True)

        with result_col2:

            st.markdown(
                '<div class="result-card">'
                '<h3>Estimated Probability</h3>',
                unsafe_allow_html=True
            )

            st.metric(
                "Model Estimated Probability",
                f"{probability * 100:.2f}%"
            )

            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Risk Probability Indicator")

        st.progress(float(probability))

        st.caption(
            "This percentage is the model's estimated probability "
            "for the positive class, not a clinically validated "
            "measure of an individual's actual risk."
        )

        st.warning(
            "Important: This result is generated by an academic "
            "machine learning model. It is not a medical diagnosis. "
            "Please consult a qualified healthcare professional "
            "for medical advice or assessment."
        )

    except Exception as e:

        st.error(f"Prediction error: {e}")


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<div class="footer">
    <b>CardioCheck</b> | Heart Disease Risk Screening Assistant
    <br>
    Developed as an academic Machine Learning project.
    <br>
    Educational use only — not intended for clinical diagnosis.
</div>
""", unsafe_allow_html=True)
