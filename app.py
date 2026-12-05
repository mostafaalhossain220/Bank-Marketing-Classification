
import streamlit as st
import pandas as pd
import joblib
import xgboost as xgb

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Bank Marketing AI",
    page_icon="🏦",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    .main {
        background-color: #f5f7fb;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(120deg, #102a43, #176b87);
        padding: 35px;
        border-radius: 15px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 34px;
    }

    .hero p {
        color: #e0f2fe;
        font-size: 16px;
    }

    .section-title {
        color: #102a43;
        font-size: 23px;
        font-weight: 700;
        margin-top: 15px;
    }

    div.stButton > button {
        background: #176b87;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 25px;
        font-weight: bold;
        width: 100%;
    }

    div.stButton > button:hover {
        background: #102a43;
        color: white;
    }

    [data-testid="stMetric"] {
        background: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    preprocessor = joblib.load("bank_preprocessor.pkl")

    classifier = xgb.XGBClassifier()
    classifier.load_model("bank_marketing_xgb.json")

    return preprocessor, classifier


preprocessor, model = load_model()


# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🏦 Bank Marketing Prediction System</h1>
    <p>Machine Learning-Based Customer Subscription Prediction</p>
    <p>Predict whether a customer is likely to subscribe to a bank term deposit.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- PROJECT OVERVIEW ----------------
st.markdown('<p class="section-title">📊 Project Overview</p>',
            unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Dataset Records", "45,211")

with col2:
    st.metric("ML Algorithm", "XGBoost")

with col3:
    st.metric("Prediction Type", "Binary Classification")

st.markdown("---")


# ---------------- CUSTOMER INPUT ----------------
st.markdown('<p class="section-title">👤 Customer Information</p>',
            unsafe_allow_html=True)

st.write("Provide the customer's information to generate a prediction.")

with st.container(border=True):

    st.markdown("#### Numeric Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age", min_value=18, max_value=100, value=35
        )

        balance = st.number_input(
            "Account Balance", value=1000
        )

    with col2:
        day = st.number_input(
            "Last Contact Day", min_value=1, max_value=31, value=15
        )

        campaign = st.number_input(
            "Current Campaign Contacts", min_value=1, value=1
        )

    with col3:
        pdays = st.number_input(
            "Days Since Previous Contact",
            min_value=-1,
            value=-1,
            help="-1 means the customer was not previously contacted."
        )

        previous = st.number_input(
            "Previous Contacts", min_value=0, value=0
        )

    st.markdown("---")
    st.markdown("#### Categorical Information")

    col4, col5, col6 = st.columns(3)

    with col4:
        job = st.selectbox("Job", [
            "admin.", "blue-collar", "entrepreneur", "housemaid",
            "management", "retired", "self-employed", "services",
            "student", "technician", "unemployed", "unknown"
        ])

        marital = st.selectbox(
            "Marital Status", ["married", "single", "divorced"]
        )

        education = st.selectbox(
            "Education", ["secondary", "tertiary", "primary", "unknown"]
        )

    with col5:
        default = st.selectbox(
            "Credit in Default", ["no", "yes"]
        )

        housing = st.selectbox(
            "Housing Loan", ["yes", "no"]
        )

        loan = st.selectbox(
            "Personal Loan", ["no", "yes"]
        )

    with col6:
        contact = st.selectbox(
            "Contact Type", ["cellular", "telephone", "unknown"]
        )

        month = st.selectbox("Last Contact Month", [
            "jan", "feb", "mar", "apr", "may", "jun",
            "jul", "aug", "sep", "oct", "nov", "dec"
        ])

        poutcome = st.selectbox(
            "Previous Campaign Outcome",
            ["unknown", "failure", "other", "success"]
        )


# ---------------- PREDICTION ----------------
st.markdown("---")
st.markdown('<p class="section-title">🔍 Customer Response Prediction</p>',
            unsafe_allow_html=True)

if st.button("🚀 Predict Customer Response", type="primary"):

    input_data = pd.DataFrame([{
        "age": age,
        "balance": balance,
        "day": day,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "poutcome": poutcome
    }])

    processed_data = preprocessor.transform(input_data)

    prediction = model.predict(processed_data)[0]

    probability = model.predict_proba(processed_data)[0][1]

    st.markdown("---")
    st.markdown("### 📈 Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if prediction == 1:
            st.success("YES — Customer is likely to subscribe.")
        else:
            st.warning("NO — Customer is unlikely to subscribe.")

    with result_col2:
        st.metric(
            "Subscription Probability",
            f"{probability * 100:.2f}%"
        )

    st.progress(float(probability))

    st.caption(
        "This result is a machine learning estimate, "
        "not a guarantee of the customer's actual decision."
    )


# ---------------- FOOTER ----------------
st.markdown("---")

st.markdown("""
<div style="text-align:center; color:gray; padding:15px;">
    <p><b>Bank Marketing Prediction System</b></p>
    <p>Developed using Python | Streamlit | Scikit-learn | XGBoost</p>
    <p>Machine Learning Classification Project</p>
</div>
""", unsafe_allow_html=True)
