from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="centered")

st.title("📊 Customer Churn Prediction System")
st.write(
    "Enter customer details below to estimate the likelihood of service discontinuation. "
    "**Note:** Predictions are statistical estimates based on historical data and are **not a guarantee**."
)

# Load the saved pipeline (scaler + encoder + RandomForest)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    BASE_DIR / "models" / "churn_model.joblib"
    if (BASE_DIR / "models" / "churn_model.joblib").exists()
    else BASE_DIR / "churn_model.joblib"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model from `{MODEL_PATH}`. Error: {e}")
    st.stop()

with st.form("churn_form"):
    st.subheader("1. Account & Billing")
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    with col2:
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=float(tenure * monthly_charges))
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    st.subheader("2. Services Subscribed")
    col3, col4, col5 = st.columns(3)
    with col3:
        gender = st.selectbox("Gender", ["Female", "Male"])
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes"])
    with col4:
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes"])
    with col5:
        device_protection = st.selectbox("Device Protection", ["No", "Yes"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes"])

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    # Compute the exact same engineered features used during training
    service_cols = [phone, multiple_lines, online_security, online_backup,
                    device_protection, tech_support, streaming_tv, streaming_movies]
    num_services = sum(1 for val in service_cols if val == "Yes")
    autopay = "Yes" if payment_method in ["Bank transfer (automatic)", "Credit card (automatic)"] else "No"

    input_df = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "num_services": num_services,
        "autopay": autopay,
    }])

    try:
        proba = model.predict_proba(input_df)[0][1]
        pred = int(proba >= 0.5)

        st.divider()
        if pred == 1:
            st.error(f"**Prediction: Likely to CHURN** (Estimated Probability: **{proba:.1%}**)")
            st.write("Suggested next step: Flag for human review and consider proactive retention outreach.")
        else:
            st.success(f"**Prediction: Likely to STAY** (Estimated Churn Probability: **{proba:.1%}**)")
            st.write("No immediate retention alert needed based on the current threshold (50%).")

        st.progress(float(proba))
        st.caption(
            "Disclaimer: This probability reflects historical patterns in the IBM Telco dataset. "
            "It does not guarantee future customer behavior and should support—not replace—human judgment."
        )
    except Exception as e:
        st.error(f"Prediction failed: {e}")