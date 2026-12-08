
import streamlit as st
import pandas as pd
import pickle


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL AND ENCODERS
# --------------------------------------------------

with open("customer_churn_model.pkl", "rb") as f:
    model_data = pickle.load(f)

loaded_model = model_data["model"]
feature_names = model_data["features_names"]

with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📊 Telecom Customer Churn Prediction")
st.write(
    "Enter customer details below to predict whether the customer "
    "is likely to churn."
)

st.divider()


# --------------------------------------------------
# CUSTOMER INFORMATION
# --------------------------------------------------

st.header("👤 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

with col2:
    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

with col3:
    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )


col1, col2, col3 = st.columns(3)

with col1:
    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

with col2:
    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=72,
        value=12
    )

with col3:
    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )


# --------------------------------------------------
# SERVICES
# --------------------------------------------------

st.header("📡 Services")

col1, col2, col3 = st.columns(3)

with col1:
    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

with col2:
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

with col3:
    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )


col1, col2, col3 = st.columns(3)

with col1:
    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

with col2:
    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

with col3:
    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )


col1, col2 = st.columns(2)

with col1:
    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

with col2:
    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )


# --------------------------------------------------
# BILLING INFORMATION
# --------------------------------------------------

st.header("💳 Billing Information")

col1, col2, col3 = st.columns(3)

with col1:
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

with col2:
    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

with col3:
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


col1, col2 = st.columns(2)

with col1:
    monthly_charges = st.number_input(
        "Monthly Charges (₹)",
        min_value=0.0,
        value=50.0,
        step=1.0
    )

with col2:
    total_charges = st.number_input(
        "Total Charges (₹)",
        min_value=0.0,
        value=600.0,
        step=10.0
    )


st.divider()


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("🔮 Predict Churn", use_container_width=True):

    input_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    input_df = pd.DataFrame([input_data])


    # Encode categorical features
    for column, encoder in encoders.items():
        input_df[column] = encoder.transform(input_df[column])


    # Make sure feature order is exactly the same
    input_df = input_df[feature_names]


    # Prediction
    prediction = loaded_model.predict(input_df)[0]

    probabilities = loaded_model.predict_proba(input_df)[0]

    churn_probability = probabilities[1] * 100


    # --------------------------------------------------
    # RESULT
    # --------------------------------------------------

    st.subheader("📋 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:

        if prediction == 1:
            st.error("⚠️ Customer is likely to CHURN")
        else:
            st.success("✅ Customer is likely to STAY")

    with col2:
        st.metric(
            "Churn Probability",
            f"{churn_probability:.2f}%"
        )


    # Risk level

    if churn_probability >= 70:
        risk = "HIGH"
        st.error("🔴 Risk Level: HIGH")

    elif churn_probability >= 40:
        risk = "MEDIUM"
        st.warning("🟡 Risk Level: MEDIUM")

    else:
        risk = "LOW"
        st.success("🟢 Risk Level: LOW")


    # Probability bar

    st.write("### Churn Probability")

    st.progress(int(churn_probability))

    st.caption(
        f"The model estimates a {churn_probability:.2f}% probability "
        "that this customer will churn."
    )





    