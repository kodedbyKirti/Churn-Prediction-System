import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f5f7fb 0%, #eef3f9 100%);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: #102a43;
    }
    [data-testid="stSidebar"] * {
        color: #f4f7fb;
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e8edf3;
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 4px 14px rgba(16, 42, 67, 0.06);
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        padding: 0 22px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        border-bottom: 3px solid #2563eb;
    }
    .hero {
        background: linear-gradient(120deg, #102a43 0%, #1d4ed8 100%);
        color: white;
        border-radius: 18px;
        padding: 26px 32px;
        margin-bottom: 18px;
    }
    .hero h1 {
        margin: 0;
        font-size: 34px;
    }
    .hero p {
        margin: 8px 0 0 0;
        color: #dbeafe;
    }
    .insight-card {
        background: white;
        border-radius: 14px;
        border: 1px solid #e8edf3;
        padding: 18px;
        height: 100%;
    }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/business-contact.png",
        width=72
    )
    st.markdown("## Churn Intelligence")
    st.caption("Decision support workspace")
    st.divider()
    st.markdown("**Model status**")
    st.success("Model loaded")
    st.markdown("**Risk thresholds**")
    st.caption("High: 70% or more")
    st.caption("Medium: 40%–69%")
    st.caption("Low: below 40%")
    st.divider()
    st.caption("AI-assisted guidance • ML-powered prediction")

@st.cache_resource
def load_model():

    with open("customer_churn_model.pkl", "rb") as f:
        model_data = pickle.load(f)

    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    return model_data["model"], model_data["features_names"], encoders


loaded_model, feature_names, encoders = load_model()


st.markdown("""
<div class="hero">
    <h1>Customer Retention Intelligence</h1>
    <p>AI-assisted churn prediction and retention decision support</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# TWO MODES
# ==========================================

mode1, mode2 = st.tabs([
    "👤 Individual Prediction",
    "📁 Bulk CSV Prediction"
])

with mode1:

    st.header("Individual Customer Prediction")

    st.write(
        "Enter the details of one customer to predict "
        "their probability of churn."
    )

    col1, col2, col3 = st.columns(3)


    # -----------------------------
    # CUSTOMER INFORMATION
    # -----------------------------

    with col1:

        gender = st.selectbox(
            "Gender",
            encoders["gender"].classes_
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        partner = st.selectbox(
            "Partner",
            encoders["Partner"].classes_
        )

        dependents = st.selectbox(
            "Dependents",
            encoders["Dependents"].classes_
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=100,
            value=12
        )

        phone_service = st.selectbox(
            "Phone Service",
            encoders["PhoneService"].classes_
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            encoders["MultipleLines"].classes_
        )


    # -----------------------------
    # INTERNET SERVICES
    # -----------------------------

    with col2:

        internet_service = st.selectbox(
            "Internet Service",
            encoders["InternetService"].classes_
        )

        online_security = st.selectbox(
            "Online Security",
            encoders["OnlineSecurity"].classes_
        )

        online_backup = st.selectbox(
            "Online Backup",
            encoders["OnlineBackup"].classes_
        )

        device_protection = st.selectbox(
            "Device Protection",
            encoders["DeviceProtection"].classes_
        )

        tech_support = st.selectbox(
            "Tech Support",
            encoders["TechSupport"].classes_
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            encoders["StreamingTV"].classes_
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            encoders["StreamingMovies"].classes_
        )


    # -----------------------------
    # BILLING INFORMATION
    # -----------------------------

    with col3:

        contract = st.selectbox(
            "Contract",
            encoders["Contract"].classes_
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            encoders["PaperlessBilling"].classes_
        )

        payment_method = st.selectbox(
            "Payment Method",
            encoders["PaymentMethod"].classes_
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=50.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=500.0
        )


    # -----------------------------
    # CREATE INPUT DATAFRAME
    # -----------------------------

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


    if st.button(
        "🔮 Predict Churn",
        type="primary",
        key="individual_predict"
    ):

        input_df = pd.DataFrame([input_data])


        # Encode categorical columns

        for column, encoder in encoders.items():

            if column in input_df.columns:

                input_df[column] = encoder.transform(
                    input_df[column]
                )


        # Ensure correct feature order

        input_df = input_df[feature_names]


        # Prediction

        prediction = loaded_model.predict(
            input_df
        )[0]

        probability = loaded_model.predict_proba(
            input_df
        )[0][1] * 100


        # Result

        st.divider()
        if probability >= 70:
            risk_label, risk_color = "HIGH RISK", "🔴"
        elif probability >= 40:
            risk_label, risk_color = "MEDIUM RISK", "🟡"
        else:
            risk_label, risk_color = "LOW RISK", "🟢"

        result_col, advice_col = st.columns([1, 2])

        with result_col:
            st.markdown('<div class="insight-card">', unsafe_allow_html=True)
            st.metric("Churn probability", f"{probability:.1f}%")
            st.progress(min(max(probability / 100, 0.0), 1.0))
            st.markdown(f"### {risk_color} {risk_label}")
            st.markdown(
                "**Likely outcome:** Churn"
                if prediction == 1
                else "**Likely outcome:** Stay"
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with advice_col:
            st.markdown('<div class="insight-card">', unsafe_allow_html=True)
            st.markdown("### AI Retention Insight")

            factors = []
            if contract == "Month-to-month":
                factors.append("month-to-month contract")
            if tenure < 12:
                factors.append("short customer tenure")
            if monthly_charges >= 80:
                factors.append("high monthly charges")
            if tech_support in ["No", "No internet service"]:
                factors.append("limited technical support")
            if paperless_billing == "Yes":
                factors.append("paperless billing")

            if probability >= 70:
                st.error("Immediate retention action is recommended.")
                st.write(
                    "Suggested next step: offer a personalized plan review, "
                    "consider a contract incentive, and prioritize proactive support."
                )
            elif probability >= 40:
                st.warning("Monitor this customer and provide proactive support.")
                st.write(
                    "Suggested next step: check satisfaction and offer an upsell "
                    "or plan optimization only if it addresses a genuine need."
                )
            else:
                st.success("This customer shows a lower churn risk.")
                st.write(
                    "Suggested next step: maintain service quality and use "
                    "loyalty communications to strengthen the relationship."
                )

            if factors:
                st.caption("Key factors detected: " + ", ".join(factors) + ".")
            st.markdown("</div>", unsafe_allow_html=True)


# ==========================================================
# MODE 2 — BULK CSV PREDICTION
# ==========================================================

with mode2:

    st.header("Bulk Customer Prediction")

    st.write(
        "Upload a CSV containing customer data. "
        "The system will automatically predict churn "
        "for every customer."
    )


    # -----------------------------
    # CSV UPLOAD
    # -----------------------------

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        key="bulk_upload"
    )


    if uploaded_file is not None:

        # Read CSV

        original_df = pd.read_csv(
            uploaded_file
        )


        st.subheader(
            "Uploaded Customer Data"
        )

        st.write(
            f"Customers found: **{len(original_df)}**"
        )

        st.dataframe(
            original_df.head(10),
            use_container_width=True
        )


        # Copy for prediction

        prediction_df = original_df.copy()

        actual_churn = None
        if "Churn" in original_df.columns:
            churn_labels = (
                original_df["Churn"]
                .astype("string")
                .str.strip()
                .str.lower()
            )
            if churn_labels.notna().all() and churn_labels.isin(["yes", "no"]).all():
                actual_churn = churn_labels.eq("yes").astype(int).to_numpy()
            else:
                st.warning(
                    "Accuracy could not be calculated: the Churn column must "
                    "contain only Yes/No actual outcomes."
                )
        else:
            st.info(
                "Upload a CSV with a Churn column containing actual Yes/No "
                "outcomes to see model accuracy."
            )


        # -----------------------------
        # REMOVE UNNECESSARY COLUMNS
        # -----------------------------

        if "customerID" in prediction_df.columns:

            prediction_df = prediction_df.drop(
                columns=["customerID"]
            )


        # Churn is the target variable.
        # If it exists in the uploaded dataset,
        # remove it before prediction.

        if "Churn" in prediction_df.columns:

            prediction_df = prediction_df.drop(
                columns=["Churn"]
            )


        # -----------------------------
        # FIX TOTAL CHARGES
        # -----------------------------

        if "TotalCharges" in prediction_df.columns:

            prediction_df["TotalCharges"] = (

                prediction_df["TotalCharges"]
                .replace(" ", "0.0")
                .astype(float)

            )


        try:

            # -----------------------------
            # ENCODE CATEGORICAL DATA
            # -----------------------------

            for column, encoder in encoders.items():

                if column in prediction_df.columns:

                    prediction_df[column] = encoder.transform(
                        prediction_df[column]
                    )


            # -----------------------------
            # CHECK FEATURES
            # -----------------------------

            missing_features = [

                feature
                for feature in feature_names
                if feature not in prediction_df.columns

            ]


            if missing_features:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_features)
                )

                st.stop()


            # Correct feature order

            prediction_df = prediction_df[
                feature_names
            ]


            # -----------------------------
            # MAKE PREDICTIONS
            # -----------------------------

            predictions = loaded_model.predict(
                prediction_df
            )

            probabilities = (
                loaded_model
                .predict_proba(prediction_df)[:, 1]
                * 100
            )


            # -----------------------------
            # CREATE RESULTS
            # -----------------------------

            results_df = original_df.copy()


            results_df["Predicted Churn"] = [

                "Churn" if prediction == 1
                else "No Churn"

                for prediction in predictions

            ]


            results_df["Churn Probability (%)"] = (

                probabilities.round(2)

            )


            results_df["Risk Level"] = [

                "High" if probability >= 70

                else "Medium" if probability >= 40

                else "Low"

                for probability in probabilities

            ]


            # -----------------------------
            # SUCCESS
            # -----------------------------

            st.success(
                "✅ Predictions completed successfully!"
            )


            # -----------------------------
            # SUMMARY
            # -----------------------------

            st.subheader(
                "📊 Prediction Summary"
            )


            total_customers = len(
                results_df
            )

            churn_count = sum(
                predictions == 1
            )

            high_risk = sum(
                results_df["Risk Level"] == "High"
            )

            medium_risk = sum(
                results_df["Risk Level"] == "Medium"
            )

            low_risk = sum(
                results_df["Risk Level"] == "Low"
            )

            accuracy = (
                (actual_churn == predictions).mean() * 100
                if actual_churn is not None
                else None
            )

            col1, col2, col3, col4, col5, col6 = st.columns(6)

            col1.metric("Total Customers", f"{total_customers:,}")
            col2.metric("Predicted Churn", f"{churn_count:,}")
            col3.metric(
                "Accuracy",
                f"{accuracy:.1f}%" if accuracy is not None else "N/A"
            )
            col4.metric("High Risk", f"{high_risk:,}")
            col5.metric("Medium Risk", f"{medium_risk:,}")
            col6.metric("Low Risk", f"{low_risk:,}")

            chart_col, insight_col = st.columns([2, 1])

            risk_counts = pd.DataFrame({
                "Customer count": [
                    low_risk,
                    medium_risk,
                    high_risk
                ]
            }, index=["Low", "Medium", "High"])

            with chart_col:
                st.markdown("#### Risk distribution")
                st.bar_chart(risk_counts)

            with insight_col:
                st.markdown('<div class="insight-card">', unsafe_allow_html=True)
                st.markdown("#### AI Portfolio Insight")
                churn_rate = (
                    churn_count / total_customers * 100
                    if total_customers else 0
                )
                st.write(
                    f"**{churn_rate:.1f}%** of customers are predicted to churn "
                    f"and **{high_risk:,}** require immediate attention."
                )
                if high_risk:
                    st.info(
                        "Recommended: start with high-risk customers, "
                        "then review contract and tenure segments."
                    )
                else:
                    st.success(
                        "No high-risk customers were detected in this upload."
                    )
                st.markdown("</div>", unsafe_allow_html=True)


            # -----------------------------
            # RESULTS
            # -----------------------------

            st.subheader(
                "📋 Prediction Results"
            )

            filter_col, search_col = st.columns([1, 2])
            with filter_col:
                selected_risk = st.selectbox(
                    "Filter by risk",
                    ["All", "High", "Medium", "Low"]
                )
            with search_col:
                search_text = st.text_input(
                    "Search uploaded rows",
                    placeholder="Enter a value such as a contract or payment method"
                )

            filtered_results = results_df.copy()
            if selected_risk != "All":
                filtered_results = filtered_results[
                    filtered_results["Risk Level"] == selected_risk
                ]
            if search_text:
                filtered_results = filtered_results[
                    filtered_results.astype(str).apply(
                        lambda row: row.str.contains(search_text, case=False, regex=False).any(),
                        axis=1
                    )
                ]

            st.dataframe(
                filtered_results,
                use_container_width=True
            )


            # -----------------------------
            # HIGH RISK CUSTOMERS
            # -----------------------------

            st.subheader(
                "🔴 High-Risk Customers"
            )


            high_risk_df = results_df[
                results_df["Risk Level"] == "High"
            ]


            if len(high_risk_df) > 0:

                st.dataframe(
                    high_risk_df,
                    use_container_width=True
                )

            else:

                st.info(
                    "No high-risk customers detected."
                )


            # -----------------------------
            # DOWNLOAD RESULTS
            # -----------------------------

            csv_data = results_df.to_csv(
                index=False
            )


            st.download_button(
                label="⬇️ Download Prediction Results",
                data=csv_data,
                file_name="churn_prediction_results.csv",
                mime="text/csv",
                key="download_results"
            )


        except Exception as e:

            st.error(
                f"❌ Error while processing the CSV: {e}"
            )