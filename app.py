import streamlit as st
import pandas as pd
import joblib

# ----------------------------------------------------
# Page Configuration
# ----------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ----------------------------------------------------
# Load Model
# ----------------------------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("models/customer_churn_xgboost_model.pkl")
    feature_names = joblib.load("models/model_features.pkl")
    scaler = joblib.load("models/model_scaler.pkl")
    return model, feature_names, scaler

model, feature_names, scaler = load_model()

# ----------------------------------------------------
# Title
# ----------------------------------------------------

st.title("📊 Customer Churn Prediction Dashboard")

st.markdown("""
This application predicts whether a telecom customer is likely to **Churn**
using a trained **XGBoost Machine Learning Model**.
""")

st.caption("📂 Dataset: **IBM Telco Customer Churn (7,043 customers)**")


col1, col2 = st.columns([2, 1])

with col1:
    st.info(
        """
### 📋 About this Application

This machine learning application predicts whether a telecom customer is likely to **leave (Churn)** or **remain (Stay)** with the company.

The prediction is generated using a trained **XGBoost Classifier**, which analyzes customer demographics, subscribed services, contract details, and billing information.
"""
    )

with col2:
    st.success(
        """
### 🚀 How to Use

1. Fill customer details from the sidebar.
2. Click **Predict Churn**.
3. Review the prediction and probability.
"""
    )

# ----------------------------------------------------
# Sidebar
# ----------------------------------------------------

st.sidebar.title("Customer Information")

with st.sidebar.form("prediction_form"):

    st.subheader("👤 Personal Information")

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    SeniorCitizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    Partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    Dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    tenure = st.slider(
        "Tenure (Months)",
        0,
        72,
        12
    )

    st.subheader("📡 Services")

    PhoneService = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    MultipleLines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    InternetService = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    OnlineSecurity = st.selectbox(
        "Online Security",
        ["No", "Yes", "No internet service"]
    )

    OnlineBackup = st.selectbox(
        "Online Backup",
        ["No", "Yes", "No internet service"]
    )

    DeviceProtection = st.selectbox(
        "Device Protection",
        ["No", "Yes", "No internet service"]
    )

    TechSupport = st.selectbox(
        "Tech Support",
        ["No", "Yes", "No internet service"]
    )

    StreamingTV = st.selectbox(
        "Streaming TV",
        ["No", "Yes", "No internet service"]
    )

    StreamingMovies = st.selectbox(
        "Streaming Movies",
        ["No", "Yes", "No internet service"]
    )

    st.subheader("💳 Billing")

    Contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    PaperlessBilling = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    MonthlyCharges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    TotalCharges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=500.0
    )

    submitted = st.form_submit_button(
        "🚀 Predict Churn",
        use_container_width=True
    )

# ----------------------------------------------------
# Raw Input Data
# ----------------------------------------------------

input_data = pd.DataFrame({
    "gender": [gender],
    "SeniorCitizen": [SeniorCitizen],
    "Partner": [Partner],
    "Dependents": [Dependents],
    "tenure": [tenure],
    "PhoneService": [PhoneService],
    "MultipleLines": [MultipleLines],
    "InternetService": [InternetService],
    "OnlineSecurity": [OnlineSecurity],
    "OnlineBackup": [OnlineBackup],
    "DeviceProtection": [DeviceProtection],
    "TechSupport": [TechSupport],
    "StreamingTV": [StreamingTV],
    "StreamingMovies": [StreamingMovies],
    "Contract": [Contract],
    "PaperlessBilling": [PaperlessBilling],
    "PaymentMethod": [PaymentMethod],
    "MonthlyCharges": [MonthlyCharges],
    "TotalCharges": [TotalCharges]
})

# ----------------------------------------------------
# Preprocessing Function
# ----------------------------------------------------

def preprocess_input(df, feature_names):

    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    binary_cols = [
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling"
    ]

    for col in binary_cols:
        df[col] = df[col].map({"Yes": 1, "No": 0})

    df["gender"] = df["gender"].map({
        "Male": 1,
        "Female": 0
    })

    categorical_cols = [
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaymentMethod"
    ]

    df = pd.get_dummies(
        df,
        columns=categorical_cols,
        drop_first=True,
        dtype=int
    )

    df = df.reindex(
        columns=feature_names,
        fill_value=0
    )

    num_cols = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AverageCharge",
    "NumServices"
    ]

    df[num_cols] = scaler.transform(df[num_cols])

    return df


processed_data = preprocess_input(
    input_data,
    feature_names
)

# Predict Button

if submitted:

    with st.spinner("Analyzing customer data..."):

        prediction = model.predict(processed_data)[0]
        probability = model.predict_proba(processed_data)[0][1]

    st.markdown("---")

    # Display Metrics

    col1, space, col2 = st.columns([2, 1, 2])

    with col1:

        if prediction == 1:
            st.metric(
                label="Prediction",
                value="🔴 Churn"
            )
        else:
            st.metric(
                label="Prediction",
                value="🟢 Likely to Stay"
            )
    with col2:

        st.metric(
            label="Churn Probability",
            value=f"{probability:.2%}"
        )

    

    st.markdown("### 📈 Churn Risk")

    st.progress(float(probability))

    if probability >= 0.80:
        st.error("Very High Risk Customer")

    elif probability >= 0.60:
        st.warning("High Risk Customer")

    elif probability >= 0.40:
        st.info("Moderate Risk Customer")

    else:
        st.success("Low Risk Customer")

    st.markdown("---")

    st.subheader("Prediction Summary")

    summary = pd.DataFrame({
        "Prediction": [
            "Churn" if prediction == 1 else "No Churn"
        ],
        "Probability": [
            f"{probability:.2%}"
        ],
        "Model": [
            "XGBoost"
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    with st.expander("📋 View Customer Input"):

        st.dataframe(
            input_data,
            use_container_width=True
        )

 
st.markdown("---")


st.caption(
"""
Developed by **Fahad Rizvi**

Machine Learning Model: **XGBoost**

Built with **Python • Streamlit • Scikit-Learn**
"""
)