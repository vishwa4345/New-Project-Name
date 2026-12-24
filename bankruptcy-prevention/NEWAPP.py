import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("bankruptcy_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Bankruptcy Prevention System",
    page_icon="📊",
    layout="centered"
)

# Application heading
st.title("🏢 Bankruptcy Prevention Classification")
st.write(
    "Enter the company's risk factors to predict its "
    "bankruptcy status."
)

st.subheader("Company Risk Assessment")

# Input fields
industrial_risk = st.selectbox(
    "Industrial Risk",
    [0, 0.5, 1],
    format_func=lambda x: {
        0: "Low",
        0.5: "Medium",
        1: "High"
    }[x]
)

management_risk = st.selectbox(
    "Management Risk",
    [0, 0.5, 1],
    format_func=lambda x: {
        0: "Low",
        0.5: "Medium",
        1: "High"
    }[x]
)

financial_flexibility = st.selectbox(
    "Financial Flexibility",
    [0, 0.5, 1],
    format_func=lambda x: {
        0: "Low",
        0.5: "Medium",
        1: "High"
    }[x]
)

credibility = st.selectbox(
    "Credibility",
    [0, 0.5, 1],
    format_func=lambda x: {
        0: "Low",
        0.5: "Medium",
        1: "High"
    }[x]
)

competitiveness = st.selectbox(
    "Competitiveness",
    [0, 0.5, 1],
    format_func=lambda x: {
        0: "Low",
        0.5: "Medium",
        1: "High"
    }[x]
)

operating_risk = st.selectbox(
    "Operating Risk",
    [0, 0.5, 1],
    format_func=lambda x: {
        0: "Low",
        0.5: "Medium",
        1: "High"
    }[x]
)

# Prediction button
if st.button("Predict Bankruptcy"):

    input_data = pd.DataFrame([{
        "industrial_risk": industrial_risk,
        "management_risk": management_risk,
        "financial_flexibility": financial_flexibility,
        "credibility": credibility,
        "competitiveness": competitiveness,
        "operating_risk": operating_risk
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Bankruptcy Predicted")
    else:
        st.success("✅ Non-Bankruptcy Predicted")

    st.metric(
        "Estimated Bankruptcy Probability",
        f"{probability[1] * 100:.2f}%"
    )

    st.caption(
        "This is an ML-based estimate, not a financial "
        "or investment decision."
    )
