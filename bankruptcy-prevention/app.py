
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Bankruptcy Prevention System",
    page_icon=f"",
    layout="wide"
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "models" / "bankruptcy_model.pkl")

# Application title
st.title("Bankruptcy Prevention System")
st.write("Predict company bankruptcy risk using business and financial indicators.")

st.divider()

# Input section
st.subheader("Enter Company Risk Indicators")

col1, col2 = st.columns(2)

with col1:
    industrial_risk = st.selectbox("Industrial Risk", [0.0, 0.5, 1.0])
    management_risk = st.selectbox("Management Risk", [0.0, 0.5, 1.0])
    financial_flexibility = st.selectbox("Financial Flexibility", [0.0, 0.5, 1.0])

with col2:
    credibility = st.selectbox("Credibility", [0.0, 0.5, 1.0])
    competitiveness = st.selectbox("Competitiveness", [0.0, 0.5, 1.0])
    operating_risk = st.selectbox("Operating Risk", [0.0, 0.5, 1.0])

st.divider()

# Button Code
if st.button("Predict Bankruptcy"):

    input_data = pd.DataFrame([{
        "industrial_risk": industrial_risk,
        "management_risk": management_risk,
        "financial_flexibility": financial_flexibility,
        "credibility": credibility,
        "competitiveness": competitiveness,
        "operating_risk": operating_risk
    }])

    st.write("Company input data:")
    st.dataframe(input_data)

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    probability = model.predict_proba(input_data)[0]


    if prediction == 1:
        st.subheader("Final Assessment: High Bankruptcy Risk")
        st.metric("Bankruptcy Probability", f"{probability[1] * 100:.2f}%")
    else:
        st.subheader("Final Assessment: Low Bankruptcy Risk")
        st.metric("Bankruptcy Probability", f"{probability[1] * 100:.2f}%")

    
    st.subheader("Prediction Probability")

    st.write(f"Non-Bankruptcy: {probability[0] * 100:.2f}%")
    st.write(f"Bankruptcy: {probability[1] * 100:.2f}%")

    probability_df = pd.DataFrame({
        "Category": ["Non-Bankruptcy", "Bankruptcy"],
        "Probability (%)": probability * 100
    })

    st.bar_chart(probability_df.set_index("Category"))