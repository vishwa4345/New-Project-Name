import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Bankruptcy Prevention System",
    page_icon="📉",
    layout="wide"
)

# Load trained model once and cache it for fast performance
@st.cache_resource
def load_model(model_path: Path):
    return joblib.load(model_path)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "bankruptcy_model.pkl"

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"Model file not found at `{MODEL_PATH}`. Please check your folder path.")
    st.stop()

# Application title
st.title("Bankruptcy Prevention System")
st.write("Predict company bankruptcy risk using business and financial indicators.")

st.divider()

# Input section
st.subheader("Enter Company Risk Indicators")

LEVEL_LABELS = {0.0: "0.0 (Low)", 0.5: "0.5 (Medium)", 1.0: "1.0 (High)"}

col1, col2 = st.columns(2)

with col1:
    industrial_risk = st.selectbox("Industrial Risk", [0.0, 0.5, 1.0], format_func=LEVEL_LABELS.get)
    management_risk = st.selectbox("Management Risk", [0.0, 0.5, 1.0], format_func=LEVEL_LABELS.get)
    financial_flexibility = st.selectbox("Financial Flexibility", [0.0, 0.5, 1.0], format_func=LEVEL_LABELS.get)

with col2:
    credibility = st.selectbox("Credibility", [0.0, 0.5, 1.0], format_func=LEVEL_LABELS.get)
    competitiveness = st.selectbox("Competitiveness", [0.0, 0.5, 1.0], format_func=LEVEL_LABELS.get)
    operating_risk = st.selectbox("Operating Risk", [0.0, 0.5, 1.0], format_func=LEVEL_LABELS.get)

st.divider()

# Prediction logic (Model encoded: 0 = Bankruptcy, 1 = Non-Bankruptcy)
if st.button("Predict Bankruptcy", type="primary"):
    input_data = pd.DataFrame([{
        "industrial_risk": industrial_risk,
        "management_risk": management_risk,
        "financial_flexibility": financial_flexibility,
        "credibility": credibility,
        "competitiveness": competitiveness,
        "operating_risk": operating_risk
    }])

    st.write("Company input data:")
    st.dataframe(input_data, use_container_width=True)

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    bankruptcy_prob = probabilities[0] * 100
    non_bankruptcy_prob = probabilities[1] * 100

    st.subheader("Final Assessment")
    if prediction == 0:
        st.error("⚠️ High Bankruptcy Risk")
    else:
        st.success("✅ Low Bankruptcy Risk")

    st.metric("Bankruptcy Probability", f"{bankruptcy_prob:.2f}%")

    st.subheader("Prediction Probability")
    st.write(f"**Non-Bankruptcy:** {non_bankruptcy_prob:.2f}%")
    st.write(f"**Bankruptcy:** {bankruptcy_prob:.2f}%")

    probability_df = pd.DataFrame({
        "Category": ["Non-Bankruptcy", "Bankruptcy"],
        "Probability (%)": [non_bankruptcy_prob, bankruptcy_prob]
    })

    st.bar_chart(probability_df.set_index("Category"))