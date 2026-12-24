import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Bankruptcy Prevention System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------
st.markdown("""
<style>
    .hero-banner {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 26px 30px;
        border-radius: 14px;
        color: white;
        margin-bottom: 18px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    }
    .hero-banner h1 {
        color: #ffffff;
        margin-bottom: 6px;
        font-size: 2.0rem;
    }
    .hero-banner p {
        color: #d9e6eb;
        font-size: 1.02rem;
        margin-bottom: 0;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Paths & Helper Functions
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "bankruptcy_model.pkl"
IMAGES_DIR = BASE_DIR / "images"

def get_image_path(image_name: str):
    """Finds image_name with .png, .jpg, or .jpeg extension inside images/ folder."""
    for ext in [".png", ".jpg", ".jpeg", ".webp"]:
        candidate = IMAGES_DIR / f"{image_name}{ext}"
        if candidate.exists():
            return str(candidate)
    return None

def render_local_image(image_name: str, fallback_emoji: str, width: int = None, use_container_width: bool = False):
    """Displays local image if found, otherwise shows a clean fallback emoji."""
    img_path = get_image_path(image_name)
    if img_path:
        if use_container_width:
            st.image(img_path, use_container_width=True)
        else:
            st.image(img_path, width=width)
    else:
        st.markdown(f"<div style='font-size:3rem; text-align:center;'>{fallback_emoji}</div>", unsafe_allow_html=True)

def render_pie_chart(non_bankruptcy_pct: float, bankruptcy_pct: float, title: str = "Risk Proportion Split"):
    """Renders a clean Donut/Pie chart using pure CSS conic-gradient (no plotly/pyplot required)."""
    safe_angle = max(0.0, min(100.0, non_bankruptcy_pct))
    html_chart = f"""
    <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:18px; text-align:center;">
        <div style="font-weight:600; font-size:1rem; color:#1e293b; margin-bottom:14px;">{title}</div>
        <div style="
            width: 190px;
            height: 190px;
            border-radius: 50%;
            margin: 0 auto 16px auto;
            background: conic-gradient(#16A34A 0% {safe_angle:.2f}%, #DC2626 {safe_angle:.2f}% 100%);
            display: flex;
            align-items: center;
            justify-content: center;
        ">
            <div style="
                width: 105px;
                height: 105px;
                background: #ffffff;
                border-radius: 50%;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                box-shadow: inset 0 1px 4px rgba(0,0,0,0.08);
            ">
                <span style="font-size:0.75rem; color:#64748b;">Bankruptcy</span>
                <span style="font-size:1.1rem; font-weight:700; color:#DC2626;">{bankruptcy_pct:.1f}%</span>
            </div>
        </div>
        <div style="display:flex; justify-content:center; gap:20px; font-size:0.88rem; color:#334155;">
            <span><span style="display:inline-block; width:11px; height:11px; background:#16A34A; border-radius:2px; margin-right:6px;"></span>Non-Bankruptcy ({non_bankruptcy_pct:.1f}%)</span>
            <span><span style="display:inline-block; width:11px; height:11px; background:#DC2626; border-radius:2px; margin-right:6px;"></span>Bankruptcy ({bankruptcy_pct:.1f}%)</span>
        </div>
    </div>
    """
    st.markdown(html_chart, unsafe_allow_html=True)

# ---------------------------------------------------------
# Load Trained Model
# ---------------------------------------------------------
@st.cache_resource
def load_model(model_path: Path):
    return joblib.load(model_path)

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"Model file not found at `{MODEL_PATH}`. Please check your folder path.")
    st.stop()

# ---------------------------------------------------------
# Initialize Session State for History
# ---------------------------------------------------------
if "history" not in st.session_state:
    st.session_state["history"] = []

FEATURE_COLS = [
    "industrial_risk",
    "management_risk",
    "financial_flexibility",
    "credibility",
    "competitiveness",
    "operating_risk"
]

LEVEL_LABELS = {0.0: "0.0 (Low)", 0.5: "0.5 (Medium)", 1.0: "1.0 (High)"}

# ---------------------------------------------------------
# Sidebar Navigation (Uses bank.png as Logo)
# ---------------------------------------------------------
with st.sidebar:
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        render_local_image("bank", "🏦", use_container_width=True)

    st.markdown("<h2 style='text-align:center; margin-top:4px;'>FinGuard AI</h2>", unsafe_allow_html=True)
    st.caption("Corporate Solvency & Bankruptcy Risk Intelligence")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "🔍 Predict Risk",
            "📂 Batch CSV Upload",
            "🕒 Prediction History"
        ]
    )

    st.divider()
    st.caption("Model Encoding: `0 = Bankruptcy` | `1 = Non-Bankruptcy`")

# ---------------------------------------------------------
# PAGE 1: HOME (Features bank.png prominently)
# ---------------------------------------------------------
if page == "🏠 Home":
    hero_col1, hero_col2 = st.columns([1.8, 1], vertical_alignment="center")

    with hero_col1:
        st.markdown("""
        <div class="hero-banner">
            <h1>🏦 Corporate Bankruptcy Prevention System</h1>
            <p>Early-warning financial risk assessment powered by Machine Learning across corporate capital, liquidity, governance, and market competitiveness indicators.</p>
        </div>
        """, unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk Indicators", "6 Core Factors")
        m2.metric("Scale Levels", "0.0 | 0.5 | 1.0")
        m3.metric("Assessment Modes", "Single & Batch")

    with hero_col2:
        with st.container(border=True):
            render_local_image("bank", "🏦", use_container_width=True)
            st.caption("Institutional Solvency & Credit Risk Intelligence")

    st.divider()

    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        st.subheader("📌 How the System Evaluates Risk")
        st.write(
            "The predictive model analyzes **6 core qualitative financial and operational indicators** "
            "scored at three levels: **0.0 (Low)**, **0.5 (Medium)**, and **1.0 (High)**."
        )
        indicators_df = pd.DataFrame({
            "Indicator": [
                "Industrial Risk",
                "Management Risk",
                "Financial Flexibility",
                "Credibility",
                "Competitiveness",
                "Operating Risk"
            ],
            "Category": [
                "External Threat",
                "Governance Threat",
                "Capital Strength",
                "Credit Strength",
                "Market Strength",
                "Operational Threat"
            ],
            "Impact on Bankruptcy": [
                "Higher (1.0) increases bankruptcy risk",
                "Higher (1.0) increases bankruptcy risk",
                "Lower (0.0) strongly increases bankruptcy risk",
                "Lower (0.0) strongly increases bankruptcy risk",
                "Lower (0.0) strongly increases bankruptcy risk",
                "Higher (1.0) increases bankruptcy risk"
            ]
        })
        st.dataframe(indicators_df, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("🚀 Quick Navigation Guide")
        st.info("**🔍 Predict Risk:** Test an individual company, inspect Bar & Pie probability charts, review key risk drivers, and download a formal assessment report.")
        st.info("**📂 Batch CSV Upload:** Upload a multi-company CSV file to score an entire portfolio at once and download results.")
        st.info("**🕒 Prediction History:** Review, compare, and export all predictions evaluated during your current session.")

# ---------------------------------------------------------
# PAGE 2: SINGLE COMPANY PREDICT (Features cash.png)
# ---------------------------------------------------------
elif page == "🔍 Predict Risk":
    head_col1, head_col2 = st.columns([4, 1], vertical_alignment="center")
    with head_col1:
        st.title("🔍 Single Company Bankruptcy Prediction")
        st.write("Evaluate working capital resilience, liquidity flexibility, and operational risk indicators.")
    with head_col2:
        render_local_image("cash", "💵", width=110)

    company_name = st.text_input("Company Name / Reference ID", value="Acme Corp Ltd.")

    st.subheader("Company Risk & Strength Indicators")
    col1, col2 = st.columns(2)

    with col1:
        industrial_risk = st.selectbox("Industrial Risk", [0.0, 0.5, 1.0], format_func=LEVEL_LABELS.get)
        management_risk = st.selectbox("Management Risk", [0.0, 0.5, 1.0], format_func=LEVEL_LABELS.get)
        financial_flexibility = st.selectbox("Financial Flexibility", [0.0, 0.5, 1.0], index=2, format_func=LEVEL_LABELS.get)

    with col2:
        credibility = st.selectbox("Credibility", [0.0, 0.5, 1.0], index=2, format_func=LEVEL_LABELS.get)
        competitiveness = st.selectbox("Competitiveness", [0.0, 0.5, 1.0], index=2, format_func=LEVEL_LABELS.get)
        operating_risk = st.selectbox("Operating Risk", [0.0, 0.5, 1.0], format_func=LEVEL_LABELS.get)

    st.divider()

    if st.button("Predict Bankruptcy Risk", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
            "industrial_risk": industrial_risk,
            "management_risk": management_risk,
            "financial_flexibility": financial_flexibility,
            "credibility": credibility,
            "competitiveness": competitiveness,
            "operating_risk": operating_risk
        }])

        # Model encoded: 0 = Bankruptcy, 1 = Non-Bankruptcy
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        bankruptcy_prob = float(probabilities[0] * 100)
        non_bankruptcy_prob = float(probabilities[1] * 100)
        status_label = "High Bankruptcy Risk" if prediction == 0 else "Low Bankruptcy Risk"

        # Save to session history
        st.session_state["history"].append({
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Company": company_name.strip() or "Unnamed Company",
            "Status": status_label,
            "Bankruptcy Prob (%)": round(bankruptcy_prob, 2),
            "Non-Bankruptcy Prob (%)": round(non_bankruptcy_prob, 2),
            "Industrial Risk": industrial_risk,
            "Management Risk": management_risk,
            "Financial Flexibility": financial_flexibility,
            "Credibility": credibility,
            "Competitiveness": competitiveness,
            "Operating Risk": operating_risk
        })

        # Top Assessment Banner & Metrics
        st.subheader(f"Assessment Result: {company_name}")
        if prediction == 0:
            st.error("⚠️ FINAL ASSESSMENT: HIGH BANKRUPTCY RISK — Immediate financial restructuring & liquidity review recommended.")
        else:
            st.success("✅ FINAL ASSESSMENT: LOW BANKRUPTCY RISK — Company shows healthy solvency indicators.")

        m1, m2, m3 = st.columns(3)
        m1.metric("Bankruptcy Probability", f"{bankruptcy_prob:.2f}%")
        m2.metric("Non-Bankruptcy Probability", f"{non_bankruptcy_prob:.2f}%")
        m3.metric("Risk Classification", "Bankrupt (0)" if prediction == 0 else "Safe (1)")

        st.divider()

        # Side-by-Side Native Bar Chart & Pie (Donut) Chart
        st.subheader("📊 Probability Distribution Charts")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            with st.container(border=True):
                st.markdown("**Probability Comparison (Bar Chart)**")
                prob_df = pd.DataFrame({
                    "Category": ["Non-Bankruptcy", "Bankruptcy"],
                    "Probability (%)": [non_bankruptcy_prob, bankruptcy_prob]
                })
                st.bar_chart(prob_df.set_index("Category"), height=245)

        with chart_col2:
            render_pie_chart(non_bankruptcy_prob, bankruptcy_prob, title="Risk Proportion Split (Pie Chart)")

        # Automated Key Risk Drivers & Downloadable Report
        st.divider()
        d_col1, d_col2 = st.columns([1.4, 1])

        with d_col1:
            st.subheader("🔎 Key Indicator Observations")
            red_flags = []
            strengths = []

            if financial_flexibility == 0.0:
                red_flags.append("Low Financial Flexibility (0.0) limits emergency capital access.")
            elif financial_flexibility == 1.0:
                strengths.append("High Financial Flexibility (1.0) supports liquidity.")

            if credibility == 0.0:
                red_flags.append("Low Credibility (0.0) restricts credit and lender trust.")
            elif credibility == 1.0:
                strengths.append("High Credibility (1.0) strengthens borrowing power.")

            if competitiveness == 0.0:
                red_flags.append("Low Competitiveness (0.0) threatens market share and margins.")
            elif competitiveness == 1.0:
                strengths.append("High Competitiveness (1.0) protects revenue stability.")

            if industrial_risk == 1.0:
                red_flags.append("High Industrial Risk (1.0) exposes firm to sector downturns.")
            if management_risk == 1.0:
                red_flags.append("High Management Risk (1.0) signals governance vulnerability.")
            if operating_risk == 1.0:
                red_flags.append("High Operating Risk (1.0) pressures day-to-day cash flow.")

            if red_flags:
                st.warning("**Risk Drivers Identified:**\n" + "\n".join([f"- {item}" for item in red_flags]))
            if strengths:
                st.info("**Protective Strengths:**\n" + "\n".join([f"- {item}" for item in strengths]))
            if not red_flags and not strengths:
                st.write("All indicators are currently at moderate (0.5) levels.")

        with d_col2:
            st.subheader("📥 Download Assessment Report")
            report_text = f"""BANKRUPTCY PREVENTION SYSTEM - ASSESSMENT REPORT
==================================================
Generated On       : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Company Name       : {company_name}
Final Assessment   : {status_label}
Bankruptcy Prob    : {bankruptcy_prob:.2f}%
Non-Bankruptcy Prob: {non_bankruptcy_prob:.2f}%

INPUT INDICATORS (0.0 = Low, 0.5 = Medium, 1.0 = High)
--------------------------------------------------
- Industrial Risk       : {industrial_risk}
- Management Risk       : {management_risk}
- Financial Flexibility : {financial_flexibility}
- Credibility           : {credibility}
- Competitiveness       : {competitiveness}
- Operating Risk        : {operating_risk}

KEY OBSERVATIONS
--------------------------------------------------
Red Flags: {', '.join(red_flags) if red_flags else 'None'}
Strengths: {', '.join(strengths) if strengths else 'None'}
"""
            st.download_button(
                label="📄 Download Executive Report (.TXT)",
                data=report_text,
                file_name=f"{company_name.replace(' ', '_')}_Risk_Report.txt",
                mime="text/plain",
                use_container_width=True
            )

            csv_export = input_data.copy()
            csv_export.insert(0, "company_name", company_name)
            csv_export["prediction"] = status_label
            csv_export["bankruptcy_prob_pct"] = round(bankruptcy_prob, 2)
            csv_export["non_bankruptcy_prob_pct"] = round(non_bankruptcy_prob, 2)

            st.download_button(
                label="📊 Download Data Row (.CSV)",
                data=csv_export.to_csv(index=False).encode("utf-8"),
                file_name=f"{company_name.replace(' ', '_')}_Prediction.csv",
                mime="text/csv",
                use_container_width=True
            )

# ---------------------------------------------------------
# PAGE 3: BATCH CSV UPLOAD (Features dollar.png)
# ---------------------------------------------------------
elif page == "📂 Batch CSV Upload":
    b_head1, b_head2 = st.columns([4, 1], vertical_alignment="center")
    with b_head1:
        st.title("📂 Batch Portfolio Bankruptcy Prediction")
        st.write("Upload a CSV file containing multiple companies to score corporate portfolio risk in bulk.")
    with b_head2:
        render_local_image("dollar", "$", width=110)

    sample_df = pd.DataFrame([
        {"company_name": "Alpha Manufacturing", "industrial_risk": 1.0, "management_risk": 1.0, "financial_flexibility": 0.0, "credibility": 0.0, "competitiveness": 0.0, "operating_risk": 1.0},
        {"company_name": "Beta FinTech Ltd", "industrial_risk": 0.0, "management_risk": 0.0, "financial_flexibility": 1.0, "credibility": 1.0, "competitiveness": 1.0, "operating_risk": 0.0},
        {"company_name": "Gamma Retail Co", "industrial_risk": 0.5, "management_risk": 0.5, "financial_flexibility": 0.5, "credibility": 0.5, "competitiveness": 0.0, "operating_risk": 0.5},
    ])

    st.download_button(
        label="📥 Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_bankruptcy_batch.csv",
        mime="text/csv"
    )

    st.divider()

    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.subheader("Uploaded Data Preview")
        st.dataframe(batch_df.head(10), use_container_width=True)

        missing_cols = [col for col in FEATURE_COLS if col not in batch_df.columns]

        if missing_cols:
            st.error(f"Missing required columns in CSV: `{', '.join(missing_cols)}`")
        else:
            if st.button("Run Batch Predictions", type="primary"):
                X_batch = batch_df[FEATURE_COLS]
                preds = model.predict(X_batch)
                probs = model.predict_proba(X_batch)

                results_df = batch_df.copy()
                results_df["Prediction"] = ["High Bankruptcy Risk" if p == 0 else "Low Bankruptcy Risk" for p in preds]
                results_df["Bankruptcy Probability (%)"] = (probs[:, 0] * 100).round(2)
                results_df["Non-Bankruptcy Probability (%)"] = (probs[:, 1] * 100).round(2)

                total_count = len(results_df)
                high_risk_count = int((preds == 0).sum())
                low_risk_count = int((preds == 1).sum())

                k1, k2, k3 = st.columns(3)
                k1.metric("Total Companies Evaluated", total_count)
                k2.metric("High Bankruptcy Risk", high_risk_count)
                k3.metric("Low Bankruptcy Risk", low_risk_count)

                st.subheader("Batch Scoring Results")
                st.dataframe(results_df, use_container_width=True)

                non_bank_pct = (low_risk_count / total_count * 100) if total_count > 0 else 0.0
                bank_pct = (high_risk_count / total_count * 100) if total_count > 0 else 0.0

                b_chart1, b_chart2 = st.columns(2)
                with b_chart1:
                    with st.container(border=True):
                        st.markdown("**Portfolio Count Comparison**")
                        batch_bar_df = pd.DataFrame({
                            "Status": ["Low Bankruptcy Risk", "High Bankruptcy Risk"],
                            "Companies": [low_risk_count, high_risk_count]
                        })
                        st.bar_chart(batch_bar_df.set_index("Status"), height=245)

                with b_chart2:
                    render_pie_chart(non_bank_pct, bank_pct, title="Portfolio Risk Distribution")

                st.download_button(
                    label="📥 Download Full Batch Results (.CSV)",
                    data=results_df.to_csv(index=False).encode("utf-8"),
                    file_name="batch_bankruptcy_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

# ---------------------------------------------------------
# PAGE 4: PREDICTION HISTORY
# ---------------------------------------------------------
elif page == "🕒 Prediction History":
    st.title("🕒 Session Prediction History")
    st.write("Compare companies evaluated during this session and export your audit log.")

    if not st.session_state["history"]:
        st.info("No predictions recorded yet. Go to **🔍 Predict Risk** to evaluate a company.")
    else:
        history_df = pd.DataFrame(st.session_state["history"])

        filter_option = st.selectbox("Filter by Risk Status", ["All", "High Bankruptcy Risk", "Low Bankruptcy Risk"])
        if filter_option != "All":
            filtered_df = history_df[history_df["Status"] == filter_option]
        else:
            filtered_df = history_df

        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        col_h1, col_h2 = st.columns(2)
        with col_h1:
            st.download_button(
                label="📥 Download History Log (.CSV)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="prediction_history_log.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_h2:
            if st.button("🗑️ Clear Session History", use_container_width=True):
                st.session_state["history"] = []
                st.rerun()