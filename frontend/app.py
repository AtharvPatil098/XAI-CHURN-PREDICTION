"""
frontend/app.py
----------------
Streamlit dashboard for the Churn Prediction System.
Provides a clean UI for predictions, SHAP explanations, and analytics.
"""

import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import os
from datetime import datetime

# ─── Config ──────────────────────────────────────────────────────────────────

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="ChurnIQ — Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Syne', sans-serif;
    }

    .main {
        background: #0f0f14;
    }

    .stApp {
        background: linear-gradient(135deg, #0f0f14 0%, #141420 100%);
    }

    h1, h2, h3 {
        font-family: 'Syne', sans-serif !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #2a2a4a;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }

    .churn-badge-yes {
        background: linear-gradient(135deg, #ff4444, #cc0000);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
        letter-spacing: 0.05em;
    }

    .churn-badge-no {
        background: linear-gradient(135deg, #00c851, #007e33);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
        letter-spacing: 0.05em;
    }

    .risk-factor-bar {
        background: #1a1a2e;
        border-left: 3px solid #e94560;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        border-radius: 0 8px 8px 0;
        font-family: 'DM Mono', monospace;
        font-size: 0.85rem;
    }

    .stButton > button {
        background: linear-gradient(135deg, #e94560, #c41230);
        color: white;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        letter-spacing: 0.05em;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        width: 100%;
        transition: transform 0.1s;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(233, 69, 96, 0.4);
    }

    .sidebar-header {
        color: #e94560;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
        margin-top: 1rem;
    }

    hr {
        border-color: #2a2a4a;
    }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def check_api_health() -> dict:
    """Ping the API health endpoint."""
    try:
        resp = requests.get(f"{API_URL}/api/v1/health", timeout=5)
        return resp.json()
    except Exception:
        return {"status": "unreachable", "model_loaded": False, "database_connected": False}


def make_prediction(payload: dict) -> dict:
    """Call the prediction endpoint."""
    resp = requests.post(f"{API_URL}/api/v1/predict", json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_stats() -> dict:
    """Fetch aggregate stats from the API."""
    try:
        resp = requests.get(f"{API_URL}/api/v1/stats", timeout=5)
        return resp.json()
    except Exception:
        return {}


def get_recent_predictions() -> list:
    """Fetch recent predictions from the API."""
    try:
        resp = requests.get(f"{API_URL}/api/v1/predictions/recent?limit=20", timeout=5)
        return resp.json()
    except Exception:
        return []


# ─── Sidebar ─────────────────────────────────────────────────────────────────

def render_sidebar():
    """Render the customer input form in the sidebar."""
    with st.sidebar:
        st.markdown("## ⚡ ChurnIQ")
        st.markdown("*Customer Intelligence Platform*")
        st.markdown("---")

        health = check_api_health()
        status_color = "🟢" if health.get("status") == "healthy" else "🔴"
        model_color = "🟢" if health.get("model_loaded") else "🔴"
        st.caption(f"{status_color} API  |  {model_color} Model")

        st.markdown("---")
        st.markdown('<div class="sidebar-header">👤 Demographics</div>', unsafe_allow_html=True)

        customer_id = st.text_input("Customer ID (optional)", value="CUST-001")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])

        st.markdown('<div class="sidebar-header">📋 Account</div>', unsafe_allow_html=True)

        tenure = st.slider("Tenure (months)", 0, 72, 12)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment Method", [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ])

        st.markdown('<div class="sidebar-header">📡 Services</div>', unsafe_allow_html=True)

        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

        st.markdown('<div class="sidebar-header">💰 Charges</div>', unsafe_allow_html=True)

        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.5)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=float(tenure * monthly_charges), step=1.0)

        payload = {
            "customer_id": customer_id or None,
            "gender": gender,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure": tenure,
            "contract": contract,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "phone_service": phone_service,
            "multiple_lines": multiple_lines,
            "internet_service": internet_service,
            "online_security": online_security,
            "online_backup": online_backup,
            "device_protection": device_protection,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
        }

        predict_clicked = st.button("🔮 Predict Churn", use_container_width=True)
        return payload, predict_clicked


# ─── Prediction Tab ───────────────────────────────────────────────────────────

def render_prediction_tab(payload: dict, predict_clicked: bool):
    """Render the prediction results."""
    st.markdown("# 🔮 Churn Prediction")
    st.markdown("*Fill in the customer details in the sidebar and click Predict.*")

    if not predict_clicked:
        # Welcome state
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info("**Step 1** → Fill customer details in sidebar")
        with col2:
            st.info("**Step 2** → Click 'Predict Churn'")
        with col3:
            st.info("**Step 3** → Review AI-powered explanation")
        return

    # Make prediction
    with st.spinner("Running AI model..."):
        try:
            result = make_prediction(payload)
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to API. Is the backend running?")
            return
        except requests.exceptions.HTTPError as e:
            st.error(f"❌ API error: {e.response.text}")
            return
        except Exception as e:
            st.error(f"❌ Unexpected error: {str(e)}")
            return

    # ── Main Result ──────────────────────────────────────────────
    st.markdown("---")
    col_result, col_prob, col_meta = st.columns([2, 2, 1])

    with col_result:
        prediction = result["prediction"]
        label = result["prediction_label"]

        if prediction == 1:
            st.markdown(f'<div class="churn-badge-yes">⚠️ {label}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="churn-badge-no">✅ {label}</div>', unsafe_allow_html=True)

        st.markdown(f"**Customer:** {payload.get('customer_id', 'N/A')}")
        st.markdown(f"**Model:** `{result.get('model_version', 'N/A')}`")

    with col_prob:
        prob = result["churn_probability"]
        color = "#e94560" if prob > 0.5 else "#00c851"

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 28, "color": color}},
            title={"text": "Churn Probability", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color, "thickness": 0.3},
                "bgcolor": "#1a1a2e",
                "borderwidth": 2,
                "bordercolor": "#2a2a4a",
                "steps": [
                    {"range": [0, 30], "color": "#0a2a1a"},
                    {"range": [30, 60], "color": "#2a2a0a"},
                    {"range": [60, 100], "color": "#2a0a0a"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                }
            }
        ))
        fig.update_layout(
            height=220,
            margin=dict(t=30, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_meta:
        if result.get("record_id"):
            st.metric("Record ID", f"#{result['record_id']}")

        ts = result.get("timestamp", "")
        if ts:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            st.caption(f"Predicted at\n{dt.strftime('%H:%M:%S UTC')}")

    # ── SHAP Risk Factors ────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🧠 Why This Prediction?")
    st.markdown("*SHAP values show which features pushed the prediction toward or away from churn.*")

    risk_factors = result.get("top_risk_factors", [])

    if risk_factors:
        col_chart, col_table = st.columns([2, 1])

        with col_chart:
            features = [f["feature"].replace("_", " ").title() for f in risk_factors]
            impacts = [f["impact"] for f in risk_factors]
            colors = ["#e94560" if v > 0 else "#00c851" for v in impacts]

            fig = go.Figure(go.Bar(
                x=impacts,
                y=features,
                orientation="h",
                marker_color=colors,
                marker_line_width=0,
                text=[f"{v:+.4f}" for v in impacts],
                textposition="outside",
                textfont={"family": "DM Mono", "size": 11},
            ))
            fig.update_layout(
                title="SHAP Feature Impact",
                xaxis_title="SHAP Value (impact on churn probability)",
                height=320,
                margin=dict(t=40, b=20, l=10, r=60),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(26,26,46,0.8)",
                font_color="white",
                xaxis=dict(gridcolor="#2a2a4a", zerolinecolor="#4a4a6a"),
                yaxis=dict(gridcolor="#2a2a4a"),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_table:
            st.markdown("**Top Risk Factors**")
            for f in risk_factors:
                impact = f["impact"]
                arrow = "🔴 +" if impact > 0 else "🟢 "
                name = f["feature"].replace("_", " ").title()
                st.markdown(
                    f'<div class="risk-factor-bar">{arrow}{impact:+.4f}<br><small>{name}</small></div>',
                    unsafe_allow_html=True
                )
    else:
        st.info("SHAP explanations not available for this prediction.")


# ─── Analytics Tab ───────────────────────────────────────────────────────────

def render_analytics_tab():
    """Render the analytics dashboard."""
    st.markdown("# 📊 Analytics Dashboard")

    stats = get_stats()
    if not stats:
        st.warning("No prediction data yet. Make some predictions first!")
        return

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Predictions", stats.get("total_predictions", 0))
    with col2:
        st.metric("Churn Predictions", stats.get("total_churned", 0), delta=None)
    with col3:
        st.metric("Retained", stats.get("total_retained", 0))
    with col4:
        rate = stats.get("churn_rate", 0)
        st.metric("Churn Rate", f"{rate:.1%}")

    st.markdown("---")

    # Recent predictions table
    st.markdown("### 🕐 Recent Predictions")
    records = get_recent_predictions()

    if records:
        df = pd.DataFrame(records)
        df["prediction"] = df["prediction"].map({1: "🔴 Churn", 0: "🟢 No Churn"})
        df["churn_probability"] = df["churn_probability"].apply(lambda x: f"{x:.1%}")
        df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%d %H:%M")

        st.dataframe(
            df[["id", "customer_id", "prediction", "churn_probability", "created_at"]],
            use_container_width=True,
            hide_index=True,
        )

        # Pie chart of churn distribution
        col_pie, col_hist = st.columns(2)
        df_raw = pd.DataFrame(records)

        with col_pie:
            counts = df_raw["prediction"].value_counts()
            fig = go.Figure(go.Pie(
                labels=["No Churn", "Churn"],
                values=[
                    counts.get(0, 0),
                    counts.get(1, 0),
                ],
                hole=0.5,
                marker_colors=["#00c851", "#e94560"],
            ))
            fig.update_layout(
                title="Prediction Distribution",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="white",
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_hist:
            fig = px.histogram(
                df_raw,
                x="churn_probability",
                nbins=20,
                title="Churn Probability Distribution",
                color_discrete_sequence=["#e94560"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(26,26,46,0.8)",
                font_color="white",
                height=300,
                xaxis=dict(gridcolor="#2a2a4a"),
                yaxis=dict(gridcolor="#2a2a4a"),
            )
            st.plotly_chart(fig, use_container_width=True)


# ─── App Entry Point ─────────────────────────────────────────────────────────

def main():
    payload, predict_clicked = render_sidebar()

    tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Analytics"])

    with tab1:
        render_prediction_tab(payload, predict_clicked)

    with tab2:
        render_analytics_tab()


if __name__ == "__main__":
    main()
