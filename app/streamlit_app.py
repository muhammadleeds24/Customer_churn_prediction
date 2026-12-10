"""Customer churn retention dashboard.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.data import add_features  # noqa: E402
from src.model import CATEGORICAL, NUMERIC  # noqa: E402

SCORED_PATH = ROOT / "data" / "processed" / "scored_customers.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "churn_clean.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
FIG_DIR = ROOT / "reports" / "figures"
THRESHOLD = 0.34  # value-optimised threshold from notebook 02
RISK_COLOURS = {"High": "#C44E52", "Medium": "#DD8452", "Low": "#4C72B0"}

st.set_page_config(page_title="Churn Retention Dashboard", page_icon="📉", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    scored = pd.read_csv(SCORED_PATH)
    clean = pd.read_csv(CLEAN_PATH)[["customerID", "TechSupport", "OnlineSecurity", "SeniorCitizen", "TotalCharges"]]
    return scored.merge(clean, on="customerID", how="left")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model.named_steps["clf"])
    return model, explainer


df = load_data()
model, explainer = load_model()

st.title("📉 Customer Churn Retention Dashboard")
st.caption("Telco customer base scored by an XGBoost churn model (test ROC-AUC 0.845). "
           f"Customers with a risk score ≥ {THRESHOLD} are flagged for the retention campaign.")

tab_overview, tab_score, tab_model = st.tabs(["Retention overview", "Score a customer", "Model performance"])

# ---------------------------------------------------------------- overview
with tab_overview:
    with st.sidebar:
        st.header("Filters")
        st.caption("Apply to the Retention overview tab")
        contract = st.multiselect("Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
        internet = st.multiselect("Internet service", sorted(df["InternetService"].unique()), default=sorted(df["InternetService"].unique()))
        payment = st.multiselect("Payment method", sorted(df["PaymentMethod"].unique()), default=sorted(df["PaymentMethod"].unique()))
        bands = st.multiselect("Risk band", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    f = df[df["Contract"].isin(contract) & df["InternetService"].isin(internet)
           & df["PaymentMethod"].isin(payment) & df["risk_band"].isin(bands)]

    flagged = f[f["flag_for_retention"] == 1]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers", f"{len(f):,}")
    k2.metric("Actual churn rate", f"{f['Churn'].mean():.1%}" if len(f) else "–")
    k3.metric("Flagged for retention", f"{len(flagged):,}", help=f"{len(flagged) / max(len(f), 1):.0%} of filtered customers have a risk score ≥ {THRESHOLD}")
    k4.metric("Monthly revenue at risk", f"{flagged['MonthlyCharges'].sum():,.0f}",
              help="Sum of monthly charges of flagged customers")

    c1, c2 = st.columns(2)
    band_summary = (f.groupby("risk_band")
                     .agg(customers=("customerID", "count"), churn_rate=("Churn", "mean"))
                     .reindex(["High", "Medium", "Low"]).dropna().reset_index())
    fig = px.bar(band_summary, x="risk_band", y="customers", color="risk_band", color_discrete_map=RISK_COLOURS,
                 text=band_summary["churn_rate"].map(lambda v: f"{v:.0%} churned"),
                 title="Customers by risk band (label = actual churn rate)")
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Customers")
    c1.plotly_chart(fig, use_container_width=True)

    seg = (f.groupby(["Contract", "InternetService"])["churn_risk_score"].mean().reset_index())
    fig = px.bar(seg, x="Contract", y="churn_risk_score", color="InternetService", barmode="group",
                 title="Average risk score by contract and internet service",
                 color_discrete_sequence=["#4C72B0", "#C44E52", "#8C8C8C"])
    fig.update_layout(yaxis_title="Average risk score", xaxis_title="")
    c2.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    order = ["0-6 m", "7-12 m", "13-24 m", "25-48 m", "49-72 m"]
    ten = f.groupby("tenure_band")["flag_for_retention"].mean().reindex(order).reset_index()
    fig = px.bar(ten, x="tenure_band", y="flag_for_retention", title="Share of customers flagged, by tenure",
                 color_discrete_sequence=["#C44E52"])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Flagged", xaxis_title="Tenure")
    c3.plotly_chart(fig, use_container_width=True)

    pay = f.groupby("PaymentMethod")["flag_for_retention"].mean().sort_values().reset_index()
    fig = px.bar(pay, y="PaymentMethod", x="flag_for_retention", orientation="h",
                 title="Share of customers flagged, by payment method", color_discrete_sequence=["#C44E52"])
    fig.update_layout(xaxis_tickformat=".0%", xaxis_title="Flagged", yaxis_title="")
    c4.plotly_chart(fig, use_container_width=True)

    st.subheader("Retention call list (highest risk first)")
    cols = ["customerID", "churn_risk_score", "risk_band", "Contract", "tenure", "InternetService",
            "PaymentMethod", "TechSupport", "OnlineSecurity", "MonthlyCharges"]
    call_list = flagged.sort_values("churn_risk_score", ascending=False)[cols]
    st.dataframe(call_list, use_container_width=True, hide_index=True, height=320,
                 column_config={"churn_risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=1, format="%.2f")})
    st.download_button("⬇️ Download call list (CSV)", call_list.to_csv(index=False), "retention_call_list.csv", "text/csv")

# ---------------------------------------------------------------- score one customer
with tab_score:
    st.subheader("Score a new or existing customer")
    st.caption("Enter the customer's details to get a churn risk score and the main reasons behind it.")
    a, b, c = st.columns(3)
    with a:
        tenure = st.slider("Tenure (months)", 0, 72, 3)
        contract_in = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment_in = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)
        monthly = st.number_input("Monthly charges", 18.0, 120.0, 85.0, step=1.0)
    with b:
        internet_in = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        no_int = internet_in == "No"
        opts = ["No internet service"] if no_int else ["No", "Yes"]
        security = st.selectbox("Online security", opts)
        backup = st.selectbox("Online backup", opts)
        protection = st.selectbox("Device protection", opts)
        support = st.selectbox("Tech support", opts)
    with c:
        tv = st.selectbox("Streaming TV", opts)
        movies = st.selectbox("Streaming movies", opts)
        phone = st.radio("Phone service", ["Yes", "No"], horizontal=True)
        lines = st.selectbox("Multiple lines", ["No phone service"] if phone == "No" else ["No", "Yes"])
        senior = st.radio("Senior citizen", ["No", "Yes"], horizontal=True)
        partner = st.radio("Partner", ["No", "Yes"], horizontal=True)
        dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)

    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": lines, "InternetService": internet_in,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection,
        "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract_in,
        "PaperlessBilling": paperless, "PaymentMethod": payment_in, "MonthlyCharges": monthly,
        "TotalCharges": monthly * tenure,
    }])
    row = add_features(row)[NUMERIC + CATEGORICAL]
    score = float(model.predict_proba(row)[:, 1][0])

    band = "High" if score >= THRESHOLD else "Low"
    m1, m2 = st.columns([1, 2])
    m1.metric("Churn risk score", f"{score:.2f}")
    if band == "High":
        m1.error(f"Flag for retention (score ≥ {THRESHOLD})")
    else:
        m1.success(f"Not flagged (score < {THRESHOLD})")

    prep = model.named_steps["prep"]
    x_t = pd.DataFrame(prep.transform(row), columns=prep.get_feature_names_out())
    sv = explainer(x_t).values[0]
    contrib = pd.Series(sv, index=x_t.columns)
    # Combine one-hot columns back into their original feature
    grouped = contrib.groupby(lambda c: next((f for f in CATEGORICAL if c.startswith(f + "_") or c == f), c)).sum()
    top = grouped.reindex(grouped.abs().sort_values(ascending=False).index).head(8)[::-1]
    fig = px.bar(x=top.values, y=top.index, orientation="h", color=np.where(top.values > 0, "Raises risk", "Lowers risk"),
                 color_discrete_map={"Raises risk": "#C44E52", "Lowers risk": "#4C72B0"},
                 title="Why: main factors behind this score (SHAP)")
    fig.update_layout(xaxis_title="Effect on risk (log-odds)", yaxis_title="", legend_title="")
    m2.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- model performance
with tab_model:
    st.subheader("How good is the model?")
    perf = pd.DataFrame({
        "Model": ["XGBoost (selected)", "Logistic regression", "Random forest", "Logistic regression + SMOTE"],
        "CV ROC-AUC": [0.847, 0.846, 0.844, 0.844], "Test ROC-AUC": [0.845, 0.842, 0.841, 0.839],
        "Test PR-AUC": [0.663, 0.632, 0.652, 0.626]})
    st.dataframe(perf, hide_index=True, use_container_width=True)
    st.markdown("- Contacting the **top 20%** riskiest customers reaches **52%** of all churners (lift 2.6×).\n"
                f"- At threshold **{THRESHOLD}** the model catches **89%** of churners on the test set.")
    g1, g2 = st.columns(2)
    g1.image(str(FIG_DIR / "10_gains_chart.png"), caption="Cumulative gains")
    g2.image(str(FIG_DIR / "08_threshold_value.png"), caption="Net value by threshold")
    st.image(str(FIG_DIR / "11_shap_summary.png"), caption="Global drivers of churn risk (SHAP)", width=700)
