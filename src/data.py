"""Data loading and cleaning for the Telco customer churn project."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "churn_clean.csv"


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Read the raw Telco churn CSV exactly as downloaded."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw data.

    - TotalCharges is stored as text and is blank for brand-new customers
      (tenure = 0). They have not been billed yet, so the blank becomes 0.
    - SeniorCitizen is 0/1 while every other yes/no column is text; make it
      Yes/No so all categorical columns are consistent.
    - Churn becomes a 0/1 target column for modelling.
    - Duplicate customer IDs are removed (there should be none).
    """
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].str.strip(), errors="coerce")
    out.loc[out["TotalCharges"].isna() & (out["tenure"] == 0), "TotalCharges"] = 0.0
    out["SeniorCitizen"] = out["SeniorCitizen"].map({0: "No", 1: "Yes"})
    out["Churn"] = out["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    out = out.drop_duplicates(subset="customerID")
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple, explainable features used in EDA and modelling."""
    out = df.copy()
    out["tenure_band"] = pd.cut(
        out["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6 m", "7-12 m", "13-24 m", "25-48 m", "49-72 m"],
    )
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    out["num_services"] = (out[service_cols] == "Yes").sum(axis=1) + (out["InternetService"] != "No")
    # Average monthly spend over the customer's life (tenure 0 -> use current charge)
    out["avg_monthly_spend"] = (out["TotalCharges"] / out["tenure"].where(out["tenure"] > 0)).fillna(out["MonthlyCharges"])
    return out


def churn_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Customers, churners and churn rate (%) for each value of a column."""
    g = df.groupby(col, observed=True)["Churn"].agg(customers="count", churned="sum")
    g["churn_rate_%"] = (100 * g["churned"] / g["customers"]).round(1)
    return g.sort_values("churn_rate_%", ascending=False)
