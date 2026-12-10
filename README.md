# Customer Churn Prediction

Predicting which telecom customers are likely to leave, explaining why, and turning the results into a retention action list.

**Status:** Complete. Cleaning and EDA, modelling and explainability, and an interactive Streamlit retention dashboard (plus a Power BI build guide).

## Business problem

Acquiring a new customer costs far more than keeping one. If the business can identify customers at high risk of leaving, it can target them with retention offers before they go.

## Data

IBM Telco Customer Churn sample dataset: 7,043 customers, 21 columns covering demographics, services, contract, billing and whether the customer churned. Same data as the Kaggle "Telco Customer Churn" dataset.

## Key findings so far

| Finding | Detail |
|---|---|
| Overall churn | 26.5% of customers (1,869 of 7,043) |
| Contract type | Month-to-month 42.7% vs one-year 11.3% vs two-year 2.8% |
| Early tenure | 52.9% churn in the first 6 months vs 9.5% after 4+ years |
| Payment method | Electronic check 45.3% vs 15–17% on automatic payments |
| Internet service | Fiber optic 41.9% vs DSL 19.0% |
| Support add-ons | No Tech Support 41.6% vs 15.2% with it |
| Highest-risk group | Month-to-month + fiber + electronic check: 18.6% of customers, 60.4% churn, 42.2% of all churners |

![Churn by contract](reports/figures/02_churn_by_contract.png)
![Churn by tenure](reports/figures/03_churn_by_tenure.png)

## Model results (Week 2)

Four models compared with 5-fold stratified cross-validation, then evaluated on a held-out 20% test set (1,409 customers).

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test recall | Test precision |
|---|---|---|---|---|---|
| **XGBoost (selected)** | **0.847** | **0.845** | **0.663** | 0.791 | 0.524 |
| Logistic regression | 0.846 | 0.842 | 0.632 | 0.783 | 0.504 |
| Random forest | 0.844 | 0.841 | 0.652 | 0.773 | 0.536 |
| Logistic regression + SMOTE | 0.844 | 0.839 | 0.626 | 0.794 | 0.498 |

**Business impact (test set, stated assumptions: offer cost 50, 30% save rate, customer worth 12 months of charges):**

| Strategy | Customers contacted | Net value |
|---|---|---|
| Contact everyone | 1,409 | 27,524 |
| Model, default threshold 0.5 | 565 | 50,686 |
| **Model, value-optimised threshold 0.34** | **721** | **52,769** |

- Contacting the **top 20%** riskiest customers reaches **52%** of all churners (lift 2.6×).
- At threshold 0.34 the model catches **89%** of churners.
- Top SHAP drivers: month-to-month contract, short tenure, no online security, fiber optic, electronic check, no tech support, which matches the EDA.

![Gains chart](reports/figures/10_gains_chart.png)
![SHAP summary](reports/figures/11_shap_summary.png)

## Retention dashboard (Week 3)

An interactive Streamlit app for the retention team:
- **Retention overview:** KPIs, risk bands, segment risk, and a filterable call list you can download
- **Score a customer:** enter a customer's details to get a risk score, plus a SHAP chart showing *why*
- **Model performance:** metrics, gains chart and global drivers

```bash
streamlit run app/streamlit_app.py
```

![Dashboard overview](reports/dashboard/dashboard_overview.png)
![Score a customer](reports/dashboard/dashboard_score_customer.png)

A step-by-step guide to building the same dashboard in **Power BI** (data model, DAX measures, page layout) is in [`docs/powerbi_dashboard_guide.md`](docs/powerbi_dashboard_guide.md).

## Project structure

```
├── app/
│   └── streamlit_app.py     # retention dashboard
├── data/
│   ├── raw/                 # original CSV
│   └── processed/           # cleaned data + scored customer list
├── docs/
│   └── powerbi_dashboard_guide.md
├── notebooks/
│   ├── 01_data_cleaning_and_eda.ipynb
│   └── 02_modelling.ipynb
├── models/                  # saved model (churn_model.joblib)
├── reports/
│   ├── figures/             # saved charts
│   └── dashboard/           # dashboard screenshots
├── src/
│   ├── data.py              # reusable loading, cleaning and feature code
│   └── model.py             # feature lists and preprocessing
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook notebooks/01_data_cleaning_and_eda.ipynb
streamlit run app/streamlit_app.py
```

## Tools

Python, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost, SHAP, Streamlit, Plotly, Jupyter, Power BI
