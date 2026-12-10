# Customer Churn Prediction

Predicting which telecom customers are likely to leave, explaining why, and turning the results into a retention action list.

**Status:** Week 1 complete (cleaning + exploratory analysis). Week 2 (modelling) next.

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

## Project structure

```
├── data/
│   ├── raw/                 # original CSV
│   └── processed/           # cleaned data for modelling
├── notebooks/
│   └── 01_data_cleaning_and_eda.ipynb
├── reports/figures/         # saved charts
├── src/
│   └── data.py              # reusable loading, cleaning and feature code
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook notebooks/01_data_cleaning_and_eda.ipynb
```

## Tools

Python, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost, SHAP, Jupyter, Power BI
