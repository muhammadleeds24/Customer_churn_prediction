# Power BI retention dashboard: build guide

This guide rebuilds the Streamlit dashboard in Power BI Desktop, using the files this project produces. Building it yourself gives you a `.pbix` for your portfolio and practice for the PL-300 exam.

## 1. Load the data

**Get data → Text/CSV**, then load both files:

| Table | File | Purpose |
|---|---|---|
| `Scored` | `data/processed/scored_customers.csv` | One row per customer, with risk score, band and retention flag |
| `Customers` | `data/processed/churn_clean.csv` | All customer attributes |

In **Power Query**:
- `Scored[churn_risk_score]` → Decimal number; `Scored[flag_for_retention]` and `Scored[Churn]` → Whole number.
- Remove from `Customers` the columns that already exist in `Scored`, apart from `customerID`.

## 2. Data model

Relate `Scored[customerID]` 1 : 1 to `Customers[customerID]`, with **cross-filter direction: Both**.

Add a small dimension table so the risk bands sort correctly (**Enter data**):

| risk_band | band_order |
|---|---|
| High | 1 |
| Medium | 2 |
| Low | 3 |

Relate it to `Scored[risk_band]`, then set **Sort by column** on `risk_band` to `band_order`. Do the same for `tenure_band` with an order column (0-6 m = 1 … 49-72 m = 5).

## 3. DAX measures

Create a `_Measures` table (**Enter data** with one empty column, then delete the column) and add:

```DAX
Customers = COUNTROWS ( Scored )

Churned = SUM ( Scored[Churn] )

Churn Rate = DIVIDE ( [Churned], [Customers] )

Flagged Customers = CALCULATE ( [Customers], Scored[flag_for_retention] = 1 )

Flagged % = DIVIDE ( [Flagged Customers], [Customers] )

Avg Risk Score = AVERAGE ( Scored[churn_risk_score] )

Monthly Revenue at Risk =
CALCULATE ( SUM ( Scored[MonthlyCharges] ), Scored[flag_for_retention] = 1 )

Churners Caught =
CALCULATE ( [Churned], Scored[flag_for_retention] = 1 )

Capture Rate = DIVIDE ( [Churners Caught], [Churned] )

-- Campaign value with the same assumptions as notebook 02 (editable)
Offer Cost = 50
Save Rate = 0.30
Months Value = 12

Campaign Net Value =
VAR SavedValue =
    SUMX (
        FILTER ( Scored, Scored[flag_for_retention] = 1 && Scored[Churn] = 1 ),
        [Save Rate] * [Months Value] * Scored[MonthlyCharges]
    )
RETURN SavedValue - [Flagged Customers] * [Offer Cost]
```

**Stretch (what-if analysis):** turn `Offer Cost` and `Save Rate` into **What-if parameters** (Modeling → New parameter). Managers can then move a slider and watch the campaign value change. This is a strong demo in interviews.

## 4. Report pages

### Page 1: Retention overview
- **KPI cards:** Customers, Churn Rate, Flagged Customers, Monthly Revenue at Risk, Campaign Net Value
- **Clustered column:** `risk_band` × Customers, with Churn Rate as the data label (or a line on the secondary axis)
- **Clustered column:** `Contract` × Avg Risk Score, legend `InternetService`
- **Column:** `tenure_band` × Flagged %
- **Bar:** `PaymentMethod` × Flagged %
- **Slicers:** Contract, InternetService, PaymentMethod, risk_band

### Page 2: Retention call list
- **Table:** customerID, churn_risk_score (conditional formatting data bars), risk_band, Contract, tenure, InternetService, PaymentMethod, TechSupport, OnlineSecurity, MonthlyCharges
- Visual-level filter: `flag_for_retention = 1`, sorted by risk score descending
- Turn on **Export data** so the retention team can download the list

### Page 3: Customer drill-through
- Drill-through field: `customerID`
- Cards for risk score, band, tenure and monthly charges, plus a table of the customer's services
- Right-click any customer on page 2 → **Drill through** → this page

## 5. Design tips
- Use the same colours as the Python charts: High `#C44E52`, Medium `#DD8452`, Low `#4C72B0`
- Put the KPI cards in one row across the top, slicers on the left, and keep to at most 6 visuals per page
- Add a text box saying where the data and model come from, e.g. "XGBoost churn model, test ROC-AUC 0.845, threshold 0.34"

## 6. Publish
Save as `reports/dashboard/churn_retention.pbix`. If you have a Power BI Service account, publish it and add the link to the README and your CV. Otherwise add screenshots of each page.
