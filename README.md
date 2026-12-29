# Demand and Revenue Forecasting Dashboard

A Streamlit dashboard that explores daily demand, revenue, marketing and stockout data, and forecasts 30 to 365 days ahead for Electronics, Home Goods and Apparel.

## Features

| Tab | Contents |
|---|---|
| Overview | KPI cards, daily and monthly trends, revenue share |
| Marketing | Spend by channel, correlations, spend and promo comparisons |
| Stockouts | Stockout days, percentage and lost units |
| Model accuracy | MAE, RMSE, MAPE, actual vs predicted, feature importance |
| Forecast | Forecast with 95% ranges, what-if comparison, CSV download |

The sidebar filters by category, date range and measure (units or revenue), and sets the what-if scenario.

## Files

- `app.py`: the dashboard
- `requirements.txt`: Python libraries
- `financial_demand_marketing_forecast_data_2.csv`: daily data, 2023 to 2025

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Push these files to the top level of a GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Create an app, select the repository and branch, and set the main file to `app.py`.

## Using your own data

Upload a CSV in the sidebar with one row per date and category, no gaps in the dates, no blank values, and at least two years of history. Required columns:

`date`, `product_category`, `units_demanded`, `units_sold`, `gross_revenue`, `unit_price`, `unit_cost`, `tv_spend`, `social_media_spend`, `search_ads_spend`, `email_marketing_spend`, `total_marketing_spend`, `discount_pct`, `is_promo`, `is_holiday`, `consumer_confidence_index`, `competitor_price_index`

`discount_pct` is a fraction (0.15 means 15%) and must be below 1.

## How forecasting works

- Seasonal Naive, Prophet and XGBoost are tested on the final year without seeing its actual values.
- Prophet or XGBoost, whichever has the lower MAPE for each measure and category, is retrained on all the data.
- Revenue models learn units sold, then multiply by the planned price after discount.
- Future inputs are copied from the same weekday one year earlier (two years for days beyond 364). Holidays are set by calendar date.
- The baseline keeps marketing spend and prices unchanged and follows last year's promo pattern.

## Limitations

- The forecast starts the day after the last date in the data. Add newer actuals to keep it current.
- Holidays that move from year to year are not handled.
- What-if results show what the models learned from past patterns. They do not prove cause and effect.
- XGBoost ranges are estimated from test-year errors and are approximate.
