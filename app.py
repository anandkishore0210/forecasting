import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from prophet import Prophet
from xgboost import XGBRegressor

DATA_FILE = "financial_demand_marketing_forecast_data_2.csv"
# Revenue is modeled with price and discount divided out (that is, units sold),
# then multiplied by the planned net price, so price changes always reach revenue.
SERIES = {"Units": "units_demanded", "Revenue": "units_sold"}
CHANNELS = ["tv_spend", "social_media_spend", "search_ads_spend", "email_marketing_spend"]
REGRESSORS = ["is_holiday", "is_promo", "discount_pct", "total_marketing_spend"]
BASE = ["is_holiday", "is_promo", "discount_pct", "unit_price", "unit_cost",
        "consumer_confidence_index", "competitor_price_index"]
SPEND = CHANNELS + ["total_marketing_spend"]
REQUIRED = ["date", "product_category", "units_demanded", "units_sold", "gross_revenue"] + BASE + SPEND
LAGS = ["lag_7", "lag_14", "lag_28", "roll_7", "roll_30"]
FEATURES = BASE + [f"{c}_sqrt" for c in SPEND] + ["dow", "month", "quarter", "doy", "weekend"] + LAGS

st.set_page_config(page_title="Demand and revenue forecast", layout="wide")


@st.cache_data
def load(file):
    df = pd.read_csv(file)
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    df["date"] = pd.to_datetime(df["date"])
    if df[REQUIRED].isna().any().any():
        raise ValueError("Required columns contain blank values.")
    if df.duplicated(["date", "product_category"]).any():
        raise ValueError("Use one row per date and category.")
    df["lost_units"] = (df.units_demanded - df.units_sold).clip(lower=0)
    df["stockout"] = df.lost_units > 0
    return df.sort_values(["product_category", "date"]).reset_index(drop=True)


def features(d):
    d = d.copy()
    for c in SPEND:
        d[f"{c}_sqrt"] = np.sqrt(d[c].clip(lower=0))
    d["dow"], d["month"] = d.date.dt.dayofweek, d.date.dt.month
    d["quarter"], d["doy"] = d.date.dt.quarter, d.date.dt.dayofyear
    d["weekend"] = (d.dow >= 5).astype(int)
    return d


@st.cache_resource(show_spinner="Training models...", max_entries=60)
def train(name, hist):
    """hist has date, y and the model inputs. Returns (model, feature importance)."""
    if name == "Prophet":
        m = Prophet(daily_seasonality=False, weekly_seasonality=True,
                    yearly_seasonality=True, interval_width=0.95)
        for r in REGRESSORS:
            m.add_regressor(r)
        m.fit(hist[["date", "y"] + REGRESSORS].rename(columns={"date": "ds"}))
        return m, None
    d = features(hist)
    for n in (7, 14, 28):
        d[f"lag_{n}"] = d.y.shift(n)
    for n in (7, 30):
        d[f"roll_{n}"] = d.y.shift(1).rolling(n).mean()
    d = d.dropna(subset=LAGS)
    model = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5,
                         subsample=0.8, colsample_bytree=0.8, random_state=42)
    model.fit(d[FEATURES], d.y)
    return model, pd.Series(model.feature_importances_, index=FEATURES)


def fit_predict(name, hist, future, series):
    """Train on hist, then predict future without seeing its actual values."""
    if name == "Seasonal naive":
        return np.resize(hist[series].values[-7:], len(future)), None, None, None
    hist = hist.assign(y=hist[series])[["date", "y"] + BASE + SPEND]
    model, importance = train(name, hist)
    if name == "Prophet":
        fc = model.predict(future[["date"] + REGRESSORS].rename(columns={"date": "ds"}))
        return fc.yhat.values, fc.yhat_lower.values, fc.yhat_upper.values, None
    fut = features(future).reset_index(drop=True)
    past, preds = list(hist.y), []
    for i in range(len(fut)):
        row = fut.iloc[[i]].copy()
        for n in (7, 14, 28):
            row[f"lag_{n}"] = past[-n]
        for n in (7, 30):
            row[f"roll_{n}"] = np.mean(past[-n:])
        value = max(0.0, float(model.predict(row[FEATURES])[0]))
        past.append(value)
        preds.append(value)
    return np.array(preds), None, None, importance


def net_price(d):
    return (d.unit_price * (1 - d.discount_pct)).values


@st.cache_resource(show_spinner="Testing the models on the last year of data...")
def backtest(df):
    cutoff = df.date.max() - pd.DateOffset(years=1)
    rows, preds, importance = [], {}, {}
    for target, series in SERIES.items():
        for cat, g in df.groupby("product_category"):
            past, test = g[g.date <= cutoff], g[g.date > cutoff]
            if len(past) < 365:
                raise ValueError(f"{cat} needs at least two years of daily data.")
            scale = net_price(test) if target == "Revenue" else 1.0
            actual = test.gross_revenue.values if target == "Revenue" else test.units_demanded.values
            out = pd.DataFrame({"date": test.date.values, "Actual": actual})
            for name in ["Seasonal naive", "Prophet", "XGBoost"]:
                yhat, _, _, imp = fit_predict(name, past, test, series)
                out[name] = yhat * scale
                err = actual - out[name].values
                rows.append({"Target": target, "Category": cat, "Model": name,
                             "MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
                             "MAPE (%)": 100 * np.mean(np.abs(err) / np.clip(actual, 1, None))})
                if imp is not None:
                    importance[target, cat] = imp
            preds[target, cat] = out
    return pd.DataFrame(rows), preds, importance


def plan(g, days, spend_mult, promo_rate, discount, inflation):
    """Future inputs: same weekday one or more years back, plus scenario changes."""
    last = g.date.max()
    dates = pd.date_range(last + pd.Timedelta(days=1), periods=days)
    years = np.array([(i // 364) + 1 for i in range(days)])
    source = dates - pd.to_timedelta(364 * years, unit="D")
    f = g.set_index("date").loc[source].reset_index(drop=True)
    f["date"] = dates
    holidays = set(g[g.is_holiday == 1].date.dt.strftime("%m-%d"))
    f["is_holiday"] = f.date.dt.strftime("%m-%d").isin(holidays).astype(int)
    for c in CHANNELS:
        f[c] *= spend_mult
    f["total_marketing_spend"] = f[CHANNELS].sum(axis=1)
    if promo_rate is not None:
        f["is_promo"] = (np.random.default_rng(42).random(days) < promo_rate).astype(int)
        f["discount_pct"] = f.is_promo * discount
    f["unit_price"] *= inflation ** years
    f["unit_cost"] *= inflation ** years
    return f


@st.cache_data(show_spinner="Forecasting...")
def forecast(df, best, target, days, spend_mult, promo_rate, discount, inflation):
    _, preds, _ = backtest(df)
    frames = []
    for cat, g in df.groupby("product_category"):
        f = plan(g, days, spend_mult, promo_rate, discount, inflation)
        name = best[target, cat]
        value, low, high, _ = fit_predict(name, g, f, SERIES[target])
        scale = net_price(f) if target == "Revenue" else 1.0
        value = value * scale
        if low is None:
            # Errors from the recursive test; the range never narrows with distance
            test = preds[target, cat]
            err = (test.Actual - test[name]).values
            sd = np.array([np.sqrt(np.mean(err[:max(30, h + 1)] ** 2)) for h in range(days)])
            sd = np.maximum.accumulate(sd)
            low, high = value - 1.96 * sd, value + 1.96 * sd
        else:
            low, high = low * scale, high * scale
        frames.append(pd.DataFrame({
            "date": f.date, "product_category": cat, "model": name,
            "forecast": np.clip(value, 0, None), "lower_95": np.clip(low, 0, None),
            "upper_95": np.clip(high, 0, None)}))
    return pd.concat(frames, ignore_index=True).round(2)


def show(fig):
    st.plotly_chart(fig, use_container_width=True)


st.title("Demand and revenue forecast")
with st.sidebar:
    upload = st.file_uploader("Replace the data (CSV)", type="csv")
try:
    df = load(upload if upload is not None else DATA_FILE)
except Exception as e:
    st.error(f"Could not load the data. {e}")
    st.stop()

all_cats = sorted(df.product_category.unique())
colors = dict(zip(all_cats, px.colors.qualitative.Safe))
with st.sidebar:
    cats = st.multiselect("Categories", all_cats, default=all_cats)
    lo, hi = df.date.min().date(), df.date.max().date()
    span = st.date_input("History dates", (lo, hi), min_value=lo, max_value=hi)
    target = st.radio("Measure", ["Units", "Revenue"])
    st.subheader("What-if scenario")
    days = st.slider("Days to forecast", 30, 365, 90)
    mult = st.slider("Marketing spend multiplier", 0.5, 2.0, 1.10, 0.05)
    custom = st.checkbox("Set my own promo rate")
    rate = st.slider("Share of days on promo", 0.0, 1.0, 0.15, 0.01, disabled=not custom)
    disc = st.slider("Promo discount", 0.0, 0.5, 0.15, 0.01, disabled=not custom)
    infl = st.slider("Price change per year", 0.90, 1.20, 1.03, 0.01)

view = df[df.product_category.isin(cats)]
if len(span) == 2:
    view = view[view.date.between(pd.Timestamp(span[0]), pd.Timestamp(span[1]))]
if view.empty:
    st.info("Pick at least one category and a date range with data.")
    st.stop()
col = "units_demanded" if target == "Units" else "gross_revenue"
style = dict(color="product_category", color_discrete_map=colors)

tabs = st.tabs(["Overview", "Marketing", "Stockouts", "Model accuracy", "Forecast"])
with tabs[0]:
    k = st.columns(5)
    k[0].metric("Revenue", f"${view.gross_revenue.sum():,.0f}")
    k[1].metric("Units demanded", f"{view.units_demanded.sum():,.0f}")
    k[2].metric("Units sold", f"{view.units_sold.sum():,.0f}")
    k[3].metric("Lost units", f"{view.lost_units.sum():,.0f}")
    k[4].metric("Stockout rows", f"{view.stockout.mean():.1%}")
    show(px.line(view, x="date", y=col, title=f"Daily {target.lower()}", **style))
    monthly = view.groupby(["product_category", pd.Grouper(key="date", freq="MS")])[
        [col, "lost_units"] + CHANNELS].sum().reset_index()
    a, b = st.columns([2, 1])
    with a:
        show(px.line(monthly, x="date", y=col, markers=True, title=f"Monthly {target.lower()}", **style))
    with b:
        show(px.pie(view, names="product_category", values="gross_revenue", title="Revenue share", hole=0.5, **style))
with tabs[1]:
    spend = monthly.groupby("date")[CHANNELS].sum().reset_index()
    show(px.area(spend, x="date", y=CHANNELS, title="Monthly spend by channel"))
    a, b = st.columns(2)
    with a:
        corr = view[SPEND + ["discount_pct", "consumer_confidence_index", "units_demanded", "gross_revenue"]].corr()
        show(px.imshow(corr.round(2), text_auto=True, zmin=-1, zmax=1,
                       color_continuous_scale="RdBu_r", title="Correlations"))
    with b:
        show(px.scatter(view, x="total_marketing_spend", y=col, opacity=0.4, title="Spend against " + target.lower(), **style))
        promo = view.assign(day=view.is_promo.map({0: "No promo", 1: "Promo"}))
        show(px.box(promo, x="day", y=col, title="Promo against other days", **style))
with tabs[2]:
    s = view.groupby("product_category").agg(stockout_days=("stockout", "sum"),
                                             stockout_share=("stockout", "mean"),
                                             lost_units=("lost_units", "sum"))
    st.dataframe(s.style.format({"stockout_share": "{:.1%}", "lost_units": "{:,.0f}"}))
    by_month = view.groupby(["product_category", pd.Grouper(key="date", freq="MS")]).agg(
        stockout_days=("stockout", "sum"), stockout_pct=("stockout", "mean"),
        lost_units=("lost_units", "sum")).reset_index()
    by_month["stockout_pct"] *= 100
    for metric, title in [("stockout_days", "Stockout days"), ("stockout_pct", "Stockout percentage"),
                          ("lost_units", "Lost units")]:
        show(px.bar(by_month, x="date", y=metric, barmode="group", title=f"{title} by month", **style))
    st.dataframe(by_month.round(1), hide_index=True)

try:
    scores, preds, importance = backtest(df)
    best = (scores[scores.Model != "Seasonal naive"].sort_values("MAPE (%)")
            .groupby(["Target", "Category"]).first().Model.to_dict())
    baseline = (1.0, None, 0.15, 1.0)  # spend, promo rate, discount, inflation
    scenario = (mult, rate if custom else None, disc, infl)
    fc = forecast(df, best, target, days, *scenario)
    base = forecast(df, best, target, days, *baseline)
    # Change one control at a time to find the ones that do nothing
    tests = {}
    if mult != 1.0:
        tests["Marketing spend"] = (mult, None, 0.15, 1.0)
    if custom:
        tests["Promo rate and discount"] = (1.0, rate, disc, 1.0)
    if infl != 1.0:
        tests["Price change"] = (1.0, None, 0.15, infl)
    unaffected = {}
    for label, values in tests.items():
        alone = forecast(df, best, target, days, *values)
        same = [c for c in cats if np.allclose(alone[alone.product_category == c].forecast,
                                               base[base.product_category == c].forecast)]
        if same:
            unaffected[label] = same
except Exception as e:
    st.error(f"Could not build the forecast. {e}")
    st.stop()

with tabs[3]:
    st.caption(f"{target} models are tested on the final year without seeing its actual values.")
    st.dataframe(scores[scores.Category.isin(cats)].round(2), hide_index=True)
    for cat in cats:
        show(px.line(preds[target, cat], x="date", y=["Actual", "Seasonal naive", "Prophet", "XGBoost"],
                     title=f"{cat}: actual and predicted {target.lower()}"))
        top = importance[target, cat].nlargest(12).sort_values()
        show(px.bar(x=top.values, y=top.index, orientation="h", title=f"{cat}: XGBoost feature importance"))
with tabs[4]:
    if not custom:
        st.info("Promo discount has no effect until you set your own promo rate.")
    for label, names in unaffected.items():
        st.warning(f"{label} has no effect on forecast {target.lower()} for {', '.join(names)}.")
    picked = fc[fc.product_category.isin(cats)]
    reference = base[base.product_category.isin(cats)]
    total, before = picked.forecast.sum(), reference.forecast.sum()
    st.metric(f"Forecast {target.lower()}, next {days} days", f"{total:,.0f}",
              f"{total / max(before, 1) - 1:+.1%} against baseline")
    for cat in cats:
        h = df[df.product_category == cat].tail(180)
        f = picked[picked.product_category == cat]
        b = reference[reference.product_category == cat]
        fig = go.Figure([
            go.Scatter(x=h.date, y=h[col], name="History", line_color="gray"),
            go.Scatter(x=f.date, y=f.upper_95, line_width=0, showlegend=False),
            go.Scatter(x=f.date, y=f.lower_95, line_width=0, fill="tonexty", name="95% range"),
            go.Scatter(x=b.date, y=b.forecast, name="Baseline", line=dict(dash="dot", color="black")),
            go.Scatter(x=f.date, y=f.forecast, name="Scenario", line_color=colors[cat])])
        fig.update_layout(title=f"{cat} ({best[target, cat]})")
        show(fig)
    table = picked.assign(baseline=reference.forecast, target=target)
    st.dataframe(table, hide_index=True)
    st.download_button("Download forecast CSV", table.to_csv(index=False), "forecast.csv", "text/csv")
