import streamlit as st
import yfinance as yf
import pandas as pd
from prophet import Prophet
import numpy as np
import plotly.express as px
from datetime import date

# 1. Page Setup
st.set_page_config(page_title="Stock Price Predictor - 2026", layout="wide")
st.title("📈 Chittie - Stock Price Forecaster Tool")

# 2. Sidebar Inputs
st.sidebar.header("User Settings")
ticker_input = st.sidebar.text_input("Enter NSE Ticker (e.g., RELIANCE, TCS):", "RELIANCE").upper()
prediction_months = st.sidebar.slider("Forecast Horizon (Months):", 1, 6, 3)

# Ensure NSE suffix for yfinance
ticker = f"{ticker_input}.NS" if not ticker_input.endswith(".NS") else ticker_input

@st.cache_data(show_spinner="Fetching Historical Data...")
def get_data(symbol):
    start_date = "2015-01-01"
    # FIX: Set multi_level_index=False to avoid the MultiIndex TypeError
    df = yf.download(symbol, start=start_date, multi_level_index=False)
    
    # Safety Check: If yfinance still returns multi-level columns, flatten them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    df.reset_index(inplace=True)
    return df

# 3. Main Logic
data = get_data(ticker)

if not data.empty:
    # Prepare data for Prophet
    df_p = data[['Date', 'Close']].rename(columns={"Date": "ds", "Close": "y"})
    df_p['ds'] = df_p['ds'].dt.tz_localize(None)

    # Split: Train on data up to 3 months ago, Test on last 3 months
    last_date = df_p['ds'].max()
    split_date = last_date - pd.DateOffset(months=3)
    train = df_p[df_p['ds'] <= split_date]
    test = df_p[df_p['ds'] > split_date]

    # 4. Model with Indian Holidays
    model = Prophet(daily_seasonality=True)
    model.add_country_holidays(country_name='IN') # Includes Diwali, Holi, etc.
    model.fit(train)

    # 5. Accuracy Calculation (WMAPE)
    # WMAPE = Σ|actual - predicted| / Σ|actual|
    test_forecast = model.predict(test[['ds']])
    actuals = test['y'].values
    preds = test_forecast['yhat'].values
    
    wmape = (np.sum(np.abs(actuals - preds)) / np.sum(np.abs(actuals))) * 100
    accuracy = 100 - wmape

    # Display Accuracy Message as requested
    st.success(f"My accuracy for {ticker_input} is {accuracy:.2f}%")

    # 6. Final Forecast for User Prediction
    full_model = Prophet(daily_seasonality=True)
    full_model.add_country_holidays(country_name='IN')
    full_model.fit(df_p)
    
    future = full_model.make_future_dataframe(periods=prediction_months * 30)
    forecast = full_model.predict(future)

    # Visualization
    st.subheader(f"Price Forecast for {ticker_input} for the next {prediction_months} months")
    from prophet.plot import plot_plotly
    fig = plot_plotly(full_model, forecast, xlabel="Date", ylabel="Price (INR)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🗓️ Monthly Seasonality Analysis")
    
    # Calculate Monthly Returns
    data['Month'] = data['Date'].dt.strftime('%b')
    data['Month_Num'] = data['Date'].dt.month
    data['Returns'] = data['Close'].pct_change() * 100
    
    monthly_stats = data.groupby('Month')['Returns'].median().reset_index()
    best_month = monthly_stats.loc[monthly_stats['Returns'].idxmax(), 'Month']
    worst_month = monthly_stats.loc[monthly_stats['Returns'].idxmin(), 'Month']

    # Strategy Message
    st.info(f"💡 **Analysis:** Based on historical data since 2015, **{best_month}** is typically the best month to **Buy** (highest median returns), while **{worst_month}** has historically been the best time to **Sell** or avoid.")

    # Plotly Box Plot
    fig_box = px.box(
        data.dropna(), 
        x='Month', 
        y='Returns', 
        points="outliers",
        category_orders={"Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]},
        title=f"Distribution of Monthly Returns for {ticker_input} (%)",
        labels={'Returns': 'Monthly Return %', 'Month': 'Month of Year'}
    )
    fig_box.update_traces(marker_color='#4285F4')
    st.plotly_chart(fig_box, use_container_width=True)

else:
    st.error("Ticker not found. Please use valid NSE symbols like 'TCS' or 'INFY'.")

