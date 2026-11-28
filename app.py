import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from datetime import date

st.set_page_config(page_title="Perishable Inventory Planner", page_icon="📦", layout="centered")

@st.cache_resource
def load_artifacts():
    model = load_model("ann_sales_model.keras")
    preprocessor = joblib.load("preprocessor.pkl")
    y_scaler = joblib.load("y_scaler.pkl")
    return model, preprocessor, y_scaler

model, preprocessor, y_scaler = load_artifacts()

families = [
    "AUTOMOTIVE", "BABY CARE", "BEAUTY", "BEVERAGES", "BOOKS",
    "BREAD/BAKERY", "CELEBRATION", "CLEANING", "DAIRY", "DELI",
    "EGGS", "FROZEN FOODS", "GROCERY I", "GROCERY II", "HARDWARE",
    "HOME AND KITCHEN I", "HOME AND KITCHEN II", "HOME APPLIANCES",
    "HOME CARE", "LADIESWEAR", "LAWN AND GARDEN", "LINGERIE",
    "LIQUOR,WINE,BEER", "MAGAZINES", "MEATS", "PERSONAL CARE",
    "PET SUPPLIES", "PLAYERS AND ELECTRONICS", "POULTRY",
    "PREPARED FOODS", "PRODUCE", "SCHOOL AND OFFICE SUPPLIES",
    "SEAFOOD"
]

st.title("📦 Perishable Inventory Planner")
st.write("ANN-based sales demand forecast with a simple inventory planning estimate.")

st.info(
    "This demo forecasts sales demand. Planned stock is calculated using a selected safety buffer. "
    "Actual expiry or waste cannot be confirmed without inventory and shelf-life records."
)

with st.form("forecast_form"):
    forecast_date = st.date_input("Forecast date", value=date(2017, 8, 16))
    store_nbr = st.number_input("Store number", min_value=1, max_value=54, value=1, step=1)
    family = st.selectbox("Product family", families)
    onpromotion = st.number_input("Number of products on promotion", min_value=0, value=0, step=1)

    st.subheader("Recent sales history")
    lag_7 = st.number_input("Sales 7 days ago", min_value=0.0, value=100.0)
    lag_14 = st.number_input("Sales 14 days ago", min_value=0.0, value=100.0)
    rolling_mean_7 = st.number_input("Previous 7-day average sales", min_value=0.0, value=100.0)
    rolling_mean_30 = st.number_input("Previous 30-day average sales", min_value=0.0, value=100.0)

    safety_buffer = st.selectbox("Safety stock buffer", [0.05, 0.10, 0.15], index=1,
                                 format_func=lambda x: f"{int(x * 100)}%")
    submitted = st.form_submit_button("Predict demand")

if submitted:
    d = pd.Timestamp(forecast_date)
    day_of_week = d.dayofweek

    input_df = pd.DataFrame([{
        "onpromotion": onpromotion,
        "year": d.year,
        "month": d.month,
        "day": d.day,
        "day_of_week": day_of_week,
        "is_weekend": int(day_of_week >= 5),
        "week_of_year": int(d.isocalendar().week),
        "lag_7": lag_7,
        "lag_14": lag_14,
        "rolling_mean_7": rolling_mean_7,
        "rolling_mean_30": rolling_mean_30,
        "store_nbr": int(store_nbr),
        "family": family
    }])

    try:
        processed = preprocessor.transform(input_df).astype("float32")
        pred_scaled = model.predict(processed, verbose=0)
        predicted_demand = float(y_scaler.inverse_transform(pred_scaled)[0, 0])
        predicted_demand = max(predicted_demand, 0)

        planned_stock = predicted_demand * (1 + safety_buffer)
        safety_quantity = planned_stock - predicted_demand

        st.subheader("Forecast result")
        col1, col2 = st.columns(2)
        col1.metric("Predicted demand", f"{predicted_demand:,.1f} units")
        col2.metric("Suggested planned stock", f"{planned_stock:,.1f} units")
        st.metric("Safety stock quantity", f"{safety_quantity:,.1f} units")
        st.caption(
            f"Includes a {int(safety_buffer * 100)}% buffer. "
            "This is a planning estimate; potential unsold stock depends on actual sales."
        )
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.warning(
            "Check that the saved model, preprocessor, and target scaler were created "
            "from the same training run and feature columns."
        )

st.divider()
st.caption("Academic project prototype • ANN demand forecasting • Inventory planning simulation")