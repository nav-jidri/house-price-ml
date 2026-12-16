import joblib
import numpy as np
import streamlit as st

from train_model import MODEL_PATH, train_model

st.set_page_config(page_title="House Price Prediction - Version 2", page_icon="🏠")
st.title("House Price Prediction")
st.write("Enter California housing details to estimate the median house value.")

if not MODEL_PATH.exists():
    train_model()

model = joblib.load(MODEL_PATH)

col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input("MedInc", min_value=0.0, value=3.87, step=0.1)
    house_age = st.number_input("HouseAge", min_value=0.0, value=29.0, step=1.0)
    ave_rooms = st.number_input("AveRooms", min_value=0.0, value=5.4, step=0.1)
    ave_bedrms = st.number_input("AveBedrms", min_value=0.0, value=1.1, step=0.1)

with col2:
    population = st.number_input("Population", min_value=0.0, value=1425.0, step=10.0)
    ave_occup = st.number_input("AveOccup", min_value=0.0, value=3.0, step=0.1)
    latitude = st.number_input("Latitude", value=37.6, step=0.1)
    longitude = st.number_input("Longitude", value=-122.2, step=0.1)

if st.button("Predict", type="primary"):
    features = np.array(
        [[med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, latitude, longitude]]
    )
    predicted_value = model.predict(features)[0]
    st.success(f"Predicted house price: ${predicted_value * 100_000:,.0f}")
    st.caption("Estimate shown in USD; the dataset target is measured in units of $100,000.")
