import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/cltv_model.joblib")
st.title("CLTV Predictor")

# TODO: replace with your real feature columns
# example: age = st.number_input("Age", 18, 100, 35)

if st.button("Predict"):
    # row = pd.DataFrame([{...}])
    # st.success(f"Predicted CLTV: {model.predict(row)[0]:,.0f}")
    pass