import streamlit as st
import numpy as np
import joblib

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("💳 Credit Card Customer Churn Predictor")

age = st.slider("Age", 18, 80, 40)
credit_limit = st.number_input("Credit Limit", 0.0)
total_trans_amt = st.number_input("Total Transaction Amount", 0.0)
total_trans_ct = st.number_input("Total Transaction Count", 0)

input_data = np.array([[age, credit_limit, total_trans_amt, total_trans_ct]])

if st.button("Predict"):
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is likely to STAY")
