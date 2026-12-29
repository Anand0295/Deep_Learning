import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent

# load the trained model, scaler, one-hot-encoding, label-encoder
model = tf.keras.models.load_model(BASE_DIR / "model.h5")

with open(BASE_DIR / "onehot_encoder_geo.pkl", "rb") as file:
    onehot_encoder_geo = pickle.load(file)

with open(BASE_DIR / "label_encoder_gender.pkl", "rb") as file:
    label_encoder_gender = pickle.load(file)

with open(BASE_DIR / "scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# Streamlit app
st.title("Customer churn prediction")

# User input
geography = st.selectbox("Geography", onehot_encoder_geo.categories_[0])
gender = st.selectbox("Gender", label_encoder_gender.classes_)
age = st.slider("Age", 18, 95)
balance = st.number_input("Balance")
credit_score = st.number_input("Credit Score")
estimated_salary = st.number_input("Estimated Salary")
tenure = st.slider("Tenure", 0, 10)
num_of_products = st.slider("Number of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit card", ["Yes", "No"])
is_active_member = st.selectbox("Is Active member", ["Yes", "No"])

# Prepare the input data
input_data = pd.DataFrame(
    {
        "CreditScore": [credit_score],
        "Gender": [label_encoder_gender.transform([gender])[0]],
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [num_of_products],
        "HasCrCard": [1 if has_cr_card == "Yes" else 0],
        "IsActiveMember": [1 if is_active_member == "Yes" else 0],
        "EstimatedSalary": [estimated_salary],
    }
)

# one-hot-encode 'geography'
geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(["Geography"]),
)

input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

input_data_scaled = scaler.transform(input_data)

# prediction
prediction = model.predict(input_data_scaled)

# probability of the prediction
prediction_prob = prediction[0][0]

if st.button("Predict"):
    st.write(f"Churn probability: {prediction_prob:.2f}")

    if prediction_prob > 0.5:
        st.write("The customer is likely to churn")
    else:
        st.write("The customer is not likely to churn")
