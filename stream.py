import streamlit as st
import numpy as np
import joblib
import pandas as pd


st.set_page_config(page_title="Diabetes Prediction System", page_icon="🩺", layout="centered")
st.markdown("""
    <style>
    .main {background-color: #f5f7fa;}
    .header-text {color: #2a9d8f; font-size: 30px; font-weight: bold;}
    .sub-header {color: #264653; font-size: 20px; font-weight: bold;}
    .advice {color: #e76f51; font-size: 18px; font-weight: bold;}
    .sidebar .sidebar-content {background-color: #e9ecef;}
    .css-1cpxqw2 {background-color: #2a9d8f !important; color: #ffffff !important;}
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_scaler():
    try:
        ensemble_model = joblib.load('ensemble_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return ensemble_model, scaler
    except FileNotFoundError:
        st.error("Model or scaler file not found. Please check the directory.")
        return None, None
    except Exception as e:
        st.error(f"An error occurred while loading the model: {e}")
        return None, None

ensemble_model, scaler = load_model_and_scaler()


st.markdown("<h1 class='header-text'>Diabetes Prediction System 🩺</h1>", unsafe_allow_html=True)
st.write("An AI-powered tool to predict the likelihood of diabetes based on patient health metrics.")


st.sidebar.header("Input Patient Data")


def user_input_features():
    pregnancies = st.sidebar.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
    glucose = st.sidebar.number_input("Glucose Level", min_value=0, max_value=200, value=120, step=1)
    blood_pressure = st.sidebar.number_input("Blood Pressure", min_value=0, max_value=150, value=80, step=1)
    skin_thickness = st.sidebar.number_input("Skin Thickness", min_value=0, max_value=100, value=20, step=1)
    insulin = st.sidebar.number_input("Insulin Level", min_value=0, max_value=900, value=80, step=1)
    bmi = st.sidebar.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    dpf = st.sidebar.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
    age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=30, step=1)

    data = {
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age
    }
    features = pd.DataFrame(data, index=[0])
    return features


input_df = user_input_features()


st.markdown("<h3 class='sub-header'>Patient Data</h3>", unsafe_allow_html=True)
st.write(input_df)

if st.sidebar.button("Predict"):
    if ensemble_model and scaler:
        with st.spinner("Analyzing data..."):
            input_scaled = scaler.transform(input_df)
            prediction = ensemble_model.predict(input_scaled)
            prediction_proba = ensemble_model.predict_proba(input_scaled)

            if prediction[0] == 1:
                st.markdown(
                    f"<div class='sub-header'>Result: The model predicts the patient is **likely diabetic**.</div>"
                    f"Probability: {prediction_proba[0][1] * 100:.2f}% likely.",
                    unsafe_allow_html=True
                )
                st.markdown(
                    "<p class='advice'>Advice: "
                    "It's recommended to consult with a healthcare provider for a comprehensive diabetes assessment. "
                    "Consider lifestyle adjustments such as a balanced diet, regular exercise, and monitoring blood sugar levels.</p>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<div class='sub-header'>Result: The model predicts the patient is **unlikely to be diabetic**.</div>"
                    f"Probability: {prediction_proba[0][0] * 100:.2f}% unlikely.",
                    unsafe_allow_html=True
                )
                st.markdown(
                    "<p class='advice'>Advice: "
                    "Although the prediction suggests a low risk of diabetes, it's beneficial to maintain a healthy lifestyle. "
                    "Continue with regular check-ups, a balanced diet, and physical activity to reduce future risks.</p>",
                    unsafe_allow_html=True
                )
    else:
        st.error("Model and scaler could not be loaded. Please check the files.")