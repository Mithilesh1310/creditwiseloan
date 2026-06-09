import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("loan_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="CreditWise",
    page_icon="💳",
    layout="wide"
)

st.title("💳 CreditWise Loan Approval Predictor")

st.write("Enter applicant details below")

col1, col2 = st.columns(2)

with col1:

    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0.0,
        value=5000.0
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income",
        min_value=0.0,
        value=0.0
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    dependents = st.number_input(
        "Dependents",
        min_value=0,
        max_value=10,
        value=0
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=700
    )

    existing_loans = st.number_input(
        "Existing Loans",
        min_value=0,
        max_value=20,
        value=0
    )

with col2:

    dti_ratio = st.number_input(
        "DTI Ratio",
        min_value=0.0,
        max_value=1.0,
        value=0.30
    )

    savings = st.number_input(
        "Savings",
        min_value=0.0,
        value=10000.0
    )

    collateral_value = st.number_input(
        "Collateral Value",
        min_value=0.0,
        value=20000.0
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0.0,
        value=15000.0
    )

    loan_term = st.number_input(
        "Loan Term",
        min_value=1,
        max_value=360,
        value=120
    )

    education = st.selectbox(
        "Education",
        ["Not Graduate", "Graduate"]
    )

employment = st.selectbox(
    "Employment Status",
    ["Contract", "Salaried", "Self-employed", "Unemployed"]
)

marital = st.selectbox(
    "Marital Status",
    ["Married", "Single"]
)

loan_purpose = st.selectbox(
    "Loan Purpose",
    ["Business", "Car", "Education", "Home", "Personal"]
)

property_area = st.selectbox(
    "Property Area",
    ["Rural", "Semiurban", "Urban"]
)

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

employer_category = st.selectbox(
    "Employer Category",
    ["Business", "Government", "MNC", "Private", "Unemployed"]
)

if st.button("Predict Loan Approval"):

    data = {
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Age": age,
        "Dependents": dependents,
        "Credit_Score": credit_score,
        "Existing_Loans": existing_loans,
        "DTI_Ratio": dti_ratio,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Education_Level": 1 if education == "Graduate" else 0,

        "Employment_Status_Salaried": 1 if employment == "Salaried" else 0,
        "Employment_Status_Self-employed": 1 if employment == "Self-employed" else 0,
        "Employment_Status_Unemployed": 1 if employment == "Unemployed" else 0,

        "Marital_Status_Single": 1 if marital == "Single" else 0,

        "Loan_Purpose_Car": 1 if loan_purpose == "Car" else 0,
        "Loan_Purpose_Education": 1 if loan_purpose == "Education" else 0,
        "Loan_Purpose_Home": 1 if loan_purpose == "Home" else 0,
        "Loan_Purpose_Personal": 1 if loan_purpose == "Personal" else 0,

        "Property_Area_Semiurban": 1 if property_area == "Semiurban" else 0,
        "Property_Area_Urban": 1 if property_area == "Urban" else 0,

        "Gender_Male": 1 if gender == "Male" else 0,

        "Employer_Category_Government": 1 if employer_category == "Government" else 0,
        "Employer_Category_MNC": 1 if employer_category == "MNC" else 0,
        "Employer_Category_Private": 1 if employer_category == "Private" else 0,
        "Employer_Category_Unemployed": 1 if employer_category == "Unemployed" else 0
    }

    input_df = pd.DataFrame([data])

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    st.write(f"Approval Probability: {probability:.2%}")