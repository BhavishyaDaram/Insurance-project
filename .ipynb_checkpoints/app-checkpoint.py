import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Insurance Charges Prediction",
    page_icon="💰",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("insurance_model.pkl")

# -----------------------------
# Header
# -----------------------------
st.title("💰 Insurance Charges Prediction")

st.markdown("""
Estimate a customer's **medical insurance charges**
based on their personal and health information.
""")

st.divider()

# -----------------------------
# Input Section
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 100, 25)

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=50.0,
        value=24.5,
        step=0.1
    )

with col2:
    children = st.slider(
        "Number of Children",
        0,
        10,
        0
    )

    smoker = st.selectbox(
        "Smoker",
        ["No", "Yes"]
    )

    region = st.selectbox(
        "Region",
        [
            "Northeast",
            "Northwest",
            "Southeast",
            "Southwest"
        ]
    )

# -----------------------------
# Feature Engineering
# -----------------------------
is_female = 1 if gender == "Female" else 0
is_smoker = 1 if smoker == "Yes" else 0
region_southeast = 1 if region == "Southeast" else 0
bmi_category_Obese = 1 if bmi >= 30 else 0

st.divider()

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Insurance Charges", use_container_width=True):

    input_df = pd.DataFrame({
        "age": [age],
        "is_female": [is_female],
        "bmi": [bmi],
        "children": [children],
        "is_smoker": [is_smoker],
        "region_southeast": [region_southeast],
        "bmi_category_Obese": [bmi_category_Obese]
    })

    prediction = model.predict(input_df)[0]

    st.success("Prediction Completed!")

    usd_prediction = prediction
    inr_prediction = usd_prediction * 86

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Estimated Insurance Charges (USD)",
            value=f"${usd_prediction:,.2f}"
        )

    with col2:
        st.metric(
            label="Approximate Value (INR)",
            value=f"₹{inr_prediction:,.0f}"
        )

    st.divider()

    st.subheader("📋 Customer Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Age",
            "Gender",
            "BMI",
            "Children",
            "Smoker",
            "Region"
        ],
        "Value": [
            age,
            gender,
            bmi,
            children,
            smoker,
            region
        ]
    })

    st.table(summary)

    st.subheader("📊 Prediction Interpretation")

    if prediction < 10000:
        st.success("🟢 The estimated insurance charges are relatively low.")

    elif prediction < 25000:
        st.warning("🟡 The estimated insurance charges are moderate.")

    else:
        st.error("🔴 The estimated insurance charges are high.")

st.markdown("---")
st.caption("Built with ❤️ using Python, Scikit-learn, Pandas and Streamlit")