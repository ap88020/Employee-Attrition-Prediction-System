import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
with open("model/attrition_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/columns.pkl", "rb") as f:
    columns = pickle.load(f)

# -----------------------------
# Header
# -----------------------------
st.title("📊 Employee Attrition Prediction System")
st.caption("Predict employee attrition using XGBoost")

# -----------------------------
# Input Form
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 60, 30)
    income = st.number_input("Monthly Income", 1000, 50000, 5000)
    distance = st.slider("Distance From Home", 1, 50, 10)
    total_years = st.slider("Total Working Years", 0, 40, 5)

with col2:
    years_company = st.slider("Years At Company", 0, 30, 3)
    job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5])
    overtime = st.selectbox("OverTime", ["No", "Yes"])
    marital = st.selectbox(
        "Marital Status",
        ["Single", "Married"]
    )

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Attrition", use_container_width=True):

    employee = {col: 0 for col in columns}

    employee["Age"] = age
    employee["MonthlyIncome"] = income
    employee["DistanceFromHome"] = distance
    employee["TotalWorkingYears"] = total_years
    employee["YearsAtCompany"] = years_company
    employee["JobLevel"] = job_level

    if "OverTime_Yes" in columns:
        employee["OverTime_Yes"] = 1 if overtime == "Yes" else 0

    if "MaritalStatus_Single" in columns:
        employee["MaritalStatus_Single"] = (
            1 if marital == "Single" else 0
        )

    df = pd.DataFrame([employee])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    st.divider()

    st.subheader("Prediction Result")

    st.metric(
        "Attrition Risk",
        f"{probability:.1%}"
    )

    if prediction == 1:
        st.error("⚠ High Risk Employee")
    else:
        st.success("✅ Low Risk Employee")

    st.progress(float(probability))

    st.write("### Employee Summary")

    st.dataframe(df.head(1))