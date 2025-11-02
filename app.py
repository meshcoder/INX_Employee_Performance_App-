import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="INX Performance Predictor", layout="centered")
st.title("INX Employee Performance – Prediction App")

# --------------------------------------------------------
# Safe model loading with error handling
# --------------------------------------------------------
@st.cache_resource
def load_pipeline():
    try:
        if not os.path.exists("rf_full_pipeline.pkl"):
            st.error("❌ Model file not found. Please ensure 'rf_full_pipeline.pkl' is in the app directory.")
            print("⚠️ Model not found in current directory.")
            return None
        model = joblib.load("rf_full_pipeline.pkl")
        st.success("✅ Model loaded successfully.")
        return model
    except Exception as e:
        st.error(f"⚠️ Error loading model: {e}")
        print("Error loading model:", e)
        return None

pipe = load_pipeline()
if pipe is None:
    st.stop()

CLASS_MAP = {0: "Low (2)", 1: "Average (3)", 2: "High (4)"}

st.markdown("Enter employee details below to predict **Performance Rating (2–4)**.")

# --------------------------------------------------------
# INPUT UI (match the pipeline's training features)
# NOTE: Omitted: ExperienceYearsAtThisCompany, ExperienceYearsInCurrentRole, YearsSinceLastPromotion
# --------------------------------------------------------

# Nominal (unordered)
colA, colB, colC = st.columns(3)
with colA:
    Gender = st.selectbox("Gender", ["Male", "Female"])
    OverTime = st.selectbox("OverTime", ["Yes", "No"])
    Attrition = st.selectbox("Attrition", ["Yes", "No"])
with colB:
    EducationBackground = st.selectbox(
        "Education Background",
        ["Life Sciences", "Medical", "Marketing", "Human Resources", "Technical Degree", "Other"]
    )
    EmpDepartment = st.selectbox(
        "Department",
        ["Sales", "Development", "Research & Development", "Human Resources", "Data Science", "Finance"]
    )
with colC:
    EmpJobRole = st.selectbox(
        "Job Role",
        ["Developer", "Senior Developer", "Sales Executive", "Sales Representative", "Manager",
         "Research Scientist", "Healthcare Representative", "Business Analyst", "Technical Architect",
         "Finance Manager", "Delivery Manager", "Data Scientist"]
    )
    BusinessTravelFrequency = st.selectbox(
        "Business Travel",
        ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
    )

MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"], index=1)

# Ordinal (ordered scales)
st.subheader("Satisfaction & Engagement (1–4)")
col1, col2, col3, col4 = st.columns(4)
with col1:
    EmpEducationLevel = st.selectbox("Education Level (1–5)", [1,2,3,4,5], index=2)
    EmpEnvironmentSatisfaction = st.selectbox("Environment Satisfaction", [1,2,3,4], index=2)
with col2:
    EmpJobInvolvement = st.selectbox("Job Involvement", [1,2,3,4], index=2)
    EmpJobLevel = st.selectbox("Job Level (1–5)", [1,2,3,4,5], index=1)
with col3:
    EmpJobSatisfaction = st.selectbox("Job Satisfaction", [1,2,3,4], index=2)
    EmpRelationshipSatisfaction = st.selectbox("Relationship Satisfaction", [1,2,3,4], index=2)
with col4:
    EmpWorkLifeBalance = st.selectbox("Work–Life Balance", [1,2,3,4], index=2)

# Numeric
st.subheader("Experience & Compensation")
col5, col6, col7, col8 = st.columns(4)
with col5:
    Age = st.number_input("Age", min_value=18, max_value=65, value=36)
    DistanceFromHome = st.number_input("Distance From Home (km)", min_value=0, max_value=60, value=8)
with col6:
    EmpHourlyRate = st.number_input("Hourly Rate", min_value=30, max_value=120, value=66)
    EmpLastSalaryHikePercent = st.number_input("Last Salary Hike (%)", min_value=10, max_value=30, value=15)
with col7:
    NumCompaniesWorked = st.number_input("Num Companies Worked", min_value=0, max_value=15, value=2)
    TotalWorkExperienceInYears = st.number_input("Total Work Experience (yrs)", min_value=0, max_value=40, value=11)
with col8:
    TrainingTimesLastYear = st.number_input("Training Times Last Year", min_value=0, max_value=10, value=3)
    YearsWithCurrManager = st.number_input("Years With Current Manager", min_value=0, max_value=20, value=4)

# --------------------------------------------------------
# Prediction with error handling
# --------------------------------------------------------
if st.button("Predict Performance"):
    try:
        row = pd.DataFrame([{
            "Gender": Gender,
            "EducationBackground": EducationBackground,
            "MaritalStatus": MaritalStatus,
            "EmpDepartment": EmpDepartment,
            "EmpJobRole": EmpJobRole,
            "BusinessTravelFrequency": BusinessTravelFrequency,
            "OverTime": OverTime,
            "Attrition": Attrition,

            "EmpEducationLevel": EmpEducationLevel,
            "EmpEnvironmentSatisfaction": EmpEnvironmentSatisfaction,
            "EmpJobInvolvement": EmpJobInvolvement,
            "EmpJobLevel": EmpJobLevel,
            "EmpJobSatisfaction": EmpJobSatisfaction,
            "EmpRelationshipSatisfaction": EmpRelationshipSatisfaction,
            "EmpWorkLifeBalance": EmpWorkLifeBalance,

            "Age": Age,
            "DistanceFromHome": DistanceFromHome,
            "EmpHourlyRate": EmpHourlyRate,
            "EmpLastSalaryHikePercent": EmpLastSalaryHikePercent,
            "NumCompaniesWorked": NumCompaniesWorked,
            "TotalWorkExperienceInYears": TotalWorkExperienceInYears,
            "TrainingTimesLastYear": TrainingTimesLastYear,
            # DROPPED: "ExperienceYearsAtThisCompany",
            # DROPPED: "ExperienceYearsInCurrentRole",
            # DROPPED: "YearsSinceLastPromotion",
            "YearsWithCurrManager": YearsWithCurrManager
        }])

        pred_id = pipe.predict(row)[0]
        proba = pipe.predict_proba(row)[0]

        st.success(f"Predicted Performance: **{CLASS_MAP[pred_id]}**")

        prob_df = pd.DataFrame({CLASS_MAP[i]: [proba[i]] for i in range(len(proba))}).T
        prob_df.columns = ["Probability"]
        st.write("Class probabilities:")
        st.table(prob_df.round(3))

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        print("Prediction error:", e)
