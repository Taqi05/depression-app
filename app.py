import streamlit as st
import numpy as np
import joblib

# load file
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
features = joblib.load('features.pkl')

st.title("Prediksi Depression")

st.write("Masukkan data berikut:")

# INPUT USER (sesuaikan dengan fitur kamu)
age = st.number_input("Age", 10, 100)

academic_pressure = st.slider("Academic Pressure (0=Low, 5=High)", 0, 5)

# Financial Stress
fs_label = st.selectbox("Financial Stress", ["Low", "Medium", "High"])
financial_stress = {"Low": 1, "Medium": 3, "High": 5}[fs_label]

work_study_hours = st.number_input("Work/Study Hours", 0, 24)

# Dietary Habits
diet_label = st.selectbox("Dietary Habits", ["Poor", "Average", "Good"])
dietary_habits = {"Poor": 1, "Average": 3, "Good": 5}[diet_label]

# Study Satisfaction
study_label = st.selectbox("Study Satisfaction", ["Low", "Medium", "High"])
study_satisfaction = {"Low": 1, "Medium": 3, "High": 5}[study_label]

# Family History
family_label = st.selectbox("Family History of Mental Illness", ["No", "Yes"])
family_history = 1 if family_label == "Yes" else 0

cgpa = st.number_input("CGPA", 0.0, 4.0)

# Degree Level
degree_label = st.selectbox("Degree Level", ["High School", "Bachelor", "Master"])
degree_level = {"High School": 0, "Bachelor": 1, "Master": 2}[degree_label]

# Suicidal Thoughts
suicidal_label = st.selectbox("Have you ever had suicidal thoughts?", ["No", "Yes"])
suicidal_thoughts = 1 if suicidal_label == "Yes" else 0

input_dict = {
    'Have you ever had suicidal thoughts ?': suicidal_thoughts,
    'Academic Pressure': academic_pressure,
    'Financial Stress': financial_stress,
    'Age': age,
    'Work/Study Hours': work_study_hours,
    'Dietary Habits': dietary_habits,
    'Study Satisfaction': study_satisfaction,
    'Family History of Mental Illness': family_history,
    'CGPA': cgpa,
    'Degree_Level': degree_level
}

input_data = np.array([[input_dict[feature] for feature in features]])

# scaling
input_scaled = scaler.transform(input_data)

# prediksi
if st.button("Predict"):
    if cgpa == 0:
        st.warning("Masukkan CGPA yang valid")
    else:
        prediction = model.predict(input_scaled)

        if prediction[0] == 1:
            st.error("Berpotensi Depresi")
        else:
            st.success("Tidak Depresi")

st.write("""
Aplikasi ini memprediksi kemungkinan depresi berdasarkan faktor seperti tekanan akademik, stres finansial, dan kebiasaan hidup.
""")
st.subheader("Hasil Prediksi")