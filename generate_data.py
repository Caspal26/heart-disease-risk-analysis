"""
Synthetic Heart Disease Risk Dataset Generator

Generates a realistic, medium-sized (n=1000) simulated patient dataset
for heart disease risk analysis. Feature relationships are modeled on
well-established cardiovascular risk factors from clinical literature
(age, cholesterol, blood pressure, smoking, exercise habits, diabetes,
family history), not derived from any real patient records.

This dataset is intentionally synthetic to avoid any real-patient
privacy concerns while still producing realistic, clinically plausible
patterns for portfolio and analysis purposes.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

# --- Demographics ---
age = np.random.normal(54, 9, n).clip(29, 80).round().astype(int)
sex = np.random.binomial(1, 0.55, n)  # 1 = male, 0 = female (roughly matches typical clinical cohorts)

# --- Clinical measurements ---
resting_bp = (110 + 0.55 * (age - 50) + np.random.normal(0, 12, n)).clip(90, 200).round().astype(int)
cholesterol = (200 + 1.1 * (age - 50) + np.random.normal(0, 35, n)).clip(120, 400).round().astype(int)
max_heart_rate = (208 - 0.7 * age + np.random.normal(0, 12, n)).clip(70, 210).round().astype(int)
fasting_blood_sugar_high = np.random.binomial(1, 0.15, n)  # >120 mg/dl

# --- Lifestyle / history factors ---
smoker = np.random.binomial(1, 0.28, n)
diabetes = np.random.binomial(1, 0.14, n)
family_history = np.random.binomial(1, 0.20, n)
exercise_hours_per_week = np.random.gamma(2, 1.4, n).clip(0, 14).round(1)
exercise_induced_angina = np.random.binomial(1, 0.15 + 0.1 * smoker, n)

# chest pain type: 0=typical angina, 1=atypical angina, 2=non-anginal, 3=asymptomatic
chest_pain_type = np.random.choice([0, 1, 2, 3], size=n, p=[0.15, 0.20, 0.30, 0.35])

# --- Simulated risk score (logistic model based on known clinical risk factors) ---
risk_score = (
    -3.4
    + 0.045 * age
    + 0.55 * sex
    + 0.018 * resting_bp
    + 0.009 * cholesterol
    - 0.02 * max_heart_rate
    + 0.9 * smoker
    + 1.1 * diabetes
    + 0.8 * family_history
    + 0.7 * exercise_induced_angina
    + 0.6 * fasting_blood_sugar_high
    - 0.12 * exercise_hours_per_week
    + 0.35 * (chest_pain_type == 0)  # typical angina raises risk most
    + np.random.normal(0, 0.8, n)   # unexplained clinical variability
)

prob_disease = 1 / (1 + np.exp(-risk_score))
heart_disease = np.random.binomial(1, prob_disease)

df = pd.DataFrame({
    "age": age,
    "sex": sex,  # 1 = male, 0 = female
    "chest_pain_type": chest_pain_type,
    "resting_bp": resting_bp,
    "cholesterol": cholesterol,
    "fasting_blood_sugar_high": fasting_blood_sugar_high,
    "max_heart_rate": max_heart_rate,
    "exercise_induced_angina": exercise_induced_angina,
    "exercise_hours_per_week": exercise_hours_per_week,
    "smoker": smoker,
    "diabetes": diabetes,
    "family_history": family_history,
    "heart_disease": heart_disease,
})

df.to_csv("heart_disease_synthetic.csv", index=False)
print("Generated dataset shape:", df.shape)
print(df["heart_disease"].value_counts(normalize=True).round(3))
print(df.head())
