"""
Portfolio Project: Heart Disease Risk Analysis
Dataset: Synthetic patient dataset (n=1000), modeled on established
cardiovascular risk factors (see generate_data.py for methodology).

Author: Caspal Okelo
Purpose: Demonstrate exploratory data analysis and predictive modeling
on clinical risk-factor data, combining healthcare domain knowledge
with Python data analysis skills.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, roc_auc_score
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv("heart_disease_synthetic.csv")
df["diagnosis_label"] = df["heart_disease"].map({0: "No Heart Disease", 1: "Heart Disease"})
df["sex_label"] = df["sex"].map({0: "Female", 1: "Male"})

print("Dataset shape:", df.shape)
print(df["diagnosis_label"].value_counts())
print(df.describe().T[["mean", "std", "min", "max"]])

# ---------------------------------------------------------------
# 2. Class balance chart
# ---------------------------------------------------------------
plt.figure(figsize=(5, 4))
ax = sns.countplot(data=df, x="diagnosis_label", hue="diagnosis_label",
                    palette={"Heart Disease": "#c0392b", "No Heart Disease": "#27ae60"}, legend=False)
ax.set_title("Heart Disease Prevalence in Sample\n(n = 1,000 patients)")
ax.set_xlabel("")
ax.set_ylabel("Number of patients")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width()/2, p.get_height()),
                ha="center", va="bottom", fontsize=11)
plt.tight_layout()
plt.savefig("01_class_distribution.png")
plt.close()

# ---------------------------------------------------------------
# 3. Age and risk factor distributions
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

sns.histplot(data=df, x="age", hue="diagnosis_label", multiple="stack",
             palette={"Heart Disease": "#c0392b", "No Heart Disease": "#27ae60"}, ax=axes[0, 0], bins=20)
axes[0, 0].set_title("Age Distribution by Diagnosis")

sns.boxplot(data=df, x="diagnosis_label", y="cholesterol", hue="diagnosis_label",
            palette={"Heart Disease": "#c0392b", "No Heart Disease": "#27ae60"}, legend=False, ax=axes[0, 1])
axes[0, 1].set_title("Cholesterol by Diagnosis")
axes[0, 1].set_xlabel("")

sns.boxplot(data=df, x="diagnosis_label", y="resting_bp", hue="diagnosis_label",
            palette={"Heart Disease": "#c0392b", "No Heart Disease": "#27ae60"}, legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Resting Blood Pressure by Diagnosis")
axes[1, 0].set_xlabel("")

sns.boxplot(data=df, x="diagnosis_label", y="max_heart_rate", hue="diagnosis_label",
            palette={"Heart Disease": "#c0392b", "No Heart Disease": "#27ae60"}, legend=False, ax=axes[1, 1])
axes[1, 1].set_title("Max Heart Rate Achieved by Diagnosis")
axes[1, 1].set_xlabel("")

fig.suptitle("Key Clinical Measurements by Diagnosis", y=1.02, fontsize=14)
plt.tight_layout()
plt.savefig("02_clinical_measurements.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 4. Lifestyle/risk factor prevalence comparison
# ---------------------------------------------------------------
risk_factors = ["smoker", "diabetes", "family_history", "exercise_induced_angina", "fasting_blood_sugar_high"]
rates = df.groupby("diagnosis_label")[risk_factors].mean().T * 100
rates = rates.rename(index={
    "smoker": "Smoker", "diabetes": "Diabetes", "family_history": "Family History",
    "exercise_induced_angina": "Exercise-Induced Angina", "fasting_blood_sugar_high": "High Fasting Blood Sugar"
})

plt.figure(figsize=(8, 5.5))
rates.plot(kind="barh", color=["#27ae60", "#c0392b"], ax=plt.gca())
plt.title("Prevalence of Risk Factors by Diagnosis Group")
plt.xlabel("% of patients with risk factor")
plt.ylabel("")
plt.legend(title="")
plt.tight_layout()
plt.savefig("03_risk_factor_prevalence.png")
plt.close()

# ---------------------------------------------------------------
# 5. Correlation heatmap
# ---------------------------------------------------------------
numeric_cols = ["age", "sex", "chest_pain_type", "resting_bp", "cholesterol",
                "fasting_blood_sugar_high", "max_heart_rate", "exercise_induced_angina",
                "exercise_hours_per_week", "smoker", "diabetes", "family_history", "heart_disease"]
plt.figure(figsize=(9, 7.5))
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": 0.8})
plt.title("Correlation Between Risk Factors and Heart Disease")
plt.tight_layout()
plt.savefig("04_correlation_heatmap.png")
plt.close()

# ---------------------------------------------------------------
# 6. Modeling: Logistic Regression + Random Forest comparison
# ---------------------------------------------------------------
feature_cols = ["age", "sex", "chest_pain_type", "resting_bp", "cholesterol",
                 "fasting_blood_sugar_high", "max_heart_rate", "exercise_induced_angina",
                 "exercise_hours_per_week", "smoker", "diabetes", "family_history"]
X = df[feature_cols]
y = df["heart_disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
log_model = LogisticRegression(max_iter=5000, random_state=42)
log_model.fit(X_train_scaled, y_train)
log_pred = log_model.predict(X_test_scaled)
log_proba = log_model.predict_proba(X_test_scaled)[:, 1]
log_acc = accuracy_score(y_test, log_pred)

# Random Forest
rf_model = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_proba = rf_model.predict_proba(X_test)[:, 1]
rf_acc = accuracy_score(y_test, rf_pred)

print(f"\nLogistic Regression accuracy: {log_acc:.3f}")
print(f"Random Forest accuracy: {rf_acc:.3f}")
print("\nLogistic Regression classification report:")
print(classification_report(y_test, log_pred, target_names=["No Disease", "Heart Disease"]))

# ---------------------------------------------------------------
# 7. Confusion matrix (best model: logistic regression)
# ---------------------------------------------------------------
cm = confusion_matrix(y_test, log_pred)
plt.figure(figsize=(5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Disease", "Heart Disease"], yticklabels=["No Disease", "Heart Disease"])
plt.title(f"Confusion Matrix — Logistic Regression\nAccuracy: {log_acc:.1%}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("05_confusion_matrix.png")
plt.close()

# ---------------------------------------------------------------
# 8. ROC curve comparison
# ---------------------------------------------------------------
fpr_log, tpr_log, _ = roc_curve(y_test, log_proba)
auc_log = roc_auc_score(y_test, log_proba)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
auc_rf = roc_auc_score(y_test, rf_proba)

plt.figure(figsize=(6, 5.5))
plt.plot(fpr_log, tpr_log, color="#2980b9", linewidth=2, label=f"Logistic Regression (AUC = {auc_log:.3f})")
plt.plot(fpr_rf, tpr_rf, color="#8e44ad", linewidth=2, label=f"Random Forest (AUC = {auc_rf:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve: Model Comparison")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("06_roc_comparison.png")
plt.close()

# ---------------------------------------------------------------
# 9. Feature importance (Random Forest)
# ---------------------------------------------------------------
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=False)

nice_names = {
    "age": "Age", "sex": "Sex (Male)", "chest_pain_type": "Chest Pain Type",
    "resting_bp": "Resting Blood Pressure", "cholesterol": "Cholesterol",
    "fasting_blood_sugar_high": "High Fasting Blood Sugar", "max_heart_rate": "Max Heart Rate",
    "exercise_induced_angina": "Exercise-Induced Angina", "exercise_hours_per_week": "Exercise Hrs/Week",
    "smoker": "Smoker", "diabetes": "Diabetes", "family_history": "Family History"
}
importance_df["feature"] = importance_df["feature"].map(nice_names)

plt.figure(figsize=(8, 6))
plt.barh(importance_df["feature"], importance_df["importance"], color="#2980b9")
plt.title("Feature Importance — Random Forest Model")
plt.xlabel("Relative importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("07_feature_importance.png")
plt.close()

print("\nAll charts saved. Analysis complete.")
