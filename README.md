# Heart Disease Risk Analysis
### A Data Analysis Portfolio Project — Caspal Okelo

---

## About This Dataset

This project uses a **synthetic (simulated) patient dataset of 1,000 individuals**, generated to reflect realistic relationships between well-established cardiovascular risk factors — age, cholesterol, blood pressure, smoking, diabetes, family history, and exercise habits — and heart disease presence.

**Why synthetic data:** I chose to build a simulated dataset rather than use a real patient dataset in order to demonstrate the same analytical and modeling skills without any real-patient privacy considerations. The relationships between variables are grounded in known clinical risk patterns (e.g., risk rising with age, smoking, and cholesterol), so the analysis below reflects realistic, clinically plausible patterns even though no real patient records were used.

---

## 1. The Sample

Out of 1,000 simulated patients, **546 (54.6%) are labeled with heart disease presence** and 454 (45.4%) without — a reasonably balanced split, similar to real hospital-based cardiac studies (which often oversample at-risk patients relative to the general population).

![Class Distribution](01_class_distribution.png)

---

## 2. Clinical Measurements by Diagnosis

![Clinical Measurements](02_clinical_measurements.png)

A few patterns stand out, consistent with real cardiovascular risk patterns:
- **Age skews older** in the heart disease group, as expected — cardiovascular risk accumulates with age.
- **Cholesterol and resting blood pressure are elevated** in patients with heart disease, though with real overlap between groups — reflecting the reality that no single measurement alone determines risk.
- **Max heart rate achieved is lower** in the heart disease group — reduced maximum heart rate under exertion is a recognized marker of reduced cardiac capacity.

---

## 3. Lifestyle and History Risk Factors

![Risk Factor Prevalence](03_risk_factor_prevalence.png)

Smoking, diabetes, family history, and exercise-induced angina are all more prevalent in the heart disease group — matching well-known clinical risk associations. None of these factors alone is decisive, which is exactly why multi-factor risk modeling (rather than single-measurement screening) is standard practice in cardiology.

---

## 4. How Risk Factors Relate to Each Other

![Correlation Heatmap](04_correlation_heatmap.png)

Age, chest pain type, exercise-induced angina, and max heart rate show the strongest individual correlations with heart disease presence in this sample — though none are strongly correlated with each other, meaning each contributes somewhat independent information to a predictive model.

---

## 5. Building and Comparing Predictive Models

I trained and compared two models — **Logistic Regression** and **Random Forest** — on an 80/20 train/test split, evaluating on data the models never saw during training.

| Model | Accuracy |
|---|---|
| Logistic Regression | 66.0% |
| Random Forest | 65.0% |

![ROC Curve Comparison](06_roc_comparison.png)

**Why accuracy is moderate, and why that's the honest result:** Unlike lab diagnostic measurements (e.g., a biopsy result), heart disease risk genuinely involves overlapping, noisy risk factors — real cardiovascular risk models in clinical practice (like the well-known Framingham Risk Score) also operate in this moderate-accuracy range, because individual patient variability is real. A model claiming 95%+ accuracy on this kind of risk-factor data would be a red flag for overfitting, not a sign of a better model.

![Confusion Matrix](05_confusion_matrix.png)

The logistic regression model correctly identified 71% of true heart disease cases (recall) — a reasonable starting point for a screening-support tool, though in a real clinical deployment, missed cases (false negatives) would need further scrutiny and likely a higher-sensitivity threshold.

---

## 6. Which Factors Drive the Model's Predictions

![Feature Importance](07_feature_importance.png)

Age, max heart rate, chest pain type, and resting blood pressure emerge as the strongest predictors in the Random Forest model — aligning well with established cardiovascular risk literature, which gives the model's logic real clinical credibility rather than being a statistical black box.

---

## What This Demonstrates

- **Synthetic data generation** grounded in real clinical risk relationships (numpy/pandas)
- **Exploratory data analysis** across demographic, clinical, and lifestyle variables
- **Comparative modeling** — Logistic Regression vs. Random Forest, with fair evaluation
- **Model evaluation beyond accuracy** — precision/recall trade-offs, ROC/AUC, confusion matrices
- **Honest interpretation of model performance** — recognizing when moderate accuracy is the clinically appropriate result, not a shortcoming
- **Domain-informed insight** — connecting statistical drivers back to known cardiovascular risk factors

---

## About Me

I'm a medical laboratory scientist and healthcare professional based in Nairobi, Kenya, with hands-on experience in clinical diagnostics, laboratory quality systems (ISO 15189, KENAS), and healthcare commercial operations. I'm building Python-based data analysis skills to bring statistical rigor to the kind of healthcare and diagnostic problems I've worked on directly for years.

**Available for:** healthcare/diagnostic data analysis, risk-factor and screening data analysis, lab quality systems consulting, healthcare market research and reporting.

*Note: This dataset is synthetically generated for demonstration purposes and does not represent real patient records.*
