# 🩺 CardioScope AI | Clinical Disease Risk Predictor

A professional-grade machine learning system for predicting cardiovascular (heart) disease risk from patient clinical metrics and observations.

---

## 🎯 Project Objective
Predict the likelihood of heart disease by applying advanced classification techniques to structured clinical data. Features a clinical simulator, a robust dummy-aligned preprocessor, four cross-validated classifiers (Logistic Regression, Support Vector Machines, Random Forests, and Gradient Boosting), and an interactive dark-themed clinical Streamlit web app.

---

## ⚙️ Architecture & File Structure

```text
Disease prediction from medical data/
│
├── data/
│   ├── generate_medical_data.py  # Simulated diagnostic patient record generator
│   ├── medical_data.csv          # Cohort patient database (3,000 records)
│
├── src/
│   ├── __init__.py
│   ├── train_classifiers.py      # Preprocessing pre-fits and cross-validated tuning
│
├── app/
│   └── dashboard.py              # Visual Streamlit cardiac calculator
│
├── models/
│   ├── medical_preprocessor.joblib  # Pre-fitted standardized categorical/numerical scaler
│   ├── medical_logistic_regression.joblib  # Tuned Logistic Regression binary
│   ├── medical_support_vector_machine.joblib # Tuned Support Vector Machine binary
│   ├── medical_random_forest.joblib        # Tuned Random Forest binary
│   ├── medical_gradient_boosting.joblib    # Tuned Gradient Boosting binary
│   └── medical_performance_summary.json    # Diagnostic benchmark summary
│
├── requirements.txt              # Project packages
└── README.md                     # High-quality documentation
```

---

## 🚀 Execution & Setup Guide

### 1. Installation
Install all required mathematical and ML packages:
```bash
pip install -r requirements.txt
```

### 2. Generate Medical Data
Execute the clinical record simulator to generate 3,000 synthetic patient records modeling blood pressure, cholesterol, BMI, chest pain, and smoking habits:
```bash
python data/generate_medical_data.py
```
This generates the raw dataset inside `data/medical_data.csv`.

### 3. Run Preprocessing & Model Training
Execute the training script to scale variables, run Grid Search cross-validation across the four classifiers, and save pre-trained models to `models/`:
```bash
python src/train_classifiers.py
```
This will compile validation metrics and serialize all model binaries to the `models/` directory.

### 4. Launch the AI Dashboard
Start the visual Streamlit patient risk calculator:
```bash
python -m streamlit run app/dashboard.py
```

---

## 🧠 Clinical Features & Risk Modelling
The clinical simulator models a non-linear risk hazard function where the ground-truth heart disease presence is driven by standard clinical variables:
- **Numerical Vitals**: Age, Body Mass Index (BMI), Systolic Blood Pressure (BP), Total Cholesterol, Fasting Blood Sugar (FBS), and Resting Heart Rate.
- **Symptomatic Variables**: Chest Pain Type (Typical Angina, Atypical, Non-Anginal, Asymptomatic) and Exercise-Induced Angina.
- **Risk Multipliers**: Smoking Status (Never, Former, Active) and Family History.

---

## 🛡️ Dashboard Features
- **🎯 Cardiovascular Risk Assessment**: Inputs patient clinical profiles (BP, cholesterol, symptoms) and runs live predictions across the selected classifier, displaying a color-coded gauge risk indicator (Low, Moderate, High Risk) with tailored clinical recommendations.
- **📊 Cohort Data Explorer**: Renders age histograms, clinical BP plots, and a clinical correlation matrix heatmap.
- **⚙️ Classifier Diagnostics**: Benchmarks model statistics, comparing multi-model ROC Curves and feature importances.
