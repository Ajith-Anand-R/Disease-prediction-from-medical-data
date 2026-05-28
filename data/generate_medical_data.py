import os
import numpy as np
import pandas as pd

def generate_medical_dataset(num_records=3000, seed=42):
    """
    Generates a highly realistic simulated medical clinical database for disease prediction.
    """
    np.random.seed(seed)
    
    # 1. Age: Uniform distribution from 30 to 80
    age = np.random.randint(30, 81, size=num_records)
    
    # 2. Gender: Male (0.5), Female (0.5)
    gender = np.random.choice(['Male', 'Female'], size=num_records)
    
    # 3. BMI (Body Mass Index): Normally distributed, slightly correlated with age
    bmi = (26.5 + np.random.normal(0, 4.2, size=num_records) + (age - 50) * 0.03).round(1)
    bmi = np.clip(bmi, 15.0, 45.0)
    
    # 4. Systolic Blood Pressure: Normal centered around 125, correlated with age and BMI
    systolic_bp = (125.0 + np.random.normal(0, 12.0, size=num_records) + (age - 50) * 0.2 + (bmi - 25.0) * 0.6).round(0)
    systolic_bp = np.clip(systolic_bp, 90, 180).astype(int)
    
    # 5. Total Cholesterol: Normal centered at 195, correlated with age and BMI
    cholesterol = (195.0 + np.random.normal(0, 28.0, size=num_records) + (age - 50) * 0.3 + (bmi - 25.0) * 0.5).round(0)
    cholesterol = np.clip(cholesterol, 120, 310).astype(int)
    
    # 6. Fasting Blood Sugar: Normal centered at 95 (mg/dL)
    fbs = (95.0 + np.random.normal(0, 18.0, size=num_records) + (bmi - 25.0) * 0.4).round(0)
    fbs = np.clip(fbs, 70, 220).astype(int)
    
    # 7. Resting Heart Rate: Normal centered at 72 (bpm)
    heart_rate = (72.0 + np.random.normal(0, 8.5, size=num_records) + (bmi - 25.0) * 0.2).round(0)
    heart_rate = np.clip(heart_rate, 50, 110).astype(int)
    
    # 8. Chest Pain Type: Categorical
    chest_pain_opts = ['Typical Angina', 'Atypical Angina', 'Non-Anginal', 'Asymptomatic']
    chest_pain_probs = [0.15, 0.25, 0.30, 0.30]
    chest_pain = np.random.choice(chest_pain_opts, p=chest_pain_probs, size=num_records)
    
    # 9. Exercise-Induced Angina: Depends on chest pain type
    exercise_angina = []
    for cp in chest_pain:
        if cp == 'Asymptomatic':
            prob = 0.15
        elif cp == 'Typical Angina':
            prob = 0.60
        else:
            prob = 0.30
        angina = np.random.binomial(n=1, p=prob)
        exercise_angina.append(angina)
    exercise_angina = np.array(exercise_angina)
    
    # 10. Family History: Binary
    family_history = np.random.binomial(n=1, p=0.30, size=num_records)
    
    # 11. Smoking Status: Categorical
    smoking_opts = ['Never', 'Former', 'Active']
    smoking_probs = [0.55, 0.25, 0.20]
    smoking_status = np.random.choice(smoking_opts, p=smoking_probs, size=num_records)
    
    # 12. Calculate Ground Truth Disease Presence (Heart Disease)
    # Modeled via a latent logistic hazard function
    chest_pain_score = np.zeros(num_records)
    chest_pain_score[chest_pain == 'Typical Angina'] = 1.2
    chest_pain_score[chest_pain == 'Non-Anginal'] = 0.4
    chest_pain_score[chest_pain == 'Asymptomatic'] = 0.1
    
    smoking_score = np.zeros(num_records)
    smoking_score[smoking_status == 'Active'] = 0.7
    smoking_score[smoking_status == 'Former'] = 0.3
    
    latent_score = (
        -3.5 
        + 0.035 * (age - 45.0) 
        + 0.12 * (bmi - 24.0) 
        + 0.025 * (systolic_bp - 120.0) 
        + 0.012 * (cholesterol - 180.0) 
        + 0.02 * (fbs - 90.0) 
        + 1.3 * family_history 
        + 0.9 * exercise_angina 
        + chest_pain_score 
        + smoking_score
        + 0.4 * (gender == 'Male').astype(float)
        + np.random.normal(0, 0.95, size=num_records) # Clinical noise
    )
    
    # Sigmoid function for probability
    prob_disease = 1.0 / (1.0 + np.exp(-latent_score))
    # Binary label: 1 = Disease Present (High Risk), 0 = Healthy (Low Risk)
    disease_presence = (prob_disease >= 0.50).astype(int)
    
    # Compile DataFrame
    df = pd.DataFrame({
        'PatientID': np.arange(50001, 50001 + num_records),
        'Age': age,
        'Gender': gender,
        'BMI': bmi,
        'Systolic_BP': systolic_bp,
        'Cholesterol': cholesterol,
        'Fasting_Blood_Sugar': fbs,
        'Resting_Heart_Rate': heart_rate,
        'Chest_Pain_Type': chest_pain,
        'Exercise_Induced_Angina': exercise_angina,
        'Family_History': family_history,
        'Smoking_Status': smoking_status,
        'Heart_Disease': disease_presence
    })
    
    return df

if __name__ == '__main__':
    print("Generating synthetic medical clinical cohort...")
    df = generate_medical_dataset(3000)
    
    os.makedirs('data', exist_ok=True)
    csv_path = os.path.join('data', 'medical_data.csv')
    df.to_csv(csv_path, index=False)
    
    print(f"Medical dataset saved successfully to: {csv_path}")
    print(f"Dataset shape: {df.shape}")
    print("\nDisease Presence Rate (Heart Disease):")
    print(df['Heart_Disease'].value_counts(normalize=True))
    print("\nSummary of numerical metrics:")
    print(df.describe().T[['mean', 'min', 'max']])
