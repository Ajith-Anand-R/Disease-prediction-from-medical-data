import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

class MedicalPreprocessor:
    """
    Handles scaling of numerical features and alignment of one-hot encoded categories
    consistently across training and inference.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.numerical_cols = ['Age', 'BMI', 'Systolic_BP', 'Cholesterol', 'Fasting_Blood_Sugar', 'Resting_Heart_Rate']
        self.categorical_cols = ['Gender', 'Chest_Pain_Type', 'Smoking_Status']
        self.binary_cols = ['Exercise_Induced_Angina', 'Family_History']
        self.all_encoded_cols = []
        self.is_fitted = False

    def fit(self, df):
        # 1. One-hot encode categoricals
        df_encoded = pd.get_dummies(df, columns=self.categorical_cols)
        
        # Record all column headers (excluding ID and Target)
        self.all_encoded_cols = [c for c in df_encoded.columns if c not in ['PatientID', 'Heart_Disease']]
        
        # Scale numerical features
        self.scaler.fit(df_encoded[self.numerical_cols])
        self.is_fitted = True
        return self

    def transform(self, df):
        if not self.is_fitted:
            raise ValueError("Preprocessor is not fitted yet!")
            
        # 1. One-hot encode
        df_encoded = pd.get_dummies(df, columns=self.categorical_cols)
        
        # 2. Align columns
        df_aligned = pd.DataFrame(index=df.index)
        for col in self.all_encoded_cols:
            if col in df_encoded.columns:
                df_aligned[col] = df_encoded[col]
            else:
                df_aligned[col] = 0
                
        # Re-cast booleans to integers
        bool_cols = df_aligned.select_dtypes(include=['bool']).columns
        df_aligned[bool_cols] = df_aligned[bool_cols].astype(int)
        
        # 3. Scale numericals
        df_aligned[self.numerical_cols] = self.scaler.transform(df_aligned[self.numerical_cols])
        
        return df_aligned

    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)

def train_medical_models():
    print("=" * 60)
    print("       DISEASE CLASSIFIER ML TRAINING PIPELINE        ")
    print("=" * 60)
    
    # 1. Load data
    data_path = os.path.join('data', 'medical_data.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run generate_medical_data.py first.")
        
    df = pd.read_csv(data_path)
    print(f"[+] Loaded raw dataset with shape: {df.shape}")
    
    # Separate Features and Target
    X = df.drop(columns=['Heart_Disease'])
    y = df['Heart_Disease']
    
    # 2. Stratified train-test split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"[+] Train size: {len(X_train_raw)}, Test size: {len(X_test_raw)}")
    
    # 3. Preprocess
    preprocessor = MedicalPreprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    # Save preprocessor
    joblib.dump(preprocessor, os.path.join(models_dir, 'medical_preprocessor.joblib'))
    print(f"[+] Preprocessing pipeline fitted and saved successfully.")
    
    # 4. Define Grid Search params
    classifiers = {
        'Logistic_Regression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {
                'C': [0.01, 0.1, 1.0, 10.0],
                'solver': ['lbfgs', 'liblinear']
            }
        },
        'Support_Vector_Machine': {
            'model': SVC(probability=True, random_state=42),
            'params': {
                'C': [0.1, 1.0, 10.0],
                'gamma': ['scale', 'auto'],
                'kernel': ['rbf', 'linear']
            }
        },
        'Random_Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 150],
                'max_depth': [5, 8, None],
                'min_samples_split': [2, 5]
            }
        },
        'Gradient_Boosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 150],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5]
            }
        }
    }
    
    performance_summary = {}
    
    for name, config in classifiers.items():
        print(f"\n--- Tuning & Training {name.replace('_', ' ')} ---")
        grid = GridSearchCV(
            estimator=config['model'],
            param_grid=config['params'],
            cv=3,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=0
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        
        # Save model weights
        model_path = os.path.join(models_dir, f"medical_{name.lower()}.joblib")
        joblib.dump(best_model, model_path)
        print(f"Best parameters: {grid.best_params_}")
        print(f"Best CV ROC-AUC: {grid.best_score_:.4f}")
        print(f"Saved trained model binary to: {model_path}")
        
        # Evaluate on Test set
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else None
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else 0.5
        
        print(f"Test Set Evaluation:")
        print(f"  - Accuracy: {accuracy:.4f}")
        print(f"  - Precision: {precision:.4f}")
        print(f"  - Recall: {recall:.4f}")
        print(f"  - F1-Score: {f1:.4f}")
        print(f"  - ROC-AUC: {roc_auc:.4f}")
        
        performance_summary[name] = {
            'best_params': grid.best_params_,
            'cv_roc_auc': float(grid.best_score_),
            'test_metrics': {
                'Accuracy': float(accuracy),
                'Precision': float(precision),
                'Recall': float(recall),
                'F1-Score': float(f1),
                'ROC-AUC': float(roc_auc)
            }
        }
        
    # Export metrics JSON
    summary_path = os.path.join(models_dir, 'medical_performance_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(performance_summary, f, indent=4)
        
    print(f"\n[+] Saved diagnostics performance JSON to: {summary_path}")
    print("\n" + "=" * 60)
    print("         TRAINING PIPELINE COMPLETED SUCCESSFULLY        ")
    print("=" * 60)

if __name__ == '__main__':
    train_medical_models()
