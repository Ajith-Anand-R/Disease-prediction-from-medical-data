import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Set Page Config
st.set_page_config(
    page_title="CardioScope AI | Clinical Risk Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Glassmorphic Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #06090e 0%, #0e121e 100%);
        color: #e2e8f0;
    }
    
    /* Glassmorphic Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        margin-bottom: 20px;
        transition: all 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 23, 68, 0.2);
        box-shadow: 0 12px 40px 0 rgba(255, 23, 68, 0.1);
    }
    
    .neon-red {
        text-shadow: 0 0 15px rgba(255, 23, 68, 0.4);
        color: #ff1744;
        font-weight: 800;
    }
    
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    /* Buttons Override */
    .stButton>button {
        background: linear-gradient(90deg, #ff1744 0%, #ff9100 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        border: none !important;
        padding: 12px 28px !important;
        border-radius: 30px !important;
        font-size: 16px !important;
        box-shadow: 0 4px 15px rgba(255, 23, 68, 0.3) !important;
        transition: all 0.25s ease !important;
        width: 100%;
    }
    
    .stButton>button:hover {
        transform: scale(1.02) !important;
        box-shadow: 0 6px 20px rgba(255, 23, 68, 0.5) !important;
    }
    
    div[data-testid="stMetricValue"] {
        font-size: 32px !important;
        font-weight: 700 !important;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: rgba(255, 255, 255, 0.02);
        padding: 6px;
        border-radius: 12px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        color: #a0aec0;
        transition: all 0.2s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(255, 255, 255, 0.06) !important;
        color: #ffffff !important;
        border-bottom: 2px solid #ff1744 !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load models and preprocessor
@st.cache_resource
def load_medical_resources():
    models = {}
    preprocessor = None
    summary = {}
    
    models_dir = 'models'
    try:
        preprocessor = joblib.load(os.path.join(models_dir, 'medical_preprocessor.joblib'))
        models['Gradient Boosting'] = joblib.load(os.path.join(models_dir, 'medical_gradient_boosting.joblib'))
        models['Support Vector Machine'] = joblib.load(os.path.join(models_dir, 'medical_support_vector_machine.joblib'))
        models['Random Forest'] = joblib.load(os.path.join(models_dir, 'medical_random_forest.joblib'))
        models['Logistic Regression'] = joblib.load(os.path.join(models_dir, 'medical_logistic_regression.joblib'))
        
        with open(os.path.join(models_dir, 'medical_performance_summary.json'), 'r') as f:
            summary = json.load(f)
    except Exception as e:
        st.error(f"Error loading models or preprocessor: {e}. Please make sure you run `src/train_classifiers.py` first.")
        
    return models, preprocessor, summary

# Helper to load dataset
@st.cache_data
def load_medical_data():
    try:
        return pd.read_csv('data/medical_data.csv')
    except Exception as e:
        st.error(f"Error loading medical dataset: {e}. Make sure to run `data/generate_medical_data.py` first.")
        return None

# Load resources
models, preprocessor, performance_summary = load_medical_resources()
df_raw = load_medical_data()

# --- HEADER SECTION ---
st.write(f"""
<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 30px;">
    <div>
        <h1 style="margin: 0; font-size: 2.5rem; font-weight: 800;">🩺 <span class="neon-red">CardioScope</span> AI</h1>
        <p style="margin: 5px 0 0 0; color: #a0aec0; font-size: 1.1rem;">Premium Clinical Disease Prediction Engine & Patient Risk Profiler</p>
    </div>
    <div style="text-align: right;">
        <span style="background: rgba(255, 23, 68, 0.1); border: 1px solid #ff1744; color: #ff1744; padding: 6px 14px; border-radius: 20px; font-weight: 600; font-size: 0.85rem;">
            ● CLINICAL DECISION ENGINE RUNNING
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Tab Controls
tab1, tab2, tab3 = st.tabs([
    "🎯 Cardiovascular Risk assessment",
    "📊 Cohort Data Explorer",
    "⚙️ Classifier Diagnostics"
])

# ==========================================
# TAB 1: CARDIOVASCULAR RISK ASSESSMENT
# ==========================================
with tab1:
    st.write("### 🎯 Assess Patient Cardiovascular Risk Profile")
    st.write("Input the clinical parameters and symptoms of the patient below to calculate their risk of cardiovascular disease using pre-trained ML classifiers.")
    
    if not models or not preprocessor:
        st.warning("⚠️ Machine learning models are currently not loaded. Complete training steps first.")
    else:
        col_ui_left, col_ui_right = st.columns(2)
        
        with col_ui_left:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.write("#### 👤 Demographics & Basic Vitals")
            
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Patient Age", min_value=18, max_value=90, value=52)
                gender = st.selectbox("Biological Gender", ['Male', 'Female'])
            with c2:
                bmi = st.slider("Body Mass Index (BMI)", min_value=15.0, max_value=45.0, value=25.8, step=0.1)
                heart_rate = st.slider("Resting Heart Rate (bpm)", min_value=45, max_value=115, value=72)
                
            st.write("#### 🧪 Blood Diagnostics & Vitals")
            c3, c4 = st.columns(2)
            with c3:
                systolic_bp = st.number_input("Systolic Blood Pressure (mmHg)", min_value=80, max_value=200, value=125, step=2)
            with c4:
                cholesterol = st.number_input("Total Cholesterol (mg/dL)", min_value=100, max_value=400, value=195, step=5)
                
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_ui_right:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.write("#### 🩺 Symptoms & Clinical Observations")
            
            c5, c6 = st.columns(2)
            with c5:
                fbs = st.number_input("Fasting Blood Sugar (mg/dL)", min_value=50, max_value=300, value=95, step=5)
                chest_pain = st.selectbox("Chest Pain Symptom", ['Asymptomatic', 'Typical Angina', 'Atypical Angina', 'Non-Anginal'])
            with c6:
                exercise_angina = st.selectbox("Exercise-Induced Angina?", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes, Present")
                family_history = st.selectbox("Family History of Heart Disease?", options=[0, 1], format_func=lambda x: "No Family History" if x == 0 else "Yes, Has History")
                
            c7, c8 = st.columns(2)
            with c7:
                smoking_status = st.selectbox("Smoking History", ['Never', 'Former', 'Active'])
            with c8:
                selected_model_name = st.selectbox("Classification Algorithm", list(models.keys()))
                
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Trigger button
        if st.button("🩺 Run Cardiovascular Diagnostic"):
            # Construct patient raw data frame
            raw_input = pd.DataFrame([{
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
                'Smoking_Status': smoking_status
            }])
            
            # Predict
            model = models[selected_model_name]
            processed_input = preprocessor.transform(raw_input)
            
            prob_disease = model.predict_proba(processed_input)[0, 1]
            
            # Determine Risk category and colors
            if prob_disease >= 0.70:
                rating, color, bg_alpha = "CRITICAL / HIGH RISK", "#ff1744", "rgba(255, 23, 68, 0.1)"
            elif prob_disease >= 0.35:
                rating, color, bg_alpha = "ELEVATED / MODERATE RISK", "#ff9100", "rgba(255, 145, 0, 0.1)"
            else:
                rating, color, bg_alpha = "LOW CARDIO RISK", "#00e676", "rgba(0, 230, 118, 0.1)"
                
            # Plotly Gauge Chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=int(prob_disease * 100),
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "<b>Risk Score Indicator</b>", 'font': {'size': 20, 'color': '#ffffff'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#ffffff", 'suffix': "%"},
                    'bar': {'color': color},
                    'bgcolor': "rgba(255,255,255,0.05)",
                    'bordercolor': "rgba(255,255,255,0.1)",
                    'steps': [
                        {'range': [0, 35], 'color': 'rgba(0, 230, 118, 0.15)'},
                        {'range': [35, 70], 'color': 'rgba(255, 145, 0, 0.15)'},
                        {'range': [70, 100], 'color': 'rgba(255, 23, 68, 0.15)'}
                    ]
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                height=260,
                margin=dict(l=30, r=30, t=50, b=20)
            )
            
            # --- DECISION REPORT ---
            st.write("---")
            st.write("## 📝 Clinical Evaluation Decision Report")
            
            col_res_left, col_res_right = st.columns([1, 1.2])
            
            with col_res_left:
                st.plotly_chart(fig_gauge, use_container_width=True)
                
            with col_res_right:
                # Banner Card
                st.markdown(f"""
                <div style="background: {bg_alpha}; border: 2px solid {color}; border-radius: 16px; padding: 24px; text-align: center; margin-bottom: 20px;">
                    <h3 style="margin: 0; text-transform: uppercase; font-size: 0.9rem; color: #a0aec0 !important; letter-spacing: 2px;">Cardio Risk Category</h3>
                    <h1 style="margin: 5px 0; font-size: 2.8rem; color: {color} !important;">{rating}</h1>
                    <div style="display: flex; justify-content: space-around; margin-top: 15px; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 15px;">
                        <div>
                            <span style="color: #a0aec0; font-size: 0.85rem;">Disease Probability</span><br>
                            <span style="font-size: 1.6rem; font-weight: 700; color: #ffffff;">{prob_disease*100:.1f}%</span>
                        </div>
                        <div>
                            <span style="color: #a0aec0; font-size: 0.85rem;">Blood Pressure</span><br>
                            <span style="font-size: 1.6rem; font-weight: 700; color: #ffffff;">{systolic_bp} mmHg</span>
                        </div>
                        <div>
                            <span style="color: #a0aec0; font-size: 0.85rem;">BMI</span><br>
                            <span style="font-size: 1.6rem; font-weight: 700; color: #ffffff;">{bmi}</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Clinical Indicators metrics
                c_ratio1, c_ratio2, c_ratio3 = st.columns(3)
                with c_ratio1:
                    bp_status = "🔴 HIGH" if systolic_bp >= 140 else ("🟡 PRE-HYPER" if systolic_bp >= 120 else "🟢 NORMAL")
                    st.metric("Blood Pressure Status", f"{systolic_bp} mmHg", delta=bp_status, delta_color="off")
                with c_ratio2:
                    chol_status = "🔴 HIGH" if cholesterol >= 240 else ("🟡 BORDERLINE" if cholesterol >= 200 else "🟢 OPTIMAL")
                    st.metric("Total Cholesterol", f"{cholesterol} mg/dL", delta=chol_status, delta_color="off")
                with c_ratio3:
                    fbs_status = "🔴 DIABETIC" if fbs >= 126 else ("🟡 IMPAIRED" if fbs >= 100 else "🟢 NORMAL")
                    st.metric("Blood Sugar Level", f"{fbs} mg/dL", delta=fbs_status, delta_color="off")
                    
            # --- ACTIONABLE CLINICAL ADVICE ---
            st.write("#### 🏥 Actionable Clinical Recommendations")
            advice = []
            
            # Risk-based advice
            if prob_disease >= 0.70:
                advice.append("🚨 **Emergency Clinical Referral Recommended**: The patient's risk profile registers at a highly critical level. We recommend scheduling a formal **12-lead Electrocardiogram (EKG)**, **Echocardiogram**, and a supervised **Treadmill Stress Test** immediately.")
            elif prob_disease >= 0.35:
                advice.append("⚠️ **Cardiological Review Recommended**: Elevated risk indicators are present. Recommend arranging a medical checkup to monitor blood pressure levels, lipid profiles, and cardiovascular fitness.")
            else:
                advice.append("✅ **Healthy Cardiovascular Profile**: Risk indicators fall well within baseline bounds. Advise standard preventative wellness habits.")
                
            # Blood Pressure advice
            if systolic_bp >= 140:
                advice.append("📉 **Blood Pressure Management**: Systolic BP is high (hypertension range). Suggest sodium restriction (<2,000 mg/day), regular aerobic exercise (150 min/week), and consultation for potential anti-hypertensive therapy.")
                
            # Cholesterol advice
            if cholesterol >= 200:
                advice.append("🥩 **Lipid Profile Optimization**: Cholesterol levels are elevated. Suggest increasing soluble fiber, limiting saturated fats, and considering omega-3 supplements or medical lipid-lowering therapies (statins).")
                
            # Fasting blood sugar
            if fbs >= 100:
                advice.append("🍬 **Glucose Regulation**: Blood glucose is impaired/pre-diabetic. Recommend reducing refined carbohydrates, managing portions, and tracking glycated hemoglobin (HbA1c) levels.")
                
            # BMI advice
            if bmi >= 25.0:
                advice.append(f"🥗 **Weight Management**: BMI of **{bmi}** indicates overweight status. Recommending a target of losing 5-10% of body weight via calorie-controlled nutrition to reduce cardiovascular load.")
                
            for ad in advice:
                st.info(ad)

# ==========================================
# TAB 2: COHORT DATA EXPLORER
# ==========================================
with tab2:
    st.write("### 📊 Cohort Exploration & Relationship Analysis")
    st.write("Investigate raw diagnostic distributions and multi-variable correlations in our clinical simulated cohort.")
    
    if df_raw is None:
        st.info("Medical database not loaded.")
    else:
        col_st1, col_st2, col_st3, col_st4 = st.columns(4)
        col_st1.metric("Total Diagnostic Files", f"{len(df_raw):,}")
        col_st2.metric("Median Age", f"{df_raw['Age'].median():.0f} Yrs")
        col_st3.metric("Cohort Cardiac Illness Rate", f"{df_raw['Heart_Disease'].mean() * 100:.1f}%")
        col_st4.metric("Avg Cholesterol Level", f"{df_raw['Cholesterol'].mean():.1f} mg/dL")
        
        st.write("---")
        
        c_plots1, c_plots2 = st.columns(2)
        
        with c_plots1:
            st.write("#### Systolic Blood Pressure by Cardiac Outcome")
            fig_bp = px.histogram(
                df_raw, 
                x="Systolic_BP", 
                color="Heart_Disease",
                color_discrete_map={1: '#ff1744', 0: '#00e676'},
                barmode="overlay",
                nbins=30,
                labels={'Heart_Disease': 'Heart Disease (1=Yes, 0=No)'}
            )
            fig_bp.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                xaxis_title="Systolic BP (mmHg)",
                yaxis_title="Count",
                legend=dict(x=0.7, y=0.9, bgcolor='rgba(0,0,0,0.5)')
            )
            st.plotly_chart(fig_bp, use_container_width=True)
            
        with c_plots2:
            st.write("#### Cholesterol vs. Age scatter")
            df_sample = df_raw.sample(n=min(len(df_raw), 1500), random_state=42)
            fig_scatter = px.scatter(
                df_sample, 
                x="Age", 
                y="Cholesterol",
                color="Heart_Disease",
                color_discrete_map={1: '#ff1744', 0: '#00e676'},
                opacity=0.6,
                labels={'Heart_Disease': 'Heart Disease'},
                size="BMI",
                size_max=12
            )
            fig_scatter.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                xaxis_title="Age (Years)",
                yaxis_title="Total Cholesterol (mg/dL)",
                legend=dict(x=0.8, y=0.9, bgcolor='rgba(0,0,0,0.5)')
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        st.write("---")
        
        c_plots3, c_plots4 = st.columns([1, 1.3])
        
        with c_plots3:
            st.write("#### Chest Pain Symptoms vs. Disease Presence")
            df_cp = df_raw.groupby('Chest_Pain_Type')['Heart_Disease'].mean().reset_index()
            df_cp['Heart Illness Rate (%)'] = df_cp['Heart_Disease'] * 100
            
            fig_bar = px.bar(
                df_cp, 
                x='Chest_Pain_Type', 
                y='Heart_Disease',
                color='Heart_Disease',
                color_continuous_scale='Reds',
                text_auto='.1%'
            )
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                coloraxis_showscale=False,
                yaxis_title="Cardiac Illness Rate (%)",
                xaxis_title=""
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with c_plots4:
            st.write("#### Clinical Feature Correlations Heatmap")
            corr_cols = ['Age', 'BMI', 'Systolic_BP', 'Cholesterol', 'Fasting_Blood_Sugar', 'Resting_Heart_Rate', 'Exercise_Induced_Angina', 'Family_History', 'Heart_Disease']
            corr = df_raw[corr_cols].corr()
            
            fig_heat = px.imshow(
                corr, 
                text_auto='.2f',
                color_continuous_scale='RdYlGn_r',
                labels=dict(x="Feature", y="Feature", color="Correlation")
            )
            fig_heat.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_heat, use_container_width=True)

# ==========================================
# TAB 3: CLASSIFIER DIAGNOSTICS
# ==========================================
with tab3:
    st.write("### ⚙️ Engine Diagnostics & Comparative Analysis")
    st.write("Examine quantitative performance benchmarks and compare multi-model ROC Curves live.")
    
    if not performance_summary:
        st.warning("⚠️ Classifier diagnostics are missing. Please run model training first.")
    else:
        st.write("#### Classifier Clinical Performance Comparison")
        
        comparison_data = []
        for model_name, info in performance_summary.items():
            metrics = info['test_metrics']
            comparison_data.append({
                'Algorithm': model_name.replace('_', ' '),
                'Accuracy': metrics['Accuracy'],
                'Precision': metrics['Precision'],
                'Recall': metrics['Recall'],
                'F1-Score': metrics['F1-Score'],
                'ROC-AUC': metrics['ROC-AUC']
            })
            
        df_comparison = pd.DataFrame(comparison_data).set_index('Algorithm')
        st.table(df_comparison.style.format("{:.4f}").background_gradient(cmap='Reds', axis=0))
        
        st.write("---")
        
        c_diag1, c_diag2 = st.columns(2)
        
        if models and preprocessor and df_raw is not None:
            # Recreate test split exactly
            X_feats = df_raw.drop(columns=['Heart_Disease'])
            y_target = df_raw['Heart_Disease']
            
            from sklearn.model_selection import train_test_split
            _, X_test_raw, _, y_test = train_test_split(
                X_feats, y_target, test_size=0.20, random_state=42, stratify=y_target
            )
            
            X_test_proc = preprocessor.transform(X_test_raw)
            
            with c_diag1:
                st.write("#### Interactive ROC Curve Comparison")
                fig_roc_comp = go.Figure()
                
                # Baseline
                fig_roc_comp.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    line=dict(color='rgba(255,255,255,0.2)', width=2, dash='dash'),
                    name='Random Guess'
                ))
                
                # Colors mapping
                col_map = {
                    'Logistic Regression': '#ffd700', 
                    'Support Vector Machine': '#00b0ff', 
                    'Random Forest': '#7c4dff',
                    'Gradient Boosting': '#ff1744'
                }
                
                for name, model in models.items():
                    y_prob = model.predict_proba(X_test_proc)[:, 1]
                    from sklearn.metrics import roc_curve, roc_auc_score
                    fpr, tpr, _ = roc_curve(y_test, y_prob)
                    auc = roc_auc_score(y_test, y_prob)
                    
                    fig_roc_comp.add_trace(go.Scatter(
                        x=fpr, y=tpr,
                        mode='lines',
                        line=dict(color=col_map[name], width=2.5),
                        name=f"{name} (AUC={auc:.4f})"
                    ))
                    
                fig_roc_comp.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color="#ffffff"),
                    xaxis=dict(title='False Positive Rate', gridcolor='rgba(255,255,255,0.05)'),
                    yaxis=dict(title='True Positive Rate', gridcolor='rgba(255,255,255,0.05)'),
                    legend=dict(x=0.55, y=0.1, bgcolor='rgba(0,0,0,0.5)', bordercolor='rgba(255,255,255,0.1)')
                )
                st.plotly_chart(fig_roc_comp, use_container_width=True)
                
            with c_diag2:
                st.write("#### Relative Feature Importance Analysis")
                selected_imp_model = st.selectbox("Inspect Classifier Features", ['Gradient Boosting', 'Random Forest'])
                
                model = models[selected_imp_model]
                importances = model.feature_importances_
                feature_names = preprocessor.all_encoded_cols
                
                indices = np.argsort(importances)[::-1][:12]
                sorted_imp = importances[indices]
                sorted_feats = [feature_names[i].replace('_', ' ') for i in indices]
                
                df_imp = pd.DataFrame({
                    'Feature': sorted_feats,
                    'Importance': sorted_imp
                }).sort_values(by='Importance', ascending=True)
                
                fig_imp_bar = px.bar(
                    df_imp,
                    y='Feature',
                    x='Importance',
                    orientation='h',
                    color='Importance',
                    color_continuous_scale='Reds'
                )
                fig_imp_bar.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color="#ffffff"),
                    coloraxis_showscale=False,
                    xaxis_title="Importance Score",
                    yaxis_title=""
                )
                st.plotly_chart(fig_imp_bar, use_container_width=True)
