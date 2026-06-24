import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="AI Predictions", page_icon="🔮", layout="wide")

st.title("🔮 Real-Time Customer Application")
st.markdown("Enter the customer's full financial profile below for a highly accurate AI decision.")
st.markdown("---")

# --- LOAD AI ENGINES & SCALER ---
@st.cache_resource
def load_assets():
    # 🟢 THE TRUE BULLETPROOF PATH (3-Step Ladder)
    current_page_dir = os.path.dirname(os.path.abspath(__file__)) 
    notebooks_dir = os.path.dirname(current_page_dir)             
    project_root = os.path.dirname(notebooks_dir)                 

    # 1. Load Models directly via Joblib (Bypassing MLflow completely!)
    classifier_path = os.path.join(project_root, "classifier.pkl")
    regressor_path = os.path.join(project_root, "regressor.pkl")
    
    # 2. Safely find the Scaler (Checks model_building first, then root folder)
    scaler_path = os.path.join(project_root, "model_building", "scaler.pkl")
    if not os.path.exists(scaler_path):
        scaler_path = os.path.join(project_root, "scaler.pkl")
        
    classifier = joblib.load(classifier_path)
    regressor = joblib.load(regressor_path)
    scaler = joblib.load(scaler_path)  
    
    return classifier, regressor, scaler

try:
    classifier, regressor, scaler = load_assets()
except Exception as e:
    st.error(f"❌ CRITICAL ERROR: Could not load models or scaler. Error: {e}")
    st.stop()

# --- CUSTOMER INPUT FORM ---
with st.form("customer_application_form"):
    st.subheader("📋 Customer Profile & Loan Details")
    
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Personal Demographics**")
        age = st.number_input("Age", min_value=18, max_value=75, value=30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital = st.selectbox("Marital Status", ["Married", "Single"])
        education = st.selectbox("Education Level", ["High School", "Graduate", "Post Graduate", "Professional"])
        house = st.selectbox("Housing Situation", ["Own", "Rented"])

    with col2:
        st.markdown("**Career & Assets**")
        employment = st.selectbox("Employment Type", ["Private", "Self-employed", "Government", "Business"])
        company = st.selectbox("Company Type", ["MNC", "Mid-size", "Small", "Startup"])
        years_working = st.number_input("Years of Employment", min_value=0.0, max_value=50.0, value=5.0)
        income = st.number_input("Monthly Income (₹)", min_value=10000, value=60000, step=5000)
        bank_balance = st.number_input("Current Bank Balance (₹)", min_value=0, value=150000, step=10000)
        emergency_fund = st.number_input("Dedicated Emergency Fund (₹)", min_value=0, value=50000, step=5000)

    with col3:
        st.markdown("**Loan & Credit History**")
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=750)
        loan_purpose = st.selectbox("Loan Purpose", ["Personal Loan EMI", "Education EMI", "Home Appliances EMI", "Vehicle EMI"])
        loan_amount = st.number_input("Requested Amount (₹)", min_value=10000, value=500000, step=10000)
        tenure = st.number_input("Loan Tenure (Months)", min_value=6, max_value=360, value=60)
        existing_loans = st.selectbox("Active Existing Loans?", ["No", "Yes"])

    st.markdown("---")
    submitted = st.form_submit_button("🚀 Run Dual-Engine AI Analysis", use_container_width=True)

# --- THE AI BRAIN ---
if submitted:
    with st.spinner("🧠 Booting Dual-Engine AI and analyzing applicant risk profile..."):
        
        # 1. Package the UI inputs 
        input_data = pd.DataFrame({
            'age': [age],
            'monthly_salary': [income],
            'bank_balance': [bank_balance],
            'emergency_fund': [emergency_fund],
            'credit_score': [credit_score],
            'requested_amount': [loan_amount],
            'requested_tenure': [tenure],
            'existing_loans': [existing_loans],
            'employment_type': [employment],
            'company_type': [company],
            'years_of_employment': [years_working],
            'emi_scenario': [loan_purpose],
            'education': [education],
            'house_type': [house],
            'gender': [gender],
            'marital_status': [marital]
        })

        # 2. FEATURE ENGINEERING
        input_data['dependents'] = 2 if marital == 'Married' else 0
        input_data['monthly_rent'] = income * 0.2 if house == 'Rented' else 0
        input_data['school_fees'] = 0
        input_data['college_fees'] = 0
        input_data['travel_expenses'] = income * 0.05
        input_data['groceries_utilities'] = income * 0.15
        input_data['other_monthly_expenses'] = income * 0.10
        
        input_data['total_monthly_expenses'] = (input_data['monthly_rent'] + input_data['school_fees'] + 
                                                input_data['college_fees'] + input_data['travel_expenses'] + 
                                                input_data['groceries_utilities'] + input_data['other_monthly_expenses'])
        
        input_data['current_emi_amount'] = income * 0.15 if existing_loans == 'Yes' else 0
        input_data['requested_emi_estimate'] = loan_amount / tenure
        input_data['disposable_income'] = income - input_data['total_monthly_expenses'] - input_data['current_emi_amount']
        
        input_data['debt_to_income_ratio'] = input_data['current_emi_amount'] / income
        input_data['expense_to_income_ratio'] = input_data['total_monthly_expenses'] / income
        input_data['affordability_ratio'] = input_data['disposable_income'] / (input_data['requested_emi_estimate'] + 1)
        input_data['employment_stability_ratio'] = years_working / age
        input_data['savings_to_loan_ratio'] = (bank_balance + emergency_fund) / loan_amount
        
        input_data['high_credit_risk_flag'] = 1 if credit_score < 650 else 0
        input_data['total_expected_debt'] = input_data['current_emi_amount'] + input_data['requested_emi_estimate']
        input_data['post_loan_dti'] = input_data['total_expected_debt'] / income
        input_data['master_trust_score'] = credit_score * input_data['employment_stability_ratio']

        # 3. YES/NO MAPPING
        input_data['existing_loans'] = input_data['existing_loans'].map({'Yes': 1, 'No': 0})
        
        # 4. ONE-HOT ENCODING
        categorical_cols = ['gender', 'marital_status', 'education', 'employment_type', 'company_type', 'house_type', 'emi_scenario']
        input_encoded = pd.get_dummies(input_data, columns=categorical_cols, dtype=int)

        # 5. ALIGNMENT TO JUPYTER'S EXACT EXPECTATIONS
        try:
            expected_columns = classifier.feature_names_in_
        except AttributeError:
            expected_columns = classifier.get_booster().feature_names
            
        expected_columns = [str(col) for col in expected_columns]
        input_encoded.columns = [str(col) for col in input_encoded.columns]
        
        input_aligned = input_encoded.reindex(columns=expected_columns, fill_value=0)
        
        # 6. SCALING
        columns_to_squish = [
            'age', 'monthly_salary', 'years_of_employment', 'monthly_rent', 'dependents',
            'school_fees', 'college_fees', 'travel_expenses', 'groceries_utilities',
            'other_monthly_expenses', 'current_emi_amount', 'credit_score', 'bank_balance',
            'emergency_fund', 'requested_amount', 'requested_tenure', 'total_monthly_expenses',
            'debt_to_income_ratio', 'expense_to_income_ratio', 'requested_emi_estimate',
            'disposable_income', 'affordability_ratio', 'employment_stability_ratio',
            'savings_to_loan_ratio', 'total_expected_debt', 'post_loan_dti', 'master_trust_score'
        ]
        
        input_aligned[columns_to_squish] = scaler.transform(input_aligned[columns_to_squish])
        
        # 7. MAKE PREDICTIONS (🟢 USING .item() FIX)
        elig_pred = int(classifier.predict(input_aligned.values).item())
        limit_pred = float(regressor.predict(input_aligned.values).item())
        
        status_mapping = {0: "🛑 Rejected", 1: "⚠️ High Risk (Manual Review Needed)", 2: "✅ Approved"}
        final_status = status_mapping.get(elig_pred, "Unknown Error")
        
        # --- RENDER THE RESULTS ---
        st.markdown("---")
        
        # Financial Health Report Dashboard
        st.subheader("📊 Applicant Financial Health Profile")
        st.caption("Calculated backend metrics feeding into the AI engines.")
        
        # Grabbing unscaled display metrics (🟢 USING .item() FIX)
        disp_income = float(input_data['disposable_income'].values.item())
        trust_score = float(input_data['master_trust_score'].values.item())
        post_dti = float(input_data['post_loan_dti'].values.item())
        total_exp = float(input_data['total_monthly_expenses'].values.item())
        
        met1, met2, met3, met4 = st.columns(4)
        met1.metric("Calculated Disposable Income", f"₹ {disp_income:,.2f}")
        met2.metric("Master Trust Score", f"{trust_score:.2f}")
        met3.metric("Post-Loan DTI Ratio", f"{post_dti*100:.1f}%")
        met4.metric("Est. Total Expenses", f"₹ {total_exp:,.2f}")

        st.markdown("---")
        st.subheader("🎯 AI Decision Engine Results")
        
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.markdown("### Eligibility Status")
            if elig_pred == 2:
                st.success(final_status)
            elif elig_pred == 1:
                st.warning(final_status)
            else:
                st.error(final_status)
                
        with res_col2:
            st.markdown("### Max Approved EMI Limit")
            st.info(f"₹ {limit_pred:,.2f} per month")
            
        if elig_pred == 2 and limit_pred > 0:
            st.balloons()
            st.caption("Agent Note: Customer is fully approved. Please proceed to document verification.")
        elif elig_pred == 1:
            st.caption("Agent Note: Customer flagged as high risk. Please route to a human underwriter for manual review.")
        elif elig_pred == 0:
            st.caption("Agent Note: Automated rejection based on credit risk profile. Do not proceed.")
