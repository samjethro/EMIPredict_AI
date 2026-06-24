import streamlit as st
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Model Monitoring", page_icon="📈", layout="wide")

st.title("📈 MLflow Production Dashboard")
st.markdown("Live telemetry and performance metrics for our deployed Dual-Engine AI.")
st.markdown("---")

# 🟢 BULLETPROOF CLOUD PATH LOGIC (The Smart Hunter)
current_page_dir = os.path.dirname(os.path.abspath(__file__)) 
parent_dir = os.path.dirname(current_page_dir)             
grandparent_dir = os.path.dirname(parent_dir)                 

# Hunt for the database and image (works locally and in cloud)
if os.path.exists(os.path.join(parent_dir, "mlflow.db")):
    db_path = os.path.join(parent_dir, "mlflow.db")
    artifact_path = os.path.join(parent_dir, "feature_importance.png")
else:
    db_path = os.path.join(grandparent_dir, "mlflow.db")
    artifact_path = os.path.join(grandparent_dir, "feature_importance.png")

# Windows SQLite Fix (converts \ to / so the database doesn't crash)
sqlite_uri = f"sqlite:///{db_path.replace('\\', '/')}"

# --- CONNECT TO MLFLOW VAULT ---
mlflow.set_tracking_uri(sqlite_uri)
client = MlflowClient()

try:
    # Get the experiment details
    experiment = mlflow.get_experiment_by_name("EMI_Financial_AI_Project")
    
    if experiment:
        st.success(f"✅ Connected to MLflow Vault (Experiment ID: {experiment.experiment_id})")
        
        # --- FETCH RUNS ---
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        
        # Filter down to just our Champion Production Runs
        prod_runs = runs[runs['tags.mlflow.runName'].str.contains("Production", na=False)]
        
        st.markdown("### 🏆 Deployed Champion Models")
        
        col1, col2 = st.columns(2)
        
        # 1. CLASSIFIER METRICS
        with col1:
            st.info("#### 🛡️ EMI Eligibility Classifier (v1)")
            class_run = prod_runs[prod_runs['tags.mlflow.runName'] == "Production_Classifier_XGB"]
            if not class_run.empty:
                # FOOLPROOF EXTRACTION: Added to safely pull the float from the array
                acc = float(class_run['metrics.Final_Test_Accuracy'].values) if 'metrics.Final_Test_Accuracy' in class_run.columns else 'N/A'
                roc = float(class_run['metrics.Final_Test_ROC_AUC'].values) if 'metrics.Final_Test_ROC_AUC' in class_run.columns else 'N/A'
                run_id = str(class_run['run_id'].values) if 'run_id' in class_run.columns else 'Unknown'
                
                st.metric(label="Production Accuracy", value=f"{acc*100:.2f}%" if acc != 'N/A' else acc)
                st.metric(label="ROC-AUC Score", value=f"{roc:.4f}" if roc != 'N/A' else roc)
                st.caption(f"Run ID: {run_id}")
                st.caption("Algorithm: XGBoost Gradient Booster")
            else:
                st.warning("Classifier metrics not found in current vault.")

        # 2. REGRESSOR METRICS
        with col2:
            st.info("#### 💰 EMI Limit Regressor (v1)")
            reg_run = prod_runs[prod_runs['tags.mlflow.runName'] == "Production_Regressor_XGB"]
            if not reg_run.empty:
                # FOOLPROOF EXTRACTION: Added to safely pull the float from the array
                rmse = float(reg_run['metrics.Final_Test_RMSE'].values) if 'metrics.Final_Test_RMSE' in reg_run.columns else 'N/A'
                r2 = float(reg_run['metrics.Final_Test_R2'].values) if 'metrics.Final_Test_R2' in reg_run.columns else 'N/A'
                run_id = str(reg_run['run_id'].values) if 'run_id' in reg_run.columns else 'Unknown'
                
                st.metric(label="Root Mean Square Error (RMSE)", value=f"₹ {rmse:,.2f}" if rmse != 'N/A' else rmse)
                st.metric(label="R-Squared (R²)", value=f"{r2:.4f}" if r2 != 'N/A' else r2)
                st.caption(f"Run ID: {run_id}")
                st.caption("Algorithm: XGBoost Gradient Booster")
            else:
                st.warning("Regressor metrics not found in current vault.")
                
        st.markdown("---")
        
        # --- ALL HISTORICAL RUNS ---
        st.markdown("### 🗄️ Historical Experiment Tracking")
        st.caption("A complete log of all baseline and contender models tested during the R&D phase.")
        
        # Clean up the dataframe for display safely
        cols_to_show = ['tags.mlflow.runName', 'status', 'start_time']
        if 'metrics.Final_Test_Accuracy' in runs.columns: cols_to_show.append('metrics.Final_Test_Accuracy')
        if 'metrics.Final_Test_RMSE' in runs.columns: cols_to_show.append('metrics.Final_Test_RMSE')
            
        display_runs = runs[cols_to_show].copy()
        display_runs['start_time'] = pd.to_datetime(display_runs['start_time']).dt.strftime('%Y-%m-%d %H:%M:%S')
        
        st.dataframe(display_runs, use_container_width=True)
        
        # --- CHAMPION MODEL ARTIFACTS ---
        st.markdown("---")
        st.markdown("### 📊 Champion Model Visualizations")
        st.caption("Feature Importance: How the XGBoost Production Engine makes its decisions.")
        
        if os.path.exists(artifact_path):
            # Display it beautifully in the dashboard
            st.image(artifact_path, use_column_width=True)
        else:
            st.info("💡 Tip: Run your Jupyter Notebook visualization cell to generate the artifact graph here.")

    else:
        st.error("❌ Could not find the 'EMI_Financial_AI_Project' experiment in the vault.")

except Exception as e:
    st.error(f"❌ CRITICAL ERROR: Could not connect to MLflow tracking server. Make sure `mlflow.db` is in the correct folder. Details: {e}")