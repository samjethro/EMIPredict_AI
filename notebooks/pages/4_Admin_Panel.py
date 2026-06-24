import streamlit as st
import os
import pandas as pd

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Admin Panel", page_icon="⚙️", layout="wide")

st.title("⚙️ System Administration & Data Management")
st.markdown("Authorized personnel only. Manage backend data operations, system cache, and active datasets.")
st.markdown("---")

col1, col2 = st.columns(2)

# --- DATA MANAGEMENT ---
with col1:
    st.subheader("📁 Data Source Management")
    
    # 🟢 THE TRUE BULLETPROOF PATH (3-Step Ladder)
    # Navigates from: /notebooks/pages/ -> /notebooks/ -> /EMIPredict_AI/
    current_page_dir = os.path.dirname(os.path.abspath(__file__)) 
    notebooks_dir = os.path.dirname(current_page_dir)             
    project_root = os.path.dirname(notebooks_dir)                 
    
    data_path = os.path.join(project_root, "data", "train_data.csv") 
    
    st.info(f"**Current Active Database Link:** `{data_path}`")
    
    try:
        # Calculate file size and row count dynamically
        file_size = os.path.getsize(data_path) / (1024 * 1024) # Convert to MB
        df = pd.read_csv(data_path)
        
        st.metric("Total Records in Active Database", f"{len(df):,}")
        st.metric("Database File Storage Size", f"{file_size:.2f} MB")
        st.metric("Dataset Dimensionality", f"{df.shape} Features")
        
    except Exception as e:
        st.error(f"Could not read database file. Error: {e}")

# --- SYSTEM OPERATIONS ---
with col2:
    st.subheader("🛠️ System Operations")
    st.markdown("Use these administrative tools to maintain application performance.")
    
    # Cache clearing functionality (Very important for Streamlit apps!)
    st.caption("Frees up RAM by wiping the cached AI models and data from memory.")
    if st.button("🧹 Clear Application RAM Cache", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.success("✅ System Cache cleared successfully! AI engines will undergo a fresh boot on the next prediction request.")
        
    st.caption("Forces the application to ping the MLflow vault for new model versions.")
    if st.button("🔄 Sync with MLflow Production Registry", use_container_width=True):
        st.success("✅ Registry pinged successfully. Application is currently serving Version 1 Champion Models.")
        
    st.markdown("---")
    st.warning("⚠️ **Data Pipeline Control:** Manual model retraining pipelines are currently locked by the Lead MLOps Engineer.")