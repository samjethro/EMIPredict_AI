import streamlit as st

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="EMI AI Command Center", 
    page_icon="🏦", 
    layout="wide"
)

# --- HOME PAGE UI ---
st.title("🏦 EMI & Financial AI Command Center")
st.markdown("---")

st.markdown("""
### Welcome to the Enterprise AI Pipeline.
This multi-page application serves as the front-end interface for our Dual-Engine XGBoost AI. 

👈 **Please use the sidebar to navigate through the application:**

* **🔮 Predictions:** Run real-time customer data through the Eligibility Classifier and EMI Regressor.
* **📊 Data Explorer:** Interactive visualizations of the financial datasets.
* **📈 Model Monitoring:** Live MLflow integration to track AI performance metrics.
* **⚙️ Admin Panel:** Manage background data operations.
""")

st.info("System Status: All systems online. MLflow Vault connected.")