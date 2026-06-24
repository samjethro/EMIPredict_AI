import streamlit as st
import pandas as pd
import plotly.express as px
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Data Explorer", page_icon="📊", layout="wide")

st.title("📊 Interactive Data Explorer")
st.markdown("Explore and visualize the historical financial datasets used to train our AI engines.")
st.markdown("---")

# --- LOAD DATA SAFELY ---
@st.cache_data
def load_data():
    # 🟢 THE TRUE BULLETPROOF PATH (3-Step Ladder)
    # Navigates from: /notebooks/pages/ -> /notebooks/ -> /EMIPredict_AI/
    current_page_dir = os.path.dirname(os.path.abspath(__file__)) 
    notebooks_dir = os.path.dirname(current_page_dir)             
    project_root = os.path.dirname(notebooks_dir)                 
    
    file_path = os.path.join(project_root, "data", "train_data.csv") 
    return pd.read_csv(file_path)

try:
    df = load_data()
    st.success(f"✅ Successfully loaded {len(df):,} customer records from the secure vault.")
    
    # --- INTERACTIVE FILTERS ---
    st.markdown("### 🔍 Master Filters")
    col_f1, col_f2 = st.columns(2)
    
    with col_f1:
        min_score = st.slider("Filter by Minimum Credit Score", min_value=300, max_value=900, value=300)
    with col_f2:
        selected_employment = st.multiselect("Filter by Employment Type", options=df['employment_type'].unique(), default=df['employment_type'].unique())
        
    # Apply the filters to our dataframe
    filtered_df = df[(df['credit_score'] >= min_score) & (df['employment_type'].isin(selected_employment))]
    
    st.markdown("---")
    
    # --- INTERACTIVE VISUALIZATIONS ---
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 💰 Income vs. Loan Amount")
        st.caption("Visualizing the relationship between customer earnings and requested loan sizes.")
        # Create an interactive scatter plot
        fig_scatter = px.scatter(
            filtered_df, 
            x="monthly_salary",    
            y="requested_amount",  
            color="emi_eligibility",
            opacity=0.6,
            color_discrete_sequence=["#ef553b", "#00cc96", "#ab63fa"]
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    with col2:
        st.markdown("#### 🎯 Eligibility Distribution")
        st.caption("The breakdown of historical approval rates based on current filters.")
        # Create an interactive donut chart
        fig_pie = px.pie(
            filtered_df, 
            names="emi_eligibility", 
            hole=0.4,
            color_discrete_sequence=["#ef553b", "#00cc96", "#ab63fa"]
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
    st.markdown("---")
    st.markdown("#### 🗄️ Raw Data Inspection")
    # Display the actual raw dataframe with a toggle
    if st.checkbox("Show Raw Financial Data"):
        st.dataframe(filtered_df.head(100)) # Show top 100 rows to keep it fast

except FileNotFoundError:
    st.error("❌ CRITICAL ERROR: Could not find `train_data.csv`. Make sure it is inside your `data/` folder.")
except Exception as e:
    st.error(f"❌ An unexpected error occurred: {e}")