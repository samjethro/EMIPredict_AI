# 🏦 EMI Financial AI: Dual-Engine Loan Assessment System

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Deployed-green.svg)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue.svg)

## 📌 Project Overview
The **EMI Financial AI** is an enterprise-grade web application designed to automate personal loan approvals. It utilizes a **Dual-Engine Machine Learning pipeline** to assess an applicant's financial health in real-time, completely replacing manual underwriting processes.

1. **The Classifier Engine:** Predicts loan eligibility (Approved, High Risk, or Rejected) based on 25+ engineered financial features.
2. **The Regressor Engine:** Dynamically calculates the absolute maximum safe EMI limit for approved applicants.

---

## 🏗️ System Architecture
The application is built on a decoupled, cloud-ready MLOps architecture:

* **Frontend UI (Streamlit):** A multi-page interactive web application handling real-time user inputs, dynamic feature engineering, and data visualizations.
* **Production AI Engine (Joblib + XGBoost):** The live application bypasses database queries and loads lightweight `.pkl` artifacts directly into RAM for sub-second inference.
* **MLOps Telemetry (MLflow + SQLite):** A parallel backend tracking system that maintains a historical log of all R&D experiments, champion models, and production metrics.

---

## 🔬 Machine Learning Methodology
This project followed a rigorous "Champion vs. Challenger" ML development lifecycle.

### 1. Feature Engineering & Preprocessing
* **Domain-Specific Metrics:** Engineered custom financial health indicators including Post-Loan DTI (Debt-to-Income) Ratio, Disposable Income, and a customized Master Trust Score.
* **Encoding & Scaling:** Applied One-Hot Encoding (`drop_first=False` in production) for categorical variables (e.g., Employment Type, Marital Status) and normalized continuous variables using `StandardScaler` to ensure uniform gradient descent.

### 2. Model Selection & R&D
Tested baseline linear models against complex ensemble tree methods:
* **Classification Track:** Logistic Regression (Baseline) vs. Random Forest vs. **XGBoost Classifier (Champion)**.
* **Regression Track:** Linear Regression (Baseline) vs. Random Forest vs. **XGBoost Regressor (Champion)**.

### 3. Production Evaluation Metrics
The final production engines were evaluated on strict financial accuracy thresholds:
* **Classifier:** Optimized for `ROC-AUC` to minimize False Positives (approving bad loans) and True Accuracy.
* **Regressor:** Optimized for `R²` (Explained Variance) and `RMSE` (Root Mean Square Error) to ensure precise, conservative monetary limits.

---

## 🚀 Key Application Features

* **🔮 Real-Time Predictions (`1_Predictions.py`):** Instantly outputs AI-driven approval statuses and risk flags.
* **📊 Interactive Data Explorer (`2_Data_Explorer.py`):** Visualizes historical training data using interactive Plotly charts.
* **📈 MLflow Production Dashboard (`3_Model_Metrics.py`):** Live telemetry page connected to the MLflow vault to display Champion Model performance.
* **⚙️ System Administration (`4_Admin_Panel.py`):** Developer tools to monitor database sizes and clear RAM caches.

---

## 💻 Local Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Samaran14/EMIPredict_AI.git](https://github.com/Samaran14/EMIPredict_AI.git)
   cd EMIPredict_AI