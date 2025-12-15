📊 Customer Churn Prediction System

This is a Machine Learning–powered Streamlit web application that predicts whether a telecom customer is likely to churn (leave) or stay, based on customer details such as tenure, contract type, charges, and services used.

The system helps businesses identify at-risk customers early and take proactive retention actions.


🎯 Key Features

🔍 Single Customer Churn Prediction

Enter customer details and instantly get Churn / Stay prediction

Adjustable churn probability threshold

📥 Bulk Prediction

Upload a CSV file with multiple customers

Download predictions with churn labels and probabilities

📊 Data Insights & Visualizations

Churn distribution

Tenure vs churn

Monthly charges vs churn

Contract type analysis

Payment method impact

Senior citizen & gender analysis

📈 Model Performance Dashboard

Accuracy, Precision, Recall, F1-score

Confusion Matrix

ROC Curve & AUC

Classification Report

Feature Importance

🧠 Explainable ML

Shows which features influence churn decisions

Easy to understand for non-technical users

🧠 Machine Learning Model

Algorithm Used: ✅ Random Forest Classifier

Why Random Forest?

Handles both numerical & categorical features well

Reduces overfitting by combining multiple decision trees

Provides feature importance for explainability

📊 Model Performance (Test Data)
Metric	Score
Accuracy	0.78
Precision	0.63
Recall	0.46
F1-Score	0.53

These are realistic scores, indicating the model is learning genuine patterns rather than memorizing data.

🛠️ Tech Stack
Layer	Tools / Libraries
UI	Streamlit
ML Model	Random Forest (scikit-learn)
Data Processing	Pandas, NumPy
Visualization	Matplotlib, Seaborn
Model Saving	Joblib
Deployment	Streamlit Cloud
📁 Folder Structure
Customer-Churn-Prediction/
│
├── app.py                     # Main Streamlit application
├── churn_model.pkl             # Trained ML model
├── scaler.pkl                  # Feature scaler
├── feature_names.pkl           # Model feature list
├── metrics.pkl                 # Saved model performance metrics
├── Telco-Customer-Churn.csv    # Dataset (optional / local)
├── requirements.txt
├── README.md
└── images/                     # Screenshots for documentation

⚙️ How to Run Locally
# 1. Clone the repository
git clone https://github.com/Praveena23-2003/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction

# 2. (Optional) Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate  # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py


📚 Dataset Source

📂 IBM Telco Customer Churn Dataset
A real-world telecom dataset widely used for churn analysis and ML projects.

💡 Why This Project Matters

Helps companies reduce customer loss

Saves money by targeting high-risk customers

Demonstrates end-to-end ML workflow

Suitable for academic evaluation, internships, and portfolios

🔮 Future Enhancements

SHAP-based per-customer explanations

Email/notification alerts for high-risk customers

Database integration (PostgreSQL / MongoDB)

Authentication with role-based access

Model retraining pipeline

Cloud deployment with CI/CD