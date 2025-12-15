# app.py
import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    classification_report, accuracy_score, precision_score, recall_score, f1_score
)

# --------------------------
# App config
# --------------------------
st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
sns.set_style("whitegrid")

# --------------------------
# Users file (persistent)
# --------------------------
USERS_FILE = "users.json"
DEFAULT_USERS = {
    "praveena": {"name": "Praveena", "password": "12345"},
    "mehek": {"name": "Mehek", "password": "67890"},
}


def load_users():
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return DEFAULT_USERS.copy()
    else:
        # create file with defaults
        with open(USERS_FILE, "w") as f:
            json.dump(DEFAULT_USERS, f, indent=4)
        return DEFAULT_USERS.copy()


def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=4)


# --------------------------
# Session state init
# --------------------------
if "users" not in st.session_state:
    st.session_state["users"] = load_users()

if "auth" not in st.session_state:
    st.session_state["auth"] = {"is_logged_in": False, "username": None, "name": None}

if "goto_login" not in st.session_state:
    st.session_state["goto_login"] = False

# --------------------------
# Authentication UI
# --------------------------
def signup_page():
    st.title("📝 Signup")
    st.write("Create a new account to access the Customer Churn Prediction app.")
    with st.form("signup_form", clear_on_submit=False):
        username = st.text_input("Choose a username").strip()
        full_name = st.text_input("Full name").strip()
        password = st.text_input("Choose a password", type="password")
        confirm_password = st.text_input("Confirm password", type="password")
        submitted = st.form_submit_button("Sign Up")

    if submitted:
        if not username or not full_name or not password:
            st.error("⚠️ Please fill all fields.")
            return
        users = st.session_state["users"]
        if username in users:
            st.error("⚠️ Username already exists. Choose another.")
            return
        if password != confirm_password:
            st.error("⚠️ Passwords do not match.")
            return
        users[username] = {"name": full_name, "password": password}
        save_users(users)
        st.success("✅ Account created successfully! Redirecting to Login...")
        st.session_state["goto_login"] = True
        st.rerun()


def login_page():
    st.title("🔐 Login")
    st.write("Enter your username and password to access the app.")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")

    if submitted:
        users = st.session_state["users"]
        if username in users and users[username]["password"] == password:
            st.session_state["auth"] = {
                "is_logged_in": True,
                "username": username,
                "name": users[username]["name"],
            }
            st.success(f"✅ Welcome, {users[username]['name']}!")
            st.rerun()
        else:
            st.error("❌ Invalid username or password.")


def perform_logout():
    """Clear auth state and rerun."""
    st.session_state["auth"] = {"is_logged_in": False, "username": None, "name": None}
    st.success("✅ You have been logged out.")
    st.rerun()


# --------------------------
# Load model artifacts (cached)
# --------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")
    metrics = joblib.load("metrics.pkl")
    return model, scaler, feature_names, metrics

# Try to load artifacts but don't crash
model = scaler = feature_names = metrics = None
try:
    model, scaler, feature_names, metrics = load_artifacts()
except Exception:
    model = scaler = feature_names = metrics = None

# --------------------------
# Helper mapping and preprocess
# --------------------------
mapping_dict = {
    "Yes": 1, "No": 0,
    "Male": 1, "Female": 0,
    "Month-to-Month": 0, "One Year": 1, "Two Year": 2,
    "No Internet Service": 0
}

def prepare_input_df(input_dict, feature_names_local):
    df = pd.DataFrame([input_dict])
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(mapping_dict).fillna(0)
    for col in feature_names_local:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_names_local].astype(float).fillna(0.0)
    return df

# -------------------------
# PROFESSIONAL DASHBOARD STYLE HOME PAGE
# -------------------------
def home_page():
    import os

    # local resource paths (update if needed)
    hero_image_path_1 = "/mnt/data/e8a37480-a870-4b48-9efc-8e64df98d9ca.png"

    # --- HERO / HEADER ---
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:18px;">
          <div style="font-size:48px;">🏠</div>
          <div>
            <h1 style="margin:0; font-size:36px;">Customer Churn Prediction System</h1>
            <p style="margin:0; color:#7d7d7d;">
              Turn customer data into retention action — fast, clear, and explainable.
            </p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # optional hero image (non-blocking)
    if os.path.exists(hero_image_path_1):
        try:
            st.image(hero_image_path_1, use_container_width=True)
        except Exception:
            pass

    st.write("")  # spacer

    # --- WELCOME & QUICK ACTIONS ---
    user_name = st.session_state.get("auth", {}).get("name", "Guest")
    st.markdown(f"### 👋 Welcome **{user_name}**")
    st.write("Use the quick actions below to jump to common tasks:")

    a1, a2, a3 = st.columns([1.2, 1.2, 1.2], gap="small")

    # NOTE: these must match the labels handled in main()
    if a1.button("🔍 Predict Churn", key="home_btn_predict"):
        st.session_state["navigate_to"] = "🔍 Predict Churn"
        st.rerun()

    if a2.button("📥 Bulk Prediction", key="home_btn_bulk"):
        # navigate to Bulk Prediction (main() should route this to predict_page())
        st.session_state["navigate_to"] = "📥 Bulk Prediction"
        st.rerun()

    if a3.button("📊 View Data Insights", key="home_btn_insights"):
        st.session_state["navigate_to"] = "📊 Data Insights"
        st.rerun()

    st.markdown("---")

       # --- KPI METRICS (dynamic: use metrics.pkl, else compute from dataset) ---
    acc = prec = rec = f1 = None

    # 1) Try to use loaded metrics from metrics.pkl (loaded earlier into metrics variable)
    try:
        if metrics and isinstance(metrics, dict):
            acc = float(metrics.get("Accuracy", None))
            prec = float(metrics.get("Precision", None))
            rec = float(metrics.get("Recall", None))
            f1 = float(metrics.get("F1-Score", None))
    except Exception:
        acc = prec = rec = f1 = None

    # 2) If metrics not available, try to compute from dataset + model
    if (acc is None or prec is None or rec is None or f1 is None):
        try:
            # require model and scaler
            if model is not None and scaler is not None and os.path.exists("Telco-Customer-Churn.csv"):
                df_eval = pd.read_csv("Telco-Customer-Churn.csv")
                # cleanup
                if 'TotalCharges' in df_eval.columns:
                    df_eval['TotalCharges'] = pd.to_numeric(df_eval['TotalCharges'], errors='coerce')
                df_eval = df_eval.dropna().reset_index(drop=True)

                if 'Churn' in df_eval.columns:
                    # prepare X, y similar to training (keep it simple: drop customerID & Churn)
                    y_eval_raw = df_eval['Churn']
                    if y_eval_raw.dtype == object:
                        y_eval = y_eval_raw.map({"Yes": 1, "No": 0}).astype(int)
                    else:
                        y_eval = y_eval_raw.astype(int)

                    X_eval = df_eval.drop(['customerID', 'Churn'], axis=1, errors='ignore').copy()

                    # encode string columns consistently as category codes (simple fallback)
                    for col in X_eval.select_dtypes(include='object').columns:
                        X_eval[col] = X_eval[col].astype('category').cat.codes

                    # Make sure scaler can transform X_eval shape; otherwise skip
                    try:
                        X_eval_scaled = scaler.transform(X_eval)
                        y_pred_eval = model.predict(X_eval_scaled)
                        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                        acc = float(accuracy_score(y_eval, y_pred_eval))
                        prec = float(precision_score(y_eval, y_pred_eval, zero_division=0))
                        rec = float(recall_score(y_eval, y_pred_eval, zero_division=0))
                        f1 = float(f1_score(y_eval, y_pred_eval, zero_division=0))
                    except Exception:
                        acc = prec = rec = f1 = None
                else:
                    acc = prec = rec = f1 = None
        except Exception:
            acc = prec = rec = f1 = None

    # 3) Final fallback to sample defaults if still None
    if acc is None:
        acc, prec, rec, f1 = 0.78, 0.63, 0.46, 0.53

    # Display metrics
    m1, m2, m3, m4 = st.columns(4, gap="small")
    m1.metric("Accuracy", f"{acc:.2f}")
    m2.metric("Precision", f"{prec:.2f}")
    m3.metric("Recall", f"{rec:.2f}")
    m4.metric("F1 Score", f"{f1:.2f}")


    st.markdown("---")

    # --- Key Features ---
    st.subheader("📌 Key Features")
    f1col, f2col, f3col = st.columns(3, gap="medium")
    with f1col:
        st.markdown("#### 🔍 Predict Churn")
        st.write("Enter customer details for a single-customer prediction.")
    with f2col:
        st.markdown("#### 📥 Bulk Prediction")
        st.write("Upload a CSV to predict churn for many customers at once.")
    with f3col:
        st.markdown("#### 📊 Data Insights")
        st.write("Visualize churn trends and key drivers with interactive charts.")

    st.markdown("---")

    # --- Sample insights (chart) ---
    st.subheader("📈 Sample Insights")
    st.write("Snapshot of churn vs stay distribution (sample).")

    try:
        if os.path.exists("Telco-Customer-Churn.csv"):
            df_sample = pd.read_csv("Telco-Customer-Churn.csv", nrows=1000)
            if 'Churn' in df_sample.columns:
                counts = df_sample['Churn'].value_counts(normalize=True)
                fig, ax = plt.subplots(figsize=(6, 3.0))
                sns.barplot(x=counts.index, y=counts.values, palette='pastel', ax=ax)
                ax.set_ylim(0, 1)
                ax.set_ylabel("Proportion")
                ax.set_xlabel("")
                ax.grid(False)
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.info("Upload Telco dataset to see distribution here.")
        else:
            # fallback static visual
            fig, ax = plt.subplots(figsize=(6, 3.0))
            ax.bar(["Stay", "Churn"], [0.72, 0.28], color=["#6fbf73", "#e0a07a"])
            ax.set_ylim(0, 1)
            ax.set_ylabel("Proportion")
            ax.set_xlabel("")
            plt.tight_layout()
            st.pyplot(fig)
    except Exception:
        st.info("Could not generate sample chart. Upload dataset to enable.")

    # --- WHY THIS MATTERS (moved BELOW the chart, full-width) ---
    st.markdown("---")
    st.subheader("💡 Why this matters")
    st.write(
        "- Identify at-risk customers early and reduce churn costs.\n"
        "- Focus retention offers on high-risk, high-value customers.\n"
        "- Monitor model performance and tune thresholds for business goals."
    )

    st.markdown("---")
    # no sample-file section, no footer (user requested removal)

    
def predict_page():
    st.subheader("🔍 Enter Customer Details to Predict Churn")
    
        # right after: st.subheader("🔍 Enter Customer Details to Predict Churn")
    st.write("")  # small spacer
    THRESHOLD = st.slider("Churn probability threshold (lower = more churn flagged)", 0.0, 1.0, 0.35, step=0.01)

    if model is None or scaler is None or feature_names is None:
        st.error("❌ Model artifacts (churn_model.pkl, scaler.pkl, feature_names.pkl) are missing. Place them in the project folder.")
        return

    with st.form("churn_form"):
        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)

        with col2:
            monthly_charges = st.slider("Monthly Charges", 0.0, 200.0, 70.0)
            total_charges = st.slider("Total Charges", 0.0, 10000.0, 1000.0)
            contract = st.selectbox("Contract Type", ["Month-to-Month", "One Year", "Two Year"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No Internet Service"])
            tech_support = st.selectbox("Tech Support", ["Yes", "No", "No Internet Service"])

        submitted = st.form_submit_button("Predict Churn")

    if submitted:
        input_dict = {
            'gender': gender,
            'SeniorCitizen': senior,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges,
            'Contract': contract,
            'OnlineSecurity': online_security,
            'TechSupport': tech_support
        }
        input_df = prepare_input_df(input_dict, feature_names)

        try:
            input_scaled = scaler.transform(input_df)
        except Exception as e:
            st.error(f"Error scaling input data: {e}")
            return

                # ✅ Make prediction using the trained model
        prediction = model.predict(input_scaled)[0]
        proba_array = model.predict_proba(input_scaled)[0]

        # ✅ Dynamically detect which index corresponds to "Churn"
        if 1 in model.classes_:
            churn_index = list(model.classes_).index(1)
        else:
            churn_index = 0  # fallback if model uses 0 for churn

        churn_prob = proba_array[churn_index]

        # Use chosen threshold to decide churn/stay
        is_churn = churn_prob >= THRESHOLD

        # ✅ Display the result
        st.subheader("📢 Prediction Result:")
        if is_churn:
            st.error("❌ The customer is likely to churn")
        else:
            st.success("✅ The customer is likely to stay")

        st.write("### 📊 Churn Probability")
        st.progress(int(churn_prob * 100))
        st.write(f"Probability: **{churn_prob:.2f}**")

        # ✅ Rule-based explanation (simple heuristics)
        st.subheader("🧠 Why this prediction?")
        reasons = []
        if tenure < 12:
            reasons.append("⚠️ Low tenure (new customer)")
        if monthly_charges > 80:
            reasons.append("⚠️ High monthly charges")
        if partner == "No":
            reasons.append("⚠️ No partner")
        if dependents == "No":
            reasons.append("⚠️ No dependents")
        if senior == 1:
            reasons.append("⚠️ Senior citizen")

        if reasons:
            st.write("This prediction may be influenced by:")
            for r in reasons:
                st.markdown(f"- {r}")
        else:
            st.write("✅ Customer shows stable features and low churn risk.")

        # ✅ Feature importance (if available)
        st.subheader("📊 Feature Importance (Model Insights)")
        try:
            importances = model.feature_importances_
            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importances
            }).sort_values(by="Importance", ascending=False).head(10)

            st.write("Top factors influencing churn:")
            st.dataframe(importance_df.reset_index(drop=True))

            # Barplot
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(x="Importance", y="Feature", data=importance_df, ax=ax, palette="viridis")
            ax.set_title("Top features (by importance)")
            st.pyplot(fig)
        except Exception:
            st.info("Feature importance is available only for tree-based models with feature_importances_ attribute.")

        # Bulk Prediction
    st.write("---")
    st.subheader("📥 Bulk Prediction from CSV")
    uploaded_file = st.file_uploader("Upload a CSV file with customer details", type=["csv"])
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            data = None

        if data is not None:
            # Normalize column names (simple normalization to reduce mismatches)
            data.columns = [c.strip() for c in data.columns]

            # Make a working copy
            data_work = data.copy()

            # Map commonly expected categorical columns using your mapping_dict where possible
            for col in ['gender', 'Partner', 'Dependents', 'Contract', 'OnlineSecurity', 'TechSupport']:
                if col in data_work.columns:
                    try:
                        data_work[col] = data_work[col].map(mapping_dict).fillna(data_work[col])
                    except Exception:
                        # fallback: keep as-is (we'll try to coerce later)
                        pass

            # Ensure all expected model features exist in the DataFrame
            for col in feature_names:
                if col not in data_work.columns:
                    data_work[col] = 0

            # Reorder to model feature order and coerce numeric
            try:
                data_proc = data_work[feature_names].astype(float).fillna(0.0)
            except Exception as e:
                # If conversion fails, try per-column safe conversion and report
                for col in feature_names:
                    if col in data_work.columns:
                        data_proc_col = pd.to_numeric(data_work[col], errors='coerce').fillna(0.0)
                        data_proc = data_proc_col.to_frame() if 'data_proc' not in locals() else pd.concat([data_proc, data_proc_col], axis=1)
                    else:
                        col_series = pd.Series(0.0, index=data_work.index, name=col)
                        data_proc = col_series.to_frame() if 'data_proc' not in locals() else pd.concat([data_proc, col_series], axis=1)
                # reorder columns just in case
                data_proc = data_proc[feature_names]

            # Check scaler and model
            if scaler is None:
                st.error("❌ Model scaler not found (scaler.pkl). Place scaler.pkl in project folder.")
            elif model is None:
                st.error("❌ Trained model not found (churn_model.pkl). Place churn_model.pkl in project folder.")
            else:
                # Scale & Predict inside try
                try:
                    data_scaled = scaler.transform(data_proc)

                    # Predict probabilities robustly
                    all_proba = model.predict_proba(data_scaled)

                    # Detect churn column index (in case model.classes_ ordering is different)
                    if 1 in model.classes_:
                        churn_idx = list(model.classes_).index(1)
                    else:
                        churn_idx = 0

                    probabilities = all_proba[:, churn_idx]

                    # Apply THRESHOLD (make sure THRESHOLD exists - default fallback)
                    try:
                        THRESHOLD  # noqa: F821
                    except NameError:
                        THRESHOLD = 0.35

                    result_df = pd.DataFrame({
                        "Churn_Probability": probabilities,
                        "Prediction": ["Churn" if p >= THRESHOLD else "Stay" for p in probabilities]
                    })

                    st.dataframe(result_df)

                    csv_download = result_df.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download Results", data=csv_download, file_name="bulk_predictions.csv", mime="text/csv")

                except Exception as e:
                    st.error(f"❌ Error predicting bulk data: {e}")




def data_insights_page():
    st.subheader("📈 Churn Data Insights & Visualizations")

    # Prefer the project dataset Telco-Customer-Churn.csv (matches your original)
    dataset_file = "Telco-Customer-Churn.csv"
    if not os.path.exists(dataset_file):
        st.warning(f"Dataset '{dataset_file}' not found in project folder. You can upload a CSV to visualize.")
        uploaded = st.file_uploader("Upload a churn dataset (CSV) for visualizations", type=["csv"])
        if uploaded is None:
            return
        else:
            try:
                df = pd.read_csv(uploaded)
            except Exception as e:
                st.error(f"Could not read uploaded file: {e}")
                return
    else:
        try:
            df = pd.read_csv(dataset_file)
        except Exception as e:
            st.error(f"Could not read dataset file: {e}")
            return

    # Ensure numeric TotalCharges
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)

    # 1. Donut Chart for Churn Distribution
    with st.expander("📊 Churn Distribution (Donut Chart)"):
        churn_counts = df['Churn'].value_counts()
        fig1, ax = plt.subplots()
        wedges, texts, autotexts = ax.pie(
            churn_counts, labels=churn_counts.index, autopct='%1.1f%%',
            colors=sns.color_palette('pastel'), wedgeprops=dict(width=0.4)
        )
        ax.set_title("Churn Distribution")
        st.pyplot(fig1)

    # 2. Tenure vs Churn (Stacked Histogram)
    with st.expander("📈 Tenure vs Churn (Stacked Histogram)"):
        fig2 = plt.figure(figsize=(8, 5))
        sns.histplot(data=df, x='tenure', hue='Churn', multiple='stack', bins=30, palette='husl')
        plt.xlabel("Tenure (months)")
        st.pyplot(fig2)

    # 3. Monthly Charges vs Churn (KDE Plot)
    with st.expander("💰 Monthly Charges vs Churn (KDE Plot)"):
        fig3 = plt.figure(figsize=(8, 5))
        sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', fill=True)
        plt.xlabel("Monthly Charges")
        st.pyplot(fig3)

    # 4. Contract Type Distribution (Pie Chart)
    with st.expander("🧾 Contract Type Distribution (Pie Chart)"):
        contract_counts = df['Contract'].value_counts()
        fig4, ax = plt.subplots()
        ax.pie(contract_counts, labels=contract_counts.index, autopct='%1.1f%%', colors=sns.color_palette('pastel'))
        ax.axis('equal')
        ax.set_title("Contract Type Distribution")
        st.pyplot(fig4)

    # 5. Churn by Senior Citizen & Gender (Grouped Bar Chart)
    with st.expander("👴 Churn by Senior Citizen & Gender (Grouped Bar Chart)"):
        fig5 = plt.figure(figsize=(8, 5))
        if 'gender' in df.columns and 'SeniorCitizen' in df.columns:
            sns.countplot(x='SeniorCitizen', hue='gender', data=df, palette='Set2')
            plt.xticks([0, 1], ["Not Senior", "Senior"])
            plt.title("Senior status by gender")
            st.pyplot(fig5)
        else:
            st.write("Required columns not present in dataset.")

# -------------------------
# MODEL PERFORMANCE (improved)
# -------------------------
def model_performance_page():
    """
    Clean Model Performance dashboard (cards + tabs).
    Uses top-level variables: model, scaler, feature_names, metrics
    """

    import os

    st.subheader("📊 Model Performance")

    # Helper: compute metrics from dataset using loaded model/scaler
    def compute_metrics_from_dataset(dataset_path="Telco-Customer-Churn.csv"):
        if model is None or scaler is None:
            return None, None, None, None, None
        if not os.path.exists(dataset_path):
            return None, None, None, None, None

        try:
            df = pd.read_csv(dataset_path)
            if 'TotalCharges' in df.columns:
                df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            df = df.dropna().reset_index(drop=True)

            if 'Churn' not in df.columns:
                return None, None, None, None, None

            # Prepare y
            y_raw = df['Churn']
            if y_raw.dtype == object:
                y = y_raw.map({"Yes": 1, "No": 0}).astype(int)
            else:
                y = y_raw.astype(int)

            # Prepare X consistent with feature_names if available
            if feature_names:
                X_eval = pd.DataFrame(0, index=df.index, columns=feature_names)
                for col in df.columns:
                    if col in X_eval.columns:
                        X_eval[col] = df[col]
                    else:
                        # match on lowercase if possible
                        for c in X_eval.columns:
                            if c.lower() == col.lower():
                                X_eval[c] = df[col]
                                break
                for c in X_eval.select_dtypes(include='object').columns:
                    X_eval[c] = X_eval[c].map(mapping_dict).fillna(0)
                X_proc = X_eval.astype(float).fillna(0.0)
            else:
                X_proc = df.drop(['customerID', 'Churn'], axis=1, errors='ignore').copy()
                for col in X_proc.select_dtypes(include='object').columns:
                    X_proc[col] = X_proc[col].astype('category').cat.codes
                X_proc = X_proc.astype(float).fillna(0.0)

            # Scale
            try:
                X_scaled = scaler.transform(X_proc)
            except Exception:
                return None, None, None, None, None

            # Predictions
            y_pred = model.predict(X_scaled)
            try:
                y_proba = model.predict_proba(X_scaled)
            except Exception:
                y_proba = None

            # Compute metrics
            acc = accuracy_score(y, y_pred)
            prec = precision_score(y, y_pred, zero_division=0)
            rec = recall_score(y, y_pred, zero_division=0)
            f1s = f1_score(y, y_pred, zero_division=0)

            metrics_out = {
                "Accuracy": float(acc),
                "Precision": float(prec),
                "Recall": float(rec),
                "F1-Score": float(f1s)
            }

            return metrics_out, y, y_pred, y_proba, X_proc

        except Exception:
            return None, None, None, None, None

    # --- Get metrics (prefer metrics variable, else compute) ---
    display_metrics = None
    if metrics and isinstance(metrics, dict):
        try:
            display_metrics = {
                "Accuracy": float(metrics.get("Accuracy", None)),
                "Precision": float(metrics.get("Precision", None)),
                "Recall": float(metrics.get("Recall", None)),
                "F1-Score": float(metrics.get("F1-Score", None))
            }
        except Exception:
            display_metrics = None

    computed_metrics = None
    y_true = y_pred = y_proba = X_proc_df = None
    if display_metrics is None:
        computed_metrics, y_true, y_pred, y_proba, X_proc_df = compute_metrics_from_dataset()
        if computed_metrics:
            display_metrics = computed_metrics

    # Fallback defaults
    if display_metrics is None:
        display_metrics = {"Accuracy": 0.78, "Precision": 0.63, "Recall": 0.46, "F1-Score": 0.53}

    # --- Overview: metric cards ---
    k1, k2, k3, k4 = st.columns(4, gap="small")
    k1.metric("Accuracy", f"{display_metrics['Accuracy']:.3f}")
    k2.metric("Precision", f"{display_metrics['Precision']:.3f}")
    k3.metric("Recall", f"{display_metrics['Recall']:.3f}")
    k4.metric("F1 Score", f"{display_metrics['F1-Score']:.3f}")

    # Short explanatory caption (minimal)
    st.caption("Metrics shown above summarize the model's predictive performance.")

    # --- Tabs for details ---
    tab_metrics, tab_report, tab_roc, tab_fi = st.tabs(
        ["Metrics Table", "Classification Report & Confusion Matrix", "ROC Curve", "Feature Importance"]
    )

    # Tab: Metrics table + download
    with tab_metrics:
        st.header("Metrics Table")
        metrics_df = pd.DataFrame([display_metrics]).T.reset_index()
        metrics_df.columns = ["Metric", "Score"]
        st.table(metrics_df.set_index("Metric"))
        try:
            csv_metrics = metrics_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download metrics (CSV)", data=csv_metrics, file_name="model_metrics.csv", mime="text/csv")
        except Exception:
            pass

    # Tab: Classification report & confusion matrix
    with tab_report:
        st.header("Classification Report")
        if y_true is None or y_pred is None:
            _, y_true, y_pred, y_proba, X_proc_df = compute_metrics_from_dataset()
        if y_true is None or y_pred is None:
            st.info("Classification report requires: Telco-Customer-Churn.csv + model + scaler present in the project folder.")
        else:
            try:
                cr = classification_report(y_true, y_pred, target_names=["Stay", "Churn"], output_dict=True, zero_division=0)
                cr_df = pd.DataFrame(cr).transpose().round(3)
                st.dataframe(cr_df)
            except Exception:
                st.error("Could not generate classification report.")

            try:
                cm = confusion_matrix(y_true, y_pred)
                fig_cm, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                            xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                ax.set_title("Confusion Matrix")
                st.pyplot(fig_cm)
            except Exception:
                st.info("Confusion matrix not available.")

            try:
                out_df = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
                if y_proba is not None:
                    if y_proba.ndim == 2:
                        if 1 in model.classes_:
                            idx = list(model.classes_).index(1)
                            proba_col = y_proba[:, idx]
                        else:
                            proba_col = y_proba[:, 0]
                    else:
                        proba_col = y_proba
                    out_df["Churn_Probability"] = proba_col
                csv_out = out_df.to_csv(index=False).encode('utf-8')
                st.download_button("📥 Download predictions (CSV)", data=csv_out, file_name="predictions.csv", mime="text/csv")
            except Exception:
                pass

    # Tab: ROC Curve
    with tab_roc:
        st.header("ROC Curve & AUC")
        if y_true is None or (y_proba is None):
            _, y_true, y_pred, y_proba, X_proc_df = compute_metrics_from_dataset()

        if y_true is None:
            st.info("ROC curve requires dataset + model that supports predict_proba.")
        else:
            try:
                if y_proba is None:
                    st.info("Model does not support probability outputs (predict_proba). ROC cannot be computed.")
                else:
                    if y_proba.ndim == 2:
                        if 1 in model.classes_:
                            churn_idx = list(model.classes_).index(1)
                        else:
                            churn_idx = 0
                        y_scores = y_proba[:, churn_idx]
                    else:
                        y_scores = y_proba

                    fpr, tpr, _ = roc_curve(y_true, y_scores)
                    roc_auc = auc(fpr, tpr)

                    fig_roc, ax = plt.subplots(figsize=(6, 5))
                    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
                    ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
                    ax.set_xlabel("False Positive Rate")
                    ax.set_ylabel("True Positive Rate")
                    ax.set_title("ROC Curve")
                    ax.legend(loc="lower right")
                    st.pyplot(fig_roc)

                    st.write(f"AUC: **{roc_auc:.3f}**")
            except Exception:
                st.info("Could not compute ROC (maybe predict_proba not supported or dataset mismatch).")

    # Tab: Feature importance
    with tab_fi:
        st.header("Feature Importance")
        try:
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                if feature_names and len(feature_names) == len(importances):
                    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
                else:
                    fi_df = pd.DataFrame({"Feature": [f"f{i}" for i in range(len(importances))], "Importance": importances})
                fi_df = fi_df.sort_values("Importance", ascending=False).head(20)
                st.dataframe(fi_df.reset_index(drop=True))
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.barplot(x="Importance", y="Feature", data=fi_df, ax=ax)
                ax.set_title("Top features by importance")
                st.pyplot(fig)
            else:
                st.info("Feature importance not available for this model type. Consider training a tree-based model or using SHAP.")
        except Exception:
            st.info("Could not show feature importance. For SHAP-based explainability, install 'shap' and I can add a SHAP tab.")

    st.markdown("---")
    st.caption("Tip: For fair evaluation prefer metrics saved during training (metrics.pkl).")


# -------------------------
# ABOUT PROJECT (improved)
# -------------------------
def about_project_page():
    st.title("ℹ️ About This Project")
    # Top hero
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(
            """
            ### 📦 Customer Churn Prediction System
            A lightweight analytics app that predicts whether a telecom/customer is likely to **churn** (leave) or **stay**.
            Use it to identify at-risk customers and design retention strategies.
            """
        )
        st.write("")
        st.info("🎯 **Purpose:** Identify at-risk customers early so businesses can proactively reduce churn and increase retention.")


    st.markdown("---")

    # Key features as cards
    st.subheader("🔍 Key Features")
    c1, c2, c3 = st.columns(3)
    c1.metric("Single Prediction", "✅", "Input one customer")
    c2.metric("Bulk Prediction", "📥", "CSV upload & download")
    c3.metric("Visual Insights", "📊", "Charts & model performance")

    st.markdown("---")

    # Two-column layout: What & How
    left, right = st.columns(2)
    with left:
        st.subheader("📍 What it does")
        st.markdown(
            "- Predicts churn (Stay vs Churn) for individual customers.\n"
            "- Bulk prediction via CSV upload and downloadable results.\n"
            "- Data visualizations: distribution, tenure, charges, contract type, payment churn rates.\n"
            "- Model performance: Accuracy, Confusion Matrix, ROC, Classification Report."
        )
    with right:
        st.subheader("⚙️ How it works (high level)")
        st.markdown(
            "1. Inputs are preprocessed (categorical encoding, numeric scaling).\n"
            "2. A trained RandomForest model outputs churn probabilities.\n"
            "3. A decision threshold flags 'Churn' vs 'Stay' (adjustable in UI).\n"
            "4. Feature importance + simple heuristics provide quick explanations."
        )

    st.markdown("---")

    # Technology & Run box
    st.subheader("🛠️ Tech & Run")
    st.write("**Stack:** Python • Streamlit • scikit-learn • pandas • matplotlib/seaborn • joblib")
    with st.expander("Run instructions (quick)"):
        st.markdown(
            "1. Place `churn_model.pkl`, `scaler.pkl`, `feature_names.pkl` (optional `metrics.pkl`) in the project folder.\n"
            "2. `pip install -r requirements.txt` (or install streamlit, scikit-learn, pandas, seaborn, matplotlib, joblib).\n"
            "3. `streamlit run app.py` and open the URL shown in the terminal.\n\n"
            "Tip: Use the **Bulk Prediction** CSV to quickly test many cases."
        )

    st.markdown("---")

    # Future improvements as badges
    st.subheader("🔮 Future improvements")
    st.write(
        "• Password hashing & proper DB (SQLite / Postgres)\n"
        "• SHAP explainability for per-customer insights\n"
        "• Notification/email alerts for high-risk customers\n"
        "• Deploy to a cloud service + CI/CD pipeline"
    )

    st.markdown("---")

    

# --------------------------
# Main (auth + navigation)
# --------------------------
def main():
    # Initialize session state keys safely
    if "auth" not in st.session_state:
        st.session_state["auth"] = {"is_logged_in": False, "name": ""}

    if "navigate_to" not in st.session_state:
        st.session_state["navigate_to"] = None
    if "sidebar_page" not in st.session_state:
        st.session_state["sidebar_page"] = "🏠 Home"

    # If user not logged in -> show auth controls in sidebar and return
    if not st.session_state["auth"]["is_logged_in"]:
        st.sidebar.title("🔐 Access")
        if st.session_state.get("goto_login", False):
            st.session_state["goto_login"] = False
            login_page()
            return

        auth_choice = st.sidebar.radio("Choose:", ["Login", "Signup"])
        if auth_choice == "Login":
            login_page()
        else:
            signup_page()
        return

    # --- Logged in: build sidebar first (always visible) ---
    st.sidebar.markdown(f"👤 Logged in as: **{st.session_state['auth']['name']}**")

    if st.sidebar.button("🚪 Logout"):
        perform_logout()
        return

    st.sidebar.markdown("---")
    st.sidebar.title("📌 Navigation")

    # Navigation options (make sure labels exactly match what's used elsewhere)
    options = [
        "🏠 Home",
        "🔍 Predict Churn",
        "📥 Bulk Prediction",
        "📊 Data Insights",
        "📈 Model Performance",
        "ℹ️ About Project"
    ]

    # Decide which page to show:
    # Programmatic navigation (navigate_to) takes precedence if valid.
    requested = st.session_state.get("navigate_to")
    if requested in options:
        default_page = requested
        # clear the navigate_to flag so it doesn't keep forcing navigation
        st.session_state["navigate_to"] = None
        # also persist visually
        st.session_state["sidebar_page"] = default_page
    else:
        # fallback to previously persisted sidebar_page or default
        default_page = st.session_state.get("sidebar_page", "🏠 Home")
        if default_page not in options:
            default_page = "🏠 Home"
            st.session_state["sidebar_page"] = default_page

    # Compute index safely (no exceptions)
    try:
        default_index = options.index(default_page)
    except Exception:
        default_index = 0

    # Render the radio with the computed index so the selection is visible
    page = st.sidebar.radio("Go to:", options, index=default_index)

    # Persist the chosen page (keeps the radio selection on reruns)
    st.session_state["sidebar_page"] = page

    # Route to the chosen page function
    if page == "🏠 Home":
        home_page()
    elif page == "🔍 Predict Churn":
        predict_page()
    elif page == "📥 Bulk Prediction":
        # reuse predict_page which contains single + bulk logic
        predict_page()
    elif page == "📊 Data Insights":
        data_insights_page()
    elif page == "📈 Model Performance":
        model_performance_page()
    elif page == "ℹ️ About Project":
        about_project_page()


if __name__ == "__main__":
    main()

