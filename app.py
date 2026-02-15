import streamlit as st
import os
import joblib
import pandas as pd

# ------------------------------
# Title
# ------------------------------
st.title("Telco Customer Churn Prediction Dashboard")

# ------------------------------
# Load Models and Scaler
# ------------------------------
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    models = joblib.load(os.path.join(BASE_DIR, "model", "saved_models.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "model", "scaler.pkl"))
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# ------------------------------
# File Upload Section
# ------------------------------
uploaded_file = st.file_uploader("Upload Test CSV File", type=["csv"])

if uploaded_file is not None:
    
    # Read file
    df = pd.read_csv(uploaded_file)

    st.subheader("Preview of Uploaded Data")
    st.dataframe(df.head())

    # Model selection
    model_name = st.selectbox("Select Model", list(models.keys()))

    if st.button("Predict"):
        try:
            # ---------------------------------
            # 1. Remove unnecessary columns
            # ---------------------------------
            df_processed = df.drop(columns=["customerID", "Churn"], errors="ignore")

            # ---------------------------------
            # 2. Apply same preprocessing as training
            # ---------------------------------
            df_processed = pd.get_dummies(df_processed, drop_first=True)

            # ---------------------------------
            # 3. Align columns with training data
            # ---------------------------------
            df_processed = df_processed.reindex(
                columns=scaler.feature_names_in_,
                fill_value=0
            )

            # ---------------------------------
            # 4. Scale features
            # ---------------------------------
            X_scaled = scaler.transform(df_processed)

            # ---------------------------------
            # 5. Predict
            # ---------------------------------
            predictions = models[model_name].predict(X_scaled)

            # ---------------------------------
            # 6. Show Results
            # ---------------------------------
            df["Prediction"] = predictions

            st.subheader("Prediction Results")
            st.dataframe(df[["Prediction"]])

        except Exception as e:
            st.error(f"Prediction error: {e}")

else:
    st.info("Please upload a CSV file to continue.")
