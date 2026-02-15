
import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix

st.set_page_config(page_title="ML Assignment 2", layout="centered")

st.title("Machine Learning Classification Models")

st.markdown("Upload your test CSV file and select a model.")

model_name = st.selectbox("Select Model", [
    "Logistic Regression",
    "Decision Tree",
    "KNN",
    "Naive Bayes",
    "Random Forest",
    "XGBoost"
])

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    model = joblib.load(f"{model_name}.pkl")
    preds = model.predict(data)

    st.subheader("Predictions")
    st.write(preds)

    st.subheader("Confusion Matrix")
    st.write(confusion_matrix([0]*len(preds), preds))

    st.subheader("Classification Report")
    st.text(classification_report([0]*len(preds), preds))

with open("sample_test.csv", "rb") as f:
    st.download_button(
        label="Download Sample Test CSV",
        data=f,
        file_name="sample_test.csv"
    )
