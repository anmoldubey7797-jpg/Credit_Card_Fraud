import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report, 
                             roc_auc_score, average_precision_score, 
                             precision_recall_curve, roc_curve)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="💳 Credit Card Fraud Detection", layout="wide")

st.title("💳 Credit Card Fraud Detection Dashboard")
st.markdown("Detect fraudulent transactions using **XGBoost + SMOTE**")

# Sidebar
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload creditcard.csv", type=["csv"])

if uploaded_file:
    # Load data
    df = pd.read_csv(uploaded_file)
    st.success("✅ Dataset Uploaded Successfully!")

    # -------------------------------
    # Data Overview
    # -------------------------------
    st.subheader("📊 Dataset Overview")
    st.write(df.head())
    st.write("Shape:", df.shape)

    # Class distribution
    st.subheader("⚖️ Class Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='Class', data=df, ax=ax, palette="coolwarm")
    st.pyplot(fig)

    # -------------------------------
    # Train/Test Split
    # -------------------------------
    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale Time and Amount
    scaler = StandardScaler()
    X_train[['Time','Amount']] = scaler.fit_transform(X_train[['Time','Amount']])
    X_test[['Time','Amount']] = scaler.transform(X_test[['Time','Amount']])

    # SMOTE
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    # -------------------------------
    # Train Model
    # -------------------------------
    st.subheader("⚡ Model Training")
    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )

    model.fit(X_train_res, y_train_res)
    st.success("✅ Model Trained with SMOTE-balanced Data!")

    # Save model
    joblib.dump(model, "fraud_detection_xgb.pkl")

    # -------------------------------
    # Evaluation
    # -------------------------------
    st.subheader("📈 Model Evaluation")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]

    col1, col2 = st.columns(2)
    with col1:
        st.metric("ROC AUC", f"{roc_auc_score(y_test, y_proba):.3f}")
    with col2:
        st.metric("PR AUC", f"{average_precision_score(y_test, y_proba):.3f}")

    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Legit','Fraud'],
                yticklabels=['Legit','Fraud'])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    st.pyplot(fig)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label="ROC Curve")
    ax.plot([0,1], [0,1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    st.pyplot(fig)

    # Precision-Recall Curve
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    fig, ax = plt.subplots()
    ax.plot(thresholds, precision[:-1], label="Precision")
    ax.plot(thresholds, recall[:-1], label="Recall")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.legend()
    st.pyplot(fig)

    # -------------------------------
    # Prediction Form
    # -------------------------------
    st.subheader("🔮 Try a Transaction Prediction")
    input_time = st.number_input("Time", min_value=0, value=1000)
    input_amount = st.number_input("Amount", min_value=0.0, value=50.0)

    # Generate dummy PCA values for demo
    input_features = [input_time] + [0.0]*28 + [input_amount]

    if st.button("Predict"):
        pred = model.predict([input_features])[0]
        if pred == 1:
            st.error("⚠️ This transaction looks FRAUDULENT!")
        else:
            st.success("✅ This transaction looks LEGIT.")
