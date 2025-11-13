import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Title of the web app
st.title("Credit Card Default Prediction")

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_excel("UCI_Credit_Card.xlsx")  # <-- updated for Excel file
    return data

data = load_data()

st.subheader("📊 Dataset Overview")
st.write(data.head())

# Features and Target
X = data.drop("default.payment.next.month", axis=1)
y = data["default.payment.next.month"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("🎯 Model Accuracy")
st.write(f"Accuracy: {accuracy * 100:.2f}%")

# Prediction Section
st.subheader("🔮 Make a Prediction")
features = {}
for col in X.columns:
    val = st.number_input(f"Enter value for {col}:", float(X[col].min()), float(X[col].max()), float(X[col].mean()))
    features[col] = val

if st.button("Predict Default"):
    input_data = np.array(list(features.values())).reshape(1, -1)
    prediction = model.predict(input_data)[0]
    if prediction == 1:
        st.error("⚠ This customer is likely to default.")
    else:
        st.success("✅ This customer is not likely to default.")
