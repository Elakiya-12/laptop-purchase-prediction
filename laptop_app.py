import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# ---------------- TITLE ----------------

st.title("💻 Laptop Purchase Prediction App")

# ---------------- LOAD DATASET ----------------

df = pd.read_csv("laptop_dataset.csv")

# ---------------- HANDLE MISSING VALUES ----------------

for col in df.columns:

    df[col] = df[col].fillna(df[col].mode()[0])

# ---------------- ENCODE TEXT COLUMNS ----------------

le = LabelEncoder()

text_columns = [
    'Age',
    'Income',
    'Student',
    'Credit_Rating',
    'Buys_Laptop'
]

for col in text_columns:

    df[col] = le.fit_transform(df[col].astype(str))

# ---------------- FEATURES AND TARGET ----------------

X = df[[
    'Age',
    'Income',
    'Student',
    'Credit_Rating'
]]

y = df['Buys_Laptop']

# ---------------- SPLIT DATASET ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- TRAIN MODEL ----------------

model = DecisionTreeClassifier()

model.fit(X_train, y_train)

# ---------------- ACCURACY ----------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

st.write("Model Accuracy:", round(accuracy, 2))

# ---------------- USER INPUTS ----------------

st.header("Enter Customer Details")

age = st.selectbox(
    "Age",
    ["Youth", "Middle", "Senior"]
)

income = st.selectbox(
    "Income",
    ["High", "Medium", "Low"]
)

student = st.selectbox(
    "Student",
    ["Yes", "No"]
)

credit = st.selectbox(
    "Credit Rating",
    ["Fair", "Excellent"]
)

# ---------------- MANUAL ENCODING ----------------

age_value = {
    "Middle": 0,
    "Senior": 1,
    "Youth": 2
}[age]

income_value = {
    "High": 0,
    "Low": 1,
    "Medium": 2
}[income]

student_value = {
    "No": 0,
    "Yes": 1
}[student]

credit_value = {
    "Excellent": 0,
    "Fair": 1
}[credit]

# ---------------- PREDICTION ----------------

if st.button("Predict Purchase"):

    input_data = np.array([[
        age_value,
        income_value,
        student_value,
        credit_value
    ]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:

        st.success("✅ Customer Will Buy Laptop")

    else:

        st.error("❌ Customer Will Not Buy Laptop")