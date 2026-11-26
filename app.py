import streamlit as st
import pickle
import pandas as pd

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("Student Marks Prediction System")

st.write("Predict your marks based on study hours")

hours = st.number_input(
    "Enter Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)

if st.button("Predict Marks"):

    result = model.predict(
        pd.DataFrame({"Hours": [hours]})
    )

    marks = max(0, min(100, result[0]))

    st.success(f"Predicted Marks: {marks:.2f}")
