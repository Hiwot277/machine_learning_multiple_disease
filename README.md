# Multi-Disease Prediction

A simple machine learning web app that predicts **diabetes**, **heart disease** and **stroke** from patient information.

> For learning purposes only. This is not a medical diagnosis.

## Tools

Python, pandas, scikit-learn, joblib and Streamlit.


```
<img width="949" height="414" alt="image" src="https://github.com/user-attachments/assets/cb0503ee-5dbe-4851-943c-b70717cc6ded" />

## How to run (Windows PowerShell)

## How it works

1. The data is cleaned and split into training (80%) and testing (20%) sets.
2. Logistic Regression, Decision Tree and Random Forest are compared using cross-validation.
3. The best model for each disease is tested and saved.
4. The app loads the saved model and makes a prediction from the values you enter.

Test results are saved in `charts/all_model_results.csv`.
