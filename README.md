<img width="949" height="414" alt="image" src="https://github.com/user-attachments/assets/3aae45e4-d850-49a3-8815-10b2be4fc17a" />
# Multi-Disease Prediction

A simple machine learning web app that predicts **diabetes**, **heart disease** and **stroke** from patient information.

> For learning purposes only. This is not a medical diagnosis.

## Tools

Python, pandas, scikit-learn, joblib and Streamlit.


## How it works

1. The data is cleaned and split into training (80%) and testing (20%) sets.
2. Logistic Regression, Decision Tree and Random Forest are compared using cross-validation.
3. The best model for each disease is tested and saved.
4. The app loads the saved model and makes a prediction from the values you enter.

Test results are saved in `charts/all_model_results.csv`.
