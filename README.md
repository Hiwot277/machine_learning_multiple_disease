# Multi-Disease Prediction

A simple machine learning web app that predicts **diabetes**, **heart disease** and **stroke** from patient information.

> For learning purposes only. This is not a medical diagnosis.

## Tools

Python, pandas, scikit-learn, joblib and Streamlit.

## Project structure

```
multi_desiese/
├── data/raw/          diabetes.csv, heart.csv, stroke.csv
├── models/            saved models
├── charts/            model results
├── src/train_all.py   trains the models
└── app.py             web app
```

## How to run (Windows PowerShell)

Run these from the main project folder.

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install pandas scikit-learn joblib streamlit
python src/train_all.py
python -m streamlit run app.py
```

## How it works

1. The data is cleaned and split into training (80%) and testing (20%) sets.
2. Logistic Regression, Decision Tree and Random Forest are compared using cross-validation.
3. The best model for each disease is tested and saved.
4. The app loads the saved model and makes a prediction from the values you enter.

Test results are saved in `charts/all_model_results.csv`.
