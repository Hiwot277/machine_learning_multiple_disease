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
