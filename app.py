from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DISEASES = {"Diabetes": "diabetes", "Heart disease": "heart", "Stroke": "stroke"}

st.title("Multi-Disease Prediction")
st.warning("This is not a medical diagnosis.")

choice = st.selectbox("Choose a disease", list(DISEASES))
name = DISEASES[choice]
model_path = ROOT / "models" / f"{name}_model.joblib"

if not model_path.exists():
    st.error("Model not found. Run: python src/train_all.py")
    st.stop()

model = joblib.load(model_path)
data = pd.read_csv(ROOT / "data" / "raw" / f"{name}.csv")

values = {}
with st.form(f"{name}_form"):
    # The model remembers which columns it was trained on
    for col in model.feature_names_in_:
        series = data[col].dropna()
        key = f"{name}_{col}"
        label = col.replace("_", " ")

        if series.dtype.kind not in "iuf" or series.nunique() <= 10:
            options = sorted(series.unique().tolist())
            values[col] = st.selectbox(label, options, key=key)
        else:
            cast = int if series.dtype.kind in "iu" else float
            values[col] = st.number_input(
                label,
                min_value=cast(series.min()),
                max_value=cast(series.max()),
                value=cast(series.median()),
                key=key,
            )

    submitted = st.form_submit_button("Predict")

if submitted:
    patient = pd.DataFrame([values])
    if model.predict(patient)[0] == 1:
        st.error(f"The model flags this patient as positive for {choice.lower()}.")
    else:
        st.success(f"The model does not flag this patient for {choice.lower()}.")