from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent

# Possible target column names (heart datasets differ)
DATASETS = {
    "diabetes": ["diabetes", "Outcome"],
    "heart": ["target", "HeartDisease", "output"],
    "stroke": ["stroke"],
}


def train(disease, target_options):
    print(f"\n===== {disease.upper()} =====")
    df = pd.read_csv(ROOT / "data" / "raw" / f"{disease}.csv")

    target = next((c for c in target_options if c in df.columns), None)
    if target is None:
        print("Target column not found. Columns are:", list(df.columns))
        return []

    df = df.drop(columns=["id"], errors="ignore")
    before = len(df)
    df = df.drop_duplicates()  # stops copies landing in both train and test
    print(f"Removed {before - len(df)} duplicate rows, {len(df)} left")

    X = df.drop(columns=[target])
    y = df[target]
    print(f"Positive cases: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    numerical = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numerical),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10,
                                                class_weight="balanced",
                                                random_state=42, n_jobs=-1),
    }

    # Choose the model using ONLY the training data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipelines, scores = {}, {}
    for name, model in models.items():
        pipelines[name] = Pipeline([("preprocessor", preprocessor), ("model", model)])
        scores[name] = cross_val_score(pipelines[name], X_train, y_train,
                                       cv=cv, scoring="roc_auc").mean()
        print(f"{name}: cross-validation ROC AUC = {scores[name]:.3f}")

    best_name = max(scores, key=scores.get)
    best = pipelines[best_name].fit(X_train, y_train)

    # Test the chosen model once
    pred = best.predict(X_test)
    prob = best.predict_proba(X_test)[:, 1]
    result = {
        "Disease": disease,
        "Model": best_name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC AUC": roc_auc_score(y_test, prob),
        "PR AUC": average_precision_score(y_test, prob),
    }

    joblib.dump(best, ROOT / "models" / f"{disease}_model.joblib")
    print("Saved:", f"models/{disease}_model.joblib")
    return [result]


if __name__ == "__main__":
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "charts").mkdir(exist_ok=True)

    results = []
    for disease, targets in DATASETS.items():
        results += train(disease, targets)

    table = pd.DataFrame(results)
    print("\nFINAL TEST RESULTS")
    print(table.round(3).to_string(index=False))
    table.to_csv(ROOT / "charts" / "all_model_results.csv", index=False)