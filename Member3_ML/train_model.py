
import os
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILE = PROJECT_ROOT / "data" / "processed_dataset.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "sentinelhome_model.pkl"
REPORT_FILE = PROJECT_ROOT / "reports" / "evaluation.txt"

NUMERIC_FEATURES = [
    "motion_detected",
    "door_open",
    "person_detected",
    "person_confidence"
]

CATEGORICAL_FEATURES = ["time_period"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "activity_status"

VALID_LABELS = ["NORMAL", "POTENTIALLY SUSPICIOUS"]


def train_model():

    if not DATA_FILE.exists():
        print("Processed dataset not found.")
        print("Run preprocess.py after collecting labelled data.")
        return

    data = pd.read_csv(DATA_FILE)

    if data.empty:
        print("No complete labelled observations available.")
        return

    if not all(col in data.columns for col in FEATURES + [TARGET]):
        print("Dataset is missing required columns.")
        return

    data = data.dropna(subset=FEATURES + [TARGET])

    data[TARGET] = data[TARGET].astype(str).str.upper()

    data = data[data[TARGET].isin(VALID_LABELS)]

    print("Usable labelled observations:", len(data))
    print("\nLabel distribution:")
    print(data[TARGET].value_counts())

    if data[TARGET].nunique() != 2:
        print("\nBoth activity classes are required.")
        return

    if data[TARGET].value_counts().min() < 10:
        print("\nNot enough observations in each class.")
        print("Collect at least 10 labelled observations per class")
        print("before attempting this initial prototype training.")
        return

    X = data[FEATURES]
    y = data[TARGET]

    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical",
             OneHotEncoder(handle_unknown="ignore"),
             CATEGORICAL_FEATURES)
        ],
        remainder="passthrough"
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", DecisionTreeClassifier(
            max_depth=4,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # Prefer scenario-aware splitting when annotations include scenario_id.
    if "scenario_id" in data.columns and data["scenario_id"].notna().any():
        scenario_counts = data.groupby("scenario_id")[TARGET].nunique()
        usable_scenarios = scenario_counts[scenario_counts > 0].index
        if len(usable_scenarios) < 2:
            print("\nAt least two labelled scenarios are required for group-safe splitting.")
            return
        from sklearn.model_selection import GroupShuffleSplit
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train_index, test_index = next(
            splitter.split(X, y, groups=data["scenario_id"])
        )
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y
        )

    train_labels = set(y_train)
    test_labels = set(y_test)
    if train_labels != set(VALID_LABELS) or test_labels != set(VALID_LABELS):
        print("\nTraining split must contain both classes and leave both classes in the test split.")
        print("Add more observations across more genuine scenarios or rerun without identical scenario columns.")
        return

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        labels=VALID_LABELS,
        zero_division=0
    )
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=VALID_LABELS
    )

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write("SentinelHome AI - Real Data Evaluation\n\n")
        file.write(f"Usable labelled observations: {len(data)}\n")
        file.write(f"Training observations: {len(X_train)}\n")
        file.write(f"Test observations: {len(X_test)}\n")
        file.write(f"Test accuracy: {accuracy:.2%}\n\n")
        file.write("Classification report:\n")
        file.write(report)
        file.write("\nConfusion matrix:\n")
        file.write(str(matrix))
        file.write(
            "\n\nLabels order: NORMAL, POTENTIALLY SUSPICIOUS"
        )

    print("\nPrototype training completed.")
    print(f"Test accuracy: {accuracy:.2%}")
    print("Model saved:", MODEL_FILE)
    print("Evaluation saved:", REPORT_FILE)


if __name__ == "__main__":
    train_model()
