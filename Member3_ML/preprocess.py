
import os
from pathlib import Path

import pandas as pd
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILE = PROJECT_ROOT / "data" / "collected_data.csv"
PROCESSED_FILE = PROJECT_ROOT / "data" / "processed_dataset.csv"
OBSERVATIONS_FILE = PROJECT_ROOT / "data" / "observations_dataset.csv"

FEATURES = [
    "motion_detected",
    "door_open",
    "person_detected",
    "person_confidence",
    "time_period"
]

TARGET = "activity_status"

REQUIRED_COLUMNS = [
    "timestamp",
    "motion_detected",
    "door_open",
    "person_detected",
    "person_confidence",
    "time_period",
    "activity_status"
]


def preprocess_data():

    if not DATA_FILE.exists():
        print("No collected hardware data found yet.")
        return

    if DATA_FILE.stat().st_size == 0:
        print("Collected data file is empty.")
        return

    data = pd.read_csv(DATA_FILE)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        print("Missing columns:", missing_columns)
        return

    print("Total collected observations:", len(data))

    print("\nMissing values:")
    print(data[REQUIRED_COLUMNS].isnull().sum())

    # Keep only rows with all required ML inputs and labels.
    normalized = data.copy()

    # Check binary sensor and camera values.
    for column in [
        "motion_detected",
        "door_open",
        "person_detected"
    ]:
        normalized[column] = pd.to_numeric(
            normalized[column], errors="coerce"
        )

    normalized["person_confidence"] = pd.to_numeric(
        normalized["person_confidence"], errors="coerce"
    )

    normalized["time_period"] = (
        normalized["time_period"].astype("string").str.strip().str.upper()
    )
    normalized[TARGET] = (
        normalized[TARGET].astype("string").str.strip().str.upper()
    )

    def derive_from_timestamp(value):
        if pd.isna(value):
            return pd.NA
        try:
            parsed = datetime.fromisoformat(str(value).strip())
            if parsed.tzinfo is None:
                return pd.NA
            return "DAY" if 6 <= parsed.hour < 18 else "NIGHT"
        except (TypeError, ValueError):
            return pd.NA

    missing_period = normalized["time_period"].isna()
    normalized.loc[missing_period, "time_period"] = (
        normalized.loc[missing_period, "timestamp"].map(derive_from_timestamp)
    )

    normalized["timestamp"] = normalized["timestamp"].astype("string")

    for column in ["motion_detected", "door_open", "person_detected"]:
        normalized.loc[~normalized[column].isin([0, 1]), column] = pd.NA
    normalized.loc[
        ~normalized["person_confidence"].between(0, 1), "person_confidence"
    ] = pd.NA
    normalized.loc[
        ~normalized["time_period"].isin(["DAY", "NIGHT"]), "time_period"
    ] = pd.NA
    normalized.loc[
        ~normalized[TARGET].isin(["NORMAL", "POTENTIALLY SUSPICIOUS"]), TARGET
    ] = pd.NA

    OBSERVATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(OBSERVATIONS_FILE, index=False)

    complete_data = normalized.dropna(subset=FEATURES + [TARGET]).copy()
    complete_data.to_csv(PROCESSED_FILE, index=False)

    print("\nComplete labelled observations:", len(complete_data))
    print("Processed data saved to:", PROCESSED_FILE)

    if len(complete_data) == 0:
        print("No complete labelled observations are ready for training.")
    else:
        print("\nActivity label distribution:")
        print(complete_data[TARGET].value_counts())


if __name__ == "__main__":
    preprocess_data()
