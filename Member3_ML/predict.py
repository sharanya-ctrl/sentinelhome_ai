
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_ROOT / "models" / "sentinelhome_model.pkl"
VALID_LABELS = ("NORMAL", "POTENTIALLY SUSPICIOUS")


def predict_activity(
    motion_detected,
    door_open,
    person_detected,
    person_confidence,
    time_period,
    model_path=MODEL_FILE
):
    model_path = Path(model_path)
    if not model_path.exists():
        return {
            "model_status": "not_ready",
            "predicted_label": None,
            "confidence": None,
            "alert": False,
            "message": "Trained ML model not found. Run train_model.py after collecting valid, labelled observations."
        }

    if isinstance(motion_detected, str):
        motion_detected = motion_detected.strip()
    if motion_detected not in (0, 1, "0", "1", False, True):
        raise ValueError("motion_detected must be 0 or 1.")

    if isinstance(door_open, str):
        door_open = door_open.strip()
    if door_open not in (0, 1, "0", "1", False, True):
        raise ValueError("door_open must be 0 or 1.")

    if person_detected is None or (isinstance(person_detected, str) and person_detected.strip() == ""):
        raise ValueError("person_detected is missing. Supply 0 or 1 from the camera module.")
    if isinstance(person_detected, str):
        person_detected = person_detected.strip()
    if person_detected not in (0, 1, "0", "1", False, True):
        raise ValueError("person_detected must be 0 or 1.")

    if person_confidence is None or (isinstance(person_confidence, str) and person_confidence.strip() == ""):
        raise ValueError("person_confidence is missing. Supply the YOLO confidence from 0 to 1.")
    person_confidence = float(person_confidence)
    if not 0 <= person_confidence <= 1:
        raise ValueError("person_confidence must be between 0 and 1.")

    if time_period is None:
        raise ValueError("time_period is missing. Supply DAY or NIGHT.")
    time_period = str(time_period).strip().upper()

    if time_period not in ("DAY", "NIGHT"):
        raise ValueError("time_period must be DAY or NIGHT.")

    model = joblib.load(model_path)

    observation = pd.DataFrame([{
        "motion_detected": int(motion_detected),
        "door_open": int(door_open),
        "person_detected": int(person_detected),
        "person_confidence": float(person_confidence),
        "time_period": time_period
    }])

    prediction = str(model.predict(observation)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(observation)[0]
        classes = list(model.classes_)
        predicted_index = classes.index(prediction)
        confidence = float(probabilities[predicted_index])

    return {
        "model_status": "ready",
        "predicted_label": prediction,
        "confidence": confidence,
        "alert": prediction == "POTENTIALLY SUSPICIOUS",
        "message": (
            "Potentially suspicious activity indicated; verify the situation."
            if prediction == "POTENTIALLY SUSPICIOUS"
            else "Activity classified as normal."
        )
    }


if __name__ == "__main__":
    print("SentinelHome AI - Prediction Module")
    print("Ready to receive observations from the main system.")
