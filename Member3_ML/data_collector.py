
import csv
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pandas import read_csv

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILE = PROJECT_ROOT / "data" / "collected_data.csv"
HARDWARE_CSV = (
    PROJECT_ROOT
    / "hardware"
    / "sentinelhome_ai"
    / "sentinelhome_ai"
    / "adv_tests"
    / "hardware"
    / "sensor_readings.csv"
)

COLUMNS = [
    "timestamp",
    "motion_detected",
    "door_open",
    "person_detected",
    "person_confidence",
    "time_period",
    "activity_status"
]


def validate_binary(value, field_name, optional=False):
    if value is None or (isinstance(value, str) and value.strip() == ""):
        if optional:
            return ""
        raise ValueError(f"{field_name} must be 0 or 1.")
    if isinstance(value, str):
        if value.strip() not in ("0", "1"):
            raise ValueError(f"{field_name} must be 0 or 1.")
        value = int(value.strip())
    if value not in (0, 1, False, True):
        raise ValueError(f"{field_name} must be 0 or 1.")
    return int(value)


def validate_confidence(value):
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return ""
    confidence = float(value)
    if not 0 <= confidence <= 1:
        raise ValueError("person_confidence must be between 0 and 1.")
    return confidence


def parse_timestamp(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError("timestamp is missing.")
    parsed = datetime.fromisoformat(str(value).strip())
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a timezone offset or UTC timezone.")
    return parsed


def derive_time_period(timestamp):
    """Derive DAY/NIGHT only from a timezone-aware observation timestamp."""
    parsed = parse_timestamp(timestamp)
    return "DAY" if 6 <= parsed.hour < 18 else "NIGHT"


def normalize_cv_result(person_detected, confidence_scores=None):
    """Adapt Member 2's (bool, annotated_frame) and details output."""
    person_detected = validate_binary(person_detected, "person_detected", optional=True)
    if confidence_scores is None:
        confidence = ""
    elif isinstance(confidence_scores, (list, tuple)):
        confidence = max((validate_confidence(v) for v in confidence_scores), default="")
    else:
        confidence = validate_confidence(confidence_scores)
    return person_detected, confidence


def save_observation(
    motion_detected,
    door_open,
    person_detected=None,
    person_confidence=None,
    time_period=None,
    activity_status=None,
    timestamp=None
):
    timestamp = timestamp or datetime.now().astimezone().isoformat(timespec="seconds")
    parse_timestamp(timestamp)
    motion_detected = validate_binary(
        motion_detected, "motion_detected"
    )

    door_open = validate_binary(
        door_open, "door_open"
    )

    person_detected = validate_binary(
        person_detected, "person_detected", optional=True
    )

    person_confidence = validate_confidence(person_confidence)

    if time_period is not None:
        time_period = time_period.upper()

        if time_period not in ("DAY", "NIGHT"):
            raise ValueError("time_period must be DAY or NIGHT.")

    if activity_status is not None:
        activity_status = activity_status.upper()

        if activity_status not in (
            "NORMAL", "POTENTIALLY SUSPICIOUS"
        ):
            raise ValueError("Invalid activity_status.")

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    observation = {
        "timestamp": timestamp,
        "motion_detected": motion_detected,
        "door_open": door_open,
        "person_detected": person_detected,
        "person_confidence": person_confidence,
        "time_period": time_period,
        "activity_status": activity_status
    }

    file_exists = DATA_FILE.exists()

    with open(DATA_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)

        if not file_exists or os.path.getsize(DATA_FILE) == 0:
            writer.writeheader()

        writer.writerow(observation)

    print("Observation saved successfully.")


def align_hardware_camera(
    camera_source,
    hardware_source=HARDWARE_CSV,
    output=DATA_FILE,
    max_seconds=2.0,
):
    """Nearest-neighbour align real hardware and camera observations by timestamp."""
    camera_source = Path(camera_source)
    hardware_source = Path(hardware_source)
    output = Path(output)
    if not camera_source.exists():
        raise FileNotFoundError(f"Camera observations CSV not found: {camera_source}")
    if not hardware_source.exists():
        raise FileNotFoundError(f"Hardware sensor CSV not found: {hardware_source}")

    hardware = read_csv(hardware_source)
    camera = read_csv(camera_source)
    required_hardware = ["timestamp", "motion_detected", "door_open"]
    required_camera = ["timestamp", "person_detected", "person_confidence"]
    missing_hardware = [column for column in required_hardware if column not in hardware.columns]
    missing_camera = [column for column in required_camera if column not in camera.columns]
    if missing_hardware:
        raise ValueError(f"Hardware CSV is missing columns: {missing_hardware}")
    if missing_camera:
        raise ValueError(f"Camera CSV is missing columns: {missing_camera}")

    hardware["_observation_time"] = hardware["timestamp"].map(
        lambda value: parse_timestamp(value)
    )
    camera["_observation_time"] = camera["timestamp"].map(
        lambda value: parse_timestamp(value)
    )
    hardware["_observation_time"] = hardware["_observation_time"].map(
        lambda value: value.astimezone(timezone.utc)
    )
    camera["_observation_time"] = camera["_observation_time"].map(
        lambda value: value.astimezone(timezone.utc)
    )
    hardware = hardware.sort_values("_observation_time")
    camera = camera.sort_values("_observation_time")

    merged = hardware.merge_asof(
        camera,
        on="_observation_time",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=max_seconds),
    )

    merged["timestamp"] = merged["_observation_time"].map(
        lambda value: value.isoformat(timespec="seconds")
    )
    merged["time_period"] = merged["timestamp"].map(derive_time_period)
    if "activity_status" not in merged:
        merged["activity_status"] = ""
    if "scenario_id" not in merged:
        merged["scenario_id"] = ""

    output.parent.mkdir(parents=True, exist_ok=True)
    merged[COLUMNS + ["scenario_id"]] .to_csv(output, index=False)
    return len(merged)


def import_hardware_csv(source=HARDWARE_CSV, output=DATA_FILE):
    """Preserve the supplied hardware readings and leave camera/label fields blank."""
    source = Path(source)
    output = Path(output)
    if not source.exists():
        raise FileNotFoundError(f"Hardware sensor CSV not found: {source}")

    data = read_csv(source)
    required = ["timestamp", "motion_detected", "door_open"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Hardware CSV is missing columns: {missing}")

    output.parent.mkdir(parents=True, exist_ok=True)
    combined = data[required].copy()
    for column in COLUMNS:
        if column not in combined.columns:
            combined[column] = ""
    combined = combined[COLUMNS]
    combined["timestamp"] = combined["timestamp"].astype(str)
    combined["motion_detected"] = combined["motion_detected"].map(
        lambda value: validate_binary(value, "motion_detected")
    )
    combined["door_open"] = combined["door_open"].map(
        lambda value: validate_binary(value, "door_open")
    )
    combined["time_period"] = combined["timestamp"].map(derive_time_period)
    combined.to_csv(output, index=False)
    return len(combined)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--import-hardware",
        action="store_true",
        help="Import the supplied real sensor_readings.csv into collected_data.csv",
    )
    args = parser.parse_args()
    if args.import_hardware:
        count = import_hardware_csv()
        print(f"Imported {count} real hardware readings.")
        raise SystemExit(0)

    print("SentinelHome AI - Data Collection Utility")
    print("Ready to receive actual sensor and camera observations.")
    print("Missing camera readings and labels can remain empty.")
