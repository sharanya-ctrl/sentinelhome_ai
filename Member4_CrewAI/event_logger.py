import csv
import os
from datetime import datetime

LOG_FILE = os.path.join(os.path.dirname(__file__), "security_events.csv")


def log_event(event_data: dict, buzzer_on: bool, decision_text: str):
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp",
                "pir_motion",
                "door_open",
                "cv_person_detected",
                "ml_prediction",
                "buzzer_triggered",
                "crewai_decision"
            ])
        writer.writerow([
            event_data.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            event_data.get("pir_motion_detected"),
            event_data.get("magnetic_door_open"),
            event_data.get("cv_person_detected"),
            event_data.get("ml_threat_prediction"),
            buzzer_on,
            decision_text.replace("\n", " ").strip()
        ])
    print(f"[LOGGER] Event saved to {LOG_FILE}")
    