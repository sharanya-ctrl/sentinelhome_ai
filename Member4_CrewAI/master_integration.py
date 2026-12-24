import sys
import time
from datetime import datetime
from pathlib import Path

from sentinel_crew import run_sentinel_crew
from event_logger import log_event
from notifier import send_alert_email

# Connect Member 2 (CV) and Member 3 (ML) folders
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "Member2_Computer_Vision"))
sys.path.insert(0, str(REPO_ROOT / "Member3_ML"))

import cv2
from computer_vision.person_detector import PersonDetector
from predict import predict_activity

# Member 1 exact Raspberry Pi 3 BCM GPIO pins (from GPIO_connections.txt)
PIR_PIN = 17      # Physical pin 11 (1 = motion, 0 = no motion)
DOOR_PIN = 27     # Physical pin 13 (PUD_UP: 1 = open, 0 = closed)
BUZZER_PIN = 22   # Physical pin 15 (HIGH = ON, LOW = OFF)

COOLDOWN_SECONDS = 15  # Prevent spamming CrewAI every second on continuous motion

try:
    import RPi.GPIO as GPIO
    HARDWARE_MODE = True
except ImportError:
    HARDWARE_MODE = False


def setup_gpio():
    if not HARDWARE_MODE:
        print("[HARDWARE] Not running on Raspberry Pi (RPi.GPIO unavailable).")
        print("[HARDWARE] Windows test mode: you will enter live sensor states (0/1) manually.")
        return

    GPIO.setmode(GPIO.BCM)
    GPIO.setup(PIR_PIN, GPIO.IN)
    GPIO.setup(DOOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.setup(BUZZER_PIN, GPIO.OUT, initial=GPIO.LOW)
    print("[HARDWARE] Raspberry Pi RPi.GPIO initialized (PIR=17, DOOR=27, BUZZER=22).")


def cleanup_gpio():
    if HARDWARE_MODE:
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        GPIO.cleanup()
        print("[HARDWARE] GPIO cleaned up safely.")


def read_sensors() -> tuple[int, int]:
    """Reads real RPi.GPIO pins on Pi, or asks for live test input on Windows."""
    if HARDWARE_MODE:
        motion = int(GPIO.input(PIR_PIN))
        door_open = int(GPIO.input(DOOR_PIN))
        return motion, door_open

    while True:
        m = input("\nEnter PIR motion sensor (1 = motion, 0 = no motion): ").strip()
        d = input("Enter Magnetic door sensor (1 = open, 0 = closed): ").strip()
        if m in ("0", "1") and d in ("0", "1"):
            return int(m), int(d)
        print("Please enter only 0 or 1.")


def trigger_buzzer(turn_on: bool, beeps: int = 5):
    """Matches Member 1 buzzer_test.py HIGH/LOW beep pattern."""
    if turn_on:
        print(f"[BUZZER] ALARM ON ({beeps} beeps)!")
        if HARDWARE_MODE:
            for _ in range(beeps):
                GPIO.output(BUZZER_PIN, GPIO.HIGH)
                time.sleep(0.5)
                GPIO.output(BUZZER_PIN, GPIO.LOW)
                time.sleep(0.5)
    else:
        print("[BUZZER] OFF (No high threat).")
        if HARDWARE_MODE:
            GPIO.output(BUZZER_PIN, GPIO.LOW)


def get_time_period() -> str:
    return "DAY" if 6 <= datetime.now().hour < 18 else "NIGHT"


def capture_and_detect_person(detector: PersonDetector) -> tuple[bool, float, int]:
    """Captures a live frame from webcam and runs Member 2's PersonDetector."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam could not be opened. Check camera connection/permissions.")

    # Warm up camera for 5 frames so auto-exposure adjusts (prevents dark frames)
    ret, frame = False, None
    for _ in range(5):
        ret, frame = cap.read()
        time.sleep(0.1)
    cap.release()

    if not ret or frame is None:
        raise RuntimeError("Failed to capture image frame from webcam.")

    person_detected, _ = detector.detect(frame)
    details = detector.get_detection_details()
    scores = details.get("confidence_scores", [])
    max_conf = float(max(scores)) if scores else 0.0
    person_count = int(details.get("person_count", 0))

    print(f"[MEMBER 2 - CV] Person detected: {person_detected} | Count: {person_count} | Confidence: {max_conf:.2f}")
    return bool(person_detected), max_conf, person_count


def process_security_event(detector: PersonDetector, motion: int, door_open: int):
    time_period = get_time_period()

    # 1. Member 2: Real Computer Vision detection
    person_detected, person_conf, person_count = capture_and_detect_person(detector)

    # 2. Member 3: Real ML prediction
    ml_result = predict_activity(
        motion_detected=motion,
        door_open=door_open,
        person_detected=int(person_detected),
        person_confidence=person_conf,
        time_period=time_period
    )
    print(f"[MEMBER 3 - ML] {ml_result}")

    # 3. Combine real outputs from Members 1, 2, and 3
    event_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "time_period": time_period,
        "pir_motion_detected": bool(motion),
        "magnetic_door_open": bool(door_open),
        "cv_person_detected": person_detected,
        "cv_person_count": person_count,
        "cv_person_confidence": round(person_conf, 2),
        "ml_model_status": ml_result.get("model_status"),
        "ml_threat_prediction": ml_result.get("predicted_label"),
        "ml_confidence": ml_result.get("confidence"),
        "ml_alert": ml_result.get("alert"),
    }

    print(f"\n[MEMBER 4 - MASTER LOOP] Combined Event:\n{event_data}")

    # 4. Member 4: CrewAI Multi-Agent Decision
    decision = run_sentinel_crew(event_data)
    buzzer_on = decision["buzzer_on"]
    raw_decision = decision["raw_decision"]

    # 5. Member 4 -> Member 1 Hardware: Buzzer Control
    trigger_buzzer(buzzer_on)

    # 6. Member 4: CSV Event Logging
    log_event(event_data, buzzer_on, raw_decision)

    # 7. Member 4: Homeowner Email Notification
    if buzzer_on:
        send_alert_email(
            subject="SentinelHome AI: HIGH Security Threat Detected",
            body=f"Event Details:\n{event_data}\n\nCrewAI Decision:\n{raw_decision}"
        )


def main():
    setup_gpio()
    print("[MEMBER 2 - CV] Loading YOLO PersonDetector once...")
    detector = PersonDetector()

    try:
        if HARDWARE_MODE:
            print("[MASTER LOOP] Live Raspberry Pi monitoring started. Press Ctrl+C to stop.")
            last_trigger_time = 0.0
            while True:
                motion, door_open = read_sensors()
                now = time.time()
                if (motion == 1 or door_open == 1) and (now - last_trigger_time >= COOLDOWN_SECONDS):
                    print(f"\n[SENSOR TRIGGERED] motion={motion}, door_open={door_open}")
                    process_security_event(detector, motion, door_open)
                    last_trigger_time = time.time()
                time.sleep(1)
        else:
            # Windows interactive test run (real webcam + real ML + real CrewAI)
            motion, door_open = read_sensors()
            process_security_event(detector, motion, door_open)
            print("\n[MASTER LOOP] Test cycle complete.")
    except KeyboardInterrupt:
        print("\n[MASTER LOOP] Monitoring stopped by user.")
    finally:
        cleanup_gpio()


if __name__ == "__main__":
    main()