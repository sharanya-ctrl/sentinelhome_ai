import csv
import time
from datetime import datetime

import RPi.GPIO as GPIO

# Raspberry Pi 3 BCM GPIO pin numbers
PIR_PIN = 17       # Physical pin 11
DOOR_PIN = 27      # Physical pin 13
BUZZER_PIN = 22    # Physical pin 15

OUTPUT_FILE = "sensor_readings.csv"
SAMPLE_INTERVAL_SECONDS = 1

def main():
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(PIR_PIN, GPIO.IN)
    GPIO.setup(DOOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.setup(BUZZER_PIN, GPIO.OUT, initial=GPIO.LOW)

    print("SentinelHome AI - sensor data collection")
    print("PIR: 1=motion, 0=no motion")
    print("Door: 1=open, 0=closed")
    print("This records the readings that the Pi actually receives.")
    print("Press Ctrl+C to stop. The CSV is saved in this folder.\n")

    try:
        with open(OUTPUT_FILE, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["timestamp", "motion_detected", "door_open"])
            csv_file.flush()

            while True:
                timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                motion = int(GPIO.input(PIR_PIN))
                door_open = int(GPIO.input(DOOR_PIN))

                writer.writerow([timestamp, motion, door_open])
                csv_file.flush()

                print(
                    f"{timestamp}, motion_detected={motion}, "
                    f"door_open={door_open}"
                )
                time.sleep(SAMPLE_INTERVAL_SECONDS)

    except KeyboardInterrupt:
        print("\nStopped. Saved actual readings to", OUTPUT_FILE)
    finally:
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        GPIO.cleanup()

if __name__ == "__main__":
    main()
