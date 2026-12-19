import RPi.GPIO as GPIO
import time

# Physical pin numbers matching labels on header P8 (RPI I/O)
PIR_PIN = 11 # RPI 11 (BCM 17)
DOOR_PIN = 13 # RPI 13 (BCM 27)
BUZZER_PIN = 15 # RPI 15 (BCM 22)

GPIO.setmode(GPIO.BOARD)
GPIO.setwarnings(False)

GPIO.setup(BUZZER_PIN, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(DOOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(PIR_PIN, GPIO.IN)

try:
    # --- STAGE 1: BUZZER (ACTUATOR TEST) ---
    input("\n[STAGE 1] Press Enter to test the BUZZER (RPI 15)...")
    for i in range(1, 4):
        print(f" Beep {i}/3 -> HIGH")
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
        time.sleep(0.25)
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        time.sleep(0.25)

    # --- STAGE 2: MAGNETIC DOOR SENSOR (SWITCH TEST) ---
    input("\n[STAGE 2] Press Enter to test DOOR SENSOR (RPI 13) for 10s...")
    print(" Move the magnet piece together and apart now.")
    last_door = None
    end_time = time.time() + 10
    while time.time() < end_time:
        state = GPIO.input(DOOR_PIN)
        if state != last_door:
            label = "CLOSED (0 / GND)" if state == 0 else "OPEN (1 / Pull-Up)"
            print(f" Door state -> {label}")
            last_door = state
        time.sleep(0.05)

    # --- STAGE 3: PIR MOTION SENSOR (CALIBRATION + TRIGGER TEST) ---
    input("\n[STAGE 3] Press Enter to test PIR SENSOR (RPI 11)...")
    print(" Stand still for 15s while PIR stabilizes (full cold boot takes ~30-60s)...")
    time.sleep(15)
    print(" Monitoring for 15s. Wave your hand over the dome, then hold still.")
    last_pir = None
    end_time = time.time() + 15
    while time.time() < end_time:
        state = GPIO.input(PIR_PIN)
        if state != last_pir:
            label = "MOTION DETECTED (1)" if state == 1 else "IDLE / NO MOTION (0)"
            print(f" PIR state -> {label}")
            last_pir = state
        time.sleep(0.1)

    print("\nAll 3 isolated stages complete.")

except KeyboardInterrupt:
    print("\nTest stopped by user.")
finally:
    GPIO.output(BUZZER_PIN, GPIO.LOW)
    GPIO.cleanup()

