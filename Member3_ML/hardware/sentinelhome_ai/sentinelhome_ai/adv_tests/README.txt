SentinelHome AI - Hardware starter folder

Contents:
hardware/sensor_data_collection.py
    Reads PIR and reed switch once per second and records actual readings
    to sensor_readings.csv. Press Ctrl+C to stop.

hardware/buzzer_test.py
    Runs a short buzzer test.

hardware/GPIO_connections.txt
    Pin mapping and wiring cautions.

HOW TO USE ON THE RASPBERRY PI

1. Copy this whole folder to the Raspberry Pi.
2. Open a terminal in the folder.
3. Run the sensor logger:

   python3 hardware/sensor_data_collection.py

4. Let it run while you perform different real conditions:
   - no motion, door closed
   - motion, door closed
   - no motion, door open
   - motion, door open

   The program does not force or invent these states. Physically create each
   condition and allow the logger to record what the sensors report.

5. Press Ctrl+C to stop. The actual readings are saved in
   sensor_readings.csv in the current working directory.

6. To test the buzzer separately:

   python3 hardware/buzzer_test.py

NOTES
- This uses RPi.GPIO, which you previously confirmed imports on your Pi.
- Run with the same account/permissions you used for your working GPIO tests.
- Never connect 5V to a Raspberry Pi GPIO pin.
- Check the PIR output voltage is 3.3V-safe before connecting OUT to GPIO 17.
- The CSV produced by the program is real-time data, not pre-filled sample data.
