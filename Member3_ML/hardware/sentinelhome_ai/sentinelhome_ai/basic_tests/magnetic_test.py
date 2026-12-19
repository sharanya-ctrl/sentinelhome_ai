import RPi.GPIO as GPIO
import time 

GPIO.setmode(GPIO.BCM)
GPIO.setup(27,GPIO.IN, pull_up_down=GPIO.PUD_UP)

#try:
#	while True:
#		if GPIO.input(27)==GPIO.LOW:
#			print("DOOR CLOSED")
#		else:
#			print("DFOOR OPENED")
#		time.sleep(0.25)
#except KeyboardInterrupt:
#	GPIO.cleanup()

while True:
	print(GPIO.input(27))
	time.sleep(1)
