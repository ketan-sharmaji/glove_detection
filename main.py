import cv2
from picamera2 import Picamera2
import automationhat
from ultralytics import YOLO
from threading import Timer
 
# Initialize the Picamera2
picam2 = Picamera2()
picam2.preview_configuration.main.size = (1280, 720)
picam2.preview_configuration.main.format = 'RGB888'
picam2.preview_configuration.align()
picam2.configure("preview")
picam2.start()
 
# Load the YOLOv8 model
model = YOLO("/home/cpirit2/env_gloves/WithGloves/best.pt")
 
# Class IDs
GLOVE_CLASS_ID = 2
NO_GLOVE_CLASS_ID = 6
PERSON_CLASS_ID = 9
DESIRED_CLASSES = [GLOVE_CLASS_ID, NO_GLOVE_CLASS_ID, PERSON_CLASS_ID]
 
# Confidence threshold
CONFIDENCE_THRESHOLD = 0.4
 

# Function to process frames and detect gloves

glove_timer = None  # Timer for turning off relays
 
# Relay deactivation logic
def trigger():
    automationhat.relay.one.off()
    automationhat.relay.two.off()
    print("Relays turned off after 30 seconds.")
 
while True:
    # Capture frame
    frame = picam2.capture_array()

    # Run inference on selected classes
    results = model(frame, classes=DESIRED_CLASSES)

    gloves_detected = any(
        int(box.cls[0])== GLOVE_CLASS_ID and box.conf[0]>= CONFIDENCE_THRESHOLD
    )


    if gloves_detected:
        automationhat.relay.one.on()
        automationhat.relay.two.on()

        print("GLoves detected Relays turned ON ")



        if glove_timer and glove_timer.is_alive():
            glove_timer.cancel()
            print("previous timer cancelled ")

        
        glove_timer = Timer(10.0,trigger)

        glove_timer.start()

        print(" New 10-second timer started.")

    cv2.imshow("YOLOV* LIVE INFERENCE (FILTERED CLASSES)",frame)


    if cv2.waitkey(1) & 0xFF ==ord('q'):
        break
        
        

cv2.destroyAllwindows() 
# Show camera feed