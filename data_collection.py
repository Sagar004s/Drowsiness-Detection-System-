import cv2
import os
from datetime import datetime

# Parameters
SAVE_PATH = "notebook/dataset"  # Directory where data will be saved
LABEL = "Close_Eyes"    # Change to "Closed_Eyes" for closed eye data
CAPTURE_INTERVAL = 5   # Save 5 images per second

# Haar cascade for eye detection (optional, for eye cropping)
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

os.makedirs(os.path.join(SAVE_PATH, LABEL), exist_ok=True)

# Start webcam
cap = cv2.VideoCapture(0)
print("[INFO] Starting webcam. Press 'q' to stop...")

frame_count = 0
start_time = datetime.now()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale for faster processing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)

    # Loop through detected eyes
    for (x, y, w, h) in eyes:
        roi = frame[y:y+h, x:x+w]
        file_name = f"{LABEL}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}.jpg"
        cv2.imwrite(os.path.join(SAVE_PATH, LABEL, file_name), roi)
        frame_count += 1
        break  # Save only first eye per frame for simplicity

    # Display frame with detected eyes
    cv2.imshow("Capturing Eyes", frame)

    # Break if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Limit capture rate
    if (datetime.now() - start_time).seconds >= 1:
        start_time = datetime.now()
        print(f"[INFO] Captured: {frame_count} images so far...")

cap.release()
cv2.destroyAllWindows()
print(f"[DONE] Total images saved: {frame_count}")
