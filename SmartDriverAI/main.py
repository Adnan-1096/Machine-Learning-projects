import cv2
import pygame
import time

# Initialize alarm
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")

# Load face and eye detectors
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Webcam
cap = cv2.VideoCapture(0)

# Variables
closed_frames = 0
blink_count = 0
drowsy_count = 0
alarm_on = False

# FPS
prev_time = time.time()

while True:

    success, frame = cap.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # FPS
    current_time = time.time()
    fps = int(1 / (current_time - prev_time))
    prev_time = current_time

    # Dashboard background
    cv2.rectangle(frame, (0, 0), (350, 180), (0, 0, 0), -1)

    eye_status = "Eyes Open"

    for (x, y, w, h) in faces:

        # Face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray)

        # Eye detection
        if len(eyes) == 0:

            eye_status = "Eyes Closed"
            closed_frames += 1

        else:

            if closed_frames > 2:
                blink_count += 1

            closed_frames = 0

            pygame.mixer.music.stop()
            alarm_on = False

            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(
                    roi_color,
                    (ex, ey),
                    (ex+ew, ey+eh),
                    (255, 0, 0),
                    2
                )

        # Drowsiness detection
        if closed_frames > 20:

            cv2.putText(
                frame,
                "DROWSINESS DETECTED!",
                (50, 250),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                3
            )

            if not alarm_on:
                pygame.mixer.music.play()
                drowsy_count += 1
                alarm_on = True

                # Save screenshot
                cv2.imwrite("sleepy_driver.jpg", frame)

    # Dashboard text
    cv2.putText(
        frame,
        "Smart Driver AI System",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"Status: {eye_status}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0) if eye_status == "Eyes Open" else (0, 0, 255),
        2,
    )

    cv2.putText(
        frame,
        f"Blinks: {blink_count}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"Drowsy Alerts: {drowsy_count}",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"FPS: {fps}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )

    cv2.imshow("Smart AI Driver Safety Monitoring System", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()