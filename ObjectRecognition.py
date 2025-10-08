import cv2
import numpy as np
import subprocess
import time
import os
from picamera2 import Picamera2
from ultralytics import YOLO

# Charger le modèle YOLOv8 pré-entraîné
model = YOLO('yolov8n.pt')

# Initialiser la caméra
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={'size': (640, 480)}))
picam2.start()

def get_raspberry_temperature():
    """ Récupère la température du Raspberry Pi """
    try:
        temp = subprocess.check_output("vcgencmd measure_temp", shell=True).decode()
        return temp.replace("temp=", "").strip()
    except Exception:
        return "N/A"

# Dossier pour les détections
detection_folder = "Detections"
os.makedirs(detection_folder, exist_ok=True)
log_file_path = os.path.join(detection_folder, "detection_log.txt")

# Variables
frame_count = 0
start_time = time.time()
detection_id = 1

try:
    while True:
        # Capture frame
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # Start inference
        inference_start_time = time.time()
        results = model(frame)
        inference_time = time.time() - inference_start_time

        detected = False  # Flag to track if something was detected this frame
        for result in results:
            boxes = result.boxes
            names = model.names
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                label = names[class_id] if names and class_id in names else f'Class {class_id}'

                if confidence > 0.5:
                    detected = True
                    # Draw box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f'{label} {confidence:.2f}', (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Temp and FPS
        temp = get_raspberry_temperature()
        frame_count += 1
        elapsed_time = time.time() - start_time

        if elapsed_time > 1:
            fps = frame_count / elapsed_time
            frame_count = 0
            start_time = time.time()

        # Display info on frame
        cv2.putText(frame, f'Temp: {temp}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f'FPS: {fps:.2f}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Inference Time: {inference_time*1000:.2f} ms', (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Log and save detection if detected
        if detected:
            # Log data
            with open(log_file_path, 'a') as f:
                f.write(f'Detection {detection_id}: Inference Time: {inference_time*1000:.2f} ms, '
                        f'FPS: {fps:.2f}, Confidence: {confidence:.2f}\n')

            # Save screenshot
            screenshot_path = os.path.join(detection_folder, f'detection_{detection_id}.jpg')
            cv2.imwrite(screenshot_path, frame)
            detection_id += 1

        # Show image
        cv2.imshow('Object Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    picam2.stop()
    cv2.destroyAllWindows()
