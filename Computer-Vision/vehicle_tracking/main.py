"""
YOLOv8 + Real-Time Vehicle Tracking
Şehir içi araç takibi sistemi

Çalıştır:
python vehicle_tracking.py
"""

import cv2
from ultralytics import YOLO

# ---------------------------------------------------
# MODEL YÜKLEME
# ---------------------------------------------------
# COCO pretrained model (araç sınıfları mevcut)
model = YOLO("yolov8n.pt")

# Araç class ID'leri (COCO dataset)
VEHICLE_CLASSES = [2, 3, 5, 7]
# 2: car
# 3: motorcycle
# 5: bus
# 7: truck

# ---------------------------------------------------
# VIDEO INPUT
# ---------------------------------------------------
cap = cv2.VideoCapture(0)  # webcam
cap = cv2.VideoCapture("traffic.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO inference
    results = model.track(frame, persist=True)

    # Detection sonuçlarını al
    boxes = results[0].boxes

    if boxes is not None:
        for box in boxes:
            cls = int(box.cls[0])

            # sadece araçları filtrele
            if cls in VEHICLE_CLASSES:

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                track_id = int(box.id[0]) if box.id is not None else 0

                # bounding box çiz
                cv2.rectangle(frame, (x1, y1),
                              (x2, y2),
                              (0, 255, 0), 2)

                cv2.putText(frame,
                            f"Vehicle ID:{track_id}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2)

    cv2.imshow("Vehicle Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()