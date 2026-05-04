import cv2
from ultralytics import YOLO

# Загружаем предобученную модель
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)  # веб-камера

if not cap.isOpened():
    print("Не удалось открыть камеру")
    raise SystemExit

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Инференс
    results = model(frame, verbose=False)
    annotated = results[0].plot()  # кадр с рамками

    cv2.imshow("YOLOv8 Webcam", annotated)

    # Выход по Esc
    key = cv2.waitKey(1)
    if key == 27:  # Esc
        break

cap.release()
cv2.destroyAllWindows()