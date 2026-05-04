import cv2
import time
from ultralytics import YOLO
import torch

# Выбор устройства
if torch.cuda.is_available():
    device = "cuda:0"   # для predict
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("Используем устройство:", device)

# ONNX + явный task, чтобы убрать warning
model = YOLO("yolov8n.onnx", task="detect")

# ВАЖНО: model.to(device) УДАЛИТЬ для ONNX
# model.to(device)  <-- удалить эту строку

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Не удалось открыть камеру")
    raise SystemExit

frame_id = 0
skip_n = 3
last_annotated = None
last_infer_ms = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    if frame_id % skip_n == 0:
        t0 = time.perf_counter()
        results = model.predict(frame, verbose=False, device=device)
        last_infer_ms = (time.perf_counter() - t0) * 1000
        last_annotated = results[0].plot()

    show_frame = last_annotated if last_annotated is not None else frame.copy()
    cv2.putText(show_frame, f"device={device} infer={last_infer_ms:.1f} ms skip={skip_n}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("YOLOv8 ONNX", show_frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()