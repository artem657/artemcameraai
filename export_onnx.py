from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.export(format="onnx")
print("Экспорт завершен: yolov8n.onnx")