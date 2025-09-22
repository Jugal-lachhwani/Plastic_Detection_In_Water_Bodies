from ultralytics import YOLO
import cv2

# Load YOLO model (you can use yolov8n.pt, yolov8s.pt, yolov8m.pt, etc.)
model = YOLO("yolov8n.pt")  

# Load image or video
source = "sample.jpg"  # can also be "video.mp4" or 0 for webcam

# Run detection
results = model(source, show=True)  # show=True will display window with detections

for r in results:
    boxes = r.boxes  # bounding boxes
    class_ids = boxes.cls.cpu().numpy().astype(int)  # detected class ids
    names = [model.names[c] for c in class_ids]  # class names
    counts = {}

    # Counting objects
    for n in names:
        counts[n] = counts.get(n, 0) + 1

    print("Object counts:", counts)
