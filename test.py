from ultralytics import YOLO
import cv2

# Load pretrained YOLOv11 model (n = nano, s = small, m = medium, l = large)
model = YOLO("my_model.pt")

# Run detection on an image
image_path = "sample.jpg"
results = model(image_path)

# Display results
results.show()  # Opens a window with detections
results.save()  # Saves output to 'runs/detect/predict'


'''
# Optional: run detection using webcam
cap = cv2.VideoCapture(0)  # 0 = default webcam
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
    # Run YOLOv11 inference
    results = model(frame)
    # Visualize detections
    annotated_frame = results[0].plot()
    cv2.imshow("YOLOv11 Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
'''