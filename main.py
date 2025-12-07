from ultralytics import YOLO
import cv2

# Load YOLOv11 model (choose one: n, s, m, l, x)
model = YOLO("my_model.pt")

# Path to your image
image_path = "sample1.jpg"

# Run detection
results = model(image_path)

# Display detection results
for result in results:
    annotated_image = result.plot()
    cv2.imshow("YOLOv11 Detection", annotated_image)
    cv2.waitKey(0)  # Wait for key press to close
    cv2.destroyAllWindows()

    # Save output image
    cv2.imwrite("output.jpg", annotated_image)

print("✅ Detection complete. Result saved as 'output.jpg'")
