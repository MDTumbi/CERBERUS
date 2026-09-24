from ultralytics import YOLO
import cv2

# Load YOLOv8 Nano
model = YOLO("yolov8n.pt")

# Open webcam
camera = cv2.VideoCapture(0)
while True:

    # Read one frame
    success, frame = camera.read()

    if not success:
        print("Could not read camera")
        break

    # Detect objects
    results = model(frame)

    # Draw YOLO detections
    output = results[0].plot() # type: ignore
    

    # Show the frame
    cv2.imshow("CERBERUS Live Detection", output)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release camera
camera.release()
cv2.destroyAllWindows()