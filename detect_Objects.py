from ultralytics import YOLO

# Load YOLOv8 Nano
model = YOLO("yolov8n.pt")

# Detect objects
results = model("cycle.jpg")

# Get the first result
result = results[0] # type: ignore

# Go through every detected object
for box in result.boxes: # type: ignore

    # Get object name
    class_id = int(box.cls[0])
    object_name = model.names[class_id]

    # Get confidence
    confidence = float(box.conf[0])

    # Get bounding box
    x1, y1, x2, y2 = box.xyxy[0].tolist()

    # Calculate centroid
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    print("Object:", object_name)
    print("Confidence:", round(confidence, 2))

    print("Bounding Box:")
    print("x1:", round(x1, 2))
    print("y1:", round(y1, 2))
    print("x2:", round(x2, 2))
    print("y2:", round(y2, 2))

    print("Centroid:")
    print("center_x:", round(center_x, 2))
    print("center_y:", round(center_y, 2))

    print("----------------------")
    # Get image width
image_width = result.orig_shape[1] # type: ignore

# Find object position
if center_x < image_width / 3:
    position = "LEFT"

elif center_x < 2 * image_width / 3:
    position = "CENTER"

else:
    position = "RIGHT"

print("Position:", position)