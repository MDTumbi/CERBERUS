from ultralytics import YOLO
from ultralytics.engine.results import Results
import cv2
from pathlib import Path
from typing import cast

BASE_DIR = Path(__file__).resolve().parent
model = YOLO(str(BASE_DIR / "yolov8n.pt"))
image_path = BASE_DIR / "cycle.jpg"
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(f"Could not read image: {image_path}")

# Detect objects
results = cast(list[Results], list(model.predict(source=image, verbose=False)))
if not results:
    raise RuntimeError("The model returned no prediction results.")

result = results[0]

# Image width
image_width = result.orig_shape[1]

if result.boxes is None:
    raise RuntimeError("The detection result does not contain bounding boxes")

for box in result.boxes:

    # Object information
    class_id = int(box.cls[0])
    object_name = model.names[class_id]
    confidence = float(box.conf[0])

    # Bounding box
    x1, y1, x2, y2 = box.xyxy[0].tolist()

    # Centroid
    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)

    # Position
    if center_x < image_width / 3:
        position = "LEFT"

    elif center_x < 2 * image_width / 3:
        position = "CENTER"

    else:
        position = "RIGHT"

    # Draw bounding box
    cv2.rectangle(
        image,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        (0, 255, 0),
        2
    ) # type: ignore

    # Draw centroid
    cv2.circle(image, (center_x, center_y), 5, (0, 0, 255), -1)

    # Write object name
    text = f"{object_name} {confidence:.2f}"

    cv2.putText(
        image,
        text,
        (int(x1), int(y1) - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # Write position
    cv2.putText(
        image,
        position,
        (int(x1), int(y2) + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

# Show image
cv2.imshow("CERBERUS AI Vision", image)

cv2.waitKey(0)
cv2.destroyAllWindows()