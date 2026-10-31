from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolov8n.pt")

# Objects that CERBERUS will consider as hazards
hazards = [
    "person",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "traffic light",
    "stop sign",
    "cell phone"
]

minimum_confidence = 0.45

# Start webcam
camera = cv2.VideoCapture(0)

while True:

    # Read camera frame
    success, frame = camera.read()

    if not success:
        print("Could not read camera")
        break

    # Run YOLO detection
    results = model(frame, conf=minimum_confidence)
    result = results[0] 
    for box in results.boxes:

    # Get image width
    image_width = frame.shape[1]

    # Process every detected object
    for box in result.boxes:  # type: ignore

        # Get object information
        class_id = int(box.cls[0])
        object_name = model.names[class_id]
        confidence = float(box.conf[0])

        # Ignore objects that are not hazards
        if object_name not in hazards:
            continue

        # Get bounding box
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        box_width = x2 - x1
        box_height = y2 - y1
        box_area = box_width * box_height
        frame_area = frame.shape[0] * frame.shape[1]

        if object_name == "person" and (
            box_height < frame.shape[0] * 0.08
            or box_area < frame_area * 0.002
        ):
            continue

        # Calculate centroid
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # Determine object position
        if center_x < image_width / 3:
            position = "LEFT"
            status = "SAFE"

        elif center_x < 2 * image_width / 3:
            position = "CENTER"
            status = "WARNING"

        else:
            position = "RIGHT"
            status = "DANGER"

        # Status colors
        status_color = {
            "SAFE": (0, 255, 0),
            "WARNING": (0, 165, 255),
            "DANGER": (0, 0, 255)
        }[status]

        # Draw bounding box
        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            status_color,
            2
        )

        # Draw centroid
        cv2.circle(
            frame,
            (center_x, center_y),
            5,
            (0, 0, 255),
            -1
        )

        # Position text above bounding box
        text_x = max(5, int(x1))
        text_y = max(25, int(y1) - 55)

        # Object name
        cv2.putText(
            frame,
            f"Object: {object_name}",
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Confidence
        cv2.putText(
            frame,
            f"Confidence: {confidence:.2f}",
            (text_x, text_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Position
        cv2.putText(
            frame,
            f"Position: {position}",
            (text_x, text_y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Status and centroid
        cv2.putText(
            frame,
            f"{status} | Centroid: ({center_x}, {center_y})",
            (text_x, text_y + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )

    # Show CERBERUS HUD
    cv2.imshow("CERBERUS HUD", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release webcam
camera.release()

# Close OpenCV windows
cv2.destroyAllWindows()