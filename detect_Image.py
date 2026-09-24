from ultralytics import YOLO
#Load YOLOv8 Nano model
model = YOLO("yolov8n.pt")  
# detect the object in an image
results=model("cycle.jpg")

#show the results
results[0].show() # type: ignore