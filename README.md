# CERBERUS

CERBERUS is a computer vision project that uses YOLOv8 and OpenCV to detect objects in images and live webcam feeds. The project is designed to identify common hazards and show their position relative to the frame.

## Project overview

This workspace contains several example scripts:

- `live_detection.py` — live webcam detection with YOLO output overlaid on the camera feed.
- `live_position.py` — live webcam detection with hazard filtering, bounding boxes, centroid, and LEFT/CENTER/RIGHT positioning.
- `detect_Image.py` — detects objects in the sample image `cycle.jpg`.
- `Visual_detection.py` — detects objects in the sample image and draws labeled bounding boxes.
- `test_install.py` — checks that OpenCV, NumPy, and Ultralytics are installed correctly.
- `yolov8n.pt` — YOLOv8 Nano model weights used by the project.

## YOLO model and training set

This project uses the pretrained Ultralytics **YOLOv8 Nano** model (`yolov8n.pt`) for
object detection. The included weights are trained on the **COCO 2017 dataset**,
which contains 80 common object classes. CERBERUS currently runs inference only;
the COCO images, labels, and a custom training script are not included in this
repository.

To train a custom YOLO model, organize the dataset in this format:

```text
dataset/
	images/
		train/
		val/
	labels/
		train/
		val/
	data.yaml
```

Each image must have a matching YOLO label file containing one object per line:

```text
class_id x_center y_center width height
```

The coordinates must be normalized to values from `0` to `1`. A minimal
`data.yaml` example is:

```yaml
path: ./dataset
train: images/train
val: images/val
names:
	0: person
	1: bicycle
	2: car
```

Start custom training with:

```powershell
yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=50 imgsz=640
```

After training, replace `yolov8n.pt` with the generated
`runs/detect/train/weights/best.pt` file, or update the model path in the Python
scripts.

## Requirements

- Python 3.9 or newer
- Windows, macOS, or Linux
- Webcam for the live detection scripts
- Internet connection to download the YOLO model weights on first run

## Setup

Open PowerShell in the project folder and create/activate a virtual environment:

```powershell
cd D:\Projects\CERBERUS
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install ultralytics opencv-python numpy
```

If the project is already using the included virtual environment, activate it with:

```powershell
cd D:\Projects\CERBERUS
.\venv\Scripts\Activate.ps1
```

## Run the project

### 1) Verify installation

```powershell
python test_install.py
```

This prints the versions of OpenCV, NumPy, and Ultralytics.

### 2) Run object detection on an image

```powershell
python detect_Image.py
```

or

```powershell
python Visual_detection.py
```

These scripts use the image file `cycle.jpg` in the project folder.

### 3) Run live webcam detection

```powershell
python live_detection.py
```

or

```powershell
python live_position.py
```

The webcam window will open. Press `q` to quit.

## Notes

- The first run may take a little time because YOLO downloads the model file if it is not already present.
- If your webcam is not detected, make sure another application is not using it.
- If you get a camera permission error, allow camera access in your OS settings.
- The model file `yolov8n.pt` should remain in the project folder.

## Useful troubleshooting

### Module not found

If Python says a module is missing, reinstall dependencies inside the active virtual environment:

```powershell
pip install ultralytics opencv-python numpy
```

### Camera not opening

Try checking the camera in another app. If the device is blocked or occupied, close other apps using the webcam and rerun the script.

### YOLO model download fails

Make sure your machine has internet access and the file `yolov8n.pt` is available in the project folder. You can also download it manually from the Ultralytics model repository if needed.

## Quick start summary

```powershell
cd D:\Projects\CERBERUS
.\venv\Scripts\Activate.ps1
python live_position.py
```

This is the fastest way to start the main real-time detection workflow.
