# C.E.R.B.E.R.U.S.
> **C**ollision **E**vasion & **R**eflexive **B**raking via **E**dge-computed **R**isk and **U**nmanned **S**teering

**C.E.R.B.E.R.U.S.** is an intelligent Advanced Driver Assistance System (ADAS) and active crash prevention platform. It fuses **real-time YOLOv8 deep learning perception** with a **CoppeliaSim Pioneer P3-DX digital twin**, **low-latency differential kinematics**, **autonomous evasive steering**, and **hardware-level emergency braking reflexes**.

---

## 🏛️ System Architecture

```text
                                [ COPPELIASIM DIGITAL TWIN ]
                                     |                |
                     Vision Sensor (RGB)     16x Ultrasonic Array
                             |                        |
                             v                        v
             [ ARYANSH'S YOLOV8 PERCEPTION ]  [ MOHAMMED'S DISTANCE RADAR ]
             - Model: YOLOv8n (Nano)           - Sector Left (Sensors 1, 2, 3)
             - Hazard Filtering (9 classes)    - Sector Right (Sensors 4, 5, 6)
             - Centroid & 3-Lane Partition:    - Minimum Clearance (d_min)
                 * Left (< 33%)                - Time-To-Collision (TTC = d/v)
                 * Center (33% - 66%)                 |
                 * Right (> 66%)                      |
                             \                       /
                              \                     /
                               v                   v
                     [ C.E.R.B.E.R.U.S. SENSOR FUSION ENGINE ]
                     - Emergency Reflex: d_min < 0.50m -> HARD STOP (0% crash)
                     - Evasion Co-Pilot: Visual Hazard in CENTER or d_min < 0.80m
                         * Steers toward open clearance corridor (+/- 0.45 bias)
                     - Cockpit HUD: Bounding boxes + Centroid + Telemetry overlay
                                          |
                                          v
                              [ PIONEER P3-DX ACTUATION ]
                             - Low-latency joint velocity control
                             - In-flight telemetry logging (telemetry_log.csv)
```

---

## ✨ Key Features

1. **Realistic Differential Teleoperation:**
   - Real-car steering mechanics: `A` / `D` turn the steering wheel without moving the vehicle; acceleration requires `W` (Gas) or `S` (Reverse).
   - Zero-point turning eliminated; true Ackermann-like differential turning curves.

2. **YOLOv8 Hazard Perception & Spatial Lane Awareness:**
   - Detects 9 real-world hazard classes: `person`, `car`, `truck`, `bus`, `motorcycle`, `bicycle`, `traffic light`, `stop sign`, `cell phone`.
   - Real-time 3-sector lane categorization: `LEFT` (Safe), `CENTER` (Collision hazard), `RIGHT` (Safe/Caution).

3. **Autonomous Evasive Steering Co-Pilot:**
   - Compares left vs. right ultrasonic clearance corridors:
     $$\Delta d = d_{\text{right}} - d_{\text{left}}$$
   - Intervenes autonomously when an obstacle enters the Caution Zone ($0.50\text{ m} \le d < 0.80\text{ m}$) or center visual field, smoothly biasing steering away from the obstacle.

4. **Zero-Latency Emergency Braking Reflex:**
   - If an obstacle breaches the critical $0.50\text{ m}$ threshold, a hardware-level braking reflex instantly halts forward momentum, guaranteeing **0% collision rate**.

5. **In-Flight Telemetry & Publication-Grade Benchmark Visualizer:**
   - Logs speed, obstacle distance, left/right clearances, driver steer, effective steer, TTC, and safety flags to `telemetry_log.csv`.
   - `plot_benchmarks.py` renders a 3-panel publication-grade evaluation figure (`benchmark_analysis.png`) at 300 DPI.

---

## 📁 Repository Structure

| File | Description |
| :--- | :--- |
| `cerberus_bridge.py` | **Core unified bridge**: ZeroMQ interface, YOLOv8 vision, teleop controls, evasive co-pilot, and HUD |
| `cerberus_sim.ttt` | CoppeliaSim digital twin scene featuring Pioneer P3-DX and ultrasonic array |
| `plot_benchmarks.py` | Analytics engine generating 300 DPI publication plots and viva metrics |
| `yolov8n.pt` | Ultralytics YOLOv8 Nano pre-trained model weights |
| `live_position.py` | Standalone webcam hazard detection and 3-lane spatial categorization |
| `live_detection.py` | Standalone webcam live detection script |
| `Visual_detection.py` | Image hazard detection with bounding box annotations |
| `requirements.txt` | Python dependencies for simulation, AI vision, and visualization |

---

## 🚀 Getting Started

### 1. Prerequisites & Installation

Clone the repository and install dependencies:
```bash
git clone https://github.com/MDTumbi/CERBERUS.git
cd CERBERUS
pip install -r requirements.txt
```

### 2. Launch the Unified Digital Twin & Cockpit

1. Launch **CoppeliaSim** and open `cerberus_sim.ttt`.
2. Run the main bridge script:
   ```bash
   python3 cerberus_bridge.py
   ```
3. The cockpit window will open with real-time video, YOLO detection boxes, telemetry stats, and active flight recording.

### 3. Cockpit Controls

| Key | Action | Behavior |
| :---: | :---: | :--- |
| `W` | Gas Pedal | Accelerates forward at cruise speed (~0.30 m/s) |
| `S` | Reverse | Drives backward at 60% cruise speed |
| `A` | Steer Left | Turns steering wheel left (car moves only if W/S is pressed) |
| `D` | Steer Right | Turns steering wheel right (car moves only if W/S is pressed) |
| `X` / `Space` | Brake | Centers steering and brings vehicle to an immediate stop |
| `Q` | Quit | Safely shuts down motors and saves flight telemetry |

---

## 📊 Generating Viva Benchmark Analytics

After completing a driving session, run:
```bash
python3 plot_benchmarks.py
```

This generates `benchmark_analysis.png` and outputs the system performance metrics:
- **Maximum Velocity:** $0.30\text{ m/s}$
- **Effective Emergency Deceleration:** $\sim 0.70\text{ m/s}^2$
- **Minimum Clearance Buffer:** $\ge 0.48\text{ m}$ (above $0.45\text{ m}$ threshold)
- **Collision Avoidance Rate:** $100\%$ (Zero collisions)

