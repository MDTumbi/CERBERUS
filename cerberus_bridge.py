import csv
import os
import sys
import time
import cv2
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

try:
  from ultralytics import YOLO
  YOLO_AVAILABLE = True
except ImportError:
  YOLO_AVAILABLE = False
  print('Warning: ultralytics is not installed. Running without AI vision.')

# 1. INITIALIZE ZERO-MQ CLIENT
client = RemoteAPIClient()
sim = client.require('sim')
print('Connected to CoppeliaSim')

# 2. FETCH ROBOT HARDWARE HANDLES
robot = sim.getObject('/PioneerP3DX')
motor_left = sim.getObject('/PioneerP3DX/leftMotor')
motor_right = sim.getObject('/PioneerP3DX/rightMotor')
cam = sim.getObject('/PioneerP3DX/visionSensor')

usensors = []
for i in range(16):
  usensor = sim.getObject(f'/PioneerP3DX/visible/ultrasonicSensor[{i}]')
  usensors.append(usensor)

# 2B. LOAD ARYANSH'S YOLOV8 MODEL & HAZARD DEFINITIONS
yolo_model = None
if YOLO_AVAILABLE and os.path.exists('yolov8n.pt'):
  try:
    yolo_model = YOLO('yolov8n.pt')
    print("Aryansh's YOLOv8 AI Vision successfully loaded into Cockpit!")
  except Exception as e:
    print(f'Failed to load YOLO model: {e}')

hazards = [
    'person',
    'car',
    'truck',
    'bus',
    'motorcycle',
    'bicycle',
    'traffic light',
    'stop sign',
    'cell phone',
]
minimum_confidence = 0.45

# 3. AUTO-START SIMULATION IF STOPPED
if sim.getSimulationState() == 0:
  sim.startSimulation()
  while sim.getSimulationState() == 0:
    time.sleep(0.05)

# Ensure motors are completely still at startup
sim.setJointTargetVelocity(motor_left, 0.0)
sim.setJointTargetVelocity(motor_right, 0.0)

# 4. VEHICLE CONTROL & KINEMATICS STATE
cruise_speed = 3.0          # Forward cruise speed (~0.3 m/s)
emergency_threshold = 0.50  # 50 cm critical safety perimeter
warning_threshold = 0.80    # 80 cm caution advisory perimeter

throttle = 0.0              # Longitudinal speed (Controlled ONLY by W / S)
steer = 0.0                 # Lateral steering bias (-0.5 Left, +0.5 Right)
v_left = 0.0
v_right = 0.0
prev_v_left = 0.0
prev_v_right = 0.0

last_throttle_time = 0
last_steer_time = 0

# 5. INITIALIZE TELEMETRY LOGGER (Flight Recorder)
telemetry_filename = 'telemetry_log.csv'
telemetry_file = open(telemetry_filename, mode='w', newline='')
telemetry_writer = csv.writer(telemetry_file)
telemetry_writer.writerow([
    'timestamp_sec',
    'speed_mps',
    'min_dist_m',
    'dist_left_m',
    'dist_right_m',
    'ttc_sec',
    'throttle',
    'driver_steer',
    'effective_steer',
    'status',
    'evasion_active',
    'brake_active',
])
start_time = time.time()

print('C.E.R.B.E.R.U.S. Bridge Active.')
print('Controls: W/S (Gas/Reverse), A/D (Steering Wheel), X/Space (Brake), Q (Quit)')
print(f'Telemetry recording active: {telemetry_filename}')

# 6. MAIN REAL-TIME CONTROL LOOP
while True:
  current_time = time.time()
  elapsed_sec = current_time - start_time

  # A. READ VELOCITY & SECTOR SENSORS (Left: 1,2,3; Right: 4,5,6)
  lin_vel, _ = sim.getObjectVelocity(robot)
  speed = float(np.linalg.norm(lin_vel))

  dist_left = 999.0
  dist_right = 999.0

  for idx in [1, 2, 3]:
    res, dist, _, _, _ = sim.readProximitySensor(usensors[idx])
    if res > 0 and dist < dist_left:
      dist_left = dist

  for idx in [4, 5, 6]:
    res, dist, _, _, _ = sim.readProximitySensor(usensors[idx])
    if res > 0 and dist < dist_right:
      dist_right = dist

  min_dist = min(dist_left, dist_right)

  if speed > 0.05 and min_dist < 2.0:
    ttc = min_dist / speed
  else:
    ttc = 99.0

  # B. CAPTURE CAMERA FRAME
  img_buffer, res_x, res_y = sim.getVisionSensorCharImage(cam)
  frame = np.frombuffer(img_buffer, dtype=np.uint8).reshape((res_y, res_x, 3))
  frame = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 0)
  frame = cv2.resize(frame, (640, 480))

  # B2. ARYANSH'S YOLO AI OBJECT DETECTION & SPATIAL POSITIONING
  visual_hazard_detected = False
  visual_hazard_pos = None

  if yolo_model is not None:
    results = yolo_model(frame, conf=minimum_confidence, verbose=False)
    result = results[0]
    image_width = frame.shape[1]

    if result.boxes is not None:
      for box in result.boxes:
        class_id = int(box.cls[0])
        object_name = yolo_model.names[class_id]
        confidence = float(box.conf[0])

        # Only process road hazards identified by Aryansh
        if object_name not in hazards:
          continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # Spatial road position (Aryansh's 3-sector lane logic)
        if center_x < image_width / 3:
          pos_label = 'LEFT'
          box_color = (0, 255, 0)      # Green (Safe advisory)
        elif center_x < 2 * image_width / 3:
          pos_label = 'CENTER'
          box_color = (0, 165, 255)    # Orange (Collision course)
          visual_hazard_detected = True
          visual_hazard_pos = 'CENTER'
        else:
          pos_label = 'RIGHT'
          box_color = (0, 0, 255)      # Red (Danger / Evasion side)

        # Draw Aryansh's Bounding Box & Centroid Circle
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
        cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)

        # Labeled tag above bounding box
        label_text = f'{object_name.upper()} {confidence:.2f} [{pos_label}]'
        cv2.putText(
            frame,
            label_text,
            (int(x1), max(25, int(y1) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2,
        )

  # C. DETERMINE SAFETY STATUS & AUTONOMOUS EVASION DECISION
  evasion_active = False
  evasion_steer_bias = 0.0
  brake_active = False
  evasion_label = ''

  if min_dist < emergency_threshold:
    status_text = 'EMERGENCY BRAKE ACTIVE!'
    status_color = (0, 0, 255)  # Bright Red
    brake_active = True
  elif ttc < 2.0 or min_dist < warning_threshold or visual_hazard_detected:
    status_text = 'COLLISION WARNING - EVADING!'
    status_color = (0, 165, 255)  # Orange
    evasion_active = True

    # Active Evasion: Steer toward open clearance side (Sensor Fusion: Ultrasonic + AI)
    if dist_left < dist_right or visual_hazard_pos == 'LEFT':
      evasion_steer_bias = 0.45   # Obstacle on Left -> Steer Right
      evasion_label = 'EVASION: STEER RIGHT >>'
    else:
      evasion_steer_bias = -0.45  # Obstacle on Right -> Steer Left
      evasion_label = '<< EVASION: STEER LEFT'
  else:
    status_text = 'PATH CLEAR'
    status_color = (0, 255, 0)    # Green

  # D. DRAW COCKPIT HUD
  cv2.putText(
      frame,
      f'Speed: {speed:.2f} m/s',
      (20, 40),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.7,
      (255, 255, 255),
      2,
  )
  cv2.putText(
      frame,
      f'Obstacle Dist: {min_dist:.2f} m (L:{dist_left:.2f} R:{dist_right:.2f})',
      (20, 80),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.65,
      (0, 255, 255),
      2,
  )
  cv2.putText(
      frame,
      f'Time to Collision: {ttc:.2f} s',
      (20, 120),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.7,
      (0, 165, 255),
      2,
  )
  cv2.putText(
      frame,
      status_text,
      (20, 160),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.8,
      status_color,
      2,
  )

  if evasion_active:
    cv2.putText(
        frame,
        evasion_label,
        (20, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 0),
        2,
    )

  # Telemetry Recording Dot
  cv2.circle(frame, (615, 25), 8, (0, 0, 255), -1)
  cv2.putText(
      frame,
      'REC',
      (570, 30),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.5,
      (0, 0, 255),
      2,
  )

  # E. RENDER WINDOW
  cv2.imshow('C.E.R.B.E.R.U.S. Cockpit', frame)

  # F. READ KEYBOARD INPUT (Real Car Teleop)
  key = cv2.waitKey(1) & 0xFF

  if key == ord('q'):
    break
  elif key == ord('w'):  # Gas Pedal (Forward)
    throttle = cruise_speed
    last_throttle_time = current_time
  elif key == ord('s'):  # Reverse Gear
    throttle = -cruise_speed * 0.6
    last_throttle_time = current_time
  elif key == ord('a'):  # Steering Wheel Left (DOES NOT move car by itself!)
    steer = -0.5
    last_steer_time = current_time
    if throttle != 0.0:
      last_throttle_time = current_time
  elif key == ord('d'):  # Steering Wheel Right (DOES NOT move car by itself!)
    steer = 0.5
    last_steer_time = current_time
    if throttle != 0.0:
      last_throttle_time = current_time
  elif key == ord('x') or key == 32:  # Brake / Stop & Center
    throttle = 0.0
    steer = 0.0
    last_throttle_time = 0
    last_steer_time = 0

  # G. AUTO-RELEASE TIMEOUTS
  if current_time - last_throttle_time > 0.4:
    throttle = 0.0

  if current_time - last_steer_time > 0.4:
    steer = 0.0

  # H. REAL-CAR DIFFERENTIAL KINEMATICS + EVASION BLEND
  effective_steer = steer
  if evasion_active and throttle > 0:
    effective_steer += evasion_steer_bias
    effective_steer = float(np.clip(effective_steer, -0.85, 0.85))

  if throttle == 0.0:
    v_left = 0.0
    v_right = 0.0
  elif effective_steer < 0:  # Steering Left while moving
    v_left = throttle * (1.0 + effective_steer)
    v_right = throttle
  elif effective_steer > 0:  # Steering Right while moving
    v_left = throttle
    v_right = throttle * (1.0 - effective_steer)
  else:  # Driving Straight
    v_left = throttle
    v_right = throttle

  # I. 🛑 ACTIVE COLLISION AVOIDANCE OVERRIDE
  if min_dist < emergency_threshold:
    if v_left > 0 or v_right > 0:
      v_left = 0.0
      v_right = 0.0
      brake_active = True

  # J. SEND TO MOTORS (Only when target velocity changes)
  if v_left != prev_v_left or v_right != prev_v_right:
    sim.setJointTargetVelocity(motor_left, v_left)
    sim.setJointTargetVelocity(motor_right, v_right)
    prev_v_left = v_left
    prev_v_right = v_right

  # K. RECORD TELEMETRY ROW
  telemetry_writer.writerow([
      f'{elapsed_sec:.3f}',
      f'{speed:.3f}',
      f'{min_dist:.3f}',
      f'{dist_left:.3f}',
      f'{dist_right:.3f}',
      f'{ttc:.2f}',
      f'{throttle:.2f}',
      f'{steer:.2f}',
      f'{effective_steer:.2f}',
      status_text,
      evasion_active,
      brake_active,
  ])

# 7. SHUTDOWN CLEANUP
sim.setJointTargetVelocity(motor_left, 0.0)
sim.setJointTargetVelocity(motor_right, 0.0)
telemetry_file.close()
cv2.destroyAllWindows()
print(f'Telemetry successfully saved to {telemetry_filename}')