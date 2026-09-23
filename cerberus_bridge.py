import sys
import time
import cv2
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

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

print('C.E.R.B.E.R.U.S. Active. W/S: Gas/Reverse, A/D: Steering Wheel, X/Space: Brake, Q: Quit')

# 5. MAIN REAL-TIME CONTROL LOOP
while True:
  current_time = time.time()

  # A. READ VELOCITY & FRONT CONE SENSORS (Indices 2, 3, 4, 5 for speed)
  lin_vel, _ = sim.getObjectVelocity(robot)
  speed = float(np.linalg.norm(lin_vel))

  min_dist = 999.0
  for idx in [2, 3, 4, 5]:
    res, dist, _, _, _ = sim.readProximitySensor(usensors[idx])
    if res > 0 and dist < min_dist:
      min_dist = dist

  if speed > 0.05 and min_dist < 2.0:
    ttc = min_dist / speed
  else:
    ttc = 99.0

  # B. CAPTURE CAMERA FRAME
  img_buffer, res_x, res_y = sim.getVisionSensorCharImage(cam)
  frame = np.frombuffer(img_buffer, dtype=np.uint8).reshape((res_y, res_x, 3))
  frame = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 0)
  frame = cv2.resize(frame, (640, 480))

  # C. DETERMINE SAFETY STATUS
  if min_dist < emergency_threshold:
    status_text = 'EMERGENCY BRAKE ACTIVE!'
    status_color = (0, 0, 255)  # Bright Red
  elif ttc < 2.0 or min_dist < warning_threshold:
    status_text = 'COLLISION WARNING!'
    status_color = (0, 165, 255)  # Orange
  else:
    status_text = 'PATH CLEAR'
    status_color = (0, 255, 0)  # Green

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
      f'Obstacle Distance: {min_dist:.2f} m',
      (20, 80),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.7,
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
    # If already moving with W or S, keep momentum alive through the turn!
    if throttle != 0.0:
      last_throttle_time = current_time
  elif key == ord('d'):  # Steering Wheel Right (DOES NOT move car by itself!)
    steer = 0.5
    last_steer_time = current_time
    # If already moving with W or S, keep momentum alive through the turn!
    if throttle != 0.0:
      last_throttle_time = current_time
  elif key == ord('x') or key == 32:  # Brake / Stop & Center
    throttle = 0.0
    steer = 0.0
    last_throttle_time = 0
    last_steer_time = 0

  # G. AUTO-RELEASE TIMEOUTS
  # If W or S is released, car stops
  if current_time - last_throttle_time > 0.4:
    throttle = 0.0

  # If A or D is released, wheel self-centers
  if current_time - last_steer_time > 0.4:
    steer = 0.0

  # H. REAL-CAR DIFFERENTIAL KINEMATICS
  # If throttle == 0 (no W or S), CAR DOES NOT MOVE!
  if throttle == 0.0:
    v_left = 0.0
    v_right = 0.0
  elif steer < 0:  # Steering Left while moving (W+A or S+A)
    v_left = throttle * (1.0 + steer)   # Inner wheel slows down
    v_right = throttle                  # Outer wheel drives
  elif steer > 0:  # Steering Right while moving (W+D or S+D)
    v_left = throttle                   # Outer wheel drives
    v_right = throttle * (1.0 - steer)  # Inner wheel slows down
  else:  # Driving Straight (W or S alone)
    v_left = throttle
    v_right = throttle

  # I. 🛑 ACTIVE COLLISION AVOIDANCE OVERRIDE
  if min_dist < emergency_threshold:
    # Only block forward motion! Reverse (S / S+A / S+D) is always allowed!
    if v_left > 0 or v_right > 0:
      v_left = 0.0
      v_right = 0.0

  # J. SEND TO MOTORS (Only over network when speed changes)
  if v_left != prev_v_left or v_right != prev_v_right:
    sim.setJointTargetVelocity(motor_left, v_left)
    sim.setJointTargetVelocity(motor_right, v_right)
    prev_v_left = v_left
    prev_v_right = v_right

# 6. SHUTDOWN CLEANUP
sim.setJointTargetVelocity(motor_left, 0.0)
sim.setJointTargetVelocity(motor_right, 0.0)
cv2.destroyAllWindows()