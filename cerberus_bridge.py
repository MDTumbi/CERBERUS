import sys
import time
import cv2
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

client = RemoteAPIClient()
sim = client.require('sim')
print('Connected to CoppeliaSim')

robot = sim.getObject('/PioneerP3DX')
motor_left = sim.getObject('/PioneerP3DX/leftMotor')
motor_right = sim.getObject('/PioneerP3DX/rightMotor')
cam = sim.getObject('/PioneerP3DX/visionSensor')

usensors = []
for i in range(16):
    usensor = sim.getObject(f'/PioneerP3DX/visible/ultrasonicSensor[{i}]')
    usensors.append(usensor)

if sim.getSimulationState() == sim.simulation_stopped:
    sim.startSimulation()

cruise_speed = 3.0
v_left = 0.0
v_right = 0.0

while True:
    lin_vel, _ = sim.getObjectVelocity(robot)
    speed = float(np.linalg.norm(lin_vel))  # m/s

    min_dist = 999.0
    for sensors in usensors:
        res, dist, _, _, _ = sim.readProximitySensor(sensors)
        if res > 0 and dist < min_dist:
            min_dist = dist

    if speed > 0.05 and min_dist < 2.0:
        ttc = min_dist / speed
    else:
        ttc = 99.0


    img_buffer, res_x, res_y = sim.getVisionSensorCharImage(cam)
    frame = np.frombuffer(img_buffer, dtype=np.uint8).reshape((res_y, res_x, 3))
    frame = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 0)
    frame = cv2.resize(frame, (640, 480))

    cv2.putText(
        frame,
        f"Speed: {speed:.2f} m/s",
        (20, 49),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"Obstacle Distance: {min_dist:.2f} m",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"Time to Collision: {ttc:.2f} s",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 165, 255),
        2,  
    )

    cv2.imshow("C.E.R.B.E.R.U.S. Cockpit", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
       break
    elif key == ord('w'):  # Drive Forward
       v_left = cruise_speed
       v_right = cruise_speed
    elif key == ord('s'):  # Strong Reverse
       v_left = -cruise_speed
       v_right = -cruise_speed
    elif key == ord('a'):  # Steer Left
       v_left = cruise_speed * 0.2
       v_right = cruise_speed * 0.8
    elif key == ord('d'):  # Steer Right
       v_left = cruise_speed * 0.8
       v_right = cruise_speed * 0.2
    elif key == ord('x') or key == 32:  # Emergency Stop
        v_left = 0.0
        v_right = 0.0
    elif key == 255:  # 🛑 FAST DECELERATION (Stops immediately on release!)
        v_left = 0.0
        v_right = 0.0
    sim.setJointTargetVelocity(motor_left, v_left)
    sim.setJointTargetVelocity(motor_right, v_right)

sim.setJointTargetVelocity(motor_left, 0.0)
sim.setJointTargetVelocity(motor_right, 0.0)
cv2.destroyAllWindows()