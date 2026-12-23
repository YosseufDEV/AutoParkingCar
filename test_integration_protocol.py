"""End-to-end protocol test: net_server <-> planner/movement_controller.

Uses a stub "brain" (no vision module required) that injects a fake car+spot on the
first camera frame, then drives the checkpoint controller. We start the real TCP
server and connect two clients:

  * role C : streams one frame, expects an ack line back.
  * role M : ticks with 'G', parses the high-level command JSON (mode/pwm/...),
             asserts forward pwm >= 100 while DRIVING, and that the car eventually
             reaches "PARKED".

Also exercises role B (one client does both) on a second connection.
"""

import json
import math
import socket
import struct
import sys
import threading
import time

import numpy as np

import config
from net_server import SharedState, start_server
from planner import ParkingPlanner, wrap_angle
from movement_controller import MovementController, Command


class FakeCar:
    def __init__(self, x, y, h, ppm=700.0):
        self.ground_center = np.array([x, y], dtype=np.float64)
        self.heading_rad = h
        self.px_per_m = ppm
        self.marker_center = self.ground_center.copy()
        self.corners = None
        self.footprint_pts = None
        self.radius_px = 18.0
        self.marker_id = 0


class FakeSpot:
    def __init__(self, cx, cy):
        self.center = np.array([cx, cy], dtype=np.float64)
        self.aspect = 1.0
        self.angle_rad = 0.0
        self.rect = ((cx, cy), (100, 100), 0)
        self.contour = np.array([[[0, 0]]], dtype=np.int32)


class StubBrain:
    def __init__(self):
        self.controller = MovementController()
        self.planner = ParkingPlanner()
        self.plan = None
        self.car = None
        self.armed = False

    def arm(self, frame_bgr=None):
        """Set up a fresh car+spot+plan (called once per driving test)."""
        if frame_bgr is None:
            frame_bgr = make_frame()
        h, w = frame_bgr.shape[:2]
        # car facing right, lower-left; spot up-right -> L-path, 1 turn
        self.car = FakeCar(int(w * 0.33), int(h * 0.7), 0.0)
        self.spot = FakeSpot(int(w * 0.66), int(h * 0.3))
        self.plan = self.planner.plan(self.car, self.spot)
        self.controller.reset()
        self.armed = True

    def process_camera_frame(self, frame_bgr):
        if not self.armed:
            self.arm(frame_bgr)

    def control_step(self):
        if self.car is None or self.plan is None:
            return Command("STOP")
        cmd = self.controller.step(self.car, self.plan)
        # Simulate the robot executing the high-level command (advance the car pose).
        apply_robot(self.car, cmd)
        return cmd


def make_frame(h=480, w=640):
    return np.zeros((h, w, 3), dtype=np.uint8)


# Robot model used to advance the *simulated* car inside the stub brain, so the
# closed loop actually progresses and `done` gets reached (mirrors test_sim_movement).
FORWARD_GAIN = 0.05
ROBOT_TURN_TOL_DEG = 2.0
ROBOT_TURN_MAX_DEG = 8.0
ROBOT_HOLD_CORR_DEG = 3.0


def apply_robot(car, cmd):
    """Advance the simulated car the way the gyro-equipped robot would."""
    if cmd.mode == "TURN":
        target = math.radians(cmd.turn_target_deg)
        err = wrap_angle(target - car.heading_rad)
        if abs(err) > math.radians(ROBOT_TURN_TOL_DEG):
            step = math.copysign(min(abs(err), math.radians(ROBOT_TURN_MAX_DEG)), err)
            car.heading_rad += step
    elif cmd.mode == "DRIVE":
        if cmd.heading_hold_deg is not None:
            hold = math.radians(cmd.heading_hold_deg)
            herr = wrap_angle(hold - car.heading_rad)
            car.heading_rad += max(-math.radians(ROBOT_HOLD_CORR_DEG),
                                   min(math.radians(ROBOT_HOLD_CORR_DEG), 6.0 * herr))
        car.ground_center[0] += FORWARD_GAIN * cmd.pwm * math.cos(car.heading_rad)
        car.ground_center[1] += FORWARD_GAIN * cmd.pwm * math.sin(car.heading_rad)
    # STOP / PARKED: hold still


def send_frame(sock, frame):
    header = struct.pack(">III", frame.nbytes, frame.shape[1], frame.shape[0])
    sock.sendall(header)
    sock.sendall(np.ndarray.tobytes(frame))


def recv_line(sock, buf):
    while True:
        nl = buf.find(b"\n")
        if nl != -1:
            line = bytes(buf[:nl]).decode()
            del buf[: nl + 1]
            return line
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("closed")
        buf.extend(chunk)


def test_role_m(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect(("127.0.0.1", port))
    s.sendall(b"M")
    buf = bytearray()
    ticks = 0
    min_pwm = 999
    max_pwm = 0
    moving_ok = True
    contract_ok = True
    done = False
    last_state = ""
    while ticks < 2000:
        s.sendall(b"G")
        line = recv_line(s, buf)
        cmd = json.loads(line)
        required = {"mode", "pwm", "turn_target_deg", "heading_hold_deg", "leg", "done"}
        if (not required.issubset(cmd) or "pwm_left" in cmd or "pwm_right" in cmd
                or cmd.get("mode") not in {"TURN", "DRIVE", "STOP", "PARKED"}):
            contract_ok = False
        if cmd.get("mode") == "TURN" and not isinstance(cmd.get("turn_target_deg"), (int, float)):
            contract_ok = False
        if cmd.get("mode") == "DRIVE" and cmd.get("heading_hold_deg") is None:
            contract_ok = False
        # forward PWM must be >= PWM_MIN while driving; turning is internal to the robot
        if cmd["mode"] == "DRIVE":
            p = abs(int(cmd["pwm"]))
            min_pwm = min(min_pwm, p)
            max_pwm = max(max_pwm, p)
            if p < config.PWM_MIN:
                moving_ok = False
        last_state = cmd["mode"]
        if cmd.get("done"):
            done = True
            break
        ticks += 1
    s.close()
    ok = done and moving_ok and contract_ok and min_pwm >= config.PWM_MIN
    print(f"[role M] ticks={ticks} final_state={last_state} min|pwm|={min_pwm} "
          f"max|pwm|={max_pwm} moving_floor_ok={moving_ok} contract_ok={contract_ok} "
          f"done={done} -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_role_c(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect(("127.0.0.1", port))
    s.sendall(b"C")
    send_frame(s, make_frame())
    ack = s.recv(4096)
    s.close()
    ok = b'"ok"' in ack or b"ok" in ack
    print(f"[role C] ack received={ok} -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_role_b(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect(("127.0.0.1", port))
    s.sendall(b"B")
    buf = bytearray()
    ticks = 0
    done = False
    while ticks < 2000:
        send_frame(s, make_frame())
        line = recv_line(s, buf)
        cmd = json.loads(line)
        if cmd.get("done"):
            done = True
            break
        ticks += 1
    s.close()
    print(f"[role B] ticks={ticks} done={done} -> {'PASS' if done else 'FAIL'}")
    return done


def main():
    port = 5011
    state = SharedState()
    brain = StubBrain()
    start_server(state, brain, "127.0.0.1", port)
    time.sleep(0.3)

    results = []
    brain.arm()
    results.append(test_role_m(port))
    brain.arm()
    results.append(test_role_b(port))
    results.append(test_role_c(port))

    ok = all(results)
    print("\n" + ("INTEGRATION OK" if ok else "INTEGRATION FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
