"""Webots controller for the AutoParkingCar -- merged camera + motor controller.

Connects to the PC "brain" (main.py) over TCP. Depending on the devices present on
this Robot node it operates as:

  * B (both)  : streams the onboard camera AND drives the motors from the
                high-level commands the brain sends back on the same socket.
                This is the typical single-file setup -- one controller does
                detection feed + actuation.
  * M (motor) : motors only -- sends a 1-byte tick, receives a motion command.
  * C (camera): camera only -- streams frames (e.g. a separate overhead rig).

The brain replies with a high-level JSON motion command:
    {"mode": "TURN"|"DRIVE"|"STOP"|"PARKED", "pwm": <int>,
     "turn_target_deg": <float>, "heading_hold_deg": <float|null>,
     "leg": <int>, "done": <bool>}

``TURN`` rotates in place to ``turn_target_deg`` using the gyro; ``DRIVE``
drives forward at ``pwm`` while gyro-holding ``heading_hold_deg``. Forward PWM
is mapped to Webots wheel angular velocity (rad/s):
    velocity = sign(pwm) * (|pwm| / 255) * max_motor_velocity
Because the brain only ever sends forward |pwm| >= 100 while driving, the car is
guaranteed to actually move. Stop is pwm == 0 -> velocity 0. The ESP32 receiver
understands the same high-level protocol, so both actuators are interchangeable
from the brain's viewpoint.

Set AUTOPARK_ROLE to force a mode (B / M / C); otherwise it is auto-detected
from the devices found on the robot.
"""

import json
import math
import os
import socket
import struct
from controller import Node, Robot

import numpy as np


# --------------------------------------------------------------------------- #
# Configuration (env-overridable)
# --------------------------------------------------------------------------- #
HOST = os.environ.get("AUTOPARK_HOST", "127.0.0.1")
PORT = int(os.environ.get("AUTOPARK_PORT", "5005"))
FORCED_ROLE = os.environ.get("AUTOPARK_ROLE", "")   # "B" / "M" / "C" or "" to auto-detect

# For role B/C: optional image orientation fixes (overhead cams are often rotated).
ROTATE = int(os.environ.get("AUTOPARK_ROTATE", "0"))   # 0 / 90 / 180 / 270
FLIP_H = os.environ.get("AUTOPARK_FLIP_H", "") in ("1", "true", "yes")
FLIP_V = os.environ.get("AUTOPARK_FLIP_V", "") in ("1", "true", "yes")

# PWM contract -- must match config.py on the PC side.
PWM_MIN = 100
PWM_MAX = 255
FALLBACK_MAX_VEL = 6.283  # rad/s, used only if Webots reports no finite max velocity

LEFT_MOTOR_NAME = "motor_l"
RIGHT_MOTOR_NAME = "motor_r"

# --- Gyro-based in-place turning / straight hold (rotation is OFF-LOADED here) ---
# The brain sends an absolute target heading (deg, image-frame). This controller
# uses the robot's InertialUnit (gyro) to rotate IN PLACE to that heading and to
# hold heading while driving straight. Calibrate GYRO_SIGN / GYRO_OFFSET_DEG so the
# gyro's +yaw matches the brain's +heading convention. If no InertialUnit is found,
# a wheel-velocity integration fallback is used (add an InertialUnit for accuracy).
GYRO_SIGN = float(os.environ.get("AUTOPARK_GYRO_SIGN", "1"))
GYRO_OFFSET_DEG = float(os.environ.get("AUTOPARK_GYRO_OFFSET_DEG", "0"))
TURN_DONE_TOL_DEG = 4.0          # stop the in-place turn within this tolerance
TURN_MIN_VEL_FRAC = 0.18         # min turn speed (frac of max_motor_vel) so it actually turns
TURN_GAIN_VEL_FRAC = 1.6         # extra turn speed per rad of remaining error
CORR_GAIN_VEL = 1.2             # gyro straight-hold correction gain
WHEELBASE_FRAC = 0.5            # fallback heading-integration gain (no IMU only)


# --------------------------------------------------------------------------- #
# PWM -> Webots motor velocity
# --------------------------------------------------------------------------- #
def pwm_to_velocity(pwm, max_motor_vel):
    """Map a signed PWM command onto a wheel angular velocity (rad/s).

    This is the single place where the abstract PWM value becomes something the
    simulator (or, on the ESP32, analogWrite) understands.
    """
    pwm = int(pwm)
    mag = abs(pwm)
    if mag <= 0:
        return 0.0
    mag = min(max(mag, PWM_MIN), PWM_MAX)        # honour the >=100 moving floor
    return math.copysign((mag / 255.0) * max_motor_vel, pwm)


def _transform(frame: np.ndarray) -> np.ndarray:
    out = frame
    if ROTATE == 90:
        out = np.rot90(out, 1)
    elif ROTATE == 180:
        out = np.rot90(out, 2)
    elif ROTATE == 270:
        out = np.rot90(out, 3)
    if FLIP_H and FLIP_V:
        out = np.flip(out, (0, 1))
    elif FLIP_H:
        out = np.flip(out, 1)
    elif FLIP_V:
        out = np.flip(out, 0)
    return np.ascontiguousarray(out, dtype=np.uint8)


# --------------------------------------------------------------------------- #
# Webots device setup
# --------------------------------------------------------------------------- #
robot = Robot()
timestep = int(robot.getBasicTimeStep())
robot_name = robot.getName()

camera = None
rotational_motors = []
device_names = []

for i in range(robot.getNumberOfDevices()):
    dev = robot.getDeviceByIndex(i)
    device_names.append(dev.getName())
    ntype = dev.getNodeType()
    if camera is None and ntype == Node.CAMERA:
        camera = dev
    elif hasattr(Node, "ROTATIONAL_MOTOR") and ntype == Node.ROTATIONAL_MOTOR:
        rotational_motors.append(dev)

print(f"[{robot_name}] Devices: {device_names}", flush=True)

if camera is not None:
    camera.enable(timestep)
    print(f"[{robot_name}] Camera '{camera.getName()}' enabled "
          f"({camera.getWidth()}x{camera.getHeight()})", flush=True)

left_motor = None
right_motor = None
if LEFT_MOTOR_NAME in device_names and RIGHT_MOTOR_NAME in device_names:
    left_motor = robot.getDevice(LEFT_MOTOR_NAME)
    right_motor = robot.getDevice(RIGHT_MOTOR_NAME)
elif len(rotational_motors) >= 2:
    left_motor, right_motor = rotational_motors[0], rotational_motors[1]
    print(f"[{robot_name}] '{LEFT_MOTOR_NAME}'/'{RIGHT_MOTOR_NAME}' not found; "
          f"auto-selected '{left_motor.getName()}' & '{right_motor.getName()}'.", flush=True)

max_motor_vel = FALLBACK_MAX_VEL
if left_motor is not None and right_motor is not None:
    left_motor.setPosition(float("inf"))
    right_motor.setPosition(float("inf"))
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    mv = min(left_motor.getMaxVelocity(), right_motor.getMaxVelocity())
    if math.isfinite(mv) and mv > 0.0:
        max_motor_vel = mv
    print(f"[{robot_name}] Motors ready (max_vel={max_motor_vel:.2f} rad/s, "
          f"PWM {PWM_MIN}..{PWM_MAX} -> vel {pwm_to_velocity(PWM_MIN, max_motor_vel):.2f}.."
          f"{pwm_to_velocity(PWM_MAX, max_motor_vel):.2f} rad/s).", flush=True)
elif camera is None:
    print(f"[{robot_name}] WARNING: no motors and no camera found!", flush=True)


def set_motors(l_vel, r_vel):
    global _last_l, _last_r
    _last_l, _last_r = l_vel, r_vel
    if left_motor is not None and right_motor is not None:
        left_motor.setVelocity(l_vel)
        right_motor.setVelocity(r_vel)


# --------------------------------------------------------------------------- #
# Gyro (InertialUnit) heading + off-loaded rotation / straight-hold
# --------------------------------------------------------------------------- #
imu = None
for i in range(robot.getNumberOfDevices()):
    d = robot.getDeviceByIndex(i)
    if d.getNodeType() == getattr(Node, "INERTIAL_UNIT", -1):
        imu = d
if imu is not None:
    imu.enable(timestep)
    print(f"[{robot_name}] InertialUnit '{imu.getName()}' enabled (gyro heading).", flush=True)
else:
    print(f"[{robot_name}] No InertialUnit found -- falling back to wheel-velocity "
          f"heading estimate (add an InertialUnit node for true gyro turns).", flush=True)

_fb_yaw = 0.0        # fallback heading estimate (rad)
_last_l = 0.0
_last_r = 0.0


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def current_heading_rad():
    """Robot heading in radians, mapped into the brain's image-frame convention."""
    if imu is not None:
        _, _, y = imu.getRollPitchYaw()
        return GYRO_SIGN * y + math.radians(GYRO_OFFSET_DEG)
    return _fb_yaw


def _clamp_vel(v):
    return max(-max_motor_vel, min(max_motor_vel, v))


def do_turn(target_rad):
    """Rotate IN PLACE to ``target_rad`` using the gyro (closed loop). Stops at tol."""
    cur = current_heading_rad()
    err = _wrap(target_rad - cur)
    if abs(err) <= math.radians(TURN_DONE_TOL_DEG):
        set_motors(0.0, 0.0)
        return
    d = 1 if err > 0 else -1
    mag = min(max(TURN_MIN_VEL_FRAC * max_motor_vel + TURN_GAIN_VEL_FRAC * max_motor_vel * abs(err),
                  TURN_MIN_VEL_FRAC * max_motor_vel), max_motor_vel)
    set_motors(d * mag, -d * mag)


def do_drive(pwm, hold_deg):
    """Drive straight forward at ``pwm`` (both wheels), gyro-holding ``hold_deg`` if given."""
    lv = pwm_to_velocity(pwm, max_motor_vel)
    rv = pwm_to_velocity(pwm, max_motor_vel)
    if hold_deg is not None:
        cur = current_heading_rad()
        err = _wrap(math.radians(float(hold_deg)) - cur)
        corr = max(-TURN_MIN_VEL_FRAC * max_motor_vel,
                   min(TURN_MIN_VEL_FRAC * max_motor_vel, CORR_GAIN_VEL * err))
        lv = _clamp_vel(lv + corr)
        rv = _clamp_vel(rv - corr)
    set_motors(lv, rv)


def apply_command(reply):
    """Turn the brain's high-level command into motor velocities (via the gyro)."""
    global _fb_yaw
    mode = reply.get("mode", "STOP")
    if mode == "TURN":
        do_turn(math.radians(float(reply.get("turn_target_deg", 0.0))))
    elif mode == "DRIVE":
        do_drive(float(reply.get("pwm", 0)), reply.get("heading_hold_deg"))
    else:  # STOP / PARKED / unknown
        set_motors(0.0, 0.0)
    # fallback heading integration (only meaningful without a real IMU)
    if imu is None:
        _fb_yaw += (_last_r - _last_l) * (timestep / 1000.0) * WHEELBASE_FRAC


def recv_line(sock, rx_buf):
    while True:
        nl = rx_buf.find(b"\n")
        if nl != -1:
            line = bytes(rx_buf[:nl]).decode("utf-8")
            del rx_buf[: nl + 1]
            return line
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("Server closed connection")
        rx_buf.extend(chunk)


# --------------------------------------------------------------------------- #
# Resolve role: B (both) if camera+motors, else M or C
# --------------------------------------------------------------------------- #
has_cam = camera is not None
has_mot = left_motor is not None and right_motor is not None

if FORCED_ROLE:
    ROLE = FORCED_ROLE.encode()
elif has_cam and has_mot:
    ROLE = b"B"
elif has_mot:
    ROLE = b"M"
elif has_cam:
    ROLE = b"C"
else:
    ROLE = b"?"

if ROLE == b"?":
    print(f"[{robot_name}] ERROR: no camera and no motors -- nothing to do.", flush=True)
    while robot.step(timestep) != -1:
        pass
    raise SystemExit(1)

print(f"[{robot_name}] Role = {ROLE.decode()} "
      f"(camera={'Y' if has_cam else 'N'}, motors={'Y' if has_mot else 'N'})", flush=True)

# Pre-allocate the camera scratch buffer for streaming roles.
cam_w = cam_h = 0
bgr_buf = None
if ROLE in (b"B", b"C") and camera is not None:
    cam_w = camera.getWidth()
    cam_h = camera.getHeight()
    bgr_buf = np.empty((cam_h, cam_w, 3), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main():
    sock = None
    rx_buf = bytearray()
    last_err = None

    while robot.step(timestep) != -1:
        if sock is None:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(0.5)
                s.connect((HOST, PORT))
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.sendall(ROLE)
                s.settimeout(3.0)
                sock = s
                rx_buf.clear()
                last_err = None
                print(f"[{robot_name}] Connected to {HOST}:{PORT} (role={ROLE.decode()})", flush=True)
            except OSError as exc:
                err = str(exc)
                if err != last_err:
                    print(f"[{robot_name}] Waiting for brain ({err})...", flush=True)
                    last_err = err
                set_motors(0.0, 0.0)
                continue

        try:
            if ROLE in (b"B", b"C"):
                # --- streaming mode: send a frame, read the reply ---
                raw = camera.getImage() if camera is not None else None
                if raw is None:
                    frame = np.zeros((cam_h, cam_w, 3), dtype=np.uint8)
                else:
                    bgra = np.frombuffer(raw, dtype=np.uint8).reshape((cam_h, cam_w, 4))
                    frame = _transform(bgra[:, :, :3])
                oh, ow = frame.shape[:2]
                header = struct.pack(">III", frame.nbytes, ow, oh)
                sock.sendall(header)
                sock.sendall(np.ndarray.tobytes(frame))

                if ROLE == b"C":
                    sock.recv(4096)  # consume the ack line from the brain
                else:  # ROLE == b"B": brain replies with a high-level command
                    reply = json.loads(recv_line(sock, rx_buf))
                    apply_command(reply)
            else:
                # --- motor-only mode (role M): ask for the next command ---
                sock.sendall(b"G")
                reply = json.loads(recv_line(sock, rx_buf))
                apply_command(reply)
        except (OSError, ConnectionError, KeyError, json.JSONDecodeError) as exc:
            print(f"[{robot_name}] Connection lost ({exc}); retrying...", flush=True)
            try:
                sock.close()
            except OSError:
                pass
            sock = None
            rx_buf.clear()
            set_motors(0.0, 0.0)


if __name__ == "__main__":
    main()
