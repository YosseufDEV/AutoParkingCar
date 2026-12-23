import json
import socket
import struct
import numpy as np
from controller import Node, Robot


robot = Robot()
timestep = int(robot.getBasicTimeStep())
robot_name = robot.getName()

camera = None
rotational_motors = []
device_names = []

for i in range(robot.getNumberOfDevices()):
    dev = robot.getDeviceByIndex(i)
    device_names.append(dev.getName())
    if camera is None and dev.getNodeType() == Node.CAMERA:
        camera = dev
    elif hasattr(Node, "ROTATIONAL_MOTOR") and dev.getNodeType() == Node.ROTATIONAL_MOTOR:
        rotational_motors.append(dev)

print(f"[{robot_name}] Devices found: {device_names}", flush=True)

if camera is not None:
    camera.enable(timestep)
    print(
        f"[{robot_name}] Camera '{camera.getName()}' enabled ({camera.getWidth()}x{camera.getHeight()})",
        flush=True,
    )

LEFT_MOTOR_NAME = "motor_l"
RIGHT_MOTOR_NAME = "motor_r"
left_motor = None
right_motor = None

if LEFT_MOTOR_NAME in device_names and RIGHT_MOTOR_NAME in device_names:
    left_motor = robot.getDevice(LEFT_MOTOR_NAME)
    right_motor = robot.getDevice(RIGHT_MOTOR_NAME)
elif len(rotational_motors) >= 2:
    left_motor, right_motor = rotational_motors[0], rotational_motors[1]
    print(
        f"[{robot_name}] '{LEFT_MOTOR_NAME}'/'{RIGHT_MOTOR_NAME}' not found; "
        f"auto-selected '{left_motor.getName()}' & '{right_motor.getName()}'.",
        flush=True,
    )

max_motor_vel = float("inf")
if left_motor is not None and right_motor is not None:
    left_motor.setPosition(float("inf"))
    right_motor.setPosition(float("inf"))
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    max_motor_vel = min(left_motor.getMaxVelocity(), right_motor.getMaxVelocity())
    print(
        f"[{robot_name}] Motors '{left_motor.getName()}' & '{right_motor.getName()}' ready "
        f"(max_vel={max_motor_vel:.2f} rad/s).",
        flush=True,
    )
elif camera is None:
    print(f"[{robot_name}] WARNING: No motors found on this robot!", flush=True)


def set_motors_speed(speed_left: float, speed_right: float):
    """Steers the vehicle inside Webots using curvature-preserving wheel speeds (rad/s)."""
    if left_motor is not None and right_motor is not None:
        wl = float(speed_left)
        wr = float(speed_right)
        peak = max(abs(wl), abs(wr))
        if peak > max_motor_vel > 0.0:
            scale = max_motor_vel / peak
            wl *= scale
            wr *= scale
        left_motor.setVelocity(wl)
        right_motor.setVelocity(wr)


def recv_line(sock: socket.socket, rx_buf: bytearray) -> str:
    while True:
        nl = rx_buf.find(b"\n")
        if nl != -1:
            line = bytes(rx_buf[:nl]).decode("utf-8")
            del rx_buf[: nl + 1]
            return line
        chunk = sock.recv(1024)
        if not chunk:
            raise ConnectionError("Server closed connection")
        rx_buf.extend(chunk)


def main():
    host, port = "127.0.0.1", 5005
    sock = None
    rx_buf = bytearray()
    last_err = None

    if camera is not None and left_motor is not None:
        role = b"B"
    elif camera is not None:
        role = b"C"
    else:
        role = b"M"

    width = camera.getWidth() if camera is not None else 0
    height = camera.getHeight() if camera is not None else 0
    bgr_buf = np.empty((height, width, 3), dtype=np.uint8) if camera is not None else None
    header = struct.pack(">III", bgr_buf.nbytes, width, height) if bgr_buf is not None else b""

    while robot.step(timestep) != -1:
        if sock is None:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(0.5)
                s.connect((host, port))
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.sendall(role)
                s.settimeout(3.0)
                sock = s
                rx_buf.clear()
                last_err = None
                print(f"[{robot_name}] Connected to {host}:{port} (role={role.decode()})", flush=True)
            except OSError as exc:
                err_str = str(exc)
                if err_str != last_err:
                    print(f"[{robot_name}] Waiting for external vision ({err_str})...", flush=True)
                    last_err = err_str
                set_motors_speed(0.0, 0.0)
                continue

        try:
            if camera is not None:
                raw_image = camera.getImage()
                if raw_image is None:
                    continue

                bgra = np.frombuffer(raw_image, dtype=np.uint8).reshape((height, width, 4))
                bgr_buf[:] = bgra[:, :, :3]

                sock.sendall(header)
                sock.sendall(memoryview(bgr_buf))
            else:
                sock.sendall(b"G")

            reply = json.loads(recv_line(sock, rx_buf))
            set_motors_speed(reply["speed_left"], reply["speed_right"])

        except (OSError, ConnectionError, KeyError, json.JSONDecodeError) as exc:
            print(f"[{robot_name}] Connection lost ({exc}), retrying...", flush=True)
            sock.close()
            sock = None
            rx_buf.clear()
            set_motors_speed(0.0, 0.0)


if __name__ == "__main__":
    main()