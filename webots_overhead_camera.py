"""Webots controller for an overhead camera used as the detection source.

Place a Camera device high above the arena (parented to a stationary Robot node,
e.g. a "CameraRig"), give it controller "webots_overhead_camera", and it will
stream its frames to the PC brain as a **camera client (role C)**. The brain then
detects the car (ArUco) and the green spot from this view -- exactly like a phone
camera would.

If the image comes out rotated or mirrored relative to the arena, set
AUTOPARK_ROTATE (0/90/180/270) and/or AUTOPARK_FLIP_H / AUTOPARK_FLIP_V.
"""

import os
import socket
import struct

import numpy as np
from controller import Node, Robot

HOST = os.environ.get("AUTOPARK_HOST", "127.0.0.1")
PORT = int(os.environ.get("AUTOPARK_PORT", "5005"))
ROTATE = int(os.environ.get("AUTOPARK_ROTATE", "0"))
FLIP_H = os.environ.get("AUTOPARK_FLIP_H", "") in ("1", "true", "yes")
FLIP_V = os.environ.get("AUTOPARK_FLIP_V", "") in ("1", "true", "yes")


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


def main():
    robot = Robot()
    timestep = int(robot.getBasicTimeStep())

    cam = None
    for i in range(robot.getNumberOfDevices()):
        d = robot.getDeviceByIndex(i)
        if d.getNodeType() == Node.CAMERA:
            cam = d
            break
    if cam is None:
        print(f"[{robot.getName()}] ERROR: no Camera device found!", flush=True)
        while robot.step(timestep) != -1:
            pass
        return

    cam.enable(timestep)
    w, h = cam.getWidth(), cam.getHeight()
    print(f"[{robot.getName()}] Overhead camera {w}x{h} -> {HOST}:{PORT} (role=C)", flush=True)

    sock = None
    last_err = None
    while robot.step(timestep) != -1:
        if sock is None:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(0.5)
                s.connect((HOST, PORT))
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.sendall(b"C")
                s.settimeout(3.0)
                sock = s
                last_err = None
                print(f"[{robot.getName()}] Connected to brain.", flush=True)
            except OSError as exc:
                err = str(exc)
                if err != last_err:
                    print(f"[{robot.getName()}] Waiting for brain ({err})...", flush=True)
                    last_err = err
                continue

        raw = cam.getImage()
        if raw is None:
            continue
        bgra = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
        bgr = _transform(bgra[:, :, :3])
        oh, ow = bgr.shape[:2]
        try:
            header = struct.pack(">III", bgr.nbytes, ow, oh)
            sock.sendall(header)
            sock.sendall(np.ndarray.tobytes(bgr))
            sock.recv(4096)  # consume the ack line from the brain
        except OSError as exc:
            print(f"[{robot.getName()}] Brain link lost ({exc}); retrying...", flush=True)
            try:
                sock.close()
            except OSError:
                pass
            sock = None


if __name__ == "__main__":
    main()
