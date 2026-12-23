"""TCP server for the AutoParkingCar brain.

Roles
-----
* ``C``  camera / overhead view  -> streams BGR frames, gets an ``ok`` ack.
         (used by phone_camera.py or webots_overhead_camera.py)
* ``M``  motor / car            -> sends a 1-byte tick ``G`` each control step,
         gets back a high-level JSON motion command (``mode``, ``pwm``,
         ``turn_target_deg``, ``heading_hold_deg``, ``leg``, ``done``).
* ``B``  both                   -> streams frames AND gets the same high-level
         motion command back on the same socket (one-client self-contained mode).

Detection + planning + control is performed by the :class:`autopark.AutoParkBrain`
passed into :func:`start_server`, so the server itself stays transport-only.
"""

import json
import socket
import struct
import threading

import numpy as np

import config


MAX_FRAME_BYTES = 50_000_000


class SharedState:
    """Process-wide, thread-safe snapshot shared by network threads + display."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_id = 0
        self.car = None
        self.spot = None
        self.plan = None
        self.cmd = None
        self.align_enabled = True
        self.pause = False
        self.car_lost_s = 0.0


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected")
        buf.extend(chunk)
    return bytes(buf)


def _read_frame(conn: socket.socket):
    nbytes, width, height = struct.unpack(">III", recv_exact(conn, 12))
    expected = width * height * 3
    if width == 0 or height == 0 or nbytes != expected or nbytes > MAX_FRAME_BYTES:
        raise ValueError(f"Invalid frame header: {width}x{height}, {nbytes} bytes")
    raw = recv_exact(conn, nbytes)
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()


def _client_loop(conn: socket.socket, addr, role: bytes, state: SharedState, brain):
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[Server] Client {addr} connected (role={role.decode()})")

        if role == b"M":
            # Motor client: tick -> high-level motion command.
            while True:
                recv_exact(conn, 1)  # robot sends b"G" each step
                cmd = brain.control_step()
                conn.sendall((json.dumps(cmd.as_dict()) + "\n").encode("utf-8"))
        else:
            # Camera (C) or Both (B) client.
            while True:
                frame = _read_frame(conn)
                with state.lock:
                    state.latest_frame = frame
                    state.frame_id += 1
                brain.process_camera_frame(frame)
                if role == b"C":
                    ack = json.dumps({"ok": True, "frame_id": state.frame_id}).encode("utf-8") + b"\n"
                    conn.sendall(ack)
                else:  # role == b"B"
                    cmd = brain.control_step()
                    conn.sendall((json.dumps(cmd.as_dict()) + "\n").encode("utf-8"))
    except (ConnectionError, OSError, ValueError) as exc:
        print(f"[Server] Client {addr} disconnected: {exc}")
    finally:
        conn.close()


def start_server(state: SharedState, brain, host: str = config.HOST, port: int = config.PORT) -> threading.Thread:
    def _serve():
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(8)
        print(f"[Server] Listening on {host}:{port}  (C=camera, M=car/motor, B=both)")
        while True:
            conn, addr = srv.accept()
            try:
                conn.settimeout(5.0)
                role = recv_exact(conn, 1)
                conn.settimeout(None)
            except (ConnectionError, OSError) as exc:
                print(f"[Server] Bad handshake from {addr}: {exc}")
                conn.close()
                continue

            if role in (b"C", b"M", b"B"):
                threading.Thread(
                    target=_client_loop, args=(conn, addr, role, state, brain), daemon=True
                ).start()
            else:
                print(f"[Server] Rejected {addr} role={role!r}")
                conn.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return t
