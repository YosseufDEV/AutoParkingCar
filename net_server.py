import json
import socket
import struct
import threading

import numpy as np

import config

MAX_FRAME_BYTES = 50_000_000


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_id = 0


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected")
        buf.extend(chunk)
    return bytes(buf)


def handle_client(conn: socket.socket, addr, state: SharedState):
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        role = recv_exact(conn, 1)
        if role != b"C":
            print(f"[Server] Rejected client {addr} with role={role.decode(errors='replace')} (camera-only mode)")
            return

        print(f"[Server] Camera client {addr} connected (role=C)")
        while True:
            nbytes, width, height = struct.unpack(">III", recv_exact(conn, 12))
            expected = width * height * 3
            if width == 0 or height == 0 or nbytes != expected or nbytes > MAX_FRAME_BYTES:
                raise ValueError(f"Invalid frame header: {width}x{height}, {nbytes} bytes")
            raw = recv_exact(conn, nbytes)
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            with state.lock:
                state.latest_frame = frame
                state.frame_id += 1
                fid = state.frame_id

            ack = json.dumps({"ok": True, "frame_id": fid}).encode("utf-8") + b"\n"
            conn.sendall(ack)
    except (ConnectionError, OSError, ValueError) as exc:
        print(f"[Server] Client {addr} disconnected: {exc}")
    finally:
        conn.close()


def start_server(state: SharedState, host: str = config.HOST, port: int = config.PORT) -> threading.Thread:
    def _serve():
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(4)
        print(f"[Server] Listening on {host}:{port} (camera + detection only)...")
        while True:
            conn, addr = srv.accept()
            threading.Thread(target=handle_client, args=(conn, addr, state), daemon=True).start()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return t
