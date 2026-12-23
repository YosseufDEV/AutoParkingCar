"""AutoParkingCar brain + live viewer.

Launches the TCP server (which runs detection + planning + control) and shows a
live overlay of: the detected car (ArUco), the green parking spot, the planned
minimal-turn path, and the high-level motion command being sent to the car.

Run:  python main.py                # starts server on config.HOST:PORT
      python main.py --port 5005

Then connect:
  * an overhead/phone camera as role C  ->  python phone_camera.py --url ...
  * the Webots car controller as role M  (or an ESP32 running the receiver sketch)

Keys:  q/Esc quit | r reset plan | a toggle align-to-spot | space pause
       [ / ] marker height -/+5mm | , / . -/+1mm | s save snapshot
"""

import argparse
import time

import cv2
import numpy as np

import config
from net_server import SharedState, start_server
from autopark import AutoParkBrain


WIN_NAME = "AutoParkingCar - Brain"
FRAME_TIMEOUT_S = 1.0


def parse_args():
    p = argparse.ArgumentParser(description="AutoParkingCar brain: detect car + green spot, park with minimal turns.")
    p.add_argument("--port", type=int, default=config.PORT, help=f"TCP port (default {config.PORT})")
    p.add_argument("--host", default=config.HOST, help=f"Bind host (default {config.HOST})")
    p.add_argument("--no-footprint", action="store_true", help="Hide car footprint overlay")
    return p.parse_args()


def _to_int_pt(pt):
    return (int(round(float(pt[0]))), int(round(float(pt[1]))))


def draw_aruco(canvas, car):
    if car is None:
        return
    if car.footprint_pts is not None:
        fp = np.round(car.footprint_pts).astype(np.int32)
        cv2.polylines(canvas, [fp], True, (0, 220, 0), 2, cv2.LINE_AA)
    if car.corners is not None:
        ci = np.round(car.corners).astype(np.int32)
        cv2.polylines(canvas, [ci], True, (255, 220, 0), 2, cv2.LINE_AA)
    if car.ground_center is not None and car.marker_center is not None:
        gc = _to_int_pt(car.ground_center)
        mc = _to_int_pt(car.marker_center)
        cv2.line(canvas, mc, gc, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, gc, 4, (255, 255, 0), -1, cv2.LINE_AA)
        arrow = 1.2 * float(car.radius_px)
        tip = (int(round(gc[0] + arrow * np.cos(car.heading_rad))),
               int(round(gc[1] + arrow * np.sin(car.heading_rad))))
        cv2.arrowedLine(canvas, gc, tip, (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)
        # Print the ArUco marker direction angle right next to the car.
        deg = np.degrees(car.heading_rad)
        cv2.putText(canvas, f"ArUco {deg:+.0f}°", (gc[0] + 10, gc[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)


def draw_spot(canvas, spot):
    if spot is None:
        return
    cv2.drawContours(canvas, [spot.contour], -1, (0, 255, 0), 2, cv2.LINE_AA)
    c = _to_int_pt(spot.center)
    cv2.circle(canvas, c, 5, (0, 255, 0), -1, cv2.LINE_AA)
    # long-axis orientation
    a = spot.angle_rad
    L = 0.6 * float(np.linalg.norm(spot.rect[1])) if spot.rect is not None else 30.0
    tip = (int(round(c[0] + L * np.cos(a))), int(round(c[1] + L * np.sin(a))))
    cv2.arrowedLine(canvas, c, tip, (0, 255, 200), 2, cv2.LINE_AA, tipLength=0.3)
    cv2.putText(canvas, "GREEN SPOT", (c[0] + 8, c[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)


def draw_plan(canvas, plan, cmd=None, car=None):
    if plan is None or not getattr(config, "SHOW_PLAN", True):
        return
    wps = [np.round(np.asarray(w)).astype(np.int32) for w in plan.waypoints]
    if len(wps) < 1:
        return
    # index of the checkpoint currently being driven toward (fall back to none)
    cur = None
    if cmd is not None:
        cur = cmd.leg if isinstance(cmd.leg, int) and cmd.leg >= 0 else None
    n = len(wps)

    # --- the full planned route line (start -> ... -> middle of spot) ---
    route_col = (255, 140, 0)
    for i in range(n - 1):
        cv2.line(canvas, tuple(wps[i]), tuple(wps[i + 1]), route_col, 2, cv2.LINE_AA)
    # travelled path (start through reached checkpoints, up to the car) brighter
    if car is not None and car.ground_center is not None:
        gc = _to_int_pt(car.ground_center)
        reached = wps[:cur] if cur is not None else wps
        path = list(reached) + [gc]
        for i in range(len(path) - 1):
            cv2.line(canvas, tuple(path[i]), tuple(path[i + 1]), (0, 200, 255), 3, cv2.LINE_AA)
        # active straight segment: car -> current checkpoint (the line being driven)
        if cur is not None and cur < n:
            cv2.line(canvas, gc, tuple(wps[cur]), (255, 255, 255), 1, cv2.LINE_AA)

    # --- checkpoint markers ---
    for i, p in enumerate(wps):
        if i == 0:
            cv2.circle(canvas, tuple(p), 5, (0, 200, 0), -1, cv2.LINE_AA)       # start
            cv2.putText(canvas, "START", (p[0] + 8, p[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1, cv2.LINE_AA)
        elif i == n - 1:
            cv2.drawMarker(canvas, tuple(p), (0, 255, 0), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
            cv2.putText(canvas, "MIDDLE (spot centre)", (p[0] + 10, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        elif cur is not None and i == cur:
            cv2.circle(canvas, tuple(p), 8, (0, 0, 255), -1, cv2.LINE_AA)       # next target
            cv2.putText(canvas, f"CP{i}", (p[0] + 8, p[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        elif cur is not None and i < cur:
            cv2.circle(canvas, tuple(p), 5, (0, 200, 0), -1, cv2.LINE_AA)       # reached
            cv2.putText(canvas, f"CP{i}", (p[0] + 8, p[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, tuple(p), 5, (255, 220, 0), -1, cv2.LINE_AA)     # pending
            cv2.putText(canvas, f"CP{i}", (p[0] + 8, p[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1, cv2.LINE_AA)

    # --- stop-in-place indicator ---
    if cmd is not None and cmd.mode == "STOP":
        txt = "STOPPED at checkpoint -- aligning next"
        cv2.putText(canvas, txt, (8, canvas.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)

    status = "PARKED" if (plan.done or (cmd is not None and cmd.done)) else f"turns~{plan.turn_count}"
    cv2.putText(canvas, f"PLAN [{status}]", (8, canvas.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)


def draw_hud(canvas, car, spot, plan, cmd, brain, fps):
    h, w = canvas.shape[:2]
    if car is not None:
        l1 = f"ID:{car.marker_id}  Axle:({car.ground_center[0]:.0f},{car.ground_center[1]:.0f})  Hdg:{np.degrees(car.heading_rad):+.1f}d"
        l1_col = (0, 255, 0)
    else:
        l1 = f"NO MARKER | waiting for car (misses={brain.vision_state.get('aruco_miss_streak', 0)})"
        l1_col = (0, 165, 255)
    if spot is not None:
        l2 = f"SPOT @({spot.center[0]:.0f},{spot.center[1]:.0f})  aspect={spot.aspect:.2f}  align={'ON' if brain.align_enabled else 'OFF'}"
    else:
        l2 = "SPOT: none detected"
    if cmd is not None:
        if cmd.mode == "TURN":
            extra = f"-> {cmd.turn_target_deg:+.0f}deg"
        elif cmd.mode == "DRIVE":
            extra = (f"hold {cmd.heading_hold_deg:+.0f}deg"
                     if cmd.heading_hold_deg is not None else "hold --")
        else:
            extra = ""
        l3 = f"CMD {cmd.mode:>6} pwm={cmd.pwm:>3} {extra} leg={cmd.leg} {fps:.1f}fps"
    else:
        l3 = f"CMD: idle   {fps:.1f}fps"
    bar = 70
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)
    cv2.putText(canvas, l1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, l1_col, 1, cv2.LINE_AA)
    cv2.putText(canvas, l2, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, l3, (8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    return canvas


def main():
    args = parse_args()
    state = SharedState()
    brain = AutoParkBrain(state)
    start_server(state, brain, args.host, args.port)

    print("[Main] Auto-Park brain running.")
    print("       Connect a camera as role C and the car as role M (or B for one client).")
    print("       Keys: q quit | r reset | a align | space pause | [ ] height | s save")

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
    last_frame_id = -1
    last_t = time.monotonic()
    fps_ema = 0.0

    try:
        while True:
            now = time.monotonic()
            with state.lock:
                frame = state.latest_frame.copy() if state.latest_frame is not None else None
                fid = state.frame_id
                car = state.car
                spot = state.spot
                plan = state.plan
                cmd = state.cmd

            if frame is not None and fid != last_frame_id:
                last_frame_id = fid
                if last_t > 0:
                    dt = now - last_t
                    if dt > 1e-4:
                        fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)
                last_t = now

            if frame is None:
                canvas = np.zeros((420, 760, 3), dtype=np.uint8)
                cv2.putText(canvas, f"Waiting for camera stream on {args.host}:{args.port} ...",
                            (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, "Connect a role-C camera (phone_camera.py / webots_overhead_camera.py).",
                            (20, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1, cv2.LINE_AA)
            else:
                canvas = frame.copy()
                draw_aruco(canvas, car)
                if getattr(config, "SHOW_SPOT", True):
                    draw_spot(canvas, spot)
                draw_plan(canvas, plan, cmd, car)
                canvas = draw_hud(canvas, car, spot, plan, cmd, brain, fps_ema)

            cv2.imshow(WIN_NAME, canvas)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord("r"):
                brain.request_reset()
                print("[Main] Plan reset requested.")
            elif k == ord("a"):
                on = brain.toggle_align()
                print(f"[Main] Align-to-spot: {'ON' if on else 'OFF'}")
            elif k == ord(" "):
                p = brain.toggle_pause()
                print(f"[Main] Pause: {p}")
            elif k == ord("]"):
                brain.adjust_height(+0.005)
            elif k == ord("["):
                brain.adjust_height(-0.005)
            elif k == ord("."):
                brain.adjust_height(+0.001)
            elif k == ord(","):
                brain.adjust_height(-0.001)
            elif k == ord("s") and frame is not None:
                fn = f"autopark_snap_{int(time.time())}.png"
                cv2.imwrite(fn, canvas)
                print(f"[Main] Saved {fn}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
