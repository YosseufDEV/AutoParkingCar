import argparse
import math
import os
import time

import cv2
import numpy as np

import config
from net_server import SharedState, start_server
from vision import detect_car_from_aruco

WIN_NAME = "Maze Bot - ArUco Detection Only"
FRAME_TIMEOUT_S = 1.0


def parse_args():
    p = argparse.ArgumentParser(
        description="Camera server + ArUco car detection only (all movement logic removed)."
    )
    p.add_argument("--port", type=int, default=config.PORT, help=f"TCP port (default: {config.PORT})")
    p.add_argument("--height", type=float, default=config.MARKER_HEIGHT_M, help="Override MARKER_HEIGHT_M (m)")
    p.add_argument(
        "--yaw-offset",
        type=float,
        default=config.MARKER_YAW_OFFSET_DEG,
        help="Override MARKER_YAW_OFFSET_DEG (deg)",
    )
    p.add_argument("--no-footprint", action="store_true", help="Hide chassis footprint quads on startup")
    return p.parse_args()


def _to_int_pt(pt: np.ndarray) -> tuple[int, int]:
    return (int(round(float(pt[0]))), int(round(float(pt[1]))))


def _is_finite_pts(pts: np.ndarray | None) -> bool:
    return pts is not None and bool(np.all(np.isfinite(pts)))


def draw_aruco_overlay(
    frame_bgr: np.ndarray,
    car,
    vision_state: dict,
    marker_height_m: float,
    yaw_offset_deg: float,
    fps: float,
    frame_fresh: bool,
    frame_age_s: float,
    show_footprint: bool,
    pivot_pin: np.ndarray | None,
    pivot_trail: list[np.ndarray],
    pivot_max_drift_mm: float,
    calib_active: bool,
) -> np.ndarray:
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if pivot_pin is not None and _is_finite_pts(pivot_pin):
        if len(pivot_trail) >= 2:
            trail_arr = np.round(np.vstack(pivot_trail)).astype(np.int32)
            cv2.polylines(canvas, [trail_arr], False, (255, 140, 0), 1, cv2.LINE_AA)
        px, py = _to_int_pt(pivot_pin)
        cv2.drawMarker(canvas, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)

    if car is not None:
        if show_footprint:
            if _is_finite_pts(car.footprint_pts):
                fp = np.round(car.footprint_pts).astype(np.int32)
                cv2.polylines(canvas, [fp], True, (0, 220, 0), 2, cv2.LINE_AA)
                front_mid = 0.5 * (car.footprint_pts[0] + car.footprint_pts[1])
                cv2.circle(canvas, _to_int_pt(front_mid), 4, (0, 255, 0), -1, cv2.LINE_AA)
            if _is_finite_pts(car.upper_footprint_pts):
                ufp = np.round(car.upper_footprint_pts).astype(np.int32)
                cv2.polylines(canvas, [ufp], True, (180, 180, 180), 1, cv2.LINE_AA)

        if _is_finite_pts(car.corners):
            corners_i = np.round(car.corners).astype(np.int32)
            cv2.polylines(canvas, [corners_i], True, (255, 220, 0), 2, cv2.LINE_AA)
            for idx in range(4):
                cx_i, cy_i = _to_int_pt(car.corners[idx])
                col = (0, 0, 255) if idx == 0 else (255, 220, 0)
                cv2.circle(canvas, (cx_i, cy_i), 3, col, -1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    str(idx),
                    (cx_i + 4, cy_i - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    col,
                    1,
                    cv2.LINE_AA,
                )

        if _is_finite_pts(car.marker_center) and _is_finite_pts(car.ground_center):
            mc = _to_int_pt(car.marker_center)
            gc = _to_int_pt(car.ground_center)
            cv2.line(canvas, mc, gc, (255, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, mc, 4, (255, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, gc, 5, (0, 255, 255), -1, cv2.LINE_AA)

            arrow_len = max(24.0, 1.2 * float(car.radius_px))
            tip = (
                int(round(float(car.ground_center[0]) + arrow_len * math.cos(car.heading_rad))),
                int(round(float(car.ground_center[1]) + arrow_len * math.sin(car.heading_rad))),
            )
            cv2.arrowedLine(canvas, gc, tip, (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)

    dict_name = vision_state.get("locked_dict") or "SEARCH"
    calib_txt = "CALIB" if calib_active else f"FOV:{config.CAM_FOV_RAD:.2f}"
    off_fwd_mm = float(getattr(config, "MARKER_OFFSET_FWD_M", 0.0)) * 1000.0
    off_rgt_mm = float(getattr(config, "MARKER_OFFSET_RIGHT_M", 0.0)) * 1000.0

    if not frame_fresh:
        l1 = f"STREAM TIMEOUT ({frame_age_s:.1f}s) - check phone_camera.py"
        l1_col = (0, 0, 255)
    elif car is not None:
        hdg_deg = math.degrees(car.heading_rad)
        gx, gy = float(car.ground_center[0]), float(car.ground_center[1])
        l1 = f"ID:{car.marker_id} ({dict_name}) Axle:({gx:.0f},{gy:.0f}) Hdg:{hdg_deg:+.1f}d {fps:.1f}fps"
        l1_col = (0, 255, 0)
    else:
        misses = int(vision_state.get("aruco_miss_streak", 0))
        l1 = f"NO MARKER | Dict:{dict_name} Miss:{misses} | {w}x{h} {fps:.1f}fps"
        l1_col = (0, 165, 255)

    scale_txt = f" {car.px_per_m:.0f}px/m" if car is not None else ""
    pin_txt = f" Pin:{pivot_max_drift_mm:.1f}mm" if pivot_pin is not None else ""
    yaw_txt = f" Y:{yaw_offset_deg:+.0f}d" if abs(yaw_offset_deg) > 1e-3 else ""
    l2 = (
        f"H:{marker_height_m * 1000.0:.0f}mm Off:({off_fwd_mm:+.1f},{off_rgt_mm:+.1f})mm"
        f"{yaw_txt}{scale_txt} {calib_txt}{pin_txt}"
    )
    l3 = "[/]:H+-5mm ,/.:+-1mm f:foot t:pin r:reset s:save q:quit"

    bar_h = 66
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.60, canvas, 0.40, 0, canvas)
    cv2.putText(canvas, l1, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, l1_col, 1, cv2.LINE_AA)
    cv2.putText(canvas, l2, (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, l3, (8, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (195, 195, 195), 1, cv2.LINE_AA)

    if w > config.DISPLAY_MAX_WIDTH:
        scale = config.DISPLAY_MAX_WIDTH / float(w)
        canvas = cv2.resize(
            canvas,
            (config.DISPLAY_MAX_WIDTH, int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return canvas


def main():
    args = parse_args()
    state = SharedState()
    start_server(state, config.HOST, args.port)

    vision_state: dict = {
        "locked_dict": None,
        "arena_normal": None,
        "last_pose_t": None,
        "camera_moving": False,
    }
    marker_height_m = float(args.height)
    yaw_offset_deg = float(args.yaw_offset)
    show_footprint = not args.no_footprint

    calib_path = str(getattr(config, "CAMERA_CALIB_PATH", ""))
    calib_active = bool(calib_path and os.path.isfile(calib_path))

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
    print(f"[Main] Detection-only server listening on {config.HOST}:{args.port}")
    print(f"[Main] Calibration: {calib_path if calib_active else f'Fallback FOV ({config.CAM_FOV_RAD} rad)'}")
    print(
        f"[Main] MARKER_SIZE_M={config.MARKER_SIZE_M:.4f} | "
        f"MARKER_HEIGHT_M={marker_height_m:.4f} | "
        f"OFFSET_FWD={config.MARKER_OFFSET_FWD_M:+.4f} | "
        f"OFFSET_RIGHT={config.MARKER_OFFSET_RIGHT_M:+.4f}"
    )

    last_frame_id = -1
    last_frame = None
    last_frame_time = 0.0
    last_car = None
    fps_ema = 0.0

    pivot_pin: np.ndarray | None = None
    pivot_trail: list[np.ndarray] = []
    pivot_max_drift_mm = 0.0

    try:
        while True:
            now = time.monotonic()
            with state.lock:
                fid = state.frame_id
                frame = (
                    state.latest_frame.copy()
                    if (state.latest_frame is not None and fid != last_frame_id)
                    else None
                )

            if frame is not None:
                if last_frame_time > 0.0:
                    dt = now - last_frame_time
                    if dt > 1e-4:
                        inst_fps = 1.0 / dt
                        fps_ema = inst_fps if fps_ema <= 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)
                last_frame_id = fid
                last_frame = frame
                last_frame_time = now

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                last_car = detect_car_from_aruco(
                    frame, gray, vision_state, marker_height_m, yaw_offset_deg
                )

                if pivot_pin is not None and last_car is not None and last_car.px_per_m > 1.0:
                    gc = last_car.ground_center.astype(np.float32)
                    pivot_trail.append(gc.copy())
                    if len(pivot_trail) > 300:
                        pivot_trail.pop(0)
                    drift_px = float(np.linalg.norm(gc - pivot_pin))
                    drift_mm = (drift_px / float(last_car.px_per_m)) * 1000.0
                    if drift_mm > pivot_max_drift_mm:
                        pivot_max_drift_mm = drift_mm

            if last_frame is not None:
                frame_age_s = now - last_frame_time
                frame_fresh = frame_age_s <= FRAME_TIMEOUT_S
                canvas = draw_aruco_overlay(
                    last_frame,
                    last_car,
                    vision_state,
                    marker_height_m,
                    yaw_offset_deg,
                    fps_ema,
                    frame_fresh,
                    frame_age_s,
                    show_footprint,
                    pivot_pin,
                    pivot_trail,
                    pivot_max_drift_mm,
                    calib_active,
                )
            else:
                canvas = np.zeros((360, 720, 3), dtype=np.uint8)
                cv2.putText(
                    canvas,
                    f"Waiting for camera stream on TCP port {args.port}...",
                    (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (0, 220, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    "Run phone_camera.py (role=C) to start streaming.",
                    (20, 205),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA,
                )

            cv2.imshow(WIN_NAME, canvas)
            k = cv2.waitKey(1 if last_frame is not None else 20) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord("["):
                marker_height_m = max(0.0, marker_height_m - 0.005)
                vision_state["arena_normal"] = None
                vision_state["last_pose_t"] = None
                print(f"[Calib] MARKER_HEIGHT_M = {marker_height_m:.4f} m ({marker_height_m * 1000.0:.0f} mm)")
            elif k == ord("]"):
                marker_height_m = min(0.30, marker_height_m + 0.005)
                vision_state["arena_normal"] = None
                vision_state["last_pose_t"] = None
                print(f"[Calib] MARKER_HEIGHT_M = {marker_height_m:.4f} m ({marker_height_m * 1000.0:.0f} mm)")
            elif k == ord(","):
                marker_height_m = max(0.0, marker_height_m - 0.001)
                vision_state["arena_normal"] = None
                vision_state["last_pose_t"] = None
                print(f"[Calib] MARKER_HEIGHT_M = {marker_height_m:.4f} m ({marker_height_m * 1000.0:.0f} mm)")
            elif k == ord("."):
                marker_height_m = min(0.30, marker_height_m + 0.001)
                vision_state["arena_normal"] = None
                vision_state["last_pose_t"] = None
                print(f"[Calib] MARKER_HEIGHT_M = {marker_height_m:.4f} m ({marker_height_m * 1000.0:.0f} mm)")
            elif k == ord("f"):
                show_footprint = not show_footprint
                print(f"[Main] Footprint overlay: {'ON' if show_footprint else 'OFF'}")
            elif k == ord("t"):
                if pivot_pin is None and last_car is not None:
                    pivot_pin = last_car.ground_center.astype(np.float32).copy()
                    pivot_trail = [pivot_pin.copy()]
                    pivot_max_drift_mm = 0.0
                    print("[PivotTest] Pin dropped. Spin the car slowly around the drive axle.")
                else:
                    if pivot_pin is not None:
                        print(f"[PivotTest] Cleared (max drift = {pivot_max_drift_mm:.1f} mm).")
                    pivot_pin = None
                    pivot_trail = []
                    pivot_max_drift_mm = 0.0
            elif k == ord("r"):
                vision_state["locked_dict"] = None
                vision_state["arena_normal"] = None
                vision_state["last_pose_t"] = None
                vision_state["aruco_miss_streak"] = 0
                print("[Main] Reset ArUco dict lock & arena normal.")
            elif k == ord("s") and last_frame is not None:
                fname = f"aruco_snap_{int(time.time())}.png"
                cv2.imwrite(fname, canvas)
                print(f"[Main] Saved {fname}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
