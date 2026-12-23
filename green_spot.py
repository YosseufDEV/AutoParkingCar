"""Green parking-spot detection for the AutoParkingCar project.

Works for a spot of *any* size: it simply finds the largest green blob in the
(optionally arena-masked) frame, fits a minimum-area rectangle to it, and reports
its centroid and long-axis orientation. The result is returned in the same
image-pixel space that ``vision.detect_car_from_aruco`` uses for the car, so the
planner can treat both as points/headings in one 2D frame.
"""

from dataclasses import dataclass

import cv2
import math
import numpy as np

import config
from vision import get_arena_mask_from_bgr, odd_int


@dataclass
class ParkingSpot:
    center: np.ndarray        # (2,) image px (centroid of the spot)
    contour: np.ndarray       # Nx1x2 int32 contour
    rect: tuple               # cv2.minAreaRect output ((cx,cy),(w,h),angle)
    angle_rad: float          # orientation of the longer axis (image space, rad)
    area_px: float            # blob area in px^2
    px_per_m: float           # metric scale estimate (from car pose or fallback)
    aspect: float             # longer / shorter side (>= 1.0)


def _ellipse_kernel(odd: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd, odd))


def detect_green_spot(frame_bgr, gray, vision_state, car=None):
    """Detect the green parking spot.

    Returns a ParkingSpot or None. ``car`` (CarInfo | None) is used to (a) restrict
    the search to the arena interior and (b) borrow its px_per_m metric scale.
    """
    h, w = frame_bgr.shape[:2]

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array(config.GREEN_HSV_LOWER, np.uint8),
        np.array(config.GREEN_HSV_UPPER, np.uint8),
    )

    if config.GREEN_REQUIRE_INSIDE_ARENA and car is not None:
        try:
            arena = get_arena_mask_from_bgr(frame_bgr, car)
            mask = cv2.bitwise_and(mask, arena)
        except Exception:
            pass  # arena mask is best-effort; don't fail the whole detection

    k = odd_int(0.01 * min(h, w), minimum=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse_kernel(k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse_kernel(k))

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(60, int(round(config.GREEN_MIN_AREA_RATIO * float(h * w))))

    best_lbl = 0
    best_area = 0
    for lbl in range(1, num):
        a = int(stats[lbl, cv2.CC_STAT_AREA])
        if a < min_area:
            continue
        if a > best_area:
            best_area = a
            best_lbl = lbl

    if best_lbl == 0:
        return None

    # Build the contour of the chosen blob and fit a rectangle.
    blob_mask = np.zeros_like(labels, dtype=np.uint8)
    blob_mask[labels == best_lbl] = 255
    contours, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    (cx, cy), (rw, rh), ang = rect
    center = np.array([cx, cy], dtype=np.float32)

    longer = max(rw, rh)
    shorter = max(1.0, min(rw, rh))
    aspect = longer / shorter

    # Orientation of the longer axis. OpenCV minAreaRect returns the angle of the
    # *width* side in [-90, 0); if height is the longer side we add 90 deg.
    if rw >= rh:
        angle_rad = math.radians(ang)
    else:
        angle_rad = math.radians(ang + 90.0)
    angle_rad = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi  # normalize (-pi, pi]

    if car is not None and getattr(car, "px_per_m", 0.0) > 0.0:
        px_per_m = float(car.px_per_m)
    else:
        px_per_m = float(config.SPOT_PX_PER_M_FALLBACK)

    spot = ParkingSpot(
        center=center,
        contour=cnt,
        rect=rect,
        angle_rad=angle_rad,
        area_px=float(best_area),
        px_per_m=px_per_m,
        aspect=float(aspect),
    )

    # Light temporal smoothing + persistence so the spot doesn't flicker.
    prev = vision_state.get("green_spot_prev")
    if prev is not None:
        if np.linalg.norm(center - prev.center) < config.GREEN_REPLAN_MOVE_PX:
            spot.center = 0.6 * prev.center + 0.4 * center
    vision_state["green_spot_prev"] = spot
    return spot
