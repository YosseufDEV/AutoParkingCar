"""Auto-park "brain": ties detection + planning + control together.

One instance is shared between the camera client(s) (which feed frames) and the
motor client (the car, which asks for the next high-level motion command). All state lives on a
:class:`net_server.SharedState` so the display thread and the network threads see
the same car / spot / plan / command.
"""

import time

import numpy as np

import config
from net_server import SharedState
from vision import detect_car_from_aruco
from green_spot import detect_green_spot
from planner import ParkingPlanner
from movement_controller import MovementController, Command


class AutoParkBrain:
    def __init__(self, state: SharedState):
        self.state = state
        self.vision_state = {
            "locked_dict": None,
            "arena_normal": None,
            "last_pose_t": None,
            "camera_moving": False,
        }
        self.marker_height_m = float(config.MARKER_HEIGHT_M)
        self.planner = ParkingPlanner()
        self.controller = MovementController()
        self.plan = None
        self.align_enabled = bool(config.ALIGN_TO_SPOT)
        self.reset_requested = False
        self.pause = False
        self.spot_lost = 0
        self._last_car_t = None
        self.car_lost_s = 0.0
        self._last_heading_t = None

    # ------------------------------------------------------------------ #
    # Called once per camera frame (role C / B client)
    # ------------------------------------------------------------------ #
    def process_camera_frame(self, frame_bgr):
        import cv2
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        car = detect_car_from_aruco(
            frame_bgr, gray, self.vision_state,
            self.marker_height_m, config.MARKER_YAW_OFFSET_DEG,
        )
        spot = detect_green_spot(frame_bgr, gray, self.vision_state, car)

        now = time.monotonic()
        if car is None:
            if self._last_car_t is not None:
                self.car_lost_s = now - self._last_car_t
        else:
            self._last_car_t = now
            self.car_lost_s = 0.0

        if self.reset_requested:
            self.plan = None
            self.controller.reset()
            self.reset_requested = False

        if car is not None and spot is not None:
            self.spot_lost = 0
            self._manage_plan(car, spot)
        else:
            self.spot_lost += 1

        with self.state.lock:
            self.state.car = car
            self.state.spot = spot
            self.state.plan = self.plan
            self.state.align_enabled = self.align_enabled
            self.state.pause = self.pause
            self.state.car_lost_s = self.car_lost_s

        # Print the detected ArUco direction/heading angle (console, throttled).
        if car is not None:
            self._print_heading(car, now)

        return car, spot, self.plan

    def _print_heading(self, car, now):
        if self._last_heading_t is None:
            self._last_heading_t = 0.0
        dt = now - self._last_heading_t
        if dt < config.HEADING_PRINT_DT_S:
            return
        self._last_heading_t = now
        deg = float(np.degrees(car.heading_rad))
        print(f"[ArUco] id={car.marker_id} heading={deg:+.1f}° "
              f"(ground=({car.ground_center[0]:.0f},{car.ground_center[1]:.0f}))")

    def _manage_plan(self, car, spot):
        if self.plan is None:
            self.plan = self.planner.plan(car, spot)
            self.controller.reset()
            return
        if self.plan.done:
            # Auto re-park if the (parked) car was bumped away from the spot.
            drift_px = float(np.linalg.norm(np.asarray(car.ground_center) - self.plan.goal))
            drift_cm = (drift_px / max(self.plan.px_per_m, 1.0)) * 100.0
            if drift_cm > config.REPARK_DRIFT_CM:
                self.plan = self.planner.plan(car, spot)
                self.controller.reset()
            return
        # The spot itself moved -> re-plan from the new situation.
        if float(np.linalg.norm(spot.center - self.plan.goal)) > config.GREEN_REPLAN_MOVE_PX:
            self.plan = self.planner.plan(car, spot)
            self.controller.reset()

    # ------------------------------------------------------------------ #
    # Called once per motor tick (role M client)
    # ------------------------------------------------------------------ #
    def control_step(self):
        with self.state.lock:
            car = self.state.car
            spot = self.state.spot
            plan = self.plan
            pause = self.pause

        if pause:
            cmd = Command("STOP", note="PAUSED")
        elif car is None or spot is None or plan is None:
            cmd = Command("STOP", note="WAITING")
        elif self.car_lost_s > config.CAR_LOST_TIMEOUT_S:
            cmd = Command("STOP", note="CAR_LOST")
        else:
            cmd = self.controller.step(car, plan, self.state)

        with self.state.lock:
            self.state.cmd = cmd
        return cmd

    # ------------------------------------------------------------------ #
    # UI / control surface used by main.py
    # ------------------------------------------------------------------ #
    def toggle_align(self):
        self.align_enabled = not self.align_enabled
        config.ALIGN_TO_SPOT = self.align_enabled
        self.plan = None
        self.controller.reset()
        return self.align_enabled

    def toggle_pause(self):
        self.pause = not self.pause
        return self.pause

    def request_reset(self):
        self.reset_requested = True

    def adjust_height(self, delta_m):
        self.marker_height_m = min(0.30, max(0.0, self.marker_height_m + delta_m))
        self.vision_state["arena_normal"] = None
        self.vision_state["last_pose_t"] = None
        self.vision_state["locked_dict"] = None
        self.vision_state["aruco_miss_streak"] = 0
        print(f"[Brain] MARKER_HEIGHT_M = {self.marker_height_m:.4f} m")
        return self.marker_height_m
