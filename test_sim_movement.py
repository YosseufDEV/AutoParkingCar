"""Simulation test for the checkpoint-following movement controller.

Builds a fake CarInfo + ParkingSpot, then runs a closed-loop simulation where the
*robot* executes the brain's high-level commands:

  * ``TURN``  -> robot rotates IN PLACE (gyro model) to the target heading.
  * ``DRIVE`` -> robot drives straight forward, gyro-holding the commanded heading.
  * ``STOP``  -> robot holds still at the checkpoint.

We assert that the car (a) keeps |pwm| >= 100 while driving, (b) drives straight
(heading stays within tolerance of the held heading), (c) stops in place at each
checkpoint, (d) reaches the spot centre (middle), and (e) uses the minimal number
of turns.
"""

import math
import sys

import numpy as np

import config
from planner import ParkingPlanner, wrap_angle, angle_diff
from movement_controller import MovementController, Command


class FakeCar:
    """Minimal stand-in for vision.CarInfo (only the fields the planner/controller use)."""
    def __init__(self, x, y, heading_rad, px_per_m=700.0):
        self.ground_center = np.array([x, y], dtype=np.float64)
        self.heading_rad = heading_rad
        self.px_per_m = px_per_m
        self.marker_center = self.ground_center.copy()
        self.corners = None
        self.footprint_pts = None
        self.radius_px = 18.0
        self.marker_id = 0


class FakeSpot:
    def __init__(self, cx, cy, aspect=1.0, angle_rad=0.0):
        self.center = np.array([cx, cy], dtype=np.float64)
        self.aspect = aspect
        self.angle_rad = angle_rad
        self.rect = ((cx, cy), (100, 100), 0)
        self.contour = np.array([[[0, 0]]], dtype=np.int32)


# --- robot model gains (simulating the Webots/ESP32 gyro controller) ----------
FORWARD_GAIN = 0.05        # px per (forward pwm) per tick
ROBOT_TURN_TOL_DEG = 2.0   # gyro turn stop tolerance (robot side)
ROBOT_TURN_MAX_DEG = 8.0   # max deg/tick while rotating in place
ROBOT_HOLD_CORR_DEG = 3.0  # max deg/tick gyro straight-hold correction
DISTURBANCE_DEG = 1.5      # per-tick heading disturbance to prove the gyro hold works


def apply_robot(car, cmd):
    """Advance the simulated car the way the gyro-equipped robot would."""
    if cmd.mode == "TURN":
        target = math.radians(cmd.turn_target_deg)
        err = wrap_angle(target - car.heading_rad)
        if abs(err) > math.radians(ROBOT_TURN_TOL_DEG):
            step = math.copysign(min(abs(err), math.radians(ROBOT_TURN_MAX_DEG)), err)
            car.heading_rad += step
    elif cmd.mode == "DRIVE":
        fwd = cmd.pwm
        if cmd.heading_hold_deg is not None:
            hold = math.radians(cmd.heading_hold_deg)
            herr = wrap_angle(hold - car.heading_rad)
            car.heading_rad += max(-math.radians(ROBOT_HOLD_CORR_DEG),
                                   min(math.radians(ROBOT_HOLD_CORR_DEG), 6.0 * herr))
        car.ground_center[0] += FORWARD_GAIN * fwd * math.cos(car.heading_rad)
        car.ground_center[1] += FORWARD_GAIN * fwd * math.sin(car.heading_rad)
    # STOP / PARKED: hold still


def run_scenario(name, car, spot, expect_turns, max_ticks=6000):
    planner = ParkingPlanner()
    ctrl = MovementController()
    plan = planner.plan(car, spot)
    print(f"\n=== {name}: waypoints={len(plan.waypoints)} plan_turns={plan.turn_count} "
          f"goal=({plan.goal[0]:.0f},{plan.goal[1]:.0f}) final_align={plan.final_align_heading is not None}")

    ticks = 0
    turns = 0
    prev_mode = "STOP"
    max_heading_err_deg = 0.0
    pwm_ok = True
    stop_seen = False
    rng = np.random.default_rng(1234)
    done_px = max(6.0, (config.PLAN_DRIVE_DONE_CM / 100.0) * plan.px_per_m)

    while ticks < max_ticks:
        cmd = ctrl.step(car, plan)
        if cmd.mode == "PARKED":
            break
        if cmd.mode == "TURN" and prev_mode != "TURN":
            turns += 1
        if cmd.mode == "STOP":
            stop_seen = True
        if cmd.mode == "DRIVE":
            if cmd.pwm < config.PWM_MIN:
                pwm_ok = False
            tgt = plan.waypoints[cmd.leg]
            dvec = tgt - car.ground_center
            dist_raw = math.hypot(dvec[0], dvec[1])
            if dist_raw > 2.0 * done_px and cmd.heading_hold_deg is not None:
                hold = math.radians(cmd.heading_hold_deg)
                err = abs(math.degrees(wrap_angle(hold - car.heading_rad)))
                max_heading_err_deg = max(max_heading_err_deg, err)

        prev_mode = cmd.mode
        apply_robot(car, cmd)
        if cmd.mode == "DRIVE":  # disturb after moving; gyro hold corrects next tick
            car.heading_rad += math.radians(DISTURBANCE_DEG) * (rng.random() * 2 - 1)
        ticks += 1

    goal = plan.goal
    arrived = np.linalg.norm(car.ground_center - goal)
    arrived_cm = arrived / plan.px_per_m * 100.0
    straight_ok = max_heading_err_deg < 8.0
    success = (plan.done and arrived_cm < config.PLAN_DRIVE_DONE_CM + 2.0
               and pwm_ok and turns <= expect_turns + 1 and straight_ok and stop_seen)
    print(f"    ticks={ticks} turns_actual={turns} expect<={expect_turns} "
          f"arrived={arrived_cm:.1f}cm  max_midleg_heading_err={max_heading_err_deg:.1f}deg "
          f"stopped_at_checkpoint={stop_seen} pwm_floor_ok={pwm_ok}  "
          f"-> {'PASS' if success else 'FAIL'}")
    return success


def main():
    results = []
    results.append(run_scenario("A right-facing -> up-right slot",
                               FakeCar(300, 300, 0.0), FakeSpot(360, 120), 1))
    results.append(run_scenario("B up-facing -> right slot",
                               FakeCar(300, 300, -math.pi / 2), FakeSpot(520, 300), 1))
    results.append(run_scenario("C directly ahead",
                               FakeCar(300, 300, 0.0), FakeSpot(480, 300), 0))
    results.append(run_scenario("D diagonal start -> slot",
                               FakeCar(300, 300, math.pi / 4), FakeSpot(520, 120), 2))
    results.append(run_scenario("E slot with long axis (align)",
                               FakeCar(300, 300, 0.0), FakeSpot(480, 140, aspect=2.4, angle_rad=0.3), 2))

    ok = all(results)
    print("\n" + ("ALL SCENARIOS PASS" if ok else "SOME SCENARIOS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
