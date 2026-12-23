"""Closed-loop movement controller -> high-level motion commands.

Runs on the PC "brain". Each control tick it reads the latest car pose and the
active plan, and emits a high-level :class:`Command` for the car:

  * ``TURN``  : rotate IN PLACE to face an absolute heading ``turn_target_deg``.
                The actual turning (and knowing when it is done) is OFF-LOADED to
                the Webots controller / ESP32, which uses its gyro to rotate to the
                target angle and stop. The brain only re-checks alignment from the
                camera and switches to DRIVE once the car is facing the checkpoint.
  * ``DRIVE`` : drive STRAIGHT FORWARD at ``pwm`` (>= PWM_MIN), optionally gyro-
                holding ``heading_hold_deg`` so the car tracks the straight line to
                the checkpoint. Heading hold is also done on the robot side.
  * ``STOP``  : hold still (in place) -- used as a brief dwell at each checkpoint
                before aligning.
  * ``PARKED``: finished.

The car never arcs: every translation is a straight line, and every change of
direction is an in-place (gyro) turn. The straight-line guarantee now comes from
the robot's gyro heading-hold during DRIVE, and the brain only has to pick
checkpoints and decide when the car is aligned.

Contract note: ``pwm`` is the forward PWM (both wheels equal). The ESP32 firmware
still applies ``pwm >= PWM_MIN`` while driving, as required. Turning PWM is chosen
internally by the robot's gyro loop, so it is no longer part of this message.
"""

import math

import numpy as np

import config
from planner import angle_diff


class Command:
    __slots__ = ("mode", "pwm", "turn_target_deg", "heading_hold_deg",
                 "leg", "done", "note", "dist_px")

    def __init__(self, mode, pwm=0, turn_target_deg=0.0, heading_hold_deg=None,
                 leg=-1, done=False, note="", dist_px=0.0):
        self.mode = mode                       # "TURN" | "DRIVE" | "STOP" | "PARKED"
        self.pwm = int(round(pwm))             # forward PWM (DRIVE only)
        self.turn_target_deg = float(turn_target_deg)   # absolute target heading (deg)
        self.heading_hold_deg = heading_hold_deg       # DRIVE straight-hold (deg) or None
        self.leg = leg
        self.done = done
        self.note = note
        self.dist_px = dist_px

    def as_dict(self):
        return {
            "mode": self.mode,
            "pwm": self.pwm,
            "turn_target_deg": round(self.turn_target_deg, 2),
            "heading_hold_deg": (None if self.heading_hold_deg is None
                                 else round(self.heading_hold_deg, 2)),
            "leg": self.leg,
            "done": self.done,
        }


class MovementController:
    def __init__(self):
        self.reset()

    def reset(self):
        # Waypoint 0 is the car's starting position, not a checkpoint to drive to.
        # Start targeting waypoint 1 so we do not make a spurious turn/dwell at S.
        self.wp_idx = 1          # index of the checkpoint we are driving toward
        self.phase = "TURN"      # "TURN" (in place) -> "DRIVE" (straight)
        self._dwell = 0          # ticks spent stopped at a checkpoint
        self._ema_fwd = None

    # --- smooth the detected heading a little (no position lag) --------------
    def _smooth(self, car):
        fx = math.cos(car.heading_rad)
        fy = math.sin(car.heading_rad)
        tau = max(1e-3, config.CAR_POSE_EMA_TAU)
        alpha = 1.0 - math.exp(-config.CONTROL_DT_S / tau)
        if self._ema_fwd is None:
            self._ema_fwd = np.array([fx, fy], dtype=np.float64)
        else:
            f = np.array([fx, fy], dtype=np.float64)
            self._ema_fwd = (1.0 - alpha) * self._ema_fwd + alpha * f
            n = max(1e-6, math.hypot(self._ema_fwd[0], self._ema_fwd[1]))
            self._ema_fwd = self._ema_fwd / n
        return np.asarray(car.ground_center, dtype=np.float64).copy(), \
               math.atan2(self._ema_fwd[1], self._ema_fwd[0])

    # --- command builders --------------------------------------------------
    def _turn_cmd(self, desired, leg, note=""):
        return Command("TURN", pwm=0, turn_target_deg=math.degrees(desired),
                       leg=leg, note=note)

    def _drive_cmd(self, desired, dist, leg):
        fwd = config.CRUISE_PWM + config.DRIVE_DIST_GAIN * min(dist, 400.0)
        fwd = min(max(fwd, config.PWM_MIN), config.PWM_MAX)
        return Command("DRIVE", pwm=fwd, heading_hold_deg=math.degrees(desired),
                       leg=leg, dist_px=dist)

    def _stop_cmd(self, leg, note):
        return Command("STOP", pwm=0, leg=leg, note=note)

    # --- main tick --------------------------------------------------------
    def step(self, car, plan, state=None):
        if plan is None or car is None:
            return Command("STOP")
        if plan.done:
            return Command("PARKED", leg=self.wp_idx, done=True)

        pos, theta = self._smooth(car)
        turn_tol = math.radians(config.PLAN_TURN_TOL_DEG)
        align_tol = math.radians(config.PLAN_ALIGN_TOL_DEG)
        drive_turn_hyst = math.radians(config.DRIVE_TURN_HYST_DEG)
        ppm = plan.px_per_m if (plan.px_per_m and plan.px_per_m > 0) else config.SPOT_PX_PER_M_FALLBACK
        done_px = max(6.0, (config.PLAN_DRIVE_DONE_CM / 100.0) * ppm)

        guard = 0
        while guard < 12:
            guard += 1

            # --- DWELL: stop in place at a checkpoint before aligning ----------
            if self.phase == "DWELL":
                self._dwell += 1
                if self._dwell >= config.CHECKPOINT_DWELL_TICKS:
                    self.phase = "TURN"
                    self._dwell = 0
                    # fall through to the turn/drive decision below
                else:
                    return self._stop_cmd(max(0, self.wp_idx - 1), note="aligning next")

            # Reached the last waypoint -> align to spot (or finish).
            if self.wp_idx >= len(plan.waypoints):
                if plan.final_align_heading is not None:
                    err = angle_diff(plan.final_align_heading, theta)
                    if abs(err) <= align_tol:
                        plan.done = True
                        return Command("PARKED", leg=self.wp_idx, done=True)
                    return self._turn_cmd(plan.final_align_heading, self.wp_idx,
                                          note="final align")
                plan.done = True
                return Command("PARKED", leg=self.wp_idx, done=True)

            target = np.asarray(plan.waypoints[self.wp_idx], dtype=np.float64)
            v = target - pos
            dist = math.hypot(v[0], v[1])
            desired = math.atan2(v[1], v[0])
            err = angle_diff(desired, theta)

            # --- Decide TURN vs DRIVE with hysteresis -----------------------
            # TURN = rotate IN PLACE (robot gyro) to face the checkpoint; once
            # aligned (within tol) DRIVE straight. Hysteresis avoids jitter flips.
            if self.phase == "TURN":
                if abs(err) <= turn_tol:
                    self.phase = "DRIVE"
                else:
                    return self._turn_cmd(desired, self.wp_idx)
            else:  # DRIVE
                if abs(err) > turn_tol + drive_turn_hyst:
                    self.phase = "TURN"
                    return self._turn_cmd(desired, self.wp_idx)
                # otherwise keep driving straight

            # --- DRIVE phase: straight forward to the checkpoint ---
            if dist <= done_px:
                self.wp_idx += 1
                self.phase = "DWELL"   # STOP in place, then align to next checkpoint
                self._dwell = 0
                return self._stop_cmd(max(0, self.wp_idx - 1), note="arrived")
            return self._drive_cmd(desired, dist, self.wp_idx)

        return Command("STOP", note="internal")
