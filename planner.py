"""Minimal-turn parking planner -> a list of straight-line checkpoints.

The car moves in **straight legs** joined by **in-place (point) turns** -- it never
arcs. The path is a short polyline of checkpoints from the car to the centre
("middle") of the green spot:

    waypoint 0 : the car's current position
    waypoint 1 : a corner (L-shaped path)
    waypoint 2 : the centre of the parking spot

At each checkpoint the car turns in place to face the *next* checkpoint direction,
then drives straight forward until its centre reaches that checkpoint. The corner
is placed on the image axis closest to the car's current heading so the car usually
starts driving immediately (no initial turn), keeping the total number of turns at
a minimum (1 in the common case, 2 only if the start is diagonal or the spot is
rotated). An optional final in-place alignment swings the car onto the spot's long
axis.
"""

import math
from dataclasses import dataclass

import numpy as np

import config


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(a: float, b: float) -> float:
    return wrap_angle(a - b)


@dataclass
class ParkingPlan:
    waypoints: list                      # [S, C, G, ...] positions in image px
    final_align_heading: float | None   # heading to finish at (spot long axis) or None
    goal: np.ndarray                    # centre of the parking spot
    px_per_m: float = 0.0
    turn_count: int = 0
    done: bool = False


class ParkingPlanner:
    def plan(self, car, spot):
        S = np.asarray(car.ground_center, dtype=np.float64).copy()
        theta0 = float(car.heading_rad)
        G = np.asarray(spot.center, dtype=np.float64).copy()

        # A square-ish / unknown spot has no meaningful orientation -> skip final align.
        align_free = (not config.ALIGN_TO_SPOT) or (spot.aspect < 1.25)

        # Choose the first leg axis (horizontal vs vertical) closest to current heading,
        # so the car usually starts driving straight away with no initial turn.
        ax_h = 0.0 if abs(angle_diff(theta0, 0.0)) <= abs(angle_diff(theta0, math.pi)) else math.pi
        ax_v = (math.pi / 2 if abs(angle_diff(theta0, math.pi / 2)) <= abs(angle_diff(theta0, -math.pi / 2))
                else -math.pi / 2)
        if abs(angle_diff(theta0, ax_h)) <= abs(angle_diff(theta0, ax_v)):
            first_axis, first_dir = "h", ax_h
        else:
            first_axis, first_dir = "v", ax_v

        # Corner checkpoint: project S onto the chosen axis toward G.
        if first_axis == "h":
            C = np.array([G[0], S[1]], dtype=np.float64)
        else:
            C = np.array([S[0], G[1]], dtype=np.float64)

        # Waypoint list [S, C, G]; drop degenerate (zero-length) legs so a spot that
        # is already directly ahead collapses to a single straight leg (0 turns).
        waypoints = [S.copy(), C, G.copy()]
        eps = 1e-3
        clean = [waypoints[0]]
        for wp in waypoints[1:]:
            if np.linalg.norm(wp - clean[-1]) > eps:
                clean.append(wp)

        # Optional final alignment: lie along the spot's long axis. Pick the
        # orientation (theta or theta+pi) closest to the last segment direction so we
        # never do a wasteful 180-degree flip.
        final_align = None
        if not align_free and len(clean) >= 2:
            theta_spot = float(spot.angle_rad)
            last_seg = math.atan2(clean[-1][1] - clean[-2][1], clean[-1][0] - clean[-2][0])
            final_align = min([theta_spot, theta_spot + math.pi],
                              key=lambda a: abs(angle_diff(a, last_seg)))

        # Estimate turn count (including a needed initial turn) for display.
        tol = math.radians(config.PLAN_TURN_TOL_DEG)
        turns = 0
        prev = theta0
        for i in range(len(clean) - 1):
            d = math.atan2(clean[i + 1][1] - clean[i][1], clean[i + 1][0] - clean[i][0])
            if abs(angle_diff(d, prev)) > tol:
                turns += 1
            prev = d
        if final_align is not None and abs(angle_diff(final_align, prev)) > tol:
            turns += 1

        return ParkingPlan(
            waypoints=clean,
            final_align_heading=final_align,
            goal=G,
            px_per_m=float(car.px_per_m),
            turn_count=turns,
        )
