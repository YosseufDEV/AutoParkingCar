# AutoParkingCar — green-spot detection & minimal-turn auto-parking

This extends the original ArUco-car-detection project with:

1. **Green parking-spot detection** (any size) — `green_spot.py`
2. **A minimal-turn planner** that drives the car in **straight lines to sequential
   checkpoints** (stop in place → align in place → drive straight to each
   checkpoint), ending at the spot centre with as few turns as possible — `planner.py`
3. **A high-level movement controller** that emits `TURN`, `DRIVE`, `STOP`, and
   `PARKED` commands. Forward driving PWM is ≥ 100; rotation is not calculated as
   differential PWM on the PC — `movement_controller.py`
4. **Webots and ESP32 actuators** (`robot_controller.py` and
   `esp32_movement_receiver.ino`) that use the gyro to rotate in place to the
   requested absolute heading and to hold a straight heading while driving.

> The PC is the "brain": it runs detection + planning + high-level control from an
> **external / overhead camera** view of the arena. The Webots controller or ESP32
> executes the gyro-based in-place rotation and straight-heading hold.

---

## Architecture

```
 overhead/phone camera (role C)  --frames-->  [ main.py brain ]
                                                |  detect car (ArUco)
                                                |  detect green spot
                                                |  plan minimal-turn path
                                                |  high-level motion commands
                                                |  (TURN / DRIVE / STOP / PARKED)
                                                v                              |
                                        [ car controller ] <--command JSON---  |
                                         Webots (role M)  or  ESP32           |
                                         gyro turn + straight hold -> motors  |
```

| File | Role |
|------|------|
| `config.py` | All tunables (green HSV, planner, forward **PWM ≥ 100**, dwell and gains). *Additions appended at the bottom.* |
| `green_spot.py` | Detects the green spot (largest green blob → centroid + long-axis orientation). |
| `planner.py` | Builds the minimal-turn **checkpoint** path (waypoints: start → corner → spot centre). |
| `movement_controller.py` | Closed-loop controller → high-level `Command(mode, pwm, turn_target_deg, heading_hold_deg)`: `TURN` (rotate **in place** to a heading), `DRIVE` (forward `pwm`, gyro-hold a heading), `STOP`, `PARKED`. |
| `autopark.py` | "Brain" that ties detection + planning + control together and shares state. |
| `net_server.py` | TCP server. Roles: `C` camera, `M` car/motor, `B` both. |
| `main.py` | Launches the brain + live viewer (car, spot, planned route line, motion command). |
| `robot_controller.py` | **Webots controller (merged camera + motor).** Auto-detects role: `B` (streams camera *and* drives motors), `M` (motors only), or `C` (camera only). Consumes the high-level command and uses the **InertialUnit (gyro)** to rotate in place to the target heading and to hold heading while driving straight. |
| `esp32_movement_receiver.ino` | ESP32 firmware: connects as role `M`, parses the high-level command, and uses its gyro for in-place turns and straight hold. |
| `phone_camera.py` | Original — stream a phone/USB camera as role `C`. |

---

## How the minimal-turn parking works

The car moves in **straight lines to sequential checkpoints** and never arcs. The
planner emits an ordered list of waypoints (checkpoints) from the car to the centre
of the green spot: **start → corner → spot centre** (an L-shape in the common case).

At each checkpoint the car:

1. **Stops in place briefly** (`STOP`, forward PWM = 0), then **turns in place**
   (a point turn — no arcing) to face the *next* checkpoint direction.
2. **Drives straight forward** until the car's *centre* reaches that checkpoint.
3. Aligns to the next checkpoint, and repeats — until the centre of the parking
   spot is reached.

The corner is placed on the image axis (horizontal or vertical) **closest to the
car's current heading**, so the car usually starts driving immediately with no
initial turn. *(optional)* A final **in-place alignment** swing onto the spot's
long axis is added only when `ALIGN_TO_SPOT = True` and the spot is not square.

Result: **1 turn in the common case** (the corner), **2 only if** the car starts
diagonal to the axes or the spot is rotated. The brain re-plans if the spot moves
or the parked car is bumped away.

> **ArUco heading angle** — the detected marker direction is printed **on screen**
> both in the live viewer (as `ArUco ±deg°` next to the car and in the top HUD)
> and, throttled, on the console (`[ArUco] id=… heading=…°`). This is the car's
> heading used by the planner/controller.
>
> **Stop-in-place at checkpoints** — when the car's centre reaches a checkpoint it
> holds still (`PWM = 0`) for a short, visible dwell (`CHECKPOINT_DWELL_TICKS`),
> then turns in place to face the next checkpoint and drives straight on. The GUI
> draws the full planned **route line** (`START → checkpoints → MIDDLE`), the
> travelled path, the active straight segment being driven, and a
> `STOPPED at checkpoint` indicator. The final checkpoint is the **middle (centre)
> of the green spot**.

---

## Running it

### 1. PC — start the brain
```bash
pip install -r requirements.txt
python main.py                 # listens on 0.0.0.0:5005
```
A window shows the car, the green spot, the planned route line, and the live high-level motion command.

### 2. Camera — give the brain an overhead view (role C)
Pick one:
* **Phone / USB camera:** `python phone_camera.py --url http://192.168.x.x:8080/video`
* **Inside Webots (recommended for testing):** add a stationary Robot with a
  Camera high above the arena and point it down at the floor. Set its controller to
  `robot_controller.py` — it auto-detects **role `C`** (camera only, since the node
  has no motors) and streams frames.

> The camera must see the **whole arena from above** so it can read the car's
> ArUco marker *and* the green spot.

### 3. Car — Webots (merged controller)
Set the car's controller to `robot_controller.py`. It auto-detects its role:
* If the robot node has **both a camera and motors**, it runs as **role `B`** —
  it streams the camera to the brain *and* drives the motors from the command the
  brain sends back. This is the single-file setup.
* Motors only → **role `M`** (receives motion commands). Camera only → **role `C`**
  (streams frames). Force a mode with `AUTOPARK_ROLE=B` / `M` / `C`.

It **transforms the high-level command into motion** using the InertialUnit (gyro):

* `TURN` → rotate **in place** to `turn_target_deg` (gyro closed-loop), then stop.
* `DRIVE` → both wheels at `pwm` (so `velocity = sign(pwm) * (|pwm|/255) * max_motor_velocity`),
  gyro-holding `heading_hold_deg` so the car tracks the straight line.
* `STOP` / `PARKED` → motors at 0.

Because the forward `DRIVE` command always uses **|pwm| ≥ 100**, the car is guaranteed
to actually move. The *rotation* is off-loaded to the robot: the brain only says
"face this heading", and the Webots/ESP32 gyro loop does the turning and stopping.

> **Gyro calibration:** set `AUTOPARK_GYRO_SIGN` (`1`/`-1`) and `AUTOPARK_GYRO_OFFSET_DEG`
> so the gyro's +yaw matches the brain's +heading (image frame). If no InertialUnit is
> present, the Webots controller falls back to a wheel-velocity heading estimate.

Open the world and press **Run**. Watch the car stop at each checkpoint, rotate in
place to face it, and drive straight to the middle of the green spot.

### 4. Car — real ESP32 (role M)
Flash `esp32_movement_receiver.ino` (set `WIFI_SSID`, `BRAIN_HOST` = your PC's LAN
IP, and the motor pins). Install an MPU6050 Arduino library for the gyro, wire the
sensor to the ESP32 I²C pins, and set `GYRO_SIGN` / `GYRO_OFFSET_DEG` for your
motor and sensor orientation. It connects as role `M` and executes the same
high-level `TURN` / `DRIVE` / `STOP` / `PARKED` protocol as Webots.

---

## Keyboard controls (main.py viewer)
| Key | Action |
|-----|--------|
| `q` / `Esc` | quit |
| `r` | reset / re-plan |
| `a` | toggle align-to-spot |
| `space` | pause / resume |
| `[` `]` | marker height −/+ 5 mm |
| `,` `.` | marker height −/+ 1 mm |
| `s` | save snapshot |

---

## Tuning (all in `config.py`)

### Green spot
* `GREEN_HSV_LOWER` / `GREEN_HSV_UPPER` — colour range of your spot. If the spot
  isn't found, lower the saturation/value floors or widen the hue.
* `GREEN_MIN_AREA_RATIO` — ignore specks smaller than this fraction of the frame.
* `GREEN_REQUIRE_INSIDE_ARENA` — restrict the search to the white floor.

### Planner
* `ALIGN_TO_SPOT` — finish aligned to the spot's long axis (adds ≤1 turn). Set
  `False` for the absolute minimum number of turns (positional park only).
* `PLAN_DRIVE_DONE_CM`, `PLAN_TURN_TOL_DEG` — arrival / alignment tolerances.

### Movement / high-level command contract
* `PWM_MIN = 100` — **minimum forward `DRIVE` PWM**. The PC never sends a forward
  value between 1 and 99 while driving; `0` means stop. Change this together with
  the actuator's `PWM_MIN`.
* `PWM_MAX = 255`, `CRUISE_PWM`, `DRIVE_DIST_GAIN` — forward speed shaping.
* `CHECKPOINT_DWELL_TICKS` — number of stopped ticks at a checkpoint before alignment.
* `DRIVE_TURN_HYST_DEG` — dead-band so tiny detection jitter doesn't flip the car
  from "drive straight" into "turn in place" mid-leg.
* The PC sends absolute `turn_target_deg` for `TURN` and `heading_hold_deg` for
  `DRIVE`; it does **not** send differential left/right turn PWM. The Webots
  `AUTOPARK_GYRO_SIGN` / `AUTOPARK_GYRO_OFFSET_DEG` settings (and the corresponding
  ESP32 constants) calibrate the gyro and motor direction.

---

## Notes / FAQ

* **"any size" green spot:** detection just takes the largest green blob, so the
  spot can be any dimensions — only its *centroid* and *long-axis orientation*
  matter for parking.
* **Why an external camera?** The ArUco marker is *on the car*, so it must be seen
  by a fixed overhead view, not by a camera carried on the car.
* **Webots gotcha:** the camera that feeds detection must be a *world-fixed*
  overhead view (not a camera that moves with the car), so the brain can read the
  car's ArUco marker and the green spot. You can either:
  - put the overhead camera on its own Robot node and set that controller's
    `AUTOPARK_ROLE=C`, or
  - put the camera **and** the car's wheels on one Robot node and let it run as
    role `B` (the merged `robot_controller.py` does both).
  If the image is rotated/mirrored, set `AUTOPARK_ROTATE` / `AUTOPARK_FLIP_H` /
  `AUTOPARK_FLIP_V` env vars.
* **One-client mode:** set the car's `AUTOPARK_ROLE=B` and it will both stream its
  own camera *and* receive the high-level motion command on the same socket
  (handy if your "car" carries the overhead-ish camera — not the usual setup here).
