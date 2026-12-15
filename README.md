# 🤖 nano-explorer
[![CI Tests](https://github.com/ahestevenz/nano-explorer/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ahestevenz/nano-explorer/actions/workflows/tests.yml)
[![Lint](https://github.com/ahestevenz/nano-explorer/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/ahestevenz/nano-explorer/actions/workflows/lint.yml)
[![Python](https://img.shields.io/badge/python-3.6-blue.svg)](https://www.python.org/downloads/release/python-360/)
[![JetPack](https://img.shields.io/badge/JetPack-4.6.1-green.svg)](https://developer.nvidia.com/embedded/jetpack)
[![Platform](https://img.shields.io/badge/platform-Jetson%20Nano-76b900.svg)](https://developer.nvidia.com/embedded/jetson-nano)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A modular command-line toolkit for the **Waveshare JetBot** powered by the **NVIDIA Jetson Nano 4GB (Maxwell, B01)**.

Covers basic motion, computer vision, navigation and ML experiments — all driven from a single CLI entry point.

---

## Platform

| Component   | Version                          |
|-------------|----------------------------------|
| JetPack     | 4.6.1 (L4T 32.7.1)              |
| OS          | Ubuntu 18.04 aarch64             |
| Python      | 3.6                              |
| CUDA        | 10.2                             |
| cuDNN       | 8.2                              |
| TensorRT    | 8.2                              |
| OpenCV      | 4.1.1 (JetPack bundled)          |
| PyTorch     | 1.10.0 (Jetson wheel)            |
| TorchVision | 0.11.0                           |

> ⚠️ PyTorch ≥ 1.11 requires Python ≥ 3.7 and is **not** compatible with JetPack 4.6.x on the Nano.


## Installation

See [doc/jetbot-setup.md](doc/jetbot-setup.md) for full Jetson Nano setup instructions.

```bash
git clone https://github.com/ahestevenz/nano-explorer.git
cd nano-explorer
pip3 install -e .
```

---

## Usage

```
nano-explorer <group> <command> [options]
```

### Motion Operations

Stream is **on by default** for all motion commands. Pass `--no-stream` to disable.

```bash
# Teleoperation via keyboard (arrow keys) — stream on by default
nano-explorer motion teleop
nano-explorer motion teleop --speed SPEED              # motor speed 0.0-1.0 (default: 0.3)
nano-explorer motion teleop --turn-gain GAIN           # differential turn gain 0.0-1.0 (default: 0.5)
nano-explorer motion teleop --mode {auto,arrows,pynput,stdin}
nano-explorer motion teleop --stream-port PORT
nano-explorer motion teleop --no-stream                # disable MJPEG stream

# Camera streaming only
nano-explorer motion stream
nano-explorer motion stream --mode {mjpeg,opencv}
nano-explorer motion stream --port PORT
nano-explorer motion stream --width W --height H --fps FPS

# Collision avoidance — stream on by default
nano-explorer motion collision
nano-explorer motion collision --model PATH            # path to .pth or .engine
nano-explorer motion collision --threshold T           # blocked probability threshold (default: 0.6)
nano-explorer motion collision --speed SPEED
nano-explorer motion collision --stream-port PORT
nano-explorer motion collision --no-stream
```

#### Motor calibration

Cheap DC gear motors commonly differ 5-15% in actual speed at the same commanded value, even
between two units of the same model — `lib/motor.py` sends both wheels the same speed with no
compensation, so this shows up as the robot arcing to one side when told to drive straight.
Calibrate a per-wheel power trim to fix it:

```bash
python tools/calibrate_motors.py --wheelbase 10.4              # wheelbase in cm is required
python tools/calibrate_motors.py --wheelbase 10.4 --speed 0.3 --duration 2.0   # defaults shown
```

`--wheelbase` is the distance between the two wheels' ground-contact points, in centimetres —
measure it once with a ruler or calipers (it doesn't change unless you change the chassis).
There's no baked-in default, since a wrong wheelbase silently skews the whole calibration.

This works by **measuring, not guessing**: rather than eyeballing live drift and nudging a trim
value key-press by key-press (hard to do well — you can't watch the robot and react on a
keyboard in the same instant), it drives a fixed, repeatable test and asks you to measure the
result with a tape measure. From that measurement plus the wheelbase, it computes the exact
trim correction directly from differential-drive kinematics — no guessing, and it converges in
1-2 test drives instead of many:

1. Mark a straight reference line on the floor (tape, a rug seam, a row of tiles) with ~2m of
   clear space ahead, and place the robot's center at one end, facing along it.
2. Press ENTER to run a test drive (forward at `--speed` for `--duration`).
3. Once it stops, measure with a tape measure and enter when prompted: how far forward it
   travelled along the line, and how far off the line it ended up (and to which side — judged
   from where you *started*, watching it drive away, same frame as the teleop arrow keys; not
   from wherever you're standing after walking up to it to measure, which is mirrored).
4. The tool computes and applies the corrected trim from those two numbers.
5. Press ENTER again to run a verification drive with the new trim — it should track much
   closer to the line now. Repeat steps 3-5 once more to refine further if needed.
6. Press `s` + ENTER to save — writes `left_trim` / `right_trim` to
   `~/.nano-explorer/config/motors/trim.yaml` (backing up any existing file first), which every
   command using `MotorController` then picks up automatically. Press `q` + ENTER at any point
   to quit without saving.

Trim lives in `~/.nano-explorer/config/motors/trim.yaml`, not `~/.nano-explorer.env` — a real
(exported) shell env var silently overrides a same-named `.env` file entry in pydantic's
`BaseSettings`, which made a stale export from an earlier debugging session indistinguishable
from a freshly calibrated value. A plain YAML file read directly has no such hidden precedence.
It also isn't the package's own bundled `config/motors/trim.yaml` — that's just the default
copied into `~/.nano-explorer/config/` the first time it's needed, so a `pip install --upgrade`
can never wipe a calibrated trim. See `config/README.md` for the full mechanism.

See the script's docstring for the kinematics derivation and the small-angle approximation it
relies on.

### Computer Vision & Detection

All vision commands stream the annotated feed (**on by default**) and allow driving the robot
with arrow keys simultaneously. Pass `--no-stream` to disable the stream.

```bash
# Object detection (jetson-inference or OpenCV DNN)
nano-explorer vision detect
nano-explorer vision detect --config YAML              # model config (default: ~/.nano-explorer/config/models/detection.yaml)
nano-explorer vision detect --threshold T              # confidence threshold (default: 0.5)
nano-explorer vision detect --speed SPEED --turn-gain GAIN
nano-explorer vision detect --stream-port PORT
nano-explorer vision detect --no-stream

# Face and people detection
nano-explorer vision faces
nano-explorer vision faces --config YAML               # model config (default: ~/.nano-explorer/config/models/face.yaml)
nano-explorer vision faces --speed SPEED --turn-gain GAIN
nano-explorer vision faces --stream-port PORT
nano-explorer vision faces --no-stream

# Object / colour / blob tracking
nano-explorer vision track
nano-explorer vision track --mode {color,blob,object}  # tracking mode (default: color)
nano-explorer vision track --color {red,green,blue,yellow,orange}
nano-explorer vision track --label CLASS               # COCO class for mode=object (default: person)
nano-explorer vision track --speed SPEED
nano-explorer vision track --stream-port PORT
nano-explorer vision track --no-stream

# Semantic segmentation (jetson-inference segNet)
nano-explorer vision segment
nano-explorer vision segment --config YAML             # model config (default: ~/.nano-explorer/config/models/segmentation.yaml)
nano-explorer vision segment --speed SPEED --turn-gain GAIN
nano-explorer vision segment --stream-port PORT
nano-explorer vision segment --no-stream

# Human pose estimation (trt_pose)
nano-explorer vision pose
nano-explorer vision pose --config YAML                # model config (default: ~/.nano-explorer/config/models/pose.yaml)
nano-explorer vision pose --speed SPEED --turn-gain GAIN
nano-explorer vision pose --stream-port PORT
nano-explorer vision pose --no-stream

# Gesture-based robot control (trt_pose)
nano-explorer vision gesture
nano-explorer vision gesture --config YAML
nano-explorer vision gesture --speed SPEED
nano-explorer vision gesture --stream-port PORT
nano-explorer vision gesture --no-stream
```

#### Recognised Gestures

`vision gesture` doesn't run a dedicated gesture-recognition model — it feeds `trt_pose`
skeleton keypoints (shoulders, wrists, hips) into a simple rule-based classifier
(`lib/vision/gesture.py`). Only the **first detected person** is used, and only whole-arm
position is considered — there's no hand/finger tracking, so gestures like a fist or a wave
aren't recognised. Poses are described from the operator's point of view, facing the camera.

Unlike the other vision commands above, gestures drive the motors directly, so arrow-key
teleop isn't available here — press `q` (or Ctrl+C) to stop.

| | | | | |
|:---:|:---:|:---:|:---:|:---:|
| <img src="doc/images/gestures/forward.svg" width="120"><br>**forward** | <img src="doc/images/gestures/backward.svg" width="120"><br>**backward** | <img src="doc/images/gestures/left.svg" width="120"><br>**turn left** | <img src="doc/images/gestures/right.svg" width="120"><br>**turn right** | <img src="doc/images/gestures/stop.svg" width="120"><br>**stop** |

| Gesture | Rule (normalised keypoint coords) | Command |
|---|---|---|
| Both arms raised above shoulders | `wrist_y < shoulder_y - 0.05` (both sides) | `forward` |
| Both arms lowered below hips | `wrist_y > hip_y + 0.05` (both sides) | `backward` |
| Left arm extended out to the side | left wrist left of left shoulder, right arm relaxed | `left` (turn) |
| Right arm extended out to the side | right wrist right of right shoulder, left arm relaxed | `right` (turn) |
| T-pose — both arms level with shoulders | `abs(wrist_y - shoulder_y) < 0.05` (both sides) | `stop` |
| No person, or keypoints not visible | — | `stop` |

A gesture is re-evaluated every frame with no debounce/hold, so a pose that flickers between
two states will flicker the motor command too.

### Navigation & Mapping (Experimental)

Stream is **on by default** for all commands. Arrow keys drive the robot while the command runs; press `q` to stop.

#### Navigation

```bash
# Colour-line following (classical HSV threshold)
nano-explorer nav line-follow
nano-explorer nav line-follow --config YAML            # config (default: ~/.nano-explorer/config/models/line_follow.yaml)
nano-explorer nav line-follow --speed SPEED            # forward speed 0.0-1.0 (default: 0.3)
nano-explorer nav line-follow --turn-gain GAIN         # differential turn gain 0.0-1.0 (default: 0.5)
nano-explorer nav line-follow --stream-port PORT
nano-explorer nav line-follow --no-stream

# Road following via regression CNN (steering angle output)
nano-explorer nav road-follow
nano-explorer nav road-follow --model PATH             # trained .pth or .engine model
nano-explorer nav road-follow --speed SPEED
nano-explorer nav road-follow --turn-gain GAIN
nano-explorer nav road-follow --stream-port PORT
nano-explorer nav road-follow --no-stream

# AprilTag / ArUco fiducial marker navigation
nano-explorer nav apriltag
nano-explorer nav apriltag --config YAML               # config (default: ~/.nano-explorer/config/models/apriltag.yaml)
nano-explorer nav apriltag --speed SPEED
nano-explorer nav apriltag --turn-gain GAIN
nano-explorer nav apriltag --stream-port PORT
nano-explorer nav apriltag --no-stream
```

#### Mapping

> `map slam` needs the ORB-SLAM2 Python bindings or pyorbslam (ORB-SLAM3), whichever `backend:`
> in `~/.nano-explorer/config/models/slam.yaml` selects (bundled default: `orbslam2`).
> `map slam --gyro-aid`, `map imu-check` and `map record` need the BNO055 IMU on I2C bus 0.
> See [doc/jetbot-setup.md](doc/jetbot-setup.md) (Steps 9a/9b and 12).

```bash
# Monocular visual odometry (ORB / SIFT / AKAZE feature tracking)
nano-explorer map odometry
nano-explorer map odometry --config YAML               # config (default: ~/.nano-explorer/config/models/odometry.yaml)
nano-explorer map odometry --speed SPEED               # motor speed 0.0-1.0 (default: 0.3)
nano-explorer map odometry --turn-gain GAIN            # turn gain 0.0-1.0 (default: 0.5)
nano-explorer map odometry --stream-port PORT
nano-explorer map odometry --no-stream

# Monocular SLAM — ORB-SLAM2 or ORB-SLAM3 backend (set in slam.yaml)
# Stream shows a live top-down trajectory map with camera picture-in-picture
nano-explorer map slam
nano-explorer map slam --config YAML                   # config (default: ~/.nano-explorer/config/models/slam.yaml)
nano-explorer map slam --speed SPEED                   # motor speed 0.0-1.0 (default: 0.2)
nano-explorer map slam --turn-gain GAIN                # turn gain 0.0-1.0 (default: 0.5)
nano-explorer map slam --stream-port PORT
nano-explorer map slam --no-stream
nano-explorer map slam --visualize                     # debug view: keypoints + frame-to-frame matches
nano-explorer map slam --no-auto-recover               # don't reverse your last moves when tracking is lost
nano-explorer map slam --max-exposure-ms MS            # cap auto-exposure (e.g. 10) to reduce motion blur; needs good light
nano-explorer map slam --gyro-aid                      # orbslam3 only: the BNO055 gyro predicts turns (see below)

# IMU and camera checks
nano-explorer map imu-check                            # BNO055 readings and sampling timing
nano-explorer map imu-check -t 30 --load               # 30 s, other cores busy (as during SLAM)
nano-explorer map imu-check --rate HZ --bus N          # defaults: 200 Hz, bus 0
nano-explorer map camera-check                         # frame timing; picks the frame timestamp source
nano-explorer map camera-check -t 20 --fps 30 --max-exposure-ms MS --load

# Record camera + IMU as a EuRoC dataset while you drive (for offline SLAM / Kalibr)
nano-explorer map record --out DIR                     # until q / Ctrl+C
nano-explorer map record --out DIR -t 120              # stop after 120 s
nano-explorer map record --out DIR --imu-only -t 10800 # IMU only, robot still (Allan variance)
nano-explorer map record --out DIR --fps 30 --max-exposure-ms MS --png-compression 1
nano-explorer map record --out DIR --queue-frames 600  # frames held in RAM while the SD card catches up
nano-explorer map record --out DIR --rate HZ --bus N   # IMU rate / bus (defaults: 200 Hz, bus 0)
nano-explorer map record --out DIR --stream            # MJPEG view while recording (costs CPU)
nano-explorer map record --out DIR --speed SPEED --turn-gain GAIN
```

Recordings are checked and post-processed on the laptop with the scripts in
[`helpers/`](#laptop-helpers-helpers).

##### Reading the map view

The stream shows the **current map only**, seen from above with the map's starting direction
pointing up. The hollow circle is where the map started, the filled circle is the robot now, and
the yellow arrow is the camera's heading, so a turn in place shows up as the arrow rotating.

A single camera can't keep its bearings once tracking has been lost for too long: ORB-SLAM3 then
stores the map and starts a new one, with its own origin, heading and scale. Earlier maps are drawn
as thumbnails along the bottom right (the three most recent, each in its own axes, since they
aren't connected to the current map), the overlay says `map #N · … earlier maps in thumbnails`,
and the log prints a warning each time. When the robot later sees a place from an earlier map,
ORB-SLAM3 merges the two, the log says so, and the merged path appears in the main view again.

How long ORB-SLAM3 keeps trying to relocalize before giving up is set by
`System.RecentlyLostSeconds` in `~/.nano-explorer/config/models/orbslam3_mono.yaml`
(`orbslam3_mono_gyro.yaml` with `--gyro-aid`; bundled default 8 s; upstream ORB-SLAM3 hard-codes 3 s). It needs pyorbslam built from the nano-explorer
fork: an older build always uses 3 s, and nano-explorer logs a warning if the setting asks for
something else. Auto-recovery replays up to that window minus 1 s (at most 8 s) of your moves.
Merged paths in the main view also need the fork; older builds still show thumbnails.

With DEBUG logging, each frame line includes `t_slam` (time inside ORB-SLAM), `t_traj` (fetching
the trajectory) and `t_view` (drawing and streaming the map), to show where frame time goes.

##### Driving for SLAM

- **Light and texture matter most.** Daylight or a lamp on the scene, and point the camera at
  textured things (shelves, posters, clutter), not plain walls or floor.
- **Start by driving forward** for a couple of seconds. A map can't initialize while parked or
  while turning in place.
- **Turn in short taps with a pause between them**, and drive forward a little between taps so
  new map points are added as the view rotates. A long, held turn is the most common way to lose
  tracking.
- **When tracking is lost, let go of the keys.** Auto-recovery replays your last moves in reverse
  to bring the camera back to the mapped view, and hands control back as soon as it relocalizes.
  Press any arrow key to take over at any time.
- **When re-initializing, drive slowly** (`--speed 0.1`–`0.15`). Fast motion moves features
  further between frames than the initializer searches.

##### Gyro-aided tracking (`--gyro-aid`, experimental)

Monocular SLAM mostly loses tracking during turns: its constant-velocity guess of where the camera
is now is wrong as soon as a turn starts or stops. With `--gyro-aid`, the BNO055's yaw rate (the
rotation about the vertical) replaces the rotation of that guess, so tracking can follow the turn.
ORB-SLAM3 stays monocular: no IMU initialization, and the scale still comes from the camera alone.

- **Needs:** `backend: orbslam3` in `~/.nano-explorer/config/models/slam.yaml`; pyorbslam built
  from the fork's `jetson-b01-maxwell` branch at `4dd9163` or later (the command refuses to start
  if the build doesn't report the gyro aid on); the BNO055 on I2C bus 0.
- **Settings:** `~/.nano-explorer/config/models/orbslam3_mono_gyro.yaml`. Same camera as
  `orbslam3_mono.yaml` but 2000 features, plus `GyroAid.UpAxis` (the vertical in the IMU's
  frame, measured at rest) and `GyroAid.TimeShiftMs` (Kalibr's camera-IMU time offset). Both
  depend on how the IMU is mounted: re-measure them if you move it.
- **What to expect** (offline, on recordings played back at ~6 fps; not yet measured on the
  robot): tracked time up from 32 % to 41 % on average, losses down from 10 to 6 per run,
  never clearly worse than without. Very fast turns (above ~90 °/s) still lose tracking. At ~3 fps
  most of the gain is gone, so the tracking loop needs to run at 5–6 fps or more.
- If the IMU stops answering mid-run, the log says so and SLAM carries on without the gyro.
  At the end of a run, the log reports the IMU samples sent and how many frames the gyro
  predicted.

##### Camera calibration

The bundled SLAM settings (`orbslam2_mono.yaml`, `orbslam3_mono.yaml`,
`orbslam3_mono_gyro.yaml`, `orbslam3_mono_inertial.yaml`, seeded on first use into
`~/.nano-explorer/config/models/`) ship with intrinsics calibrated for this robot's IMX219 CSI
camera at 640x480. Monocular initialization is sensitive to these being close to correct — wrong
values are a common reason it keeps rejecting its own initial map (`Wrong initialization,
reseting...`). With a different camera or lens, calibrate against a printed checkerboard before
your first `map slam` run. The tool patches `orbslam2_mono.yaml` only: copy the `Camera.*`
values into the ORB-SLAM3 files yourself.

```bash
# Runs on the Nano — needs the camera. Streams live corner detection over MJPEG so you
# can position the board without a monitor attached.
python tools/calibrate_camera.py
python tools/calibrate_camera.py --board-cols 9 --board-rows 6 --samples 15  # defaults shown
python tools/calibrate_camera.py --camera usb --stream-port 8090
python tools/calibrate_camera.py --update-config   # back up + patch orbslam2_mono.yaml in place
python tools/calibrate_camera.py --apply-from ~/.nano-explorer/config/models/orbslam2_mono.calibrated.yaml
                                                    # re-apply a previous result, no recapture
```

Open the printed stream URL, hold the checkerboard in view, press `c` to capture each sample
(needs a detected board), and `q` when done to run the fit. See the script's docstring for the
full step-by-step procedure and guidance on how many captures to take.

---

## Laptop helpers (`helpers/`)

Scripts that run on a laptop, not the robot, mostly on `map record` datasets. Each script's
docstring has the full usage.

| Script | What it does |
|---|---|
| `helpers/check_recording.py` | Checks recordings (layout, lost or late frames, IMU rate and gaps); `--write-times` writes a trimmed frame list |
| `helpers/fix_gyro_scale.py` | Rescales the gyro in recordings made before `lib/imu.py` applied its scale correction |
| `helpers/shift_imu_time.py` | Applies Kalibr's camera-IMU time offset to recordings (moves the IMU stamps) |
| `helpers/orbslam3_offline/` | Docker image that runs ORB-SLAM3 on recordings: modes `mono`, `mono_inertial`, `mono_gyro`; `STEP=5` plays them back at about the robot's live rate |

```bash
python3 helpers/check_recording.py ~/recordings/seq*
python3 helpers/shift_imu_time.py ~/recordings/seq*
docker build -t orbslam3-offline helpers/orbslam3_offline
docker run --rm -e MODES="mono mono_gyro" -e STEP=5 \
  -v ~/recordings:/recordings:ro -v "$PWD/config/models":/config:ro \
  -v ~/orbslam3_results:/results orbslam3-offline seq01
```

---

## Data Pipeline Tools

Data collection and training scripts for nano-explorer's ML models (collision avoidance,
road following) now live in a separate repo:
[nano-explorer-ml-tools](https://github.com/ahestevenz/nano-explorer-ml-tools).

Training scripts there are portable (any machine with PyTorch); collection scripts drive
the physical robot, so they need nano-explorer installed editable in the same environment
(`pip install -e /path/to/nano-explorer`) and must run on the Nano. See that repo's README
for full usage. Trained `.pth` files get copied into this repo's `assets/models/` (or pointed
at directly via `--model` / the relevant `NANO_*_MODEL_PATH` env var) once ready.

---

## Configuration

All model paths, camera parameters and detection thresholds live in `config/`.
Edit the relevant YAML before running a command — no source changes needed.

See [`config/README.md`](config/README.md) for field descriptions.

---

## Running Tests

```bash
# All tests
python3 -m pytest tests/ -v

# Single group
python3 -m pytest tests/vision/ -v
```

---

## Development

### Environment disclaimer

The development and production environments are intentionally different due to the constraints of the Jetson Nano hardware.

| | Development (laptop/CI) | Production (Jetson Nano) |
|---|---|---|
| Python | 3.8 + | 3.6 (JetPack 4.6.1) |
| PyTorch | Latest pip wheel | 1.10.0 NVIDIA aarch64 wheel |
| OpenCV | `opencv-python-headless` (pip) | 4.1.1 bundled with JetPack |
| CUDA / TensorRT | Not available | CUDA 10.2, TensorRT 8.2 |
| Hardware libs | Mocked / absent | `Jetson.GPIO`, `adafruit-*`, etc. |

Hardware-specific packages (`orbslam2`, `pyorbslam`, `pycuda`, `pupil-apriltags`, `trt_pose`, `torch2trt`, `Adafruit-PCA9685`, `Jetson.GPIO`) cannot be installed on a standard x86 machine and are **not** listed as pip dependencies. See [`doc/jetbot-setup.md`](doc/jetbot-setup.md) for Nano-side installation instructions.

#### Test suite scope

The test suite is designed to verify **internal logic** (frame processing, config validation, algorithm correctness, motor command calculations) rather than hardware integration. Hardware modules are replaced with `MagicMock` stubs at import time when the real packages are unavailable, so the same test suite runs unchanged both locally and in CI.

CI passes on every push and pull request to confirm that the core logic is sound. It does **not** guarantee that the code will behave identically on the Nano — differences in library versions, camera drivers, and CUDA behaviour mean that **on-device testing remains essential** before any deployment.

---

### Setup

```bash
pip install pre-commit black ruff pylint
pre-commit install   # registers the git hook
```

### Running the checks manually

```bash
# Run all hooks against every file
pre-commit run --all-files

# Or run individual tools
ruff check lib/ commands/        # linter
ruff format lib/ commands/       # formatter check
black --check lib/ commands/     # format check
pylint lib/ commands/            # static analysis
```

### Tools

| Tool | Role |
|---|---|
| [ruff](https://docs.astral.sh/ruff/) | Linter + import sorter (replaces flake8 + isort) |
| [black](https://black.readthedocs.io/) | Opinionated code formatter |
| [pylint](https://pylint.readthedocs.io/) | Deep static analysis |
| [pre-commit](https://pre-commit.com/) | Git hook manager — runs all of the above on commit |

The same checks run automatically in CI on every push and pull request via GitHub Actions.

---

## Contributing

1. Fork → branch → PR against `main`
2. All new code must pass `flake8` and include a matching test
3. CI runs automatically on every push and pull request

---

## License

MIT — see [LICENSE](LICENSE).
