# Road Sign Robot (CIS044-3 Advanced Robotics)

A ROS 2 Humble system that drives a 4WD skid-steer robot from road signs. An ESP32-CAM streams video, a CNN recognises the sign, a state machine turns it into a velocity command, and an Arduino UNO R4 WiFi drives the motors through an L298N.

| GTSRB class | Sign | Label | Robot action |
|---|---|---|---|
| 14 | Stop | `stop` | stop |
| 33 | Turn right ahead | `right` | turn right on the spot, then drive on |
| 34 | Turn left ahead | `left` | turn left on the spot, then drive on |
| 35 | Ahead only | `ahead` | drive forward |

The classifier is trained on all 43 GTSRB classes; every other class is ignored.

## Architecture

```
ESP32-CAM ─► camera_node ─/image_raw─► sign_detector ─/sign_detection─► behaviour_node ─/cmd_vel─► micro_ros_agent ─USB─► UNO R4 (r4_base) ─► L298N ─► 4 TT motors
                                         └─/sign_debug/image─► rqt_image_view          └─/robot_state
```

| Node | What it does |
|---|---|
| `camera_node` | Reads the ESP32-CAM MJPEG stream in a background thread, keeps only the newest frame, and publishes new frames on `/image_raw`, scaled down to fit 480×270. Reconnects automatically if the stream drops. |
| `sign_detector` | Classifies the centre square of each frame with TrafficSignNet. A sign is published on `/sign_detection` only after it wins 5 of the last 7 frames at ≥ 90% confidence. Publishes an annotated `/sign_debug/image`. |
| `behaviour_node` | State machine STOPPED / DRIVE / TURN_LEFT / TURN_RIGHT (logic in `behaviour_logic.py`, no ROS imports). Publishes `/cmd_vel` at 10 Hz in every state and `/robot_state` on each change. |
| `r4_base` (firmware) | Subscribes to `cmd_vel`, mixes it into left/right wheel duties and drives the L298N. The built-in 12×8 LED matrix shows the command (↑ ← → ↓ or a STOP octagon), and the onboard L LED (D13) is lit while the agent is connected. Reconnects to the agent by itself. |

**Behaviour rules:**
- From STOPPED, only `ahead` starts driving.
- While driving, `left`/`right` turn on the spot for `t_turn` seconds, and `stop` stops.
- While turning, all signs are ignored.
- After a sign is acted on, the same sign is ignored for `cooldown` seconds after the action ends, because the detector keeps re-publishing a sign while it is in view.

**Safety watchdog:** if no `cmd_vel` arrives for 500 ms, or the micro-ROS agent is lost, the firmware stops both motors and blinks the STOP octagon. `behaviour_node` publishes at 10 Hz in every state, so the watchdog only trips on real failures, such as a crashed node or a pulled cable.

## Hardware and wiring

| UNO R4 pin | Connects to | Needed? |
|---|---|---|
| D2 / D4 | L298N IN1 / IN2 (left side direction) | **required** |
| D7 / D8 | L298N IN3 / IN4 (right side direction) | **required** |
| D5 (PWM) | L298N ENA (left side speed) | optional, see [Speed control](#optional-speed-control-ena--enb) |
| D6 (PWM) | L298N ENB (right side speed) | optional, see [Speed control](#optional-speed-control-ena--enb) |
| A0 | battery divider, VBAT / 3 | optional, see [Battery monitor](#optional-battery-monitor-a0) |
| GND | L298N GND (common ground with the motor battery) | **required** |

- Left motors go to L298N OUT1/OUT2 and right motors to OUT3/OUT4. The motor battery goes to the L298N's 12 V input.
- While the R4 is powered over USB, don't also feed it from the L298N's 5 V output, because two 5 V supplies would push against each other.

## Setup (Ubuntu 22.04, ROS 2 Humble)

Use **system Python** (`/usr/bin/python3`), because `ros2 run` uses it. If a virtualenv is active, run `deactivate` first, and point PyCharm at `/usr/bin/python3`.

```bash
sudo apt install ros-humble-cv-bridge ros-humble-teleop-twist-keyboard ros-humble-rqt-image-view \
                 ros-humble-rqt-graph ros-humble-turtlesim python3-colcon-common-extensions
python3 -m pip install --user -r requirements.txt     # TF 2.15.1, NumPy < 2 (needed by cv_bridge)
python3 -c "import numpy, cv_bridge, tensorflow; print(numpy.__version__)"   # must print 1.x
```

Do not `pip install opencv-python`; OpenCV comes from apt.

**micro-ROS agent** (once, in its own workspace):
```bash
mkdir -p ~/microros_ws/src && cd ~/microros_ws
git clone -b humble https://github.com/micro-ROS/micro_ros_setup.git src/micro_ros_setup
source /opt/ros/humble/setup.bash
rosdep update && rosdep install --from-paths src --ignore-src -y
colcon build && source install/local_setup.bash
ros2 run micro_ros_setup create_agent_ws.sh && ros2 run micro_ros_setup build_agent.sh
```

**Arduino toolchain** (Arduino IDE 2 or `arduino-cli`):
```bash
arduino-cli core install arduino:renesas_uno
# micro_ros_arduino, Humble release (v2.0.8-humble), installed from its release zip:
arduino-cli config set library.enable_unsafe_install true
arduino-cli lib install --zip-path micro_ros_arduino-2.0.8-humble.zip
# Upload permission for the UNO R4 (once, then replug the board):
sudo ~/.arduino15/packages/arduino/hardware/renesas_uno/*/post_install.sh
```

**Dataset:** put the Kaggle GTSRB dataset (`Train.csv`, `Test.csv`, `Train/`, `Test/`) in `training/data/`. It is git-ignored.

## Build and test

```bash
source /opt/ros/humble/setup.bash
cd ros2_ws && colcon build --symlink-install
source install/setup.bash                       # in every new terminal
cd src/sign_robot && python3 -m pytest test -q  # 63 tests: preprocess, detector vote, behaviour logic
```

## Train the classifier

```bash
python3 training/train_trafficsignnet.py --dataset training/data --output training/output --epochs 30
```
This takes about 7 minutes on a laptop CPU (around 13 s per epoch). The script crops each image to its GTSRB ROI, uses `preprocess()` from the ROS package so training and inference can't drift apart, and copies the model and `signnames.csv` into `ros2_ws/src/sign_robot/models/`.

**Result:** 96.9% accuracy on the GTSRB test set (12,630 images).

| Sign | Precision | Recall |
|---|---|---|
| Stop | 97.5% | 100% |
| Turn right ahead | 98.1% | 100% |
| Turn left ahead | 99.2% | 100% |
| Ahead only | 99.7% | 97.4% |

## Run the robot

For the first run after any wiring change, **put the robot on a box with its wheels off the ground.**

```bash
# 1. flash the firmware (board on USB)
arduino-cli compile --fqbn arduino:renesas_uno:unor4wifi firmware/sign_robot_r4
arduino-cli upload -p /dev/ttyACM0 --fqbn arduino:renesas_uno:unor4wifi firmware/sign_robot_r4

# 2. board link (own terminal); the onboard L LED lights when connected
source /opt/ros/humble/setup.bash && source ~/microros_ws/install/local_setup.bash
ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyACM0

# 3. camera, detector and behaviour (ESP32-CAM at http://192.168.1.200:81/stream)
ros2 launch sign_robot sign_robot.launch.py
ros2 launch sign_robot sign_robot.launch.py turtlesim:=true          # also show /cmd_vel on a turtle
ros2 launch sign_robot sign_robot.launch.py source:=<url-or-index>   # other camera

# 4. watch the recogniser
ros2 run rqt_image_view rqt_image_view /sign_debug/image
```

Show `ahead` first: from STOPPED it is the only sign that starts the robot. Hold each sign so it **fills the square** drawn on the debug image. The model was trained on images cropped to the sign, so small or off-centre signs are often rejected. Box colours: grey means rejected, yellow means the frame counts as a vote, green means the vote passed.

### Wheel test with teleop

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

| Key | Matrix | Wheels |
|---|---|---|
| `i` | ↑ | all four forward |
| `j` | ← | left side backward, right side forward |
| `l` | → | left side forward, right side backward |
| `,` | ↓ | all four backward |
| `k`, or stop teleop | STOP | all stop (within 0.5 s if teleop stops) |

Other manual checks:
```bash
ros2 topic pub --once /sign_detection std_msgs/String "{data: 'ahead'}"   # skip the camera
ros2 topic echo /robot_state
ros2 bag record /sign_detection /cmd_vel /robot_state
```

## How a command becomes wheel speed

The firmware mixes `linear.x = v` (m/s) and `angular.z = w` (rad/s, positive turns left) into a duty for each side:

```
left  = (v − w · TRACK_WIDTH_M / 2) / MAX_WHEEL_SPEED      clamped to [−1, 1]
right = (v + w · TRACK_WIDTH_M / 2) / MAX_WHEEL_SPEED
```

The sign of each duty sets that side's IN pins: forward is IN1 HIGH / IN2 LOW, reverse is the opposite, and both go LOW when `|duty| < 0.02`. The size of the duty becomes PWM on ENA/ENB: `MIN_PWM + |duty| × (255 − MIN_PWM)`, so TT motors don't stall at low duty. The PWM only has an effect when ENA/ENB are wired (see below).

## Optional features

The robot runs with just the motors. The extras below can be enabled when you need them. Each one is either already in the code and only needs wiring, or written in full and commented out between marker lines:

```
// ===== ROBOT: <what it enables> — <when it applies> =====
// ...
// ===== END ROBOT =====
```

To enable a block, select the lines between the markers and press **Ctrl+/** in Arduino IDE or PyCharm. Find them all with `grep -rn "ROBOT:" firmware ros2_ws/src`. The firmware compiles as committed (45% flash, 69% RAM) and with every optional block enabled (47% flash, 70% RAM).

### Optional: speed control (ENA / ENB)

**No code change is needed.** The firmware already writes PWM to D5 (ENA) and D6 (ENB).

- **Without it** (jumpers on the L298N's ENA and ENB pins): each channel is always enabled, so every move runs at **full speed**. Direction control works normally, but `MIN_PWM` and the duty size have no effect, and the turns are full-speed spins. Both jumpers must be fitted. A channel with neither a jumper nor a wire stays switched off, and that side never moves.
- **To enable:** remove the ENA and ENB jumpers, then wire **D5 → ENA** and **D6 → ENB**. Speeds then follow the mix above. Calibrate `MIN_PWM` and `MAX_WHEEL_SPEED` (see [Calibration](#calibration)).

### Optional: battery monitor (A0)

This reads the battery through a VBAT/3 divider, publishes `std_msgs/Float32` on `battery_voltage` at 1 Hz, and refuses motion below 9.6 V: the motors stop and the STOP octagon blinks.

- **Wiring:** battery + → 20 kΩ → A0 → 10 kΩ → GND. That gives A0 = VBAT / 3, so a full 3S pack at 12.6 V reads 4.2 V, safely under 5 V.
- **Firmware:** uncomment all 8 battery blocks (rows 1, 3, 4 and 5–9 in the table below). The executor already has a free handle for the timer.
- **Only enable this when the divider is wired and the battery is connected.** Otherwise A0 reads ~0 V and the robot refuses every command.

```bash
ros2 topic echo /battery_voltage
```

### Optional: untethered Wi-Fi

This replaces the USB link with micro-ROS over UDP.

- **Firmware:** uncomment the Wi-Fi credentials block and the Wi-Fi transport block (rows 2 and 10). Fill in your network name, password and the laptop's IP address.
- **The one extra edit:** comment out `set_microros_transports();` (line 351) just above the transport block.
- **Agent:** run it over UDP instead of serial:
  ```bash
  ros2 run micro_ros_agent micro_ros_agent udp4 --port 8888
  ```
- **Never commit or push the file with your real Wi-Fi details in it.** Put the placeholders back before committing.

### Optional: calibrated turn time

`t_turn` defaults to 2.0 s. Once the robot turns on the floor, time a real 90° turn at `w_turn` and uncomment the calibrated `t_turn` block in `params.yaml` (row 11). It overrides the default.

### Optional blocks

| # | File : line | Block | Feature |
|---|---|---|---|
| 1 | `firmware/sign_robot_r4/sign_robot_r4.ino:24` | battery message type (`std_msgs/msg/float32.h`) | Battery |
| 2 | `sign_robot_r4.ino:91` | Wi-Fi credentials (`WIFI_SSID`, `WIFI_PASS`, `AGENT_IP`, `AGENT_PORT`) | Wi-Fi |
| 3 | `sign_robot_r4.ino:98` | battery constants (divider ×3, `VBAT_MIN_V` 9.6 V, 1 Hz period) | Battery |
| 4 | `sign_robot_r4.ino:116` | battery micro-ROS objects (publisher, timer, message) | Battery |
| 5 | `sign_robot_r4.ino:249` | low-battery cut-off in `updateOutputs()` | Battery |
| 6 | `sign_robot_r4.ino:267` | battery timer callback (reads A0, publishes `battery_voltage`) | Battery |
| 7 | `sign_robot_r4.ino:289` | create battery publisher + timer in `createEntities()` | Battery |
| 8 | `sign_robot_r4.ino:302` | add the battery timer to the executor | Battery |
| 9 | `sign_robot_r4.ino:314` | destroy battery publisher + timer in `destroyEntities()` | Battery |
| 10 | `sign_robot_r4.ino:353` | Wi-Fi transport `set_microros_wifi_transports(...)` | Wi-Fi |
| 11 | `ros2_ws/src/sign_robot/config/params.yaml:33` | calibrated `t_turn` for a real 90° turn | Calibration |

## Calibration

These values are marked `TODO(calibrate)` in the firmware or `params.yaml`:

| Value | Default | How to measure |
|---|---|---|
| `TRACK_WIDTH_M` | 0.14 m | wheel centre to centre, left to right |
| `MAX_WHEEL_SPEED` | 0.60 m/s | time the robot over 1 m at full duty |
| `MIN_PWM` | 110 | lowest PWM that still turns the wheels on the floor (needs ENA/ENB wired) |
| `t_turn` | 2.0 s | time a real 90° turn at `w_turn` (1.0 rad/s) |
| `v_cruise` / `w_turn` | 0.2 m/s / 1.0 rad/s | in `params.yaml`; lower them if the robot is too fast for the camera |

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| One side never moves | That channel's enable pin has neither a jumper nor a wire. Fit the ENA/ENB jumper, or wire it to D5/D6. Then check IN1–IN4 go to D2/D4/D7/D8 and the motor wires are tight in OUT1–OUT4. |
| One side spins backwards | Swap that side's two motor wires on the L298N output terminals. |
| `j` turns right and `l` turns left | The left and right motor pairs are swapped. Swap the OUT1/OUT2 and OUT3/OUT4 connections. |
| Robot won't move with the battery monitor enabled | A0 reads below 9.6 V: the divider isn't wired or the battery is low. Check with `ros2 topic echo /battery_voltage`. |
| Agent shows only `running...`, L LED stays off, uploads fail with "No device found" | The R4's USB bridge has stopped responding. **Unplug and replug the board.** |
| Agent loops `session established` → `delete_client`, no `r4_base` | The R4 core loses the last byte of serial frames over 42 bytes. The firmware's `arduino_transport_write` override (calls `Serial.flush()`) fixes this. Keep it. |
| Uploads fail with "No device found" after a fresh install | The UNO R4 udev rule is missing. Run `post_install.sh` (see Setup), then replug. |
| `camera_node` keeps warning "cannot open camera source" | The ESP32-CAM serves **one client at a time**. Close its web page, any other viewer, and any old `camera_node`. |
| `/image_raw` arrives at ~1 Hz or not at all | The image is too big for Fast DDS shared memory (512 KB). Keep `width`/`height` at 480×270 or smaller. |
| `_ARRAY_API not found` | NumPy 2 was installed. Reinstall with `pip install --user "numpy<2"`. |
| CUDA / cuDNN errors when `sign_detector` starts | Harmless: there is no GPU, so TensorFlow runs on the CPU. |

Never print to `Serial` in the firmware: micro-ROS uses the USB serial port, and any extra bytes corrupt it.

## Repository layout

```
training/train_trafficsignnet.py   training, evaluation, export (TrafficSignNet, TF 2.15)
training/signnames.csv             names of all 43 GTSRB classes
training/output/                   model, training_plot.png, confusion_matrix.png, classification_report.txt
ros2_ws/src/sign_robot/            the ROS 2 package (ament_python)
  sign_robot/preprocess.py         image preprocessing shared by training and the detector
  sign_robot/camera_node.py  sign_detector.py  behaviour_logic.py  behaviour_node.py
  launch/sign_robot.launch.py      config/params.yaml      models/      test/
firmware/sign_robot_r4/            UNO R4 WiFi micro-ROS firmware
```
