// sign_robot_r4.ino - micro-ROS base controller for the Road Sign Robot
// Board: Arduino UNO R4 WiFi (FQBN arduino:renesas_uno:unor4wifi)
// Library: micro_ros_arduino (Humble release)
//
// Role in the system:
//   behaviour_node --/cmd_vel--> micro_ros_agent --USB serial--> this sketch (node "r4_base")
//
// The sketch subscribes to cmd_vel (geometry_msgs/Twist) and:
//   * NOW: shows the command on four LEDs (left / forward / stop / right) and
//     as an arrow / stop symbol on the board's built-in 12x8 LED matrix.
//   * LATER (real robot): also drives a 4WD skid-steer chassis through an L298N.
// The robot-only code is already written below, but commented out in marked
// ROBOT blocks (find them with: grep -n "===== ROBOT"). Uncommenting them
// (Ctrl+/) is the only change needed - see README "Enabling the real robot".
//
// Safety: a watchdog stops everything (and blinks the red LED) if no cmd_vel
// arrives for 500 ms or the micro-ROS agent is lost. behaviour_node publishes
// at 10 Hz in every state, so the watchdog only trips on real failures.
//
// No Serial.print anywhere: micro-ROS owns the USB serial port and any extra
// bytes would corrupt the transport. The onboard LED (D13) shows the agent link.

#include <micro_ros_arduino.h>

#include <rcl/rcl.h>
#include <rcl/error_handling.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <rmw_microros/rmw_microros.h>
#include <geometry_msgs/msg/twist.h>
#include <Arduino_LED_Matrix.h>  // built-in 12x8 matrix; ships with the UNO R4 board package

// ===== ROBOT: battery message type — uncomment when the battery divider on A0 is wired =====
// #include <std_msgs/msg/float32.h>
// ===== END ROBOT =====

// ----------------------------------------------------------------- serial transport fix
// UNO R4 core bug workaround. micro-ROS frames longer than 42 bytes leave the
// framing layer in several Serial.write() calls. On the R4, UART::write()
// returns while its last byte is still being shifted out, so the next write
// starts too early and one byte is lost: every frame > 42 bytes (e.g. the
// "create node" request) then fails its CRC at the agent, which shows up as an
// endless "session established" / "delete_client" loop and no r4_base node.
// Waiting for TX_COMPLETE with Serial.flush() after each chunk fixes it.
// This overrides the library's weak default; the Wi-Fi transport is unaffected.
// (Signature must match the declaration in micro_ros_arduino.h.)
extern "C" size_t arduino_transport_write(struct uxrCustomTransport *transport, const uint8_t *buf,
                                          size_t len, uint8_t *errcode) {
  (void)transport;
  (void)errcode;
  size_t sent = Serial.write(const_cast<uint8_t *>(buf), len);  // R4 core takes non-const
  Serial.flush();
  return sent;
}

// ----------------------------------------------------------------- pins
// LED pins (active now, also kept on the real robot)
const uint8_t PIN_LED_LEFT    = 9;   // yellow, 680 ohm
const uint8_t PIN_LED_FORWARD = 10;  // green,  680 ohm
const uint8_t PIN_LED_STOP    = 11;  // red,    680 ohm
const uint8_t PIN_LED_RIGHT   = 12;  // yellow, 680 ohm
const uint8_t PIN_LED_LINK    = LED_BUILTIN;  // D13: on while the agent is connected

// L298N pins (used only inside ROBOT blocks; fixed by the wiring design)
const uint8_t PIN_IN1 = 2;   // left side direction
const uint8_t PIN_IN2 = 4;   // left side direction
const uint8_t PIN_ENA = 5;   // left side speed (PWM)
const uint8_t PIN_ENB = 6;   // right side speed (PWM)
const uint8_t PIN_IN3 = 7;   // right side direction
const uint8_t PIN_IN4 = 8;   // right side direction
const uint8_t PIN_VBAT = A0; // battery divider, reads VBAT / 3

// ----------------------------------------------------------------- timing / thresholds
const uint32_t CMD_TIMEOUT_MS     = 500;   // watchdog: stop if cmd_vel is older than this
const uint32_t BLINK_HALF_MS      = 250;   // 2 Hz blink = 250 ms on, 250 ms off
const float    DEAD_BAND          = 0.05;  // |v| or |w| below this counts as zero for the LEDs
const float    DUTY_DEAD_BAND     = 0.02;  // |duty| below this switches a motor side off
const uint32_t AGENT_PING_WAIT_MS = 500;   // how often to look for the agent while waiting
const uint32_t AGENT_CHECK_MS     = 200;   // how often to check the agent while connected
const int      PING_TIMEOUT_MS    = 100;
const uint8_t  PING_ATTEMPTS      = 1;
const uint32_t SPIN_TIMEOUT_MS    = 10;    // short, so LED blinking stays smooth
const size_t   EXECUTOR_HANDLES   = 2;     // cmd_vel subscription + (ROBOT) battery timer

// ----------------------------------------------------------------- wheel constants
// Live on purpose: computeWheelDuties() uses them now, they do nothing on their own.
const float TRACK_WIDTH_M   = 0.14;  // TODO(calibrate): measure wheel centre to centre
const float MAX_WHEEL_SPEED = 0.60;  // TODO(calibrate): time the robot over 1 m at full duty
const int   MIN_PWM         = 110;   // TODO(calibrate): lowest PWM that turns the wheels on the floor

// ----------------------------------------------------------------- LED matrix frames
// 12x8 bitmaps for ArduinoLEDMatrix::loadFrame(): 96 pixels row by row, the
// first (top-left, USB connector on the left) pixel in the top bit of word 0.
// Generated from the ASCII art shown; O = LED on.
//        OO                OO              O                    O
//       OOOO               OO             OO                    OO
//      OOOOOO              OO            OOOOOOOOO         OOOOOOOOO
//     OOOOOOOO             OO            OOOOOOOOO         OOOOOOOOO
//        OO             OOOOOOOO          OO                    OO
//        OO              OOOOOO            O                    O
//        OO               OOOO
//        OO                OO
//     FORWARD            REVERSE          LEFT               RIGHT
const uint32_t FRAME_FORWARD[3] = {0x0600F01F, 0x83FC0600, 0x60060060};
const uint32_t FRAME_REVERSE[3] = {0x06006006, 0x00603FC1, 0xF80F0060};
const uint32_t FRAME_LEFT[3]    = {0x00010030, 0x07FC7FC3, 0x00100000};
const uint32_t FRAME_RIGHT[3]   = {0x00000800, 0xC3FE3FE0, 0x0C008000};
// STOP: a filled octagon (rows 4, 6, 8, 8, 8, 8, 6, 4 LEDs wide, centred)
const uint32_t FRAME_STOP[3]    = {0x0F01F83F, 0xC3FC3FC3, 0xFC1F80F0};
const uint32_t FRAME_BLANK[3]   = {0x00000000, 0x00000000, 0x00000000};

// ===== ROBOT: Wi-Fi credentials — uncomment when the robot runs untethered over Wi-Fi =====
//char WIFI_SSID[]     = "SLT FIBRE_929";       // TODO(calibrate): your network name
//char WIFI_PASS[]     = "hansanaHA@021027";   // TODO(calibrate): your network password
//char AGENT_IP[]      = "192.168.1.45";   // TODO(calibrate): laptop IP running micro_ros_agent udp4
//const uint16_t AGENT_PORT = 8888;
// ===== END ROBOT =====

// ===== ROBOT: battery constants — uncomment when the battery divider on A0 is wired =====
// const float    VBAT_DIVIDER    = 3.0;    // divider ratio: A0 sees VBAT / 3
// const float    ADC_REF_V       = 5.0;
// const float    ADC_MAX         = 1023.0; // UNO R4 analogRead defaults to 10 bits
// const float    VBAT_MIN_V      = 9.6;    // refuse motion below this (3S Li-ion ~3.2 V/cell)
// const uint32_t BATTERY_PERIOD_MS = 1000; // 1 Hz battery_voltage publish
// ===== END ROBOT =====

// ----------------------------------------------------------------- micro-ROS objects
rcl_allocator_t   allocator;
rclc_support_t    support;
rcl_node_t        node;
rcl_subscription_t cmd_sub;
rclc_executor_t   executor;
geometry_msgs__msg__Twist cmd_msg;

ArduinoLEDMatrix matrix;

// ===== ROBOT: battery micro-ROS objects — uncomment when the battery divider on A0 is wired =====
// rcl_publisher_t   battery_pub;
// rcl_timer_t       battery_timer;
// std_msgs__msg__Float32 battery_msg;
// volatile bool     battery_low = false;
// ===== END ROBOT =====

// Agent connection state machine (from micro_ros_arduino's reconnection example)
enum AgentState { WAITING_AGENT, AGENT_AVAILABLE, AGENT_CONNECTED, AGENT_DISCONNECTED };
AgentState agent_state = WAITING_AGENT;

// Latest command, written by handleCmd()
float    cmd_v = 0.0f;
float    cmd_w = 0.0f;
uint32_t cmd_time_ms = 0;
bool     cmd_received = false;

// ----------------------------------------------------------------- helpers
// Runs X at most once every MS milliseconds (per call site). No delay().
#define EXECUTE_EVERY_N_MS(MS, X)              \
  do {                                         \
    static uint32_t last_ms_ = 0;              \
    if (millis() - last_ms_ >= (MS)) {         \
      X;                                       \
      last_ms_ = millis();                     \
    }                                          \
  } while (0)

#define RCCHECK_BOOL(fn)                       \
  do {                                         \
    if ((fn) != RCL_RET_OK) { return false; }  \
  } while (0)

// Used where a failure can't be acted on (e.g. tearing down after the agent
// vanished). Plain (void) does not silence GCC's warn_unused_result.
#define RC_IGNORE(fn)                          \
  do {                                         \
    rcl_ret_t rc_ignored_ = (fn);              \
    (void)rc_ignored_;                         \
  } while (0)

static bool blinkPhase() {
  return (millis() / BLINK_HALF_MS) % 2 == 0;
}

// Show a frame on the LED matrix. Only reloads when the frame changes: the
// matrix is refreshed from a timer interrupt, loop() just swaps its buffer.
static void showFrame(const uint32_t *frame) {
  static const uint32_t *shown = nullptr;
  if (frame != shown) {
    matrix.loadFrame(frame);
    shown = frame;
  }
}

static void setLeds(bool left, bool forward, bool stop, bool right) {
  digitalWrite(PIN_LED_LEFT, left ? HIGH : LOW);
  digitalWrite(PIN_LED_FORWARD, forward ? HIGH : LOW);
  digitalWrite(PIN_LED_STOP, stop ? HIGH : LOW);
  digitalWrite(PIN_LED_RIGHT, right ? HIGH : LOW);
}

// ----------------------------------------------------------------- decision / output
// Store the newest command and when it arrived; the outputs are updated in loop().
void handleCmd(float v, float w) {
  cmd_v = v;
  cmd_w = w;
  cmd_time_ms = millis();
  cmd_received = true;
}

// Exactly one LED is lit. Turning wins over driving, so a turn-in-place is visible.
// The LED matrix shows the same decision as a symbol.
void updateLeds(float v, float w) {
  if (fabsf(w) > DEAD_BAND) {
    setLeds(w > 0, false, false, w < 0);          // +w = turn left (ROS convention)
    showFrame(w > 0 ? FRAME_LEFT : FRAME_RIGHT);
  } else if (v > DEAD_BAND) {
    setLeds(false, true, false, false);
    showFrame(FRAME_FORWARD);
  } else if (v < -DEAD_BAND) {
    setLeds(false, blinkPhase(), false, false);   // reversing (teleop only)
    showFrame(FRAME_REVERSE);
  } else {
    setLeds(false, false, true, false);
    showFrame(FRAME_STOP);
  }
}

// Skid-steer mix: wheel speed = v -/+ w * track/2, normalised by the top speed
// and clamped to [-1, 1]. Pure maths, so it is live even without motors.
void computeWheelDuties(float v, float w, float &left, float &right) {
  const float half_track = TRACK_WIDTH_M / 2.0f;
  left  = constrain((v - w * half_track) / MAX_WHEEL_SPEED, -1.0f, 1.0f);
  right = constrain((v + w * half_track) / MAX_WHEEL_SPEED, -1.0f, 1.0f);
}

// ===== ROBOT: one L298N channel — uncomment when the motors are wired =====
// // Direction from the sign of duty, speed from its magnitude. Small duties are
// // lifted to at least MIN_PWM because TT motors stall below that on the floor.
// // TODO(calibrate): if one side spins backwards, swap that motor's two wires.
// void driveSide(uint8_t pin_a, uint8_t pin_b, uint8_t pin_en, float duty) {
//   float mag = fabsf(duty);
//   if (mag < DUTY_DEAD_BAND) {
//     digitalWrite(pin_a, LOW);
//     digitalWrite(pin_b, LOW);
//     analogWrite(pin_en, 0);
//     return;
//   }
//   digitalWrite(pin_a, duty > 0 ? HIGH : LOW);
//   digitalWrite(pin_b, duty > 0 ? LOW : HIGH);
//   int pwm = MIN_PWM + (int)(mag * (255 - MIN_PWM));
//   analogWrite(pin_en, constrain(pwm, 0, 255));
// }
// ===== END ROBOT =====

// Empty on the LED-only build; the body is the ROBOT block inside.
void driveMotors(float left, float right) {
  (void)left;   // silence unused warnings while the body is commented
  (void)right;
  // ===== ROBOT: drive the motors — uncomment when the motors are wired =====
  // driveSide(PIN_IN1, PIN_IN2, PIN_ENA, left);
  // driveSide(PIN_IN3, PIN_IN4, PIN_ENB, right);
  // ===== END ROBOT =====
}

// Watchdog / fault stop: zero command, motors off, red LED and matrix STOP blinking.
static void safeStop() {
  driveMotors(0.0f, 0.0f);
  const bool on = blinkPhase();
  setLeds(false, false, on, false);
  showFrame(on ? FRAME_STOP : FRAME_BLANK);
}

// Called every loop(): decide from the newest command, then drive the outputs.
static void updateOutputs() {
  const bool fresh = agent_state == AGENT_CONNECTED && cmd_received &&
                     (millis() - cmd_time_ms) < CMD_TIMEOUT_MS;
  if (!fresh) {
    safeStop();
    return;
  }
  // ===== ROBOT: low-battery cut-off — uncomment when the battery divider on A0 is wired =====
  // if (battery_low) {
  //   safeStop();
  //   return;
  // }
  // ===== END ROBOT =====
  float left, right;
  computeWheelDuties(cmd_v, cmd_w, left, right);
  driveMotors(left, right);
  updateLeds(cmd_v, cmd_w);
}

// ----------------------------------------------------------------- micro-ROS callbacks
void cmdVelCallback(const void *msgin) {
  const geometry_msgs__msg__Twist *msg = (const geometry_msgs__msg__Twist *)msgin;
  handleCmd((float)msg->linear.x, (float)msg->angular.z);
}

// ===== ROBOT: battery timer callback — uncomment when the battery divider on A0 is wired =====
// // Kept commented on USB power: A0 reads ~0 V there, which would block every command.
// void batteryTimerCallback(rcl_timer_t *timer, int64_t last_call_time) {
//   (void)last_call_time;
//   if (timer == NULL) {
//     return;
//   }
//   float vbat = analogRead(PIN_VBAT) * ADC_REF_V / ADC_MAX * VBAT_DIVIDER;
//   battery_low = vbat < VBAT_MIN_V;
//   battery_msg.data = vbat;
//   RC_IGNORE(rcl_publish(&battery_pub, &battery_msg, NULL));
// }
// ===== END ROBOT =====

// ----------------------------------------------------------------- entity lifecycle
bool createEntities() {
  allocator = rcl_get_default_allocator();
  RCCHECK_BOOL(rclc_support_init(&support, 0, NULL, &allocator));
  RCCHECK_BOOL(rclc_node_init_default(&node, "r4_base", "", &support));
  RCCHECK_BOOL(rclc_subscription_init_default(
      &cmd_sub, &node, ROSIDL_GET_MSG_TYPE_SUPPORT(geometry_msgs, msg, Twist), "cmd_vel"));

  // ===== ROBOT: battery publisher + timer — uncomment when the battery divider on A0 is wired =====
  // RCCHECK_BOOL(rclc_publisher_init_default(
  //     &battery_pub, &node, ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Float32), "battery_voltage"));
  // RCCHECK_BOOL(rclc_timer_init_default(
  //     &battery_timer, &support, RCL_MS_TO_NS(BATTERY_PERIOD_MS), batteryTimerCallback));
  // ===== END ROBOT =====

  // 2 handles even though only one is used now, so the battery timer can be
  // enabled without touching this line.
  executor = rclc_executor_get_zero_initialized_executor();
  RCCHECK_BOOL(rclc_executor_init(&executor, &support.context, EXECUTOR_HANDLES, &allocator));
  RCCHECK_BOOL(rclc_executor_add_subscription(&executor, &cmd_sub, &cmd_msg, &cmdVelCallback, ON_NEW_DATA));

  // ===== ROBOT: add the battery timer to the executor — uncomment when the battery divider on A0 is wired =====
  // RCCHECK_BOOL(rclc_executor_add_timer(&executor, &battery_timer));
  // ===== END ROBOT =====
  return true;
}

void destroyEntities() {
  // The agent is gone, so don't wait for it to confirm each deletion.
  rmw_context_t *rmw_context = rcl_context_get_rmw_context(&support.context);
  RC_IGNORE(rmw_uros_set_context_entity_destroy_session_timeout(rmw_context, 0));

  RC_IGNORE(rcl_subscription_fini(&cmd_sub, &node));
  // ===== ROBOT: destroy battery publisher + timer — uncomment when the battery divider on A0 is wired =====
  // RC_IGNORE(rcl_publisher_fini(&battery_pub, &node));
  // RC_IGNORE(rcl_timer_fini(&battery_timer));
  // ===== END ROBOT =====
  RC_IGNORE(rclc_executor_fini(&executor));
  RC_IGNORE(rcl_node_fini(&node));
  RC_IGNORE(rclc_support_fini(&support));
}

// ----------------------------------------------------------------- setup / loop
void setup() {
  pinMode(PIN_LED_LEFT, OUTPUT);
  pinMode(PIN_LED_FORWARD, OUTPUT);
  pinMode(PIN_LED_STOP, OUTPUT);
  pinMode(PIN_LED_RIGHT, OUTPUT);
  pinMode(PIN_LED_LINK, OUTPUT);
  setLeds(false, false, true, false);
  digitalWrite(PIN_LED_LINK, LOW);
  matrix.begin();  // starts the matrix refresh timer
  showFrame(FRAME_STOP);

  // ===== ROBOT: motor pins — uncomment when the motors are wired =====
  // pinMode(PIN_IN1, OUTPUT);
  // pinMode(PIN_IN2, OUTPUT);
  // pinMode(PIN_ENA, OUTPUT);
  // pinMode(PIN_ENB, OUTPUT);
  // pinMode(PIN_IN3, OUTPUT);
  // pinMode(PIN_IN4, OUTPUT);
  // digitalWrite(PIN_IN1, LOW);   // motors off at boot
  // digitalWrite(PIN_IN2, LOW);
  // digitalWrite(PIN_IN3, LOW);
  // digitalWrite(PIN_IN4, LOW);
  // analogWrite(PIN_ENA, 0);
  // analogWrite(PIN_ENB, 0);
  // ===== END ROBOT =====

  // USB serial transport (laptop tethered). Agent:
  //   ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyACM0
  // Comment this line out when you enable the Wi-Fi block below.
  set_microros_transports();

  // ===== ROBOT: Wi-Fi transport — uncomment when the robot runs untethered (and comment out set_microros_transports() above) =====
  // // Agent: ros2 run micro_ros_agent micro_ros_agent udp4 --port 8888
  //set_microros_wifi_transports(WIFI_SSID, WIFI_PASS, AGENT_IP, AGENT_PORT);
  // ===== END ROBOT =====

  agent_state = WAITING_AGENT;
}

void loop() {
  switch (agent_state) {
    case WAITING_AGENT:
      EXECUTE_EVERY_N_MS(AGENT_PING_WAIT_MS,
          agent_state = (rmw_uros_ping_agent(PING_TIMEOUT_MS, PING_ATTEMPTS) == RMW_RET_OK)
                            ? AGENT_AVAILABLE : WAITING_AGENT;);
      break;
    case AGENT_AVAILABLE:
      agent_state = createEntities() ? AGENT_CONNECTED : WAITING_AGENT;
      if (agent_state == WAITING_AGENT) {
        destroyEntities();
      }
      cmd_received = false;  // a new session starts with no command (watchdog stop)
      break;
    case AGENT_CONNECTED:
      EXECUTE_EVERY_N_MS(AGENT_CHECK_MS,
          agent_state = (rmw_uros_ping_agent(PING_TIMEOUT_MS, PING_ATTEMPTS) == RMW_RET_OK)
                            ? AGENT_CONNECTED : AGENT_DISCONNECTED;);
      if (agent_state == AGENT_CONNECTED) {
        rclc_executor_spin_some(&executor, RCL_MS_TO_NS(SPIN_TIMEOUT_MS));
      }
      break;
    case AGENT_DISCONNECTED:
      destroyEntities();
      agent_state = WAITING_AGENT;
      break;
  }

  digitalWrite(PIN_LED_LINK, agent_state == AGENT_CONNECTED ? HIGH : LOW);
  updateOutputs();
}
