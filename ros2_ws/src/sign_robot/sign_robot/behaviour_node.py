"""behaviour_node: turns detected signs into velocity commands.

Role in the system:
    sign_detector --/sign_detection--> behaviour_node --/cmd_vel--> micro_ros_agent --> r4_base
                                                     `--/robot_state--> logs / rosbag

All decisions live in behaviour_logic.BehaviourLogic (plain Python, unit-
tested). This node only feeds it signs and the node clock, and publishes:
  * /cmd_vel at rate_hz in EVERY state, zeros included. The firmware stops
    the robot and blinks red if no command arrives for 500 ms, so a steady
    stream means the watchdog only trips on real failures (node crashed,
    cable pulled). It also stops the robot within 500 ms of this node exiting.
  * /robot_state once at start-up and on every transition, with an INFO log.
"""
from typing import Optional

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from sign_robot.behaviour_logic import BehaviourLogic, State


class BehaviourNode(Node):
    """ROS wrapper around BehaviourLogic."""

    def __init__(self) -> None:
        super().__init__('behaviour_node')
        self.declare_parameter('v_cruise', 0.2)   # m/s in DRIVE
        self.declare_parameter('w_turn', 1.0)     # rad/s while turning (+ = left)
        self.declare_parameter('t_turn', 2.0)     # s per turn; recalibrate to 90 deg on the robot
        self.declare_parameter('cooldown', 2.0)   # s a label is ignored after its action ends
        self.declare_parameter('rate_hz', 10.0)   # /cmd_vel publish rate

        gp = self.get_parameter
        self._logic = BehaviourLogic(
            v_cruise=float(gp('v_cruise').value),
            w_turn=float(gp('w_turn').value),
            t_turn=float(gp('t_turn').value),
            cooldown=float(gp('cooldown').value),
        )
        rate_hz = float(gp('rate_hz').value)

        self._pub_cmd = self.create_publisher(Twist, 'cmd_vel', 10)
        self._pub_state = self.create_publisher(String, 'robot_state', 10)
        self.create_subscription(String, 'sign_detection', self._on_sign, 10)
        self.create_timer(1.0 / rate_hz, self._on_timer)

        self.get_logger().info(
            f'v_cruise={self._logic.v_cruise} w_turn={self._logic.w_turn} '
            f't_turn={self._logic.t_turn} cooldown={self._logic.cooldown} rate={rate_hz} Hz')
        self._publish_state('start-up')

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_sign(self, msg: String) -> None:
        label = msg.data.strip().lower()
        now = self._now()
        # Finish a timed-out turn first, so that transition is published and
        # logged too (on_sign would otherwise do it silently).
        before = self._logic.state
        self._check_turn_finished(now)
        old = self._logic.state
        new = self._logic.on_sign(label, now)
        if new is not None:
            self._publish_state(f"sign '{label}'", old)
        if self._logic.state != before:
            self._publish_cmd()  # react now, not up to 1/rate_hz later
        if new is None:
            # Ignoring is normal (signs repeat every frame), so DEBUG only.
            self.get_logger().debug(f"sign '{label}' ignored in {self._logic.state.value}")

    def _on_timer(self) -> None:
        self._check_turn_finished(self._now())
        self._publish_cmd()

    def _check_turn_finished(self, now: float) -> None:
        old = self._logic.state
        if self._logic.update(now) is not None:
            self._publish_state('turn finished', old)

    def _publish_cmd(self) -> None:
        v, w = self._logic.velocity()
        msg = Twist()
        msg.linear.x = v
        msg.angular.z = w
        self._pub_cmd.publish(msg)

    def _publish_state(self, reason: str, old: Optional[State] = None) -> None:
        state = self._logic.state.value
        self._pub_state.publish(String(data=state))
        if old is None:
            self.get_logger().info(f'state {state} ({reason})')
        else:
            self.get_logger().info(f'{old.value} -> {state} ({reason})')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BehaviourNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl+C: Humble raises either, depending on timing
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
