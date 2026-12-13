"""sign_detector: classifies camera frames and publishes confirmed road signs.

Role in the system:
    camera_node --/image_raw--> sign_detector --/sign_detection--> behaviour_node
                                      `--/sign_debug/image--> rqt_image_view

Per frame:
  1. Cut out the centre square (side = roi_frac x the shorter image side). The
     model was trained on GTSRB images cropped to the sign, so it is most
     reliable when the sign fills this square; on whole uncropped test images
     "Ahead only" accuracy drops from 97% to 87%. Holding the sign so it fills
     the drawn square is therefore part of using the robot.
  2. Run the same preprocess() as training, then the TrafficSignNet model.
  3. The frame votes for one of the four action labels only if the top class
     is an action class AND its probability is at least min_conf; otherwise it
     votes "none".
  4. If one label holds at least vote_needed of the last vote_window votes, it
     is published on /sign_detection. This rejects single misread frames.
     While the vote keeps passing the label is re-published every frame;
     behaviour_node's cooldown decides whether to act on it again.
  5. A debug image (ROI box, top class, confidence, vote) is published so the
     recogniser can be watched live in rqt_image_view.

The cropping and voting helpers are plain functions/classes (no ROS state, no
TensorFlow), so they are unit-tested in test/test_sign_detector.py.
"""
import csv
import os
import time
from collections import Counter, deque
from typing import Dict, List, Optional, Tuple

# Must be set before TensorFlow is imported, or its C++ start-up logging floods
# the console. TensorFlow itself is imported lazily in SignDetector.__init__.
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from ament_index_python.packages import get_package_share_directory  # noqa: E402
from cv_bridge import CvBridge  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from sign_robot.preprocess import preprocess  # noqa: E402

NONE_LABEL = 'none'

# GTSRB ClassId -> label used on /sign_detection. All other classes are ignored.
ACTION_LABELS: Dict[int, str] = {14: 'stop', 33: 'right', 34: 'left', 35: 'ahead'}


# --------------------------------------------------------------------------
# ROS-free helpers (unit-tested in test/test_sign_detector.py)
# --------------------------------------------------------------------------

def centre_square(h: int, w: int, roi_frac: float) -> Tuple[int, int, int]:
    """Return (x0, y0, side) of the centred square whose side is roi_frac*min(h, w)."""
    side = max(1, int(round(roi_frac * min(h, w))))
    side = min(side, h, w)
    return (w - side) // 2, (h - side) // 2, side


def frame_label(probs: np.ndarray, min_conf: float) -> Tuple[str, int, float]:
    """Turn one softmax vector into this frame's vote.

    Returns (vote, top_class_id, top_prob); vote is an action label or 'none'.
    """
    top = int(np.argmax(probs))
    conf = float(probs[top])
    if top in ACTION_LABELS and conf >= min_conf:
        return ACTION_LABELS[top], top, conf
    return NONE_LABEL, top, conf


class SignVote:
    """Sliding-window majority vote over per-frame labels."""

    def __init__(self, window: int, needed: int) -> None:
        if not 1 <= needed <= window:
            raise ValueError(f'need 1 <= vote_needed ({needed}) <= vote_window ({window})')
        self._votes: deque = deque(maxlen=window)
        self.needed = needed

    def add(self, label: str) -> Optional[str]:
        """Add one frame's label; return the winning action label, or None."""
        self._votes.append(label)
        label, count = self.leader()
        if label != NONE_LABEL and count >= self.needed:
            return label
        return None

    def leader(self) -> Tuple[str, int]:
        """Most frequent non-'none' label in the window and its count."""
        counts = Counter(v for v in self._votes if v != NONE_LABEL)
        if not counts:
            return NONE_LABEL, 0
        return counts.most_common(1)[0]

    @property
    def window(self) -> int:
        return self._votes.maxlen

    def clear(self) -> None:
        self._votes.clear()


def load_sign_names(path: str) -> List[str]:
    """Read signnames.csv (ClassId,SignName) into a list indexed by ClassId."""
    with open(path, newline='') as f:
        rows = {int(r['ClassId']): r['SignName'] for r in csv.DictReader(f)}
    return [rows.get(i, str(i)) for i in range(max(rows) + 1)]


# --------------------------------------------------------------------------
# ROS node
# --------------------------------------------------------------------------

class SignDetector(Node):
    """ROS wrapper: subscribes to frames, publishes detections and a debug view."""

    def __init__(self) -> None:
        super().__init__('sign_detector')
        share = get_package_share_directory('sign_robot')
        self.declare_parameter('model_path', os.path.join(share, 'models', 'trafficsignnet.keras'))
        self.declare_parameter('labels_path', os.path.join(share, 'models', 'signnames.csv'))
        self.declare_parameter('roi_frac', 0.5)
        self.declare_parameter('min_conf', 0.90)
        self.declare_parameter('vote_window', 7)
        self.declare_parameter('vote_needed', 5)

        gp = self.get_parameter
        self._roi_frac = float(gp('roi_frac').value)
        self._min_conf = float(gp('min_conf').value)
        self._vote = SignVote(int(gp('vote_window').value), int(gp('vote_needed').value))
        self._names = load_sign_names(gp('labels_path').value)

        model_path = gp('model_path').value
        self.get_logger().info(f'loading model {model_path}')
        import tensorflow as tf  # lazy: slow import, see TF_CPP_MIN_LOG_LEVEL above
        self._model = tf.keras.models.load_model(model_path)
        # Warm-up call so the first real frame isn't slowed by graph tracing.
        self._model(np.zeros((1, 32, 32, 3), np.float32), training=False)

        self._bridge = CvBridge()
        self._last_published: Optional[str] = None
        self._pub_det = self.create_publisher(String, 'sign_detection', 10)
        self._pub_dbg = self.create_publisher(Image, 'sign_debug/image', qos_profile_sensor_data)
        self.create_subscription(Image, 'image_raw', self._on_image, qos_profile_sensor_data)
        self.get_logger().info(
            f'ready: roi_frac={self._roi_frac} min_conf={self._min_conf} '
            f'vote {self._vote.needed}/{self._vote.window}')

    def _on_image(self, msg: Image) -> None:
        t0 = time.perf_counter()
        frame = self._bridge.imgmsg_to_cv2(msg, 'bgr8')
        h, w = frame.shape[:2]
        x0, y0, side = centre_square(h, w, self._roi_frac)
        crop = frame[y0:y0 + side, x0:x0 + side]

        x = preprocess(crop)
        probs = self._model(x[None], training=False).numpy()[0]
        vote, top, conf = frame_label(probs, self._min_conf)
        winner = self._vote.add(vote)

        if winner is not None:
            self._pub_det.publish(String(data=winner))
            # INFO once per new detection; repeats while the sign stays in
            # view would otherwise print ~8 lines per second.
            if winner != self._last_published:
                _, count = self._vote.leader()
                self.get_logger().info(
                    f'detected {winner} ({count}/{self._vote.window} votes, conf {conf:.2f})')
            else:
                self.get_logger().debug(f'detected {winner} (repeat)')
        self._last_published = winner

        self._publish_debug(frame, msg.header, (x0, y0, side), vote, top, conf, winner)
        self.get_logger().debug(f'frame processed in {(time.perf_counter() - t0) * 1e3:.1f} ms')

    def _publish_debug(self, frame: np.ndarray, header, roi: Tuple[int, int, int],
                       vote: str, top: int, conf: float, winner: Optional[str]) -> None:
        if self._pub_dbg.get_subscription_count() == 0:
            return  # nobody watching: skip the drawing work
        img = frame.copy()
        x0, y0, side = roi
        # Box colour: green = vote passed, yellow = frame counts as a vote,
        # grey = frame rejected (not an action class, or below min_conf).
        colour = (0, 200, 0) if winner else (0, 220, 255) if vote != NONE_LABEL else (160, 160, 160)
        cv2.rectangle(img, (x0, y0), (x0 + side, y0 + side), colour, 2)

        name = self._names[top] if top < len(self._names) else str(top)
        lead, count = self._vote.leader()
        lines = [
            f'{top}: {name}  {conf:.2f}',
            f'vote: {lead} {count}/{self._vote.window} (need {self._vote.needed})'
            + (f'  -> {winner.upper()}' if winner else ''),
        ]
        cv2.rectangle(img, (0, 0), (img.shape[1], 18 * len(lines) + 6), (0, 0, 0), -1)
        for i, text in enumerate(lines):
            cv2.putText(img, text, (5, 17 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        colour if i == 1 else (255, 255, 255), 1, cv2.LINE_AA)

        out = self._bridge.cv2_to_imgmsg(img, 'bgr8')
        out.header = header
        self._pub_dbg.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SignDetector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl+C: Humble raises either, depending on timing
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
