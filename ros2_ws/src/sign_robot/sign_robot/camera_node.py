"""camera_node: publishes camera frames on /image_raw.

Role in the system:
    ESP32-CAM (MJPEG over HTTP) --> camera_node --/image_raw--> sign_detector

The source is the ESP32-CAM stream at every stage of the project (LED version
and real robot). A digit string (e.g. "0") still selects a local webcam, which
is handy for bench tests.

Design:
  * A background thread reads the stream as fast as it arrives and keeps only
    the newest frame. Otherwise OpenCV's internal buffer fills up and the
    detector would act on frames that are seconds old.
  * A timer at `fps` publishes that frame, but only if it is new: the
    ESP32-CAM delivers ~8 fps at 1280x720, so re-sending the same frame at
    15 Hz would just make the detector vote on duplicates.
  * Frames are scaled down (aspect ratio kept) to fit inside width x height
    (default 480x270) before publishing. ROS 2 Humble's default middleware
    (Fast DDS) moves local messages through a 512 KB shared-memory segment;
    bigger best-effort images fall back to fragmented UDP and are almost all
    lost (measured: 1280x720 -> 1.2 Hz, 640x480 -> 0 Hz, 480x270 -> 8 Hz).
    The detector shrinks its centre crop to 32x32 anyway, so nothing is lost.
  * If the stream drops (Wi-Fi glitch, camera reboot) the reader logs a
    warning, releases the capture and retries every `reconnect_period` s.
    The node never crashes because of the camera.
"""
import threading
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

DEFAULT_SOURCE = 'http://192.168.1.200:81/stream'  # ESP32-CAM


class FrameGrabber(threading.Thread):
    """Reads frames in the background and keeps only the newest one."""

    def __init__(self, node: Node, source: Union[int, str], reconnect_period: float,
                 timeout_ms: int) -> None:
        super().__init__(daemon=True)
        self._node = node
        self._source = source
        self._reconnect_period = reconnect_period
        self._timeout_ms = timeout_ms
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._seq = 0  # increments with every new frame

    def latest(self) -> Tuple[int, Optional[np.ndarray]]:
        """Return (sequence number, newest frame). The frame is not copied."""
        with self._lock:
            return self._seq, self._frame

    def stop(self) -> None:
        self._stop_event.set()

    def _open(self) -> Optional[cv2.VideoCapture]:
        log = self._node.get_logger()
        if isinstance(self._source, int):
            cap = cv2.VideoCapture(self._source)
        else:
            # Timeouts stop a dead camera from blocking this thread forever.
            cap = cv2.VideoCapture(self._source, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self._timeout_ms,
                                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, self._timeout_ms])
        if not cap.isOpened():
            cap.release()
            log.warning(f'cannot open camera source {self._source!r}; '
                        f'retrying in {self._reconnect_period:.0f} s')
            return None
        log.info(f'camera source {self._source!r} opened')
        return cap

    def run(self) -> None:
        log = self._node.get_logger()
        cap: Optional[cv2.VideoCapture] = None
        while not self._stop_event.is_set():
            if cap is None:
                cap = self._open()
                if cap is None:
                    self._stop_event.wait(self._reconnect_period)
                    continue
            ok, frame = cap.read()
            if not ok or frame is None:
                log.warning(f'camera read failed; reconnecting in {self._reconnect_period:.0f} s')
                cap.release()
                cap = None
                self._stop_event.wait(self._reconnect_period)
                continue
            with self._lock:
                self._frame = frame
                self._seq += 1
        if cap is not None:
            cap.release()


class CameraNode(Node):
    """Publishes the newest camera frame on /image_raw at up to `fps` Hz."""

    def __init__(self) -> None:
        super().__init__('camera_node')
        source = self.declare_parameter('source', DEFAULT_SOURCE).value
        fps = float(self.declare_parameter('fps', 15.0).value)
        # Published frames are scaled to fit inside width x height (see header).
        self._max_w = int(self.declare_parameter('width', 480).value)
        self._max_h = int(self.declare_parameter('height', 270).value)
        reconnect_period = float(self.declare_parameter('reconnect_period', 2.0).value)
        timeout_ms = int(self.declare_parameter('timeout_ms', 3000).value)
        self._frame_id = str(self.declare_parameter('frame_id', 'camera').value)

        src: Union[int, str] = int(source) if str(source).isdigit() else str(source)
        self._bridge = CvBridge()
        self._pub = self.create_publisher(Image, 'image_raw', qos_profile_sensor_data)
        self._last_seq = 0
        self._grabber = FrameGrabber(self, src, reconnect_period, timeout_ms)
        self._grabber.start()
        self._timer = self.create_timer(1.0 / fps, self._publish)
        self.get_logger().info(f'publishing /image_raw from {src!r} at up to {fps:.0f} Hz')

    def _publish(self) -> None:
        seq, frame = self._grabber.latest()
        if frame is None or seq == self._last_seq:
            return  # nothing new since the last tick
        self._last_seq = seq
        msg = self._bridge.cv2_to_imgmsg(self._fit(frame), encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        self._pub.publish(msg)

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        """Shrink (never enlarge) the frame to fit inside width x height."""
        h, w = frame.shape[:2]
        scale = min(self._max_w / w, self._max_h / h)
        if scale >= 1.0:
            return frame
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

    def destroy_node(self) -> None:
        self._grabber.stop()
        self._grabber.join(timeout=5.0)
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl+C: Humble raises either, depending on timing
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
