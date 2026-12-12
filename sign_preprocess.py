"""Shared preprocessing + class names.

Import this from BOTH the training script and anything that runs the model
(the ESP32-CAM test script now, the ROS2 sign_detector node later). If training
and inference preprocess differently, accuracy collapses on the camera.
"""
import cv2
import numpy as np

IMG_SIZE = 32
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

# GTSRB ClassId -> name (index = ClassId)
CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing veh over 3.5 tons", "Right-of-way at intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Veh > 3.5 tons prohibited",
    "No entry", "General caution", "Dangerous curve left", "Dangerous curve right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End speed + passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End no passing veh > 3.5 tons",
]
NUM_CLASSES = len(CLASS_NAMES)  # 43

# The classes the robot will act on (from the implementation plan)
ACTION_CLASSES = {14: "STOP", 33: "TURN_RIGHT", 34: "TURN_LEFT", 35: "AHEAD"}


def preprocess(bgr: np.ndarray) -> np.ndarray:
    """BGR image (any size, as from cv2.imread / camera) -> 32x32x3 float32 RGB in [0, 1].

    CLAHE is applied to the lightness channel only, which evens out the
    very dark / washed-out images in GTSRB and on a cheap camera.
    """
    img = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    img = cv2.cvtColor(cv2.merge((_clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32") / 255.0