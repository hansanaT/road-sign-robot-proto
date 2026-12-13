"""Image preprocessing shared by training and inference.

Both training/train_trafficsignnet.py and the sign_detector node import
`preprocess()` from here, so the network always sees images prepared in
exactly the same way. If the two paths drifted apart (different colour order,
size or contrast normalisation), accuracy on the camera would collapse even
though test accuracy looked fine.

Input is always an OpenCV BGR uint8 image: training images are loaded with
cv2.imread and camera frames arrive as bgr8 through cv_bridge.
"""
import cv2
import numpy as np
from skimage import exposure

IMG_SIZE = 32          # TrafficSignNet input is 32x32x3
CLAHE_CLIP_LIMIT = 0.1  # as in the PyImageSearch TrafficSignNet tutorial


def preprocess(bgr: np.ndarray) -> np.ndarray:
    """OpenCV BGR uint8 image -> float32 (32, 32, 3) RGB in [0, 1].

    Steps:
        1. BGR -> RGB (the model is trained on RGB).
        2. Resize to 32x32, ignoring the aspect ratio. INTER_AREA is used
           because we are almost always shrinking, and it avoids aliasing.
        3. CLAHE (skimage equalize_adapthist) to even out the very dark and
           washed-out images in GTSRB and from a cheap webcam. It already
           returns floats in [0, 1].
        4. Cast to float32. We deliberately do NOT divide by 255 again (the
           tutorial does, which squashes every pixel into [0, 0.004]).
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        shape = None if bgr is None else bgr.shape
        raise ValueError(f'preprocess expects an HxWx3 BGR image, got shape {shape}')
    if bgr.shape[0] == 0 or bgr.shape[1] == 0:
        raise ValueError(f'preprocess got an empty image, shape {bgr.shape}')

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    equalised = exposure.equalize_adapthist(small, clip_limit=CLAHE_CLIP_LIMIT)
    return equalised.astype(np.float32)
