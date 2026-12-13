"""Unit tests for sign_robot.preprocess (no ROS needed).

Checks the contract both training and the detector rely on: any BGR uint8
image becomes a float32 32x32x3 array in [0, 1], colour order is converted
to RGB, and bad inputs are rejected instead of silently mis-shaped.
"""
import numpy as np
import pytest

from sign_robot.preprocess import IMG_SIZE, preprocess


def _random_bgr(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize('h, w', [(480, 640), (32, 32), (17, 45), (200, 120)])
def test_shape_dtype_range(h: int, w: int) -> None:
    out = preprocess(_random_bgr(h, w))
    assert out.shape == (IMG_SIZE, IMG_SIZE, 3)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_not_divided_by_255_twice() -> None:
    # A full-range image must still use most of [0, 1] after CLAHE.
    out = preprocess(_random_bgr(64, 64))
    assert out.max() > 0.5


def test_uniform_image_is_finite() -> None:
    out = preprocess(np.full((50, 50, 3), 128, dtype=np.uint8))
    assert np.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_bgr_is_converted_to_rgb() -> None:
    # Left half pure blue, right half pure red (in BGR order).
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :32] = (255, 0, 0)   # blue
    img[:, 32:] = (0, 0, 255)   # red
    out = preprocess(img)
    left, right = out[:, :12].mean(axis=(0, 1)), out[:, 20:].mean(axis=(0, 1))
    # In RGB: channel 2 dominates on the blue side, channel 0 on the red side.
    assert left[2] > left[0]
    assert right[0] > right[2]


@pytest.mark.parametrize('bad', [
    np.zeros((32, 32), dtype=np.uint8),       # grayscale
    np.zeros((32, 32, 4), dtype=np.uint8),    # BGRA
    np.zeros((0, 32, 3), dtype=np.uint8),     # empty
])
def test_rejects_bad_input(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        preprocess(bad)
