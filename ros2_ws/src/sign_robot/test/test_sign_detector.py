"""Unit tests for the ROS-free helpers in sign_detector (crop, per-frame vote, window vote)."""
import numpy as np
import pytest

from sign_robot.sign_detector import (ACTION_LABELS, NONE_LABEL, SignVote, centre_square,
                                      frame_label, load_sign_names)


def one_hot(cls: int, p: float, n: int = 43, dtype=np.float32) -> np.ndarray:
    probs = np.full(n, (1.0 - p) / (n - 1), dtype)
    probs[cls] = p
    return probs


@pytest.mark.parametrize('h,w', [(270, 480), (480, 270), (100, 100)])
def test_centre_square_is_centred_and_sized(h, w):
    x0, y0, side = centre_square(h, w, 0.5)
    assert side == round(0.5 * min(h, w))
    assert x0 + side + x0 in (w, w - 1)   # equal margins (±1 for odd leftovers)
    assert y0 + side + y0 in (h, h - 1)


def test_centre_square_full_frame_and_clamped():
    assert centre_square(270, 480, 1.0) == (105, 0, 270)
    assert centre_square(270, 480, 2.0)[2] == 270   # never larger than the image


def test_action_label_map_matches_spec():
    assert ACTION_LABELS == {14: 'stop', 33: 'right', 34: 'left', 35: 'ahead'}


@pytest.mark.parametrize('cls,label', sorted(ACTION_LABELS.items()))
def test_confident_action_class_votes(cls, label):
    assert frame_label(one_hot(cls, 0.95), 0.90) == (label, cls, pytest.approx(0.95))


def test_low_confidence_votes_none():
    assert frame_label(one_hot(14, 0.85), 0.90)[0] == NONE_LABEL


def test_threshold_is_inclusive():
    # float64 so 0.90 is exact (as float32 it is 0.8999999)
    assert frame_label(one_hot(35, 0.90, dtype=np.float64), 0.90)[0] == "ahead"


def test_non_action_class_votes_none_even_if_confident():
    vote, top, conf = frame_label(one_hot(1, 0.99), 0.90)   # speed limit 30
    assert (vote, top) == (NONE_LABEL, 1)


def test_vote_needs_five_of_seven():
    v = SignVote(7, 5)
    results = [v.add(x) for x in ['left', 'none', 'left', 'left', 'none', 'left']]
    assert results == [None] * 6           # only 4 'left' so far
    assert v.add('left') == 'left'          # 5th 'left' in the window -> passes
    assert v.leader() == ('left', 5)


def test_vote_window_slides():
    v = SignVote(7, 5)
    for x in ['stop'] * 5 + ['none'] * 2:
        v.add(x)
    assert v.leader() == ('stop', 5)
    assert v.add('none') is None            # oldest 'stop' drops out -> 4/7
    assert v.leader() == ('stop', 4)


def test_mixed_labels_do_not_pass():
    v = SignVote(7, 5)
    out = [v.add(x) for x in ['left', 'right'] * 4]
    assert out == [None] * 8


def test_none_never_wins():
    v = SignVote(7, 5)
    assert all(v.add(NONE_LABEL) is None for _ in range(10))
    assert v.leader() == (NONE_LABEL, 0)


def test_invalid_vote_params_rejected():
    with pytest.raises(ValueError):
        SignVote(5, 7)
    with pytest.raises(ValueError):
        SignVote(7, 0)


def test_sign_names_file_has_all_classes():
    import os
    path = os.path.join(os.path.dirname(__file__), '..', 'models', 'signnames.csv')
    names = load_sign_names(path)
    assert len(names) == 43
    assert names[14] == 'Stop' and names[35] == 'Ahead only'
