"""Unit tests for behaviour_logic: every transition-table row, turn timeout, cooldown, velocities.

Times are plain floats (seconds); t_turn = 2.0 and cooldown = 2.0 as in params.yaml.
"""
import pytest

from sign_robot.behaviour_logic import BehaviourLogic, State

SIGNS = ['stop', 'left', 'right', 'ahead']


def logic_in(state: State) -> BehaviourLogic:
    """Return a BehaviourLogic in `state` at t = 0, with no cooldown active."""
    lg = BehaviourLogic(v_cruise=0.2, w_turn=1.0, t_turn=2.0, cooldown=2.0)
    if state == State.STOPPED:
        return lg
    lg.on_sign('ahead', -100.0)            # STOPPED -> DRIVE long ago (cooldown expired)
    if state == State.TURN_LEFT:
        lg.on_sign('left', 0.0)
    elif state == State.TURN_RIGHT:
        lg.on_sign('right', 0.0)
    assert lg.state == state
    return lg


# ------------------------------------------------------------ transition table

def test_initial_state_is_stopped():
    assert BehaviourLogic().state == State.STOPPED


def test_stopped_ahead_drives():
    lg = logic_in(State.STOPPED)
    assert lg.on_sign('ahead', 0.0) == State.DRIVE
    assert lg.state == State.DRIVE


@pytest.mark.parametrize('sign', ['stop', 'left', 'right'])
def test_stopped_ignores_other_signs(sign):
    lg = logic_in(State.STOPPED)
    assert lg.on_sign(sign, 0.0) is None
    assert lg.state == State.STOPPED


@pytest.mark.parametrize('sign,expected', [
    ('left', State.TURN_LEFT),
    ('right', State.TURN_RIGHT),
    ('stop', State.STOPPED),
])
def test_drive_transitions(sign, expected):
    lg = logic_in(State.DRIVE)
    assert lg.on_sign(sign, 0.0) == expected
    assert lg.state == expected


def test_drive_ahead_is_no_change():
    lg = logic_in(State.DRIVE)
    assert lg.on_sign('ahead', 0.0) is None
    assert lg.state == State.DRIVE


@pytest.mark.parametrize('turn', [State.TURN_LEFT, State.TURN_RIGHT])
@pytest.mark.parametrize('sign', SIGNS)
def test_turning_ignores_every_sign(turn, sign):
    lg = logic_in(turn)
    assert lg.on_sign(sign, 1.0) is None   # mid-turn (turn lasts 0..2 s)
    assert lg.state == turn


@pytest.mark.parametrize('turn', [State.TURN_LEFT, State.TURN_RIGHT])
def test_turn_times_out_to_drive(turn):
    lg = logic_in(turn)
    assert lg.update(1.99) is None
    assert lg.state == turn
    assert lg.update(2.0) == State.DRIVE
    assert lg.state == State.DRIVE
    assert lg.update(2.1) is None          # reports the change only once


def test_unknown_label_is_ignored():
    for state in State:
        lg = logic_in(state)
        assert lg.on_sign('none', 0.5) is None
        assert lg.on_sign('yield', 0.5) is None
        assert lg.state == state


def test_sign_after_turn_timeout_without_update():
    # No update() call in between: on_sign must first finish the turn, then act.
    lg = logic_in(State.TURN_LEFT)
    assert lg.on_sign('stop', 2.5) == State.STOPPED


# -------------------------------------------------------------------- cooldown

def test_stop_cooldown_blocks_same_label_only():
    lg = logic_in(State.DRIVE)
    assert lg.on_sign('stop', 0.0) == State.STOPPED
    assert lg.on_sign('ahead', 0.5) == State.DRIVE     # different label: acts at once
    assert lg.on_sign('stop', 1.0) is None             # same label within 2 s
    assert lg.state == State.DRIVE
    assert lg.on_sign('stop', 2.0) == State.STOPPED    # cooldown over at exactly 2 s


def test_ahead_cooldown():
    lg = logic_in(State.STOPPED)
    assert lg.on_sign('ahead', 0.0) == State.DRIVE
    assert lg.on_sign('stop', 0.5) == State.STOPPED
    assert lg.on_sign('ahead', 1.9) is None
    assert lg.on_sign('ahead', 2.0) == State.DRIVE


def test_turn_cooldown_counts_from_end_of_turn():
    lg = logic_in(State.TURN_LEFT)                     # turn started at 0, ends at 2
    assert lg.update(2.0) == State.DRIVE
    assert lg.on_sign('left', 3.9) is None             # 1.9 s after the turn ended
    assert lg.state == State.DRIVE
    assert lg.on_sign('left', 4.0) == State.TURN_LEFT  # 2 s after the end


def test_turn_cooldown_uses_turn_end_even_if_update_is_late():
    lg = logic_in(State.TURN_RIGHT)
    assert lg.update(3.0) == State.DRIVE               # timer fired 1 s late
    assert lg.on_sign('right', 4.0) == State.TURN_RIGHT  # 2 s after the real end (t=2)


def test_other_turn_allowed_during_turn_cooldown():
    lg = logic_in(State.TURN_LEFT)
    lg.update(2.0)
    assert lg.on_sign('right', 2.5) == State.TURN_RIGHT


def test_sign_held_in_view_turns_only_once():
    # sign_detector re-publishes 'left' every frame (~8 Hz) while it is in view.
    lg = logic_in(State.DRIVE)
    turns = 0
    t = 0.0
    while t < 3.95:                         # turn 0..2 s, then cooldown until 4 s
        lg.update(t)
        if lg.on_sign('left', t) == State.TURN_LEFT:
            turns += 1
        t += 0.125
    assert turns == 1
    assert lg.state == State.DRIVE
    assert lg.on_sign('left', 4.0) == State.TURN_LEFT   # still in view after cooldown: turns again


def test_cooldowns_are_per_label():
    lg = logic_in(State.DRIVE)
    lg.on_sign('stop', 0.0)                 # 'stop' ignored until 2.0
    lg.on_sign('ahead', 0.5)                # 'ahead' ignored until 2.5
    assert lg.in_cooldown('stop', 1.0) and lg.in_cooldown('ahead', 1.0)
    assert not lg.in_cooldown('stop', 2.2) and lg.in_cooldown('ahead', 2.2)


def test_zero_cooldown_allowed():
    lg = BehaviourLogic(cooldown=0.0)
    lg.on_sign('ahead', 0.0)
    lg.on_sign('stop', 0.0)
    assert lg.on_sign('ahead', 0.0) == State.DRIVE


@pytest.mark.parametrize('kwargs', [{'t_turn': 0.0}, {'cooldown': -1.0}])
def test_invalid_params_rejected(kwargs):
    with pytest.raises(ValueError):
        BehaviourLogic(**kwargs)


# ------------------------------------------------------------------ velocities

@pytest.mark.parametrize('state,vel', [
    (State.STOPPED, (0.0, 0.0)),
    (State.DRIVE, (0.2, 0.0)),
    (State.TURN_LEFT, (0.0, 1.0)),      # positive angular.z = left (ROS convention)
    (State.TURN_RIGHT, (0.0, -1.0)),
])
def test_velocity_per_state(state, vel):
    assert logic_in(state).velocity() == vel
