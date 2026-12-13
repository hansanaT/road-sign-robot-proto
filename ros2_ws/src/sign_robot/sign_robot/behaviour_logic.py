"""behaviour_logic: the robot's sign-driven state machine, in plain Python.

Role in the system:
    sign_detector --/sign_detection--> behaviour_node --/cmd_vel--> r4_base
                                       (wraps this module)

This module has no ROS imports so it can be unit-tested with pytest
(test/test_behaviour_logic.py). Time is passed in by the caller (the node's
clock in behaviour_node, plain numbers in the tests), so tests never sleep.

Transition table (AGENTS.md section 5.5):

    STOPPED     + ahead               -> DRIVE
    STOPPED     + stop / left / right -> ignored
    DRIVE       + left                -> TURN_LEFT
    DRIVE       + right               -> TURN_RIGHT
    DRIVE       + stop                -> STOPPED
    DRIVE       + ahead               -> no change
    TURN_LEFT/TURN_RIGHT + any sign   -> ignored
    TURN_LEFT/TURN_RIGHT + t_turn elapsed -> DRIVE

Cooldown: after acting on a sign, the same label is ignored for `cooldown`
seconds counted from the END of the action (for turns, from when t_turn
finishes). sign_detector keeps re-publishing a sign while it is in view, so
without this a stop sign would stop the robot again the moment it was told to
drive, and a turn sign would trigger a second turn straight after the first.
"""
from enum import Enum
from typing import Dict, Optional, Tuple


class State(str, Enum):
    STOPPED = 'STOPPED'
    DRIVE = 'DRIVE'
    TURN_LEFT = 'TURN_LEFT'
    TURN_RIGHT = 'TURN_RIGHT'


# (state, sign) pairs that cause a transition. Everything else is ignored.
TRANSITIONS: Dict[Tuple[State, str], State] = {
    (State.STOPPED, 'ahead'): State.DRIVE,
    (State.DRIVE, 'left'): State.TURN_LEFT,
    (State.DRIVE, 'right'): State.TURN_RIGHT,
    (State.DRIVE, 'stop'): State.STOPPED,
}

TURN_STATES = (State.TURN_LEFT, State.TURN_RIGHT)


class BehaviourLogic:
    """Sign-driven state machine. All times are in seconds (any common origin)."""

    def __init__(self, v_cruise: float = 0.2, w_turn: float = 1.0,
                 t_turn: float = 2.0, cooldown: float = 2.0) -> None:
        if t_turn <= 0 or cooldown < 0:
            raise ValueError('t_turn must be > 0 and cooldown >= 0')
        self.v_cruise = v_cruise
        self.w_turn = w_turn
        self.t_turn = t_turn
        self.cooldown = cooldown

        self.state = State.STOPPED
        self._turn_end: Optional[float] = None       # when the current turn finishes
        # Each label has its own cooldown: acting on 'ahead' must not cancel
        # a running 'stop' cooldown. label -> time until which it is ignored.
        self._cooldown_until: Dict[str, float] = {}

    # ------------------------------------------------------------------ inputs

    def update(self, now: float) -> Optional[State]:
        """Advance time. Returns the new state if a turn just finished, else None."""
        if self.state in TURN_STATES and self._turn_end is not None and now >= self._turn_end:
            # The turn's cooldown runs from its end, which is _turn_end, not
            # `now`: update() may be called a little late.
            self._start_cooldown(self._turn_label(), self._turn_end)
            self._turn_end = None
            self.state = State.DRIVE
            return self.state
        return None

    def on_sign(self, label: str, now: float) -> Optional[State]:
        """Handle a detected sign. Returns the new state if it changed, else None."""
        self.update(now)  # finish a timed-out turn first, so the sign sees the right state
        if self.in_cooldown(label, now):
            return None
        new_state = TRANSITIONS.get((self.state, label))
        if new_state is None:
            return None

        self.state = new_state
        if new_state in TURN_STATES:
            self._turn_end = now + self.t_turn
            # Cooldown for a turn starts when the turn ends (see update()).
            # Until then the TURN_* state ignores every sign anyway.
        else:
            self._start_cooldown(label, now)
        return new_state

    # ----------------------------------------------------------------- outputs

    def velocity(self) -> Tuple[float, float]:
        """(linear.x, angular.z) for the current state. Positive angular.z turns left."""
        if self.state == State.DRIVE:
            return self.v_cruise, 0.0
        if self.state == State.TURN_LEFT:
            return 0.0, self.w_turn
        if self.state == State.TURN_RIGHT:
            return 0.0, -self.w_turn
        return 0.0, 0.0

    def in_cooldown(self, label: str, now: float) -> bool:
        return now < self._cooldown_until.get(label, float('-inf'))

    # ----------------------------------------------------------------- helpers

    def _start_cooldown(self, label: str, action_end: float) -> None:
        self._cooldown_until[label] = action_end + self.cooldown

    def _turn_label(self) -> str:
        return 'left' if self.state == State.TURN_LEFT else 'right'
