"""Single-hand number detection (0-5) and hold-to-trigger state machine."""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

Point2D = Tuple[float, float]

FINGER_NAMES = ("Jempol", "Telunjuk", "Tengah", "Manis", "Kelingking")
FINGER_JOINTS = (
    (5, 6, 8),    # Index: MCP, PIP, TIP
    (9, 10, 12),  # Middle: MCP, PIP, TIP
    (13, 14, 16), # Ring: MCP, PIP, TIP
    (17, 18, 20), # Pinky: MCP, PIP, TIP
)


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _joint_cosine(a: Point2D, b: Point2D, c: Point2D) -> float:
    """Cosine of angle between vectors (a->b) and (b->c). Closer to 1 = straighter."""
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    m1 = math.hypot(v1x, v1y)
    m2 = math.hypot(v2x, v2y)
    if m1 < 1e-6 or m2 < 1e-6:
        return 0.0
    return (v1x * v2x + v1y * v2y) / (m1 * m2)


def count_extended_fingers(landmarks: Sequence[Point2D]) -> Tuple[int, List[str]]:
    """
    Count extended fingers (0-5) from 21 hand landmarks in pixel or normalized coords.
    Orientation-resilient and works identically for left and right hands.
    """
    if len(landmarks) < 21:
        return 0, []

    wrist = landmarks[0]
    thumb_mcp = landmarks[2]
    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    pinky_mcp = landmarks[17]

    palm_scale = max(_dist(wrist, middle_mcp), 1e-6)
    palm_center = (
        (wrist[0] + index_mcp[0] + middle_mcp[0] + pinky_mcp[0]) / 4.0,
        (wrist[1] + index_mcp[1] + middle_mcp[1] + pinky_mcp[1]) / 4.0,
    )

    extended: List[str] = []

    # Thumb: extended if tip is farther from pinky MCP than IP joint AND separated from index MCP
    d_tip_pinky = _dist(thumb_tip, pinky_mcp)
    d_ip_pinky = _dist(thumb_ip, pinky_mcp)
    d_tip_index_mcp = _dist(thumb_tip, index_mcp)
    thumb_straight = _joint_cosine(thumb_mcp, thumb_ip, thumb_tip) > 0.20

    if (
        d_tip_pinky > d_ip_pinky * 1.07
        and d_tip_index_mcp > palm_scale * 0.42
        and thumb_straight
    ):
        extended.append(FINGER_NAMES[0])

    # Index, Middle, Ring, Pinky
    for idx, (mcp_i, pip_i, tip_i) in enumerate(FINGER_JOINTS, start=1):
        mcp = landmarks[mcp_i]
        pip = landmarks[pip_i]
        tip = landmarks[tip_i]

        d_wrist_tip = _dist(wrist, tip)
        d_wrist_pip = _dist(wrist, pip)
        d_center_tip = _dist(palm_center, tip)
        d_center_pip = _dist(palm_center, pip)
        straightness = _joint_cosine(mcp, pip, tip)

        if (
            d_wrist_tip > d_wrist_pip * 1.12
            and d_center_tip > d_center_pip * 1.12
            and straightness > 0.25
        ):
            extended.append(FINGER_NAMES[idx])

    return len(extended), extended


@dataclass
class NumberState:
    detected_number: Optional[int] = None
    extended_fingers: List[str] = field(default_factory=list)
    hold_progress: float = 0.0
    is_holding_trigger: bool = False
    should_trigger: bool = False


class NumberGestureDetector:
    """Smooths finger counts across frames and tracks hold-to-trigger for number 3."""

    def __init__(
        self,
        trigger_number: int = 3,
        hold_seconds: float = 1.5,
        smoothing_frames: int = 5,
        grace_seconds: float = 0.18,
    ) -> None:
        self.trigger_number = trigger_number
        self.hold_seconds = max(0.1, hold_seconds)
        self.grace_seconds = grace_seconds
        self._history: Deque[int] = deque(maxlen=max(1, smoothing_frames))
        self._hold_start: Optional[float] = None
        self._last_match_time: Optional[float] = None
        self._triggered_in_current_hold: bool = False

    def reset(self) -> None:
        self._history.clear()
        self._hold_start = None
        self._last_match_time = None
        self._triggered_in_current_hold = False

    def update(
        self,
        landmarks: Optional[Sequence[Point2D]],
        cooldown_active: bool = False,
        now: Optional[float] = None,
    ) -> NumberState:
        current = time.monotonic() if now is None else now

        if landmarks is None:
            self.reset()
            return NumberState()

        raw_count, fingers = count_extended_fingers(landmarks)
        self._history.append(raw_count)

        counts = Counter(self._history)
        smoothed_number, _ = counts.most_common(1)[0]

        if cooldown_active:
            self._hold_start = None
            self._last_match_time = None
            self._triggered_in_current_hold = False
            return NumberState(
                detected_number=smoothed_number,
                extended_fingers=fingers,
                hold_progress=0.0,
                is_holding_trigger=False,
                should_trigger=False,
            )

        if smoothed_number == self.trigger_number:
            if self._hold_start is None:
                self._hold_start = current
                self._triggered_in_current_hold = False
            self._last_match_time = current

            elapsed = current - self._hold_start
            progress = min(1.0, elapsed / self.hold_seconds)
            should_trigger = False
            if progress >= 1.0 and not self._triggered_in_current_hold:
                self._triggered_in_current_hold = True
                should_trigger = True

            return NumberState(
                detected_number=smoothed_number,
                extended_fingers=fingers,
                hold_progress=progress,
                is_holding_trigger=True,
                should_trigger=should_trigger,
            )

        # Grace window prevents single-frame flicker from wiping progress
        if (
            self._hold_start is not None
            and self._last_match_time is not None
            and (current - self._last_match_time) <= self.grace_seconds
        ):
            elapsed = current - self._hold_start
            progress = min(1.0, elapsed / self.hold_seconds)
            return NumberState(
                detected_number=smoothed_number,
                extended_fingers=fingers,
                hold_progress=progress,
                is_holding_trigger=True,
                should_trigger=False,
            )

        self._hold_start = None
        self._last_match_time = None
        self._triggered_in_current_hold = False
        return NumberState(
            detected_number=smoothed_number,
            extended_fingers=fingers,
            hold_progress=0.0,
            is_holding_trigger=False,
            should_trigger=False,
        )
