"""Non-blocking Windows audio chimes for gesture feedback."""

from __future__ import annotations

import threading
from typing import Sequence, Tuple

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None


class SoundFeedback:
    """Plays soft non-blocking chimes using winsound on Windows."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def toggle_mute(self) -> bool:
        self.enabled = not self.enabled
        if self.enabled:
            self.play_action()
        return self.enabled

    def _play_sequence(self, notes: Sequence[Tuple[int, int]]) -> None:
        if not self.enabled or winsound is None:
            return

        def _worker() -> None:
            for freq, duration_ms in notes:
                try:
                    winsound.Beep(freq, duration_ms)
                except RuntimeError:
                    break

        threading.Thread(target=_worker, daemon=True).start()

    def play_launch(self) -> None:
        """Ascending triad chime when Antigravity is triggered."""
        self._play_sequence([(523, 75), (659, 75), (784, 130)])

    def play_stamp(self) -> None:
        """Crisp two-tone chime when a shape is stamped onto the canvas."""
        self._play_sequence([(587, 65), (880, 100)])

    def play_action(self) -> None:
        """Soft single blip for utility actions (undo, clear, save)."""
        self._play_sequence([(660, 55)])
