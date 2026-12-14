"""MediaPipe Hand Landmarker wrapper returning 21 pixel landmarks + handedness per hand."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np

Point2D = Tuple[float, float]

HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass
class DetectedHand:
    landmarks: List[Point2D]
    handedness: str  # "Left" | "Right"


def ensure_hand_model(model_path: Path) -> Path:
    """Ensure the MediaPipe hand_landmarker.task model file exists locally."""
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[HandTracker] Mengunduh model MediaPipe ke {model_path} ...")
    urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, str(model_path))
    return model_path


class HandTracker:
    """Detects up to 2 hands and returns 21 pixel-space landmarks + handedness per hand."""

    def __init__(
        self,
        model_path: str | Path = "models/hand_landmarker.task",
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._backend: str = "tasks"
        self._last_ts_ms: int = 0
        self._landmarker = None
        self._legacy_hands = None

        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
            resolved_model = ensure_hand_model(Path(model_path))
            base_options = mp.tasks.BaseOptions(model_asset_path=str(resolved_model))
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
            self._backend = "tasks"
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._legacy_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._backend = "solutions"
        else:
            raise RuntimeError("Versi MediaPipe tidak mendukung HandLandmarker maupun solutions.hands.")

    def detect(self, bgr_frame: np.ndarray) -> List[DetectedHand]:
        """Process a BGR OpenCV frame and return DetectedHand objects."""
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        detected: List[DetectedHand] = []

        if self._backend == "tasks" and self._landmarker is not None:
            now_ms = int(time.monotonic() * 1000)
            if now_ms <= self._last_ts_ms:
                now_ms = self._last_ts_ms + 1
            self._last_ts_ms = now_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect_for_video(mp_image, now_ms)
            if result and result.hand_landmarks:
                for idx, hand_lm in enumerate(result.hand_landmarks):
                    label = "Right" if idx == 0 else "Left"
                    if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                        label = result.handedness[idx][0].category_name or label
                    pts = [(lm.x * w, lm.y * h) for lm in hand_lm]
                    detected.append(DetectedHand(landmarks=pts, handedness=label))
        elif self._legacy_hands is not None:
            result = self._legacy_hands.process(rgb)
            if result and result.multi_hand_landmarks:
                for idx, hand_lm in enumerate(result.multi_hand_landmarks):
                    label = "Right" if idx == 0 else "Left"
                    if result.multi_handedness and idx < len(result.multi_handedness):
                        label = result.multi_handedness[idx].classification[0].label or label
                    pts = [(lm.x * w, lm.y * h) for lm in hand_lm.landmark]
                    detected.append(DetectedHand(landmarks=pts, handedness=label))

        return detected

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._legacy_hands is not None:
            self._legacy_hands.close()
            self._legacy_hands = None
