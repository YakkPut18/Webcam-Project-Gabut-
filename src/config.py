"""Configuration loading and defaults for Webcam Gesture Control."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class AppConfig:
    camera_index: int = 1
    frame_width: int = 1280
    frame_height: int = 720
    antigravity_paths: List[str] = field(
        default_factory=lambda: [
            r"%LOCALAPPDATA%\Programs\antigravity\Antigravity.exe",
            r"%LOCALAPPDATA%\Programs\Antigravity IDE\Antigravity.exe",
        ]
    )
    trigger_number: int = 3
    trigger_hold_seconds: float = 1.5
    trigger_cooldown_seconds: float = 6.0
    number_smoothing_frames: int = 5
    cross_enter_ratio: float = 0.40
    cross_exit_ratio: float = 0.62
    cross_debounce_seconds: float = 0.45
    sound_enabled: bool = True
    show_debug: bool = False
    dark_canvas: bool = False
    capture_dir: str = "captures"


def load_config(path: str | Path = "config.json") -> AppConfig:
    config = AppConfig()
    cfg_path = Path(path)
    if not cfg_path.exists():
        return config

    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return config

    for key, value in raw.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config
