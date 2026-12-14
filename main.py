"""Main entry point for Webcam Gesture Studio (1-Hand Number/Antigravity & 2-Hand Stacked 2D Filter Portal)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Tuple

import cv2

from src.app_launcher import AntigravityLauncher
from src.config import load_config
from src.hand_tracker import HandTracker
from src.number_detector import NumberGestureDetector, NumberState
from src.renderer import HUDRenderer
from src.shape_builder import CrossHandPortalBuilder
from src.sound import SoundFeedback

WINDOW_TITLE = "Webcam Gesture Studio — Portal 2D Filter & Antigravity Trigger"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Webcam hand gesture number detector, Antigravity launcher, and 2-hand 2D Filter Portal."
    )
    parser.add_argument("--camera", type=int, default=None, help="Index webcam (default dari config.json)")
    parser.add_argument("--config", type=str, default="config.json", help="Path file konfigurasi JSON")
    return parser.parse_args()


def open_webcam(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def normalize_frame_size(frame, min_width: int = 1024):
    """Upscale low-res webcam frames (e.g. 640x480) preserving aspect ratio so HUD stays crisp."""
    h, w = frame.shape[:2]
    if w >= min_width or w <= 0:
        return frame
    scale = min_width / float(w)
    return cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    cfg = load_config(project_root / args.config)
    cam_index = cfg.camera_index if args.camera is None else args.camera

    model_path = project_root / "models" / "hand_landmarker.task"
    capture_dir = project_root / cfg.capture_dir

    launcher = AntigravityLauncher(
        candidate_paths=cfg.antigravity_paths,
        cooldown_seconds=cfg.trigger_cooldown_seconds,
    )
    sound = SoundFeedback(enabled=cfg.sound_enabled)
    number_detector = NumberGestureDetector(
        trigger_number=cfg.trigger_number,
        hold_seconds=cfg.trigger_hold_seconds,
        smoothing_frames=cfg.number_smoothing_frames,
    )
    portal_builder = CrossHandPortalBuilder(
        cross_enter_ratio=cfg.cross_enter_ratio,
        cross_exit_ratio=cfg.cross_exit_ratio,
        cross_debounce_seconds=cfg.cross_debounce_seconds,
    )
    renderer = HUDRenderer()

    print("=== Webcam Gesture Studio (2-Hand 2D Filter Portal) ===")
    print(f"Antigravity Path : {launcher.executable_path or 'Belum ditemukan (cek config.json)'}")
    print(f"Membuka kamera #{cam_index} ...")

    try:
        tracker = HandTracker(model_path=model_path)
    except Exception as exc:
        print(f"[ERROR] Gagal menginisialisasi MediaPipe HandTracker: {exc}", file=sys.stderr)
        return 1

    cap = open_webcam(cam_index, cfg.frame_width, cfg.frame_height)
    if not cap.isOpened():
        tracker.close()
        print(
            f"[ERROR] Tidak dapat membuka webcam index {cam_index}. "
            "Pastikan kamera tidak dipakai aplikasi lain atau coba --camera 0 / --camera 1.",
            file=sys.stderr,
        )
        return 1

    show_debug = cfg.show_debug
    dark_canvas = cfg.dark_canvas

    toast_message = ""
    toast_color: Tuple[int, int, int] = (120, 255, 140)
    toast_until = 0.0

    def show_toast(msg: str, color: Tuple[int, int, int] = (120, 255, 140), duration: float = 2.4) -> None:
        nonlocal toast_message, toast_color, toast_until
        toast_message = msg
        toast_color = color
        toast_until = time.monotonic() + duration

    prev_frame_time = time.monotonic()
    fps = 0.0

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                print("[WARN] Gagal membaca frame dari webcam.")
                break

            frame = cv2.flip(raw_frame, 1)  # Mirror view
            frame = normalize_frame_size(frame)
            now = time.monotonic()
            dt = max(now - prev_frame_time, 1e-6)
            prev_frame_time = now
            fps = fps * 0.85 + (1.0 / dt) * 0.15 if fps > 0 else (1.0 / dt)

            detected_hands = tracker.detect(frame)
            hand_tuples = [(h.handedness, h.landmarks) for h in detected_hands]
            cooldown_rem = launcher.cooldown_remaining(now)

            portal_state = portal_builder.update(hand_tuples, now=now)
            if portal_state.event == "portal_on":
                sound.play_stamp()
                show_toast(portal_state.event_message, (220, 100, 255), 2.4)
            elif portal_state.event == "line_on":
                sound.play_action()
                show_toast(portal_state.event_message, portal_builder.current_color, 2.0)
            elif portal_state.event == "line_off":
                sound.play_action()
                show_toast(portal_state.event_message, (160, 195, 230), 1.6)

            number_state = NumberState()
            if len(detected_hands) >= 2:
                number_detector.reset()
                if portal_state.portal_bands:
                    mode = "portal"
                elif portal_state.active_lines:
                    mode = "line"
                else:
                    mode = "ready"
            elif len(detected_hands) == 1:
                mode = "number"
                number_state = number_detector.update(
                    detected_hands[0].landmarks,
                    cooldown_active=cooldown_rem > 0,
                    now=now,
                )
                if number_state.should_trigger:
                    res = launcher.trigger(now)
                    if res.status in ("launched", "focused"):
                        sound.play_launch()
                        show_toast(res.message, (100, 255, 160), duration=3.2)
                    else:
                        show_toast(res.message, (80, 160, 255), duration=3.2)
            else:
                mode = "idle"
                number_detector.reset()

            active_toast = toast_message if now < toast_until else ""

            output = renderer.render(
                frame=frame,
                hands=hand_tuples,
                mode=mode,
                number_state=number_state,
                portal_state=portal_state,
                fps=fps,
                cooldown_remaining=launcher.cooldown_remaining(now),
                color_name=portal_builder.current_color_name,
                preset_name=portal_builder.current_preset_name,
                sound_enabled=sound.enabled,
                show_debug=show_debug,
                dark_canvas=dark_canvas,
                toast_message=active_toast,
                toast_color=toast_color,
                camera_index=cam_index,
                cross_enter_ratio=cfg.cross_enter_ratio,
                cross_exit_ratio=cfg.cross_exit_ratio,
            )

            cv2.imshow(WINDOW_TITLE, output)

            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("f"), ord("F")):
                pname = portal_builder.cycle_filter()
                sound.play_action()
                show_toast(f"Preset Filter: {pname}", (220, 120, 255), 1.8)
            elif key == 32:  # Spacebar -> stamp current portal or line
                stamped = portal_builder.stamp_now()
                if stamped is not None:
                    sound.play_stamp()
                    show_toast(f"{stamped.label} di-stamp ke layar!", portal_builder.current_color, 2.0)
                else:
                    show_toast("Belum ada garis atau portal 2D aktif", (120, 190, 255), 1.6)
            elif key in (ord("z"), ord("Z")):
                if portal_builder.undo():
                    sound.play_action()
                    show_toast("Undo berhasil", (140, 210, 255), 1.6)
            elif key in (ord("c"), ord("C")):
                if portal_builder.clear():
                    sound.play_action()
                    show_toast("Semua garis & portal direset", (140, 210, 255), 1.6)
            elif key in (ord("k"), ord("K")):
                cname = portal_builder.cycle_color()
                sound.play_action()
                show_toast(f"Warna border: {cname}", portal_builder.current_color, 1.6)
            elif key in (ord("d"), ord("D")):
                show_debug = not show_debug
                show_toast(f"Debug Landmark: {'ON' if show_debug else 'OFF'}", (160, 230, 255), 1.6)
            elif key in (ord("b"), ord("B")):
                dark_canvas = not dark_canvas
                show_toast(f"Kanvas Gelap: {'ON' if dark_canvas else 'OFF'}", (200, 170, 255), 1.6)
            elif key in (ord("m"), ord("M")):
                enabled = sound.toggle_mute()
                show_toast(f"Audio Chime: {'ON' if enabled else 'MUTE'}", (180, 230, 200), 1.6)
            elif key in (ord("v"), ord("V")):
                switched = False
                for offset in range(1, 5):
                    next_idx = (cam_index + offset) % 5
                    test_cap = open_webcam(next_idx, cfg.frame_width, cfg.frame_height)
                    if test_cap.isOpened():
                        ok_test, _ = test_cap.read()
                        if ok_test:
                            cap.release()
                            cap = test_cap
                            cam_index = next_idx
                            switched = True
                            sound.play_action()
                            show_toast(f"Beralih ke Kamera #{cam_index}", (140, 230, 255), 2.0)
                            break
                    test_cap.release()
                if not switched:
                    show_toast("Tidak ada kamera lain yang tersedia", (100, 160, 255), 2.0)
            elif key in (ord("s"), ord("S")):
                capture_dir.mkdir(parents=True, exist_ok=True)
                filename = f"portal2d_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                out_path = capture_dir / filename
                cv2.imwrite(str(out_path), output)
                sound.play_action()
                show_toast(f"Tersimpan: captures/{filename}", (120, 255, 160), 2.5)
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
