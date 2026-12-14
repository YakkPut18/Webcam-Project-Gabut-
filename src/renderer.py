"""Modern AR / Neon HUD & multi-band 2D Filter Portal renderer (Portal de Filtros style)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from .number_detector import NumberState
from .shape_builder import (
    FINGER_PAIRS,
    CrossLine,
    CrossPortalState,
    Point2D,
    PortalBand,
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

ColorBGR = Tuple[int, int, int]


def _blend_rect(
    frame: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: ColorBGR,
    alpha: float,
    border_color: Optional[ColorBGR] = None,
    border_thickness: int = 1,
) -> None:
    h, w = frame.shape[:2]
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(w, pt2[0]), min(h, pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)
    if border_color is not None:
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, border_thickness, cv2.LINE_AA)


def _apply_portal_filter_roi(roi_bgr: np.ndarray, filter_id: str, accent_color: ColorBGR) -> np.ndarray:
    """Apply a live visual filter effect to a BGR ROI inside a 2D portal band."""
    if roi_bgr.size == 0:
        return roi_bgr

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    if filter_id == "thermal":
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    if filter_id == "violet":
        g_f = gray.astype(np.float32)
        b = np.clip(g_f * 0.86 + 68.0, 0, 255).astype(np.uint8)
        g = np.clip(g_f * 0.22 + 10.0, 0, 255).astype(np.uint8)
        r = np.clip(g_f * 0.72 + 58.0, 0, 255).astype(np.uint8)
        violet = cv2.merge([b, g, r])
        return cv2.addWeighted(violet, 0.84, roi_bgr, 0.16, 0)

    if filter_id == "dual_thermal_violet":
        h = roi_bgr.shape[0]
        split_y = max(1, int(h * 0.36))
        out = np.empty_like(roi_bgr)
        out[:split_y] = cv2.applyColorMap(gray[:split_y], cv2.COLORMAP_JET)
        g_low = gray[split_y:].astype(np.float32)
        b = np.clip(g_low * 0.84 + 66.0, 0, 255).astype(np.uint8)
        g = np.clip(g_low * 0.22 + 10.0, 0, 255).astype(np.uint8)
        r = np.clip(g_low * 0.70 + 56.0, 0, 255).astype(np.uint8)
        violet = cv2.merge([b, g, r])
        out[split_y:] = cv2.addWeighted(violet, 0.84, roi_bgr[split_y:], 0.16, 0)
        return out

    if filter_id == "neon_edge":
        edges = cv2.Canny(gray, 55, 140)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        out = np.full_like(roi_bgr, (18, 12, 28))
        out[edges > 0] = accent_color
        return out

    if filter_id == "xray":
        return 255 - roi_bgr

    # "neon_glass"
    tint = np.full_like(roi_bgr, accent_color)
    return cv2.addWeighted(tint, 0.28, roi_bgr, 0.72, 0)


def _draw_cross_line(frame: np.ndarray, line: CrossLine, is_live: bool = True) -> None:
    p1 = (int(round(line.left_pt[0])), int(round(line.left_pt[1])))
    p2 = (int(round(line.right_pt[0])), int(round(line.right_pt[1])))
    color = line.color

    glow = np.zeros_like(frame)
    cv2.line(glow, p1, p2, color, 14 if is_live else 10, cv2.LINE_AA)
    cv2.line(glow, p1, p2, color, 6 if is_live else 4, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=6 if is_live else 4)
    cv2.addWeighted(frame, 1.0, glow, 0.72 if is_live else 0.50, 0, dst=frame)

    cv2.line(frame, p1, p2, color, 4 if is_live else 3, cv2.LINE_AA)
    cv2.line(frame, p1, p2, (255, 255, 255), 1, cv2.LINE_AA)

    for pt in (p1, p2):
        cv2.circle(frame, pt, 7 if is_live else 4, color, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 3 if is_live else 2, (255, 255, 255), -1, cv2.LINE_AA)


def _draw_portal_band(
    canvas: np.ndarray,
    source_frame: np.ndarray,
    band: PortalBand,
    is_live: bool = True,
) -> None:
    if len(band.vertices) < 3:
        return

    h, w = canvas.shape[:2]
    pts = np.array([(int(round(x)), int(round(y))) for x, y in band.vertices], dtype=np.int32)

    x, y, bw, bh = cv2.boundingRect(pts)
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w, x + bw)
    y2 = min(h, y + bh)

    if x2 > x1 and y2 > y1:
        local_pts = pts - np.array([[x1, y1]], dtype=np.int32)
        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.fillPoly(mask, [local_pts], 255)

        src_roi = source_frame[y1:y2, x1:x2]
        filtered_roi = _apply_portal_filter_roi(src_roi, band.filter_id, band.border_color)

        dst_roi = canvas[y1:y2, x1:x2]
        mask_bool = mask > 0
        if is_live:
            dst_roi[mask_bool] = filtered_roi[mask_bool]
        else:
            blended = cv2.addWeighted(filtered_roi, 0.72, dst_roi, 0.28, 0)
            dst_roi[mask_bool] = blended[mask_bool]

    # Clean glowing perimeter around each 2D portal band
    glow = np.zeros_like(canvas)
    cv2.polylines(glow, [pts], True, band.border_color, 8 if is_live else 6, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=4 if is_live else 3)
    cv2.addWeighted(canvas, 1.0, glow, 0.55 if is_live else 0.38, 0, dst=canvas)
    cv2.polylines(canvas, [pts], True, (245, 248, 255), 2 if is_live else 1, cv2.LINE_AA)


def _draw_debug_landmarks(
    frame: np.ndarray,
    hands: Sequence[Tuple[str, Sequence[Point2D]]],
    pair_ratios: Dict[str, float],
    enter_ratio: float,
    exit_ratio: float,
) -> None:
    for hand_idx, (_label, lm) in enumerate(hands):
        bone_color = (255, 210, 80) if hand_idx == 0 else (180, 120, 255)
        for a, b in HAND_CONNECTIONS:
            p1 = (int(lm[a][0]), int(lm[a][1]))
            p2 = (int(lm[b][0]), int(lm[b][1]))
            cv2.line(frame, p1, p2, bone_color, 1, cv2.LINE_AA)
        for i, (x, y) in enumerate(lm):
            is_tip = i in (4, 8, 12, 16, 20)
            cv2.circle(frame, (int(x), int(y)), 5 if is_tip else 3, (90, 255, 160) if is_tip else (220, 230, 240), -1, cv2.LINE_AA)

    if pair_ratios and len(hands) >= 2:
        h = frame.shape[0]
        x0, y0 = 18, h - 208
        _blend_rect(frame, (x0, y0), (x0 + 275, y0 + 152), (12, 14, 22), 0.78, (90, 110, 140))
        cv2.putText(frame, "DEBUG JARAK PASANGAN JARI", (x0 + 10, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 220, 255), 1, cv2.LINE_AA)
        for row, (key, label, _) in enumerate(FINGER_PAIRS):
            val = pair_ratios.get(key, 9.99)
            col = (90, 255, 140) if val <= enter_ratio else (210, 215, 230)
            cv2.putText(frame, f"{label:<12}: {val:.2f}", (x0 + 12, y0 + 44 + row * 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Enter <= {enter_ratio:.2f} | Exit >= {exit_ratio:.2f}", (x0 + 12, y0 + 142), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (175, 185, 205), 1, cv2.LINE_AA)


class HUDRenderer:
    """Draws the Modern AR / Neon HUD, stacked 2D Filter Portals, elastic cross-lines, and number trigger."""

    def render(
        self,
        frame: np.ndarray,
        hands: Sequence[Tuple[str, Sequence[Point2D]]],
        mode: str,
        number_state: NumberState,
        portal_state: CrossPortalState,
        fps: float,
        cooldown_remaining: float,
        color_name: str,
        preset_name: str,
        sound_enabled: bool,
        show_debug: bool,
        dark_canvas: bool,
        toast_message: str = "",
        toast_color: ColorBGR = (120, 255, 140),
        camera_index: int = 1,
        cross_enter_ratio: float = 0.40,
        cross_exit_ratio: float = 0.62,
    ) -> np.ndarray:
        source_frame = frame
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        if dark_canvas:
            canvas[:] = (16, 18, 26)
            step = 48
            for gx in range(0, w, step):
                cv2.line(canvas, (gx, 0), (gx, h), (28, 32, 46), 1)
            for gy in range(0, h, step):
                cv2.line(canvas, (0, gy), (w, gy), (28, 32, 46), 1)

        # 1. Stamped scenes (persistent layer)
        for scene in portal_state.stamped_scenes:
            if scene.bands:
                for band in scene.bands:
                    _draw_portal_band(canvas, source_frame, band, is_live=False)
            else:
                for line in scene.lines:
                    _draw_cross_line(canvas, line, is_live=False)

        # 2. Live 2D Portal Bands OR single active Cross-Hand Elastic Line
        if portal_state.portal_bands:
            for band in portal_state.portal_bands:
                _draw_portal_band(canvas, source_frame, band, is_live=True)
            # Crisp fingertip nodes on all active lines
            for line in portal_state.active_lines:
                for pt in (line.left_pt, line.right_pt):
                    p = (int(round(pt[0])), int(round(pt[1])))
                    cv2.circle(canvas, p, 5, line.color, -1, cv2.LINE_AA)
                    cv2.circle(canvas, p, 2, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            for line in portal_state.active_lines:
                _draw_cross_line(canvas, line, is_live=True)

        # 3. Proximity ring feedback when two matching fingertips get close to snapping
        if len(hands) >= 2 and not show_debug:
            lm0, lm1 = hands[0][1], hands[1][1]
            for key, _label, tip_idx in FINGER_PAIRS:
                ratio = portal_state.pair_ratios.get(key, 9.99)
                if ratio < cross_exit_ratio * 1.15:
                    ring_col = (90, 255, 160) if ratio <= cross_enter_ratio else (140, 220, 255)
                    for lm in (lm0, lm1):
                        pt = (int(lm[tip_idx][0]), int(lm[tip_idx][1]))
                        cv2.circle(canvas, pt, 11, ring_col, 2, cv2.LINE_AA)

        # 4. Debug landmarks or subtle fingertip dots
        if show_debug:
            _draw_debug_landmarks(
                canvas,
                hands,
                portal_state.pair_ratios,
                cross_enter_ratio,
                cross_exit_ratio,
            )
        elif dark_canvas:
            for _label, lm in hands:
                for tip_i in (4, 8, 12, 16, 20):
                    pt = (int(lm[tip_i][0]), int(lm[tip_i][1]))
                    cv2.circle(canvas, pt, 4, (140, 220, 255), -1, cv2.LINE_AA)

        # 5. Top Translucent HUD Bar
        _blend_rect(canvas, (14, 14), (w - 14, 78), (12, 15, 24), 0.72, (60, 72, 98), 1)

        mode_map = {
            "portal": (f"PORTAL 2D AKTIF ({len(portal_state.portal_bands)} LAPIS)", (220, 100, 255)),
            "line": ("GARIS ANTAR TANGAN AKTIF", (90, 255, 180)),
            "number": ("MODE ANGKA (1 TANGAN)", (255, 215, 60)),
            "ready": ("2 TANGAN — SENTUHKAN JARI UNTUK PORTAL 2D", (140, 220, 255)),
            "idle": ("MENUNGGU TANGAN...", (150, 165, 190)),
        }
        mode_text, mode_color = mode_map.get(mode, mode_map["idle"])
        cv2.circle(canvas, (34, 46), 7, mode_color, -1, cv2.LINE_AA)
        title_scale = 0.56 if w >= 1150 else 0.46
        cv2.putText(canvas, mode_text, (50, 52), cv2.FONT_HERSHEY_SIMPLEX, title_scale, (245, 248, 255), 2, cv2.LINE_AA)

        status_right = (
            f"Cam #{camera_index}  |  FPS: {fps:4.1f}  |  Stamp: {len(portal_state.stamped_scenes)}  |  "
            f"Audio: {'ON' if sound_enabled else 'MUTE'}"
        )
        status_scale = 0.45 if w >= 1150 else 0.38
        (stw, _), _ = cv2.getTextSize(status_right, cv2.FONT_HERSHEY_SIMPLEX, status_scale, 1)
        cv2.putText(canvas, status_right, (w - stw - 24, 51), cv2.FONT_HERSHEY_SIMPLEX, status_scale, (195, 210, 230), 1, cv2.LINE_AA)

        # 6. Mode-specific floating card
        if mode in ("portal", "line", "ready"):
            card_w = min(530, w - 28)
            border_col = (220, 100, 255) if mode == "portal" else ((90, 255, 180) if mode == "line" else (110, 175, 230))
            _blend_rect(canvas, (14, 92), (14 + card_w, 196), (12, 15, 24), 0.72, border_col, 1)
            active_names = ", ".join(l.pair_label for l in portal_state.active_lines) if portal_state.active_lines else "Belum ada"
            heading = (
                f"PORTAL 2D: {len(portal_state.portal_bands)} Lapis  ({preset_name})"
                if portal_state.portal_bands
                else (f"GARIS AKTIF: {active_names}" if portal_state.active_lines else "SIAP MEMBUAT PORTAL 2D")
            )
            cv2.putText(canvas, heading[:50], (28, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (248, 252, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Pasangan aktif: {active_names}  |  Border: {color_name}", (28, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (205, 220, 240), 1, cv2.LINE_AA)
            cv2.putText(canvas, portal_state.hint_text[:68], (28, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (145, 230, 255), 1, cv2.LINE_AA)

        elif mode == "number" and number_state.detected_number is not None:
            _blend_rect(canvas, (14, 92), (375, 244), (12, 15, 24), 0.74, (255, 215, 60), 1)
            cv2.putText(canvas, str(number_state.detected_number), (36, 178), cv2.FONT_HERSHEY_SIMPLEX, 2.7, (255, 240, 90), 5, cv2.LINE_AA)
            cv2.putText(canvas, "ANGKA TERDETEKSI", (122, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 185, 210), 1, cv2.LINE_AA)
            fingers_str = ", ".join(number_state.extended_fingers) if number_state.extended_fingers else "Tangan mengepal"
            cv2.putText(canvas, fingers_str[:29], (122, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 250), 1, cv2.LINE_AA)

            bar_x1, bar_y1, bar_x2, bar_y2 = 122, 164, 355, 184
            cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (45, 52, 70), -1)
            if cooldown_remaining > 0:
                cv2.putText(canvas, f"Cooldown Antigravity: {cooldown_remaining:.1f}s", (122, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 200, 255), 1, cv2.LINE_AA)
            elif number_state.is_holding_trigger:
                fill_w = int((bar_x2 - bar_x1) * number_state.hold_progress)
                cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), (80, 255, 160), -1)
                pct = int(number_state.hold_progress * 100)
                cv2.putText(canvas, f"Membuka Antigravity... {pct}%", (122, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 255, 180), 1, cv2.LINE_AA)
            else:
                cv2.putText(canvas, "Tahan angka 3 (1.5s) -> Antigravity", (122, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 195, 215), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (100, 115, 145), 1)
            cv2.putText(canvas, "Tunjukkan 2 tangan -> Mode Portal 2D", (28, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (145, 230, 255), 1, cv2.LINE_AA)

        # 7. Center Toast Banner
        if toast_message:
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(toast_message, font, 0.56, 2)
            tx = (w - tw) // 2 - 20
            ty = 96
            _blend_rect(canvas, (tx, ty), (tx + tw + 40, ty + th + 24), (16, 22, 32), 0.86, toast_color, 2)
            cv2.putText(canvas, toast_message, (tx + 20, ty + th + 11), font, 0.56, (250, 252, 255), 2, cv2.LINE_AA)

        # 8. Bottom Hotkey Bar
        _blend_rect(canvas, (14, h - 46), (w - 14, h - 12), (12, 15, 24), 0.72, (55, 65, 90), 1)
        controls_text = (
            "[F] Filter Portal  [Spasi] Stamp  [Z] Undo  [C] Reset  [K] Warna  "
            "[V] Cam  [S] PNG  [D] Debug  [B] Gelap  [M] Mute  [Q] Keluar"
        )
        bar_scale = 0.41 if w >= 1150 else 0.35
        cv2.putText(canvas, controls_text, (22, h - 23), cv2.FONT_HERSHEY_SIMPLEX, bar_scale, (200, 212, 232), 1, cv2.LINE_AA)

        return canvas
