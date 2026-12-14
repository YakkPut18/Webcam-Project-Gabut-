"""Cross-hand finger-pair toggle Line & multi-band 2D Filter Portal builder."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Point2D = Tuple[float, float]
ColorBGR = Tuple[int, int, int]

# Ordered from bottom (thumb) upward so adjacent active pairs form clean stacked 2D bands
FINGER_PAIRS = (
    ("thumb", "Ibu Jari", 4),
    ("index", "Telunjuk", 8),
    ("middle", "Jari Tengah", 12),
    ("ring", "Jari Manis", 16),
    ("pinky", "Kelingking", 20),
)

NEON_PALETTE: List[Tuple[str, ColorBGR]] = [
    ("Cyan Neon", (255, 240, 0)),
    ("Magenta Neon", (220, 60, 255)),
    ("Emerald Neon", (120, 255, 80)),
    ("Amber Gold", (50, 200, 255)),
    ("Electric Violet", (255, 110, 150)),
]

# Multi-band filter presets: (preset_id, display_name, per_band_filter_sequence)
PORTAL_PRESETS: List[Tuple[str, str, Tuple[str, ...]]] = [
    ("portal_layered", "Portal Berlapis (Violet + Thermal)", ("violet", "thermal", "neon_edge", "xray")),
    ("dual_split", "Dual Split (Thermal + Violet)", ("dual_thermal_violet", "thermal", "violet", "neon_edge")),
    ("thermal", "Thermal Vision (JET)", ("thermal",)),
    ("violet", "Cyber Violet", ("violet",)),
    ("neon_edge", "Neon Edge", ("neon_edge",)),
    ("xray", "X-Ray Invert", ("xray",)),
    ("neon_glass", "Neon Glass", ("neon_glass",)),
]


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _segments_intersect(a: Point2D, b: Point2D, c: Point2D, d: Point2D) -> bool:
    """Return True if line segments AB and CD strictly intersect (detects bowtie quads)."""
    def ccw(p1: Point2D, p2: Point2D, p3: Point2D) -> float:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = ccw(a, c, d)
    d2 = ccw(b, c, d)
    d3 = ccw(a, b, c)
    d4 = ccw(a, b, d)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def _polygon_area(points: Sequence[Point2D]) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def make_clean_band_quad(l1: Point2D, r1: Point2D, l2: Point2D, r2: Point2D) -> List[Point2D]:
    """Build a non-self-intersecting 4-vertex quad connecting Line 1 (l1-r1) and Line 2 (l2-r2)."""
    if _segments_intersect(l1, r1, l2, r2):
        # Crossed hands -> connect endpoints cleanly without bowtie
        return [l1, l2, r1, r2]
    if _segments_intersect(r1, r2, l2, l1):
        return [l1, r1, l2, r2]
    return [l1, r1, r2, l2]


@dataclass
class CrossLine:
    pair_key: str
    pair_label: str
    left_pt: Point2D
    right_pt: Point2D
    color: ColorBGR

    @property
    def length(self) -> float:
        return _dist(self.left_pt, self.right_pt)


@dataclass
class PortalBand:
    label: str
    vertices: List[Point2D]
    filter_id: str
    border_color: ColorBGR

    @property
    def area(self) -> float:
        return _polygon_area(self.vertices)


@dataclass
class StampedScene:
    label: str
    lines: List[CrossLine]
    bands: List[PortalBand]


@dataclass
class _PairSlot:
    active: bool = False
    is_touching: bool = False
    last_toggle_time: float = -1e9
    left_pt: Optional[Point2D] = None
    right_pt: Optional[Point2D] = None
    ratio: float = 9.99


@dataclass
class CrossPortalState:
    active_lines: List[CrossLine] = field(default_factory=list)
    portal_bands: List[PortalBand] = field(default_factory=list)
    stamped_scenes: List[StampedScene] = field(default_factory=list)
    pair_ratios: Dict[str, float] = field(default_factory=dict)
    any_active: bool = False
    event: Optional[str] = None  # "line_on" | "line_off" | "portal_on" | None
    event_message: str = ""
    hint_text: str = "Sentuhkan 2 ibu jari untuk garis, lalu 2 telunjuk/jari tengah untuk bentuk 2D Portal"


class CrossHandPortalBuilder:
    """
    Cross-hand finger-pair toggle Line & multi-band 2D Filter Portal builder:
    - Touch Left & Right Thumb (#4) -> Toggles Thumb Elastic Line ON/OFF (stays unbroken when pulled apart!).
    - Touch Left & Right Index (#8) -> Toggles Index Elastic Line ON/OFF.
    - Touch Left & Right Middle (#12) / Ring (#16) / Pinky (#20) -> Toggles their respective Elastic Lines.
    - Every pair of adjacent active lines forms a live 2D Filter Portal band between the two hands
      (e.g. Thumb+Index = Cyber Violet 2D quad, +Middle = Thermal Rainbow 2D band on top!).
    """

    def __init__(
        self,
        cross_enter_ratio: float = 0.40,
        cross_exit_ratio: float = 0.62,
        cross_debounce_seconds: float = 0.45,
    ) -> None:
        self.cross_enter_ratio = cross_enter_ratio
        self.cross_exit_ratio = max(cross_exit_ratio, cross_enter_ratio + 0.10)
        self.cross_debounce_seconds = cross_debounce_seconds

        self._slots: Dict[str, _PairSlot] = {key: _PairSlot() for key, _, _ in FINGER_PAIRS}
        self.stamped_scenes: List[StampedScene] = []
        self._color_index: int = 0
        self._preset_index: int = 0
        self._last_lines: List[CrossLine] = []
        self._last_bands: List[PortalBand] = []

    @property
    def current_color_name(self) -> str:
        return NEON_PALETTE[self._color_index][0]

    @property
    def current_color(self) -> ColorBGR:
        return NEON_PALETTE[self._color_index][1]

    @property
    def current_preset_name(self) -> str:
        return PORTAL_PRESETS[self._preset_index][1]

    def _band_filter_for_index(self, band_idx: int) -> str:
        filters = PORTAL_PRESETS[self._preset_index][2]
        return filters[band_idx % len(filters)]

    def cycle_color(self) -> str:
        self._color_index = (self._color_index + 1) % len(NEON_PALETTE)
        return self.current_color_name

    def cycle_filter(self) -> str:
        self._preset_index = (self._preset_index + 1) % len(PORTAL_PRESETS)
        return self.current_preset_name

    def stamp_now(self) -> Optional[StampedScene]:
        if not self._last_lines and not self._last_bands:
            return None
        label = (
            f"Portal 2D ({len(self._last_bands)} Lapis)"
            if self._last_bands
            else f"Garis ({self._last_lines[0].pair_label})"
        )
        scene = StampedScene(
            label=label,
            lines=[
                CrossLine(l.pair_key, l.pair_label, l.left_pt, l.right_pt, l.color)
                for l in self._last_lines
            ],
            bands=[
                PortalBand(b.label, list(b.vertices), b.filter_id, b.border_color)
                for b in self._last_bands
            ],
        )
        self.stamped_scenes.append(scene)
        return scene

    def undo(self) -> bool:
        if self.stamped_scenes:
            self.stamped_scenes.pop()
            return True
        # Otherwise turn off the highest active finger pair
        for key, _, _ in reversed(FINGER_PAIRS):
            if self._slots[key].active:
                self._slots[key].active = False
                return True
        return False

    def clear(self) -> bool:
        had = bool(self.stamped_scenes) or any(s.active for s in self._slots.values())
        self.stamped_scenes.clear()
        for s in self._slots.values():
            s.active = False
            s.is_touching = False
        return had

    def _smooth(self, prev: Optional[Point2D], cur: Point2D, alpha: float = 0.55) -> Point2D:
        if prev is None:
            return cur
        return (alpha * cur[0] + (1.0 - alpha) * prev[0], alpha * cur[1] + (1.0 - alpha) * prev[1])

    def update(
        self,
        hands: Sequence[Tuple[str, Sequence[Point2D]]],
        now: Optional[float] = None,
    ) -> CrossPortalState:
        current = time.monotonic() if now is None else now
        any_active_before = sum(1 for s in self._slots.values() if s.active)

        if len(hands) < 2:
            # Keep active toggles intact if user momentarily drops a hand; reset touching state
            for slot in self._slots.values():
                slot.is_touching = False
            any_active = any(s.active for s in self._slots.values())
            self._last_lines = []
            self._last_bands = []
            hint = (
                "Tampilkan 2 tangan lagi untuk melanjutkan garis/portal 2D (atau tekan C untuk reset)"
                if any_active
                else "Tunjukkan 2 tangan: sentuhkan 2 ibu jari -> Garis, +2 telunjuk/tengah -> Portal 2D"
            )
            return CrossPortalState(
                stamped_scenes=list(self.stamped_scenes),
                any_active=any_active,
                hint_text=hint,
            )

        # Always order hands left-to-right on screen by palm center X
        lm0, lm1 = hands[0][1], hands[1][1]
        c0x = (lm0[0][0] + lm0[9][0]) * 0.5
        c1x = (lm1[0][0] + lm1[9][0]) * 0.5
        left_lm, right_lm = (lm0, lm1) if c0x <= c1x else (lm1, lm0)

        scale_l = _dist(left_lm[0], left_lm[9])
        scale_r = _dist(right_lm[0], right_lm[9])
        avg_scale = max((scale_l + scale_r) * 0.5, 1.0)

        pair_ratios: Dict[str, float] = {}
        event: Optional[str] = None
        event_msg = ""

        for key, label, tip_idx in FINGER_PAIRS:
            slot = self._slots[key]
            l_pt = left_lm[tip_idx]
            r_pt = right_lm[tip_idx]
            ratio = _dist(l_pt, r_pt) / avg_scale
            slot.ratio = ratio
            pair_ratios[key] = ratio

            was_touching = slot.is_touching
            if was_touching:
                if ratio >= self.cross_exit_ratio:
                    slot.is_touching = False
            else:
                if ratio <= self.cross_enter_ratio:
                    slot.is_touching = True

            slot.left_pt = self._smooth(slot.left_pt, l_pt)
            slot.right_pt = self._smooth(slot.right_pt, r_pt)

            if (
                not was_touching
                and slot.is_touching
                and (current - slot.last_toggle_time) >= self.cross_debounce_seconds
            ):
                slot.last_toggle_time = current
                slot.active = not slot.active
                if slot.active:
                    event = "line_on"
                    event_msg = f"Garis {label} AKTIF! Renggangkan tanganmu"
                else:
                    event = "line_off"
                    event_msg = f"Garis {label} dimatikan"

        active_lines: List[CrossLine] = []
        for key, label, _tip_idx in FINGER_PAIRS:
            slot = self._slots[key]
            if slot.active and slot.left_pt is not None and slot.right_pt is not None:
                active_lines.append(
                    CrossLine(
                        pair_key=key,
                        pair_label=label,
                        left_pt=slot.left_pt,
                        right_pt=slot.right_pt,
                        color=self.current_color,
                    )
                )

        # Build stacked 2D Portal bands between every consecutive pair of active lines!
        portal_bands: List[PortalBand] = []
        if len(active_lines) >= 2:
            for band_idx in range(len(active_lines) - 1):
                line_a = active_lines[band_idx]
                line_b = active_lines[band_idx + 1]
                quad = make_clean_band_quad(
                    line_a.left_pt,
                    line_a.right_pt,
                    line_b.left_pt,
                    line_b.right_pt,
                )
                portal_bands.append(
                    PortalBand(
                        label=f"{line_a.pair_label} <-> {line_b.pair_label}",
                        vertices=quad,
                        filter_id=self._band_filter_for_index(band_idx),
                        border_color=self.current_color,
                    )
                )
            if event == "line_on" and len(active_lines) > any_active_before:
                event = "portal_on"
                event_msg = f"Portal 2D aktif! ({len(portal_bands)} lapis bentuk 2D)"

        self._last_lines = active_lines
        self._last_bands = portal_bands
        any_active = len(active_lines) > 0

        if portal_bands:
            hint = f"{len(portal_bands)} lapis Portal 2D aktif! Sentuhkan pasangan jari lain untuk tambah lapis, atau [F] ganti filter"
        elif active_lines:
            hint = f"Garis {active_lines[0].pair_label} aktif! Sentuhkan 2 telunjuk/jari lain untuk membentuk Portal 2D"
        else:
            hint = "Sentuhkan 2 ibu jari -> Garis | +2 telunjuk -> Portal 2D Ungu | +2 jari tengah -> +Thermal Rainbow"

        return CrossPortalState(
            active_lines=active_lines,
            portal_bands=portal_bands,
            stamped_scenes=list(self.stamped_scenes),
            pair_ratios=pair_ratios,
            any_active=any_active,
            event=event,
            event_message=event_msg,
            hint_text=hint,
        )
