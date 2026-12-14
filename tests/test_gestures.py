"""Automated unit tests for number detection, cross-hand 2D Filter Portal bands, and launcher."""

from __future__ import annotations

import unittest

from src.app_launcher import AntigravityLauncher
from src.number_detector import NumberGestureDetector, count_extended_fingers
from src.shape_builder import CrossHandPortalBuilder, PORTAL_PRESETS


def make_hand(
    origin_x: float = 300.0,
    origin_y: float = 400.0,
    scale: float = 100.0,
    side: str = "right",
    extended: set[str] | None = None,
    tip_overrides: dict[int, tuple[float, float]] | None = None,
) -> list[tuple[float, float]]:
    """Build synthetic 21-point hand landmarks in pixel space."""
    if extended is None:
        extended = set()
    sign = 1.0 if side == "right" else -1.0

    lm = [(origin_x, origin_y)] * 21
    lm[0] = (origin_x, origin_y)

    lm[5] = (origin_x - sign * 0.30 * scale, origin_y - 0.95 * scale)
    lm[9] = (origin_x, origin_y - 1.00 * scale)
    lm[13] = (origin_x + sign * 0.28 * scale, origin_y - 0.92 * scale)
    lm[17] = (origin_x + sign * 0.52 * scale, origin_y - 0.80 * scale)

    lm[1] = (origin_x - sign * 0.28 * scale, origin_y - 0.22 * scale)
    lm[2] = (origin_x - sign * 0.45 * scale, origin_y - 0.45 * scale)
    if "thumb" in extended:
        lm[3] = (origin_x - sign * 0.72 * scale, origin_y - 0.68 * scale)
        lm[4] = (origin_x - sign * 0.98 * scale, origin_y - 0.88 * scale)
    else:
        lm[3] = (origin_x - sign * 0.28 * scale, origin_y - 0.62 * scale)
        lm[4] = (origin_x - sign * 0.12 * scale, origin_y - 0.72 * scale)

    finger_defs = [
        ("index", 5, 6, 7, 8, -0.30),
        ("middle", 9, 10, 11, 12, 0.0),
        ("ring", 13, 14, 15, 16, 0.28),
        ("pinky", 17, 18, 19, 20, 0.52),
    ]
    for name, mcp_i, pip_i, dip_i, tip_i, x_off in finger_defs:
        mx, my = lm[mcp_i]
        if name in extended:
            lm[pip_i] = (mx + sign * x_off * 0.10 * scale, my - 0.42 * scale)
            lm[dip_i] = (mx + sign * x_off * 0.14 * scale, my - 0.72 * scale)
            lm[tip_i] = (mx + sign * x_off * 0.18 * scale, my - 0.98 * scale)
        else:
            lm[pip_i] = (mx, my - 0.26 * scale)
            lm[dip_i] = (mx, my + 0.05 * scale)
            lm[tip_i] = (mx, my + 0.24 * scale)

    if tip_overrides:
        for idx, pt in tip_overrides.items():
            lm[idx] = pt
    return lm


def make_two_hands(touch_tips: set[int] | None = None) -> list[tuple[str, list[tuple[float, float]]]]:
    if touch_tips is None:
        touch_tips = set()
    left_ov: dict[int, tuple[float, float]] = {
        4: (260.0, 420.0),
        8: (240.0, 290.0),
        12: (200.0, 170.0),
        16: (170.0, 210.0),
        20: (140.0, 260.0),
    }
    right_ov: dict[int, tuple[float, float]] = {
        4: (760.0, 400.0),
        8: (740.0, 270.0),
        12: (770.0, 220.0),
        16: (810.0, 250.0),
        20: (840.0, 290.0),
    }
    meet_y = {4: 410.0, 8: 280.0, 12: 200.0, 16: 230.0, 20: 270.0}
    for tip_i in touch_tips:
        left_ov[tip_i] = (496.0, meet_y[tip_i])
        right_ov[tip_i] = (504.0, meet_y[tip_i])

    left = make_hand(origin_x=220.0, origin_y=480.0, scale=120.0, side="left", tip_overrides=left_ov)
    right = make_hand(origin_x=780.0, origin_y=480.0, scale=120.0, side="right", tip_overrides=right_ov)
    return [("Left", left), ("Right", right)]


class TestNumberDetection(unittest.TestCase):
    def test_count_0_to_5(self) -> None:
        cases = [
            (set(), 0),
            ({"index"}, 1),
            ({"index", "middle"}, 2),
            ({"index", "middle", "ring"}, 3),
            ({"thumb", "index", "middle"}, 3),
            ({"index", "middle", "ring", "pinky"}, 4),
            ({"thumb", "index", "middle", "ring", "pinky"}, 5),
        ]
        for fingers, expected in cases:
            for side in ("left", "right"):
                lm = make_hand(side=side, extended=fingers)
                count, _ = count_extended_fingers(lm)
                self.assertEqual(count, expected, f"Failed for side={side}, fingers={fingers}")

    def test_hold_trigger_for_number_3(self) -> None:
        det = NumberGestureDetector(trigger_number=3, hold_seconds=1.5, smoothing_frames=3)
        lm3 = make_hand(extended={"index", "middle", "ring"})
        self.assertFalse(det.update(lm3, cooldown_active=False, now=10.0).should_trigger)
        self.assertTrue(det.update(lm3, cooldown_active=False, now=11.6).should_trigger)
        self.assertFalse(det.update(lm3, cooldown_active=False, now=12.0).should_trigger)


class TestCrossHandPortalBuilder(unittest.TestCase):
    def test_progressive_stacked_2d_portal_bands(self) -> None:
        builder = CrossHandPortalBuilder(
            cross_enter_ratio=0.40,
            cross_exit_ratio=0.62,
            cross_debounce_seconds=0.35,
        )

        # 1. Touch 2 thumbs -> Line #1 active (stays unbroken when pulled apart)
        s1 = builder.update(make_two_hands({4}), now=1.0)
        self.assertEqual(s1.event, "line_on")
        self.assertEqual(len(s1.active_lines), 1)
        self.assertEqual(len(s1.portal_bands), 0)

        s1_open = builder.update(make_two_hands(set()), now=1.4)
        self.assertEqual(len(s1_open.active_lines), 1)
        self.assertGreater(s1_open.active_lines[0].length, 250.0)

        # 2. Touch 2 index fingers -> 2D Portal Band #1 (Cyber Violet) forms!
        s2 = builder.update(make_two_hands({8}), now=2.0)
        self.assertEqual(s2.event, "portal_on")
        self.assertEqual(len(s2.active_lines), 2)
        self.assertEqual(len(s2.portal_bands), 1)
        self.assertEqual(s2.portal_bands[0].filter_id, "violet")

        # Pull apart -> 1 band stays active
        s2_open = builder.update(make_two_hands(set()), now=2.5)
        self.assertEqual(len(s2_open.portal_bands), 1)

        # 3. Touch 2 middle fingers -> Stacked 2D Portal Band #2 (Thermal Rainbow) forms on top!
        s3 = builder.update(make_two_hands({12}), now=3.1)
        self.assertEqual(s3.event, "portal_on")
        self.assertEqual(len(s3.active_lines), 3)
        self.assertEqual(len(s3.portal_bands), 2)
        self.assertEqual(s3.portal_bands[0].filter_id, "violet")
        self.assertEqual(s3.portal_bands[1].filter_id, "thermal")

        # 4. Stamp & preset cycle
        stamped = builder.stamp_now()
        self.assertIsNotNone(stamped)
        self.assertEqual(len(stamped.bands), 2)
        prev = builder.current_preset_name
        builder.cycle_filter()
        self.assertNotEqual(builder.current_preset_name, prev)
        self.assertGreaterEqual(len(PORTAL_PRESETS), 6)

        # 5. Touch 2 middle fingers again -> turns off Middle line, back to 1 band
        builder.update(make_two_hands(set()), now=3.5)
        s4 = builder.update(make_two_hands({12}), now=4.0)
        self.assertEqual(s4.event, "line_off")
        self.assertEqual(len(s4.active_lines), 2)
        self.assertEqual(len(s4.portal_bands), 1)


class TestLauncherCooldown(unittest.TestCase):
    def test_cooldown_and_not_found(self) -> None:
        launcher = AntigravityLauncher(candidate_paths=[r"C:\nonexistent\Antigravity.exe"], cooldown_seconds=6.0)
        self.assertEqual(launcher.cooldown_remaining(now=0.0), 0.0)
        launcher._last_trigger_time = 10.0
        self.assertAlmostEqual(launcher.cooldown_remaining(now=12.5), 3.5, places=2)
        self.assertEqual(launcher.trigger(now=12.5).status, "cooldown")


if __name__ == "__main__":
    unittest.main()
