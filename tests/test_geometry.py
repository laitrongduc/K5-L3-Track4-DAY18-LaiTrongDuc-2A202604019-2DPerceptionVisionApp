import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import TemporalAlertFilter, classify_pressure, keypoints_to_psi


def _pt(cx: float, cy: float, radius: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    return cx + radius * math.cos(rad), cy + radius * math.sin(rad)


class GeometryTests(unittest.TestCase):
    def test_exact_psi_readings(self):
        center = (200.0, 200.0)
        scale_min = _pt(*center, 100.0, 135.0)
        scale_max = _pt(*center, 100.0, 45.0)
        for expected_psi in (0.0, 25.0, 50.0, 80.0, 100.0):
            angle = 135.0 + (expected_psi / 100.0) * 270.0
            tip = _pt(*center, 85.0, angle)
            psi, sweep, _ = keypoints_to_psi(center, scale_min, scale_max, tip)
            self.assertAlmostEqual(sweep, 270.0, places=4)
            self.assertAlmostEqual(psi, expected_psi, places=4)

    def test_rotation_invariance(self):
        center = (150.0, 180.0)
        for rot in (30.0, -45.0, 110.0):
            scale_min = _pt(*center, 90.0, 135.0 + rot)
            scale_max = _pt(*center, 90.0, 45.0 + rot)
            tip = _pt(*center, 70.0, 135.0 + rot + 0.72 * 270.0)
            psi, _, _ = keypoints_to_psi(center, scale_min, scale_max, tip)
            self.assertAlmostEqual(psi, 72.0, places=4)

    def test_dead_zone_clamping(self):
        center = (100.0, 100.0)
        scale_min = _pt(*center, 80.0, 135.0)
        scale_max = _pt(*center, 80.0, 45.0)
        tip_under = _pt(*center, 60.0, 120.0)
        tip_over = _pt(*center, 60.0, 60.0)
        self.assertEqual(keypoints_to_psi(center, scale_min, scale_max, tip_under)[0], 0.0)
        self.assertEqual(keypoints_to_psi(center, scale_min, scale_max, tip_over)[0], 100.0)

    def test_classify_pressure(self):
        self.assertEqual(classify_pressure(40.0), "NORMAL")
        self.assertEqual(classify_pressure(65.0), "WARNING")
        self.assertEqual(classify_pressure(79.9), "WARNING")
        self.assertEqual(classify_pressure(80.0), "OVERPRESSURE")

    def test_temporal_alert_hysteresis(self):
        flt = TemporalAlertFilter(on_frames=3, off_frames=5, median_window=3)
        # Single spike should not trigger alert
        self.assertFalse(flt.update(50.0)[1])
        self.assertFalse(flt.update(88.0)[1])
        self.assertFalse(flt.update(52.0)[1])
        # Sustained overpressure triggers after 3 consecutive high medians
        states = [flt.update(85.0)[1] for _ in range(4)]
        self.assertTrue(states[-1])
        # Brief 2-frame drop / miss must NOT clear alert
        self.assertTrue(flt.update(None)[1])
        self.assertTrue(flt.update(None)[1])
        self.assertTrue(flt.update(86.0)[1])
        # Sustained normal readings clear alert after off_frames=5
        off_states = [flt.update(40.0)[1] for _ in range(6)]
        self.assertFalse(off_states[-1])


if __name__ == "__main__":
    unittest.main()
