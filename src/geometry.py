from collections import deque
import math
import statistics
from typing import Sequence

PSI_MIN = 0.0
PSI_MAX = 100.0
WARN_PSI = 65.0
CRIT_PSI = 80.0
PSI_TO_BAR = 0.0689476
KEYPOINT_NAMES = ("center", "scale_min", "scale_max", "tip")


def cw_delta(start_rad: float, end_rad: float) -> float:
    return (end_rad - start_rad) % (2.0 * math.pi)


def keypoints_to_psi(
    center: Sequence[float],
    scale_min: Sequence[float],
    scale_max: Sequence[float],
    tip: Sequence[float],
    psi_min: float = PSI_MIN,
    psi_max: float = PSI_MAX,
) -> tuple[float, float, float]:
    cx, cy = float(center[0]), float(center[1])
    ang_min = math.atan2(float(scale_min[1]) - cy, float(scale_min[0]) - cx)
    ang_max = math.atan2(float(scale_max[1]) - cy, float(scale_max[0]) - cx)
    ang_tip = math.atan2(float(tip[1]) - cy, float(tip[0]) - cx)

    sweep = cw_delta(ang_min, ang_max)
    needle = cw_delta(ang_min, ang_tip)
    if sweep < 1e-6:
        return psi_min, 0.0, 0.0

    if needle > sweep:
        over = needle - sweep
        under = 2.0 * math.pi - needle
        psi = psi_min if under < over else psi_max
    else:
        psi = psi_min + (psi_max - psi_min) * (needle / sweep)

    return psi, math.degrees(sweep), math.degrees(needle)


def classify_pressure(
    psi: float,
    warn_psi: float = WARN_PSI,
    crit_psi: float = CRIT_PSI,
) -> str:
    if psi >= crit_psi:
        return "OVERPRESSURE"
    if psi >= warn_psi:
        return "WARNING"
    return "NORMAL"


class TemporalAlertFilter:
    def __init__(self, on_frames: int = 3, off_frames: int = 5, median_window: int = 5):
        self.on_frames = max(1, int(on_frames))
        self.off_frames = max(1, int(off_frames))
        self.history: deque[float] = deque(maxlen=max(1, int(median_window)))
        self.on_run = 0
        self.off_run = 0
        self.alert = False

    def reset(self) -> None:
        self.history.clear()
        self.on_run = 0
        self.off_run = 0
        self.alert = False

    def update(
        self,
        max_psi: float | None,
        crit_psi: float = CRIT_PSI,
    ) -> tuple[float | None, bool]:
        if max_psi is None:
            smoothed = None
            seen = False
        else:
            self.history.append(float(max_psi))
            smoothed = float(statistics.median(self.history))
            seen = smoothed >= crit_psi

        self.on_run = self.on_run + 1 if seen else 0
        self.off_run = 0 if seen else self.off_run + 1
        if self.on_run >= self.on_frames:
            self.alert = True
        if self.off_run >= self.off_frames:
            self.alert = False
        return smoothed, self.alert
