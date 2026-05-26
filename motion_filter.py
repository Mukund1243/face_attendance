"""Drop static CCTV frames before running face detection (OpenCV MOG2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

import cv2
import numpy as np

FrameIndex = int
BGRFrame = np.ndarray


@dataclass
class MotionFilterConfig:
    resize_width: int = 320
    min_motion_ratio: float = 0.0015
    min_contour_area: float = 400.0
    warmup_frames: int = 8
    morph_kernel: int = 5


@dataclass
class MotionStats:
    frame_idx: int
    motion_ratio: float
    largest_contour_area: float
    kept: bool


class MotionFilter:
    def __init__(self, cfg: MotionFilterConfig | None = None) -> None:
        self.cfg = cfg or MotionFilterConfig()
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=120, varThreshold=16, detectShadows=False
        )
        self._kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.cfg.morph_kernel, self.cfg.morph_kernel)
        )
        self._frames_seen = 0

    def reset(self) -> None:
        self.__init__(self.cfg)

    def _prepare_gray(self, bgr: BGRFrame) -> np.ndarray:
        h, w = bgr.shape[:2]
        if w > self.cfg.resize_width:
            scale = self.cfg.resize_width / w
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    def measure(self, bgr: BGRFrame) -> Tuple[float, float]:
        gray = self._prepare_gray(bgr)
        fg = self._bg.apply(gray)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kernel)
        _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        motion_ratio = float(np.count_nonzero(mask)) / mask.size
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        largest = max((cv2.contourArea(c) for c in contours), default=0.0)
        self._frames_seen += 1
        return motion_ratio, float(largest)

    def is_moving(self, bgr: BGRFrame) -> bool:
        ratio, area = self.measure(bgr)
        if self._frames_seen <= self.cfg.warmup_frames:
            return True
        return ratio >= self.cfg.min_motion_ratio and area >= self.cfg.min_contour_area


def subsample_indices(indices: List[FrameIndex], every_n: int) -> List[FrameIndex]:
    if every_n < 1:
        raise ValueError("every_n must be >= 1")
    return indices[::every_n]
