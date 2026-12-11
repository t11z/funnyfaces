"""Face landmark helpers on top of the 478-point MediaPipe face mesh."""
from __future__ import annotations

import math

import numpy as np

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]
EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39,
        40, 185]
IRIS_A = [468, 469, 470, 471, 472]
IRIS_B = [473, 474, 475, 476, 477]

FOREHEAD = 10
CHIN = 152
NOSE_TIP = 4
NOSE_BOTTOM = 2
UPPER_LIP_TOP = 0
UPPER_LIP_INNER = 13
LOWER_LIP_INNER = 14
MOUTH_A = 61
MOUTH_B = 291
CHEEK_A = 205
CHEEK_B = 425
EYE_A_OUTER = 33
EYE_B_OUTER = 263


class Face:
    """One detected face in pixel coordinates (N x 3 array: x, y, z)."""

    def __init__(self, pts: np.ndarray):
        self.pts = pts.astype(np.float32)

    def p(self, i: int) -> np.ndarray:
        return self.pts[i, :2]

    def mean(self, idx) -> np.ndarray:
        return self.pts[idx, :2].mean(axis=0)

    @property
    def eye_a(self) -> np.ndarray:
        return self.mean(IRIS_A) if len(self.pts) > 470 else self.mean(EYE_A)

    @property
    def eye_b(self) -> np.ndarray:
        return self.mean(IRIS_B) if len(self.pts) > 470 else self.mean(EYE_B)

    @property
    def eye_mid(self) -> np.ndarray:
        return (self.eye_a + self.eye_b) / 2

    @property
    def d(self) -> float:
        """Face unit: distance between the outer eye corners."""
        return float(np.linalg.norm(self.p(EYE_B_OUTER) - self.p(EYE_A_OUTER))) or 1.0

    @property
    def angle(self) -> float:
        """Roll angle in radians (0 = upright)."""
        v = self.p(EYE_B_OUTER) - self.p(EYE_A_OUTER)
        return math.atan2(float(v[1]), float(v[0]))

    @property
    def right(self) -> np.ndarray:
        a = self.angle
        return np.array([math.cos(a), math.sin(a)], np.float32)

    @property
    def up(self) -> np.ndarray:
        r = self.right
        return np.array([r[1], -r[0]], np.float32)

    @property
    def mouth_open(self) -> float:
        """Mouth opening relative to face size (0 = closed, ~0.3 = wide open)."""
        return float(np.linalg.norm(self.p(LOWER_LIP_INNER) - self.p(UPPER_LIP_INNER))) / self.d

    def bbox(self, pad: float = 0.0):
        oval = self.pts[FACE_OVAL, :2]
        x0, y0 = oval.min(axis=0)
        x1, y1 = oval.max(axis=0)
        p = pad * self.d
        return x0 - p, y0 - p, x1 + p, y1 + p

    def polygon(self, idx) -> np.ndarray:
        return np.round(self.pts[idx, :2]).astype(np.int32)


class Smoother:
    """Exponential smoothing of landmarks across video frames to reduce jitter."""

    def __init__(self, alpha: float = 0.55):
        self.alpha = alpha
        self.prev: list[np.ndarray] = []

    def __call__(self, faces: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for i, f in enumerate(faces):
            if i < len(self.prev) and self.prev[i].shape == f.shape:
                prev = self.prev[i]
                # Large jumps (new face / fast motion) reset smoothing.
                jump = np.abs(f[:, :2] - prev[:, :2]).mean()
                scale = np.ptp(f[:, 0]) + 1e-3
                a = 1.0 if jump > 0.15 * scale else self.alpha
                f = prev + a * (f - prev)
            out.append(f)
        self.prev = out
        return out

    def reset(self):
        self.prev = []
