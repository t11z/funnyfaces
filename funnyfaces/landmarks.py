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
NOSE_BRIDGE = 168
BROW_A = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
BROW_B = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
INNER_MOUTH = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81,
               80, 191]
LOWER_INNER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
TEMPLE_A = 127   # side of the head next to the eye (image left)
TEMPLE_B = 356
HEAD_A = 54      # upper corner of the forehead (image left)
HEAD_B = 284


EAR_A = 234     # where the ear meets the cheek (image left)
EAR_B = 454

_MESH_TILT = -0.12  # rad


class Expr:
    """What the face is doing, each value from 0 to 1.  Filled from the blendshapes of the tracker
    (see Context.set_expressions); without them it is estimated from the landmarks."""

    __slots__ = ("jaw", "brows", "frown", "blink_a", "blink_b", "smile", "pucker", "puff")

    def __init__(self, jaw=0.0, brows=0.0, frown=0.0, blink_a=0.0, blink_b=0.0, smile=0.0, pucker=0.0, puff=0.0):
        self.jaw, self.brows, self.frown = jaw, brows, frown
        self.blink_a, self.blink_b = blink_a, blink_b
        self.smile, self.pucker, self.puff = smile, pucker, puff

    @staticmethod
    def from_landmarks(pts: np.ndarray, d: float) -> "Expr":
        def gap(a, b):
            return float(np.linalg.norm(pts[a] - pts[b])) / d

        def blink(top, bottom, inner, outer):
            ratio = gap(top, bottom) / max(gap(inner, outer), 1e-3)
            return float(np.clip((0.2 - ratio) / 0.12, 0.0, 1.0))

        return Expr(jaw=float(np.clip((gap(LOWER_LIP_INNER, UPPER_LIP_INNER) - 0.04) / 0.26, 0.0, 1.0)),
                    blink_a=blink(159, 145, 133, 33), blink_b=blink(386, 374, 362, 263))


class Face:
    """One detected face in pixel coordinates (N x 3 array: x, y, z).

    Besides the landmarks it offers a head-fixed 3D frame (right, up, forward) so accessories
    can be placed in 3D and follow yaw, pitch and roll of the head."""

    def __init__(self, pts: np.ndarray):
        self.pts = np.asarray(pts, np.float32)
        r = self.pts[EYE_B_OUTER] - self.pts[EYE_A_OUTER]
        self.d = float(np.linalg.norm(r)) or 1.0  # face unit: 3D distance of the outer eye corners
        self.R = r / self.d
        u = self.pts[FOREHEAD] - self.pts[CHIN]
        u = u - self.R * float(u @ self.R)
        n = float(np.linalg.norm(u))
        u = u / n if n > 1e-6 else np.array([0, -1, 0], np.float32)
        fwd = np.cross(self.R, u)
        # In the mesh the forehead lies behind the chin even when the head is upright.
        c, s = math.cos(_MESH_TILT), math.sin(_MESH_TILT)
        self.U = (c * u + s * fwd).astype(np.float32)
        self.F = (c * fwd - s * u).astype(np.float32)  # points towards the camera
        v = self.pts[EYE_B_OUTER, :2] - self.pts[EYE_A_OUTER, :2]
        self.angle = math.atan2(float(v[1]), float(v[0]))  # roll, 0 = upright
        ca, sa = math.cos(self.angle), math.sin(self.angle)
        self.right = np.array([ca, sa], np.float32)
        self.up = np.array([sa, -ca], np.float32)
        self._expr: Expr | None = None

    @property
    def expr(self) -> Expr:
        if self._expr is None:
            self._expr = Expr.from_landmarks(self.pts, self.d)
        return self._expr

    @expr.setter
    def expr(self, e: Expr):
        self._expr = e

    def moved(self, xy: np.ndarray) -> "Face":
        """Copy of this face with new 2D landmark positions (after a deformation)."""
        pts = self.pts.copy()
        pts[:, :2] = xy
        f = Face(pts)
        f._expr = self._expr
        return f

    def p(self, i: int) -> np.ndarray:
        return self.pts[i, :2]

    def p3(self, i: int) -> np.ndarray:
        return self.pts[i]

    def mean(self, idx) -> np.ndarray:
        return self.pts[idx, :2].mean(axis=0)

    def mean3(self, idx) -> np.ndarray:
        return self.pts[idx].mean(axis=0)

    def local(self, origin3: np.ndarray, u: float = 0.0, v: float = 0.0, w: float = 0.0) -> np.ndarray:
        """3D point: origin + (u right, v up, w forward) in face units."""
        return origin3 + self.d * (u * self.R + v * self.U + w * self.F)

    @property
    def has_iris(self) -> bool:
        return len(self.pts) > 477

    @property
    def eye_a(self) -> np.ndarray:
        return self.mean(IRIS_A) if self.has_iris else self.mean(EYE_A)

    @property
    def eye_b(self) -> np.ndarray:
        return self.mean(IRIS_B) if self.has_iris else self.mean(EYE_B)

    @property
    def eye_a3(self) -> np.ndarray:
        return self.mean3(IRIS_A) if self.has_iris else self.mean3(EYE_A)

    @property
    def eye_b3(self) -> np.ndarray:
        return self.mean3(IRIS_B) if self.has_iris else self.mean3(EYE_B)

    @property
    def eye_mid(self) -> np.ndarray:
        return (self.eye_a + self.eye_b) / 2

    @property
    def mouth_open(self) -> float:
        """Mouth opening relative to face size (0 = closed, ~0.3 = wide open)."""
        return float(np.linalg.norm(self.pts[LOWER_LIP_INNER] - self.pts[UPPER_LIP_INNER])) / self.d

    def bbox(self, pad: float = 0.0):
        oval = self.pts[FACE_OVAL, :2]
        x0, y0 = oval.min(axis=0)
        x1, y1 = oval.max(axis=0)
        p = pad * self.d
        return x0 - p, y0 - p, x1 + p, y1 + p

    def polygon(self, idx) -> np.ndarray:
        return np.round(self.pts[idx, :2]).astype(np.int32)


class Smoother:
    """One-Euro filter on the landmarks: strong smoothing while the head is still (no jitter),
    almost none during fast motion (no lag)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 9.0, d_cutoff: float = 1.5):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.prev: list[np.ndarray] = []
        self.dprev: list[np.ndarray] = []
        self.t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, faces: list[np.ndarray], t: float | None = None) -> list[np.ndarray]:
        dt = 1 / 30 if t is None or self.t_prev is None else float(np.clip(t - self.t_prev, 1e-3, 0.25))
        self.t_prev = t
        out, dout = [], []
        for i, f in enumerate(faces):
            size = float(np.ptp(f[:, 0]) + np.ptp(f[:, 1])) / 2 + 1e-3
            if i < len(self.prev) and self.prev[i].shape == f.shape:
                prev = self.prev[i]
                if np.abs(f[:, :2] - prev[:, :2]).mean() > 0.25 * size:  # different face
                    out.append(f)
                    dout.append(np.zeros_like(f))
                    continue
                dx = (f - prev) / dt
                dhat = self.dprev[i] + self._alpha(self.d_cutoff, dt) * (dx - self.dprev[i])
                # Speed in face sizes per second: per landmark, plus the motion of the whole face.
                speed = np.linalg.norm(dhat[:, :2], axis=1, keepdims=True) / size
                speed = np.maximum(speed, float(np.linalg.norm(dhat[:, :2].mean(axis=0))) / size)
                a = self._alpha(self.min_cutoff + self.beta * speed, dt)
                out.append(prev + a * (f - prev))
                dout.append(dhat)
            else:
                out.append(f)
                dout.append(np.zeros_like(f))
        self.prev, self.dprev = out, dout
        return out

    def reset(self):
        self.prev, self.dprev, self.t_prev = [], [], None
