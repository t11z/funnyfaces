"""Face deformations built as inverse sampling maps for cv2.remap."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import landmarks as L
from .landmarks import Face


# --- elementary operations on sampling coordinates (mx, my) -------------------------

def _weight(mx, my, cx, cy, rx, ry):
    dx = mx - cx
    dy = my - cy
    r2 = (dx / rx) ** 2 + (dy / ry) ** 2
    w = np.clip(1.0 - r2, 0.0, 1.0) ** 2
    return dx, dy, w


def bulge(mx, my, c, r, s):
    """s > 0 magnifies the area around c, s < 0 shrinks it."""
    dx, dy, w = _weight(mx, my, c[0], c[1], r, r)
    f = 1.0 - s * w
    return c[0] + dx * f, c[1] + dy * f


def stretch(mx, my, c, rx, ry, axis, s, angle=0.0):
    """Stretch (s > 0) or squeeze (s < 0) along the face's own axis (0 = x, 1 = y)."""
    ca, sa = np.cos(angle), np.sin(angle)
    dx = mx - c[0]
    dy = my - c[1]
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    r2 = (u / rx) ** 2 + (v / ry) ** 2
    w = np.clip(1.0 - r2, 0.0, 1.0) ** 1.5
    f = 1.0 - s * w
    if axis == 0:
        u = u * f
    else:
        v = v * f
    return c[0] + u * ca - v * sa, c[1] + u * sa + v * ca


def swirl(mx, my, c, r, s):
    dx, dy, w = _weight(mx, my, c[0], c[1], r, r)
    a = s * w * 3.0
    ca, sa = np.cos(a), np.sin(a)
    return c[0] + dx * ca - dy * sa, c[1] + dx * sa + dy * ca


def shift(mx, my, c, r, vec, s):
    """Drag content inside radius r by vec (pixels) * s."""
    _, _, w = _weight(mx, my, c[0], c[1], r, r)
    return mx - vec[0] * s * w, my - vec[1] * s * w


def wave(mx, my, c, rx, ry, s, t):
    _, _, w = _weight(mx, my, c[0], c[1], rx, ry)
    amp = s * rx * 0.08
    return (mx + amp * w * np.sin(my / (ry * 0.18) + t * 6.0),
            my + amp * 0.5 * w * np.sin(mx / (rx * 0.2) + t * 4.0))


# --- presets -------------------------------------------------------------------------

@dataclass
class Warp:
    key: str
    name: str
    icon: str
    fn: Callable  # (mx, my, face, k, t) -> (mx, my)
    animated: bool = False


def _big_eyes(mx, my, f: Face, k, t):
    r = 0.42 * f.d
    mx, my = bulge(mx, my, f.eye_a, r, 0.62 * k)
    return bulge(mx, my, f.eye_b, r, 0.62 * k)


def _tiny_eyes(mx, my, f: Face, k, t):
    r = 0.36 * f.d
    mx, my = bulge(mx, my, f.eye_a, r, -1.2 * k)
    return bulge(mx, my, f.eye_b, r, -1.2 * k)


def _big_nose(mx, my, f: Face, k, t):
    c = (f.p(L.NOSE_TIP) * 0.7 + f.p(6) * 0.3)
    return bulge(mx, my, c, 0.5 * f.d, 0.7 * k)


def _big_mouth(mx, my, f: Face, k, t):
    c = (f.p(L.UPPER_LIP_INNER) + f.p(L.LOWER_LIP_INNER)) / 2
    return bulge(mx, my, c, 0.6 * f.d, 0.6 * k)


def _alien(mx, my, f: Face, k, t):
    mx, my = _big_eyes(mx, my, f, k * 1.1, t)
    chin = f.p(L.CHIN)
    c = chin * 0.6 + f.p(L.NOSE_TIP) * 0.4
    mx, my = stretch(mx, my, c, 0.9 * f.d, 0.7 * f.d, 0, -0.7 * k, f.angle)
    mx, my = bulge(mx, my, f.p(L.MOUTH_A) * 0.5 + f.p(L.MOUTH_B) * 0.5, 0.45 * f.d, -0.8 * k)
    return mx, my


def _chubby(mx, my, f: Face, k, t):
    r = 0.55 * f.d
    a = f.p(L.CHEEK_A) * 0.8 + f.p(L.MOUTH_A) * 0.2
    b = f.p(L.CHEEK_B) * 0.8 + f.p(L.MOUTH_B) * 0.2
    mx, my = bulge(mx, my, a, r, 0.55 * k)
    mx, my = bulge(mx, my, b, r, 0.55 * k)
    return stretch(mx, my, f.p(L.NOSE_TIP), 1.3 * f.d, 1.1 * f.d, 0, 0.25 * k, f.angle)


def _long_face(mx, my, f: Face, k, t):
    c = f.p(L.NOSE_TIP)
    return stretch(mx, my, c, 1.4 * f.d, 1.7 * f.d, 1, 0.45 * k, f.angle)


def _squeeze(mx, my, f: Face, k, t):
    c = f.p(L.NOSE_TIP)
    return stretch(mx, my, c, 1.1 * f.d, 1.5 * f.d, 0, -0.6 * k, f.angle)


def _egghead(mx, my, f: Face, k, t):
    top = f.p(L.FOREHEAD) + f.up * 0.15 * f.d
    mx, my = bulge(mx, my, top, 1.0 * f.d, 0.55 * k)
    return stretch(mx, my, f.p(L.CHIN), 0.8 * f.d, 0.7 * f.d, 0, -0.5 * k, f.angle)


def _swirl(mx, my, f: Face, k, t):
    return swirl(mx, my, f.p(L.NOSE_TIP), 1.2 * f.d, 0.6 * k)


def _wobble(mx, my, f: Face, k, t):
    return wave(mx, my, f.p(L.NOSE_TIP), 1.4 * f.d, 1.8 * f.d, 1.2 * k, t)


def _grin(mx, my, f: Face, k, t):
    up = f.up
    r = 0.4 * f.d
    v = up * f.d * 0.25 + f.right * f.d * 0.0
    mx, my = shift(mx, my, f.p(L.MOUTH_A), r, v - f.right * f.d * 0.12, k)
    return shift(mx, my, f.p(L.MOUTH_B), r, v + f.right * f.d * 0.12, k)


WARPS: list[Warp] = [
    Warp("none", "Keine", "🙂", lambda mx, my, f, k, t: (mx, my)),
    Warp("big_eyes", "Glubschaugen", "👀", _big_eyes),
    Warp("tiny_eyes", "Mini-Augen", "😑", _tiny_eyes),
    Warp("big_nose", "Riesennase", "👃", _big_nose),
    Warp("big_mouth", "Großmaul", "👄", _big_mouth),
    Warp("grin", "Dauergrinsen", "😁", _grin),
    Warp("alien", "Alien", "👽", _alien),
    Warp("chubby", "Pausbacken", "🐹", _chubby),
    Warp("egghead", "Eierkopf", "🥚", _egghead),
    Warp("long", "Langgesicht", "🐴", _long_face),
    Warp("squeeze", "Gequetscht", "🗜️", _squeeze),
    Warp("swirl", "Strudel", "🌀", _swirl),
    Warp("wobble", "Wackelpudding", "🍮", _wobble, animated=True),
]
WARP_BY_KEY = {w.key: w for w in WARPS}


def apply_warp(frame: np.ndarray, faces: list[Face], key: str, k: float, t: float) -> np.ndarray:
    warp = WARP_BY_KEY.get(key)
    if warp is None or key == "none" or k <= 0 or not faces:
        return frame
    h, w = frame.shape[:2]
    out = frame
    for f in faces:
        x0, y0, x1, y1 = f.bbox(pad=0.9)
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1) + 1), min(h, int(y1) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        gx = np.arange(x0, x1, dtype=np.float32)
        gy = np.arange(y0, y1, dtype=np.float32)
        mx, my = np.meshgrid(gx, gy)
        mx, my = warp.fn(mx, my, f, k, t)
        # Fade the displacement to zero at the ROI border so nothing tears.
        bw = max(4, int(0.12 * min(x1 - x0, y1 - y0)))
        ex = np.minimum(np.arange(x1 - x0), np.arange(x1 - x0)[::-1]) / bw
        ey = np.minimum(np.arange(y1 - y0), np.arange(y1 - y0)[::-1]) / bw
        edge = np.clip(np.minimum.outer(ey, ex), 0, 1).astype(np.float32)
        gxx, gyy = np.meshgrid(gx, gy)
        mx = gxx + (mx - gxx) * edge
        my = gyy + (my - gyy) * edge
        if out is frame:
            out = frame.copy()
        out[y0:y1, x0:x1] = cv2.remap(out, mx.astype(np.float32), my.astype(np.float32),
                                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out
