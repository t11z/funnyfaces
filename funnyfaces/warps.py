"""Face deformations built as inverse sampling maps for cv2.remap.

Every deformation is a chain of smooth, fold-free elementary operations that are anchored on
face landmarks and aligned with the head (roll). The displacement field is evaluated on a coarse
grid, upsampled and applied with bicubic sampling, so the result has no steps or tearing. The
same field is inverted for the landmarks so that accessories follow the deformed face."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import landmarks as L
from .landmarks import Face


# --- elementary operations on sampling coordinates (mx, my) -------------------------

def _to_local(mx, my, c, angle):
    ca, sa = np.cos(angle), np.sin(angle)
    dx = mx - c[0]
    dy = my - c[1]
    return dx * ca + dy * sa, -dx * sa + dy * ca, ca, sa


def _from_local(u, v, c, ca, sa):
    return c[0] + u * ca - v * sa, c[1] + u * sa + v * ca


def _kernel(u, v, rx, ry):
    w = np.clip(1.0 - (u / rx) ** 2 - (v / ry) ** 2, 0.0, 1.0)
    return w * w


def bulge(mx, my, c, rx, ry, s, angle=0.0):
    """s > 0 magnifies the area around c (s < 1), s < 0 shrinks it (s > -1.2)."""
    u, v, ca, sa = _to_local(mx, my, c, angle)
    f = 1.0 - s * _kernel(u, v, rx, ry)
    return _from_local(u * f, v * f, c, ca, sa)


def stretch(mx, my, c, rx, ry, axis, s, angle=0.0):
    """Stretch (s > 0) or squeeze (s < 0) along the face's own axis (0 = across, 1 = along)."""
    u, v, ca, sa = _to_local(mx, my, c, angle)
    f = 1.0 - s * _kernel(u, v, rx, ry)
    if axis == 0:
        u = u * f
    else:
        v = v * f
    return _from_local(u, v, c, ca, sa)


def shift(mx, my, c, rx, ry, vec, angle=0.0):
    """Drag the content around c by vec (pixels); keep |vec| below 0.6 * radius."""
    u, v, _, _ = _to_local(mx, my, c, angle)
    w = _kernel(u, v, rx, ry)
    return mx - vec[0] * w, my - vec[1] * w


# --- presets -------------------------------------------------------------------------

@dataclass
class Warp:
    key: str
    name: str
    icon: str
    fn: Callable  # (mx, my, face, k, t) -> (mx, my)
    animated: bool = False


def _eyes(mx, my, f: Face, s, r=0.37):
    for c in (f.eye_a, f.eye_b):
        mx, my = bulge(mx, my, c + f.up * 0.02 * f.d, r * f.d, r * 0.92 * f.d, s, f.angle)
    return mx, my


def _mouth_c(f: Face):
    return (f.p(L.UPPER_LIP_INNER) + f.p(L.LOWER_LIP_INNER)) / 2


def _big_eyes(mx, my, f: Face, k, t):
    return _eyes(mx, my, f, 0.6 * k)


def _big_nose(mx, my, f: Face, k, t):
    c = f.p(L.NOSE_TIP) * 0.75 + f.p(6) * 0.25
    return bulge(mx, my, c, 0.46 * f.d, 0.5 * f.d, 0.72 * k, f.angle)


def _big_mouth(mx, my, f: Face, k, t):
    return bulge(mx, my, _mouth_c(f), 0.66 * f.d, 0.5 * f.d, 0.62 * k, f.angle)


def _grin(mx, my, f: Face, k, t):
    d = f.d
    r = 0.42 * d
    lift = f.up * 0.17 * d * k
    out = f.right * 0.07 * d * k
    mx, my = shift(mx, my, f.p(L.MOUTH_A), r, r, lift - out, f.angle)
    mx, my = shift(mx, my, f.p(L.MOUTH_B), r, r, lift + out, f.angle)
    # A real smile pushes the cheeks up and narrows the eyes a little.
    for cheek in (f.p(L.CHEEK_A), f.p(L.CHEEK_B)):
        mx, my = bulge(mx, my, cheek + f.up * 0.08 * d, 0.36 * d, 0.3 * d, 0.22 * k, f.angle)
    for eye in (f.eye_a, f.eye_b):
        mx, my = stretch(mx, my, eye, 0.36 * d, 0.2 * d, 1, -0.3 * k, f.angle)
    return mx, my


def _alien(mx, my, f: Face, k, t):
    d = f.d
    top = f.p(L.FOREHEAD) + f.up * 0.1 * d
    mx, my = bulge(mx, my, top, 1.15 * d, 0.9 * d, 0.3 * k, f.angle)
    mx, my = _eyes(mx, my, f, 0.66 * k, 0.4)
    c = f.p(L.CHIN) * 0.65 + f.p(L.NOSE_TIP) * 0.35
    mx, my = stretch(mx, my, c, 1.0 * d, 0.8 * d, 0, -0.75 * k, f.angle)
    return bulge(mx, my, _mouth_c(f), 0.42 * d, 0.36 * d, -0.55 * k, f.angle)


def _chubby(mx, my, f: Face, k, t):
    d = f.d
    for cheek, corner in ((L.CHEEK_A, L.MOUTH_A), (L.CHEEK_B, L.MOUTH_B)):
        c = f.p(cheek) * 0.7 + f.p(corner) * 0.3
        side = 1.0 if cheek == L.CHEEK_B else -1.0
        c = c + f.right * side * 0.1 * d
        mx, my = bulge(mx, my, c, 0.62 * d, 0.6 * d, 0.6 * k, f.angle)
    c = f.p(L.NOSE_TIP) * 0.4 + f.p(L.CHIN) * 0.6
    return stretch(mx, my, c, 1.5 * d, 0.95 * d, 0, 0.3 * k, f.angle)


def _egghead(mx, my, f: Face, k, t):
    d = f.d
    top = f.p(L.FOREHEAD) + f.up * 0.12 * d
    mx, my = bulge(mx, my, top, 1.15 * d, 1.0 * d, 0.58 * k, f.angle)
    return stretch(mx, my, f.p(L.CHIN) + f.up * 0.15 * d, 0.95 * d, 0.75 * d, 0, -0.55 * k, f.angle)


def _long_face(mx, my, f: Face, k, t):
    c = f.p(L.NOSE_TIP) - f.up * 0.15 * f.d
    mx, my = stretch(mx, my, c, 1.3 * f.d, 1.75 * f.d, 1, 0.5 * k, f.angle)
    return stretch(mx, my, c, 1.2 * f.d, 1.5 * f.d, 0, -0.25 * k, f.angle)


def _wide_face(mx, my, f: Face, k, t):
    c = f.p(L.NOSE_TIP)
    mx, my = stretch(mx, my, c, 1.6 * f.d, 1.45 * f.d, 0, 0.42 * k, f.angle)
    return stretch(mx, my, c, 1.4 * f.d, 1.5 * f.d, 1, -0.22 * k, f.angle)


def _baby(mx, my, f: Face, k, t):
    d = f.d
    mx, my = _eyes(mx, my, f, 0.42 * k, 0.36)
    mx, my = bulge(mx, my, f.p(L.NOSE_TIP), 0.36 * d, 0.36 * d, -0.42 * k, f.angle)
    for cheek, side in ((L.CHEEK_A, -1.0), (L.CHEEK_B, 1.0)):
        c = f.p(cheek) + f.right * side * 0.08 * d - f.up * 0.08 * d
        mx, my = bulge(mx, my, c, 0.5 * d, 0.5 * d, 0.36 * k, f.angle)
    # Short lower face, high round forehead.
    mx, my = stretch(mx, my, f.p(L.CHIN) + f.up * 0.2 * d, 1.1 * d, 0.75 * d, 1, -0.4 * k, f.angle)
    return bulge(mx, my, f.p(L.FOREHEAD), 1.0 * d, 0.8 * d, 0.25 * k, f.angle)


def _tiny_face(mx, my, f: Face, k, t):
    c = f.p(L.NOSE_TIP) * 0.6 + f.p(L.NOSE_BRIDGE) * 0.4
    return bulge(mx, my, c, 0.86 * f.d, 1.02 * f.d, -0.62 * k, f.angle)


def _big_chin(mx, my, f: Face, k, t):
    d = f.d
    c = f.p(L.CHIN) - f.up * 0.02 * d
    mx, my = bulge(mx, my, c, 0.74 * d, 0.5 * d, 0.68 * k, f.angle)
    return shift(mx, my, f.p(L.CHIN) - f.up * 0.2 * d, 0.8 * d, 0.5 * d, -f.up * 0.12 * d * k, f.angle)


WARPS: list[Warp] = [
    Warp("none", "Keine", "🙂", lambda mx, my, f, k, t: (mx, my)),
    Warp("big_eyes", "Glubschaugen", "👀", _big_eyes),
    Warp("baby", "Babyface", "👶", _baby),
    Warp("tiny", "Mini-Gesicht", "🤏", _tiny_face),
    Warp("big_nose", "Riesennase", "👃", _big_nose),
    Warp("big_mouth", "Großmaul", "👄", _big_mouth),
    Warp("grin", "Dauergrinsen", "😁", _grin),
    Warp("chubby", "Pausbacken", "🐹", _chubby),
    Warp("big_chin", "Riesenkinn", "🌙", _big_chin),
    Warp("alien", "Alien", "👽", _alien),
    Warp("egghead", "Eierkopf", "🥚", _egghead),
    Warp("long", "Langgesicht", "🐴", _long_face),
    Warp("wide", "Breitgesicht", "🐸", _wide_face),
]
WARP_BY_KEY = {w.key: w for w in WARPS}

_PAD = 1.15  # region around the face (in face units) that a deformation may touch


def _roi(f: Face, shape):
    h, w = shape[:2]
    x0, y0, x1, y1 = f.bbox(pad=_PAD)
    return max(0, int(x0)), max(0, int(y0)), min(w, int(x1) + 1), min(h, int(y1) + 1)


def _sample(warp: Warp, f: Face, k, t, x, y, roi):
    """Sampling position for the points (x, y); fades to identity at the border of roi."""
    x0, y0, x1, y1 = roi
    sx, sy = warp.fn(x, y, f, k, t)
    bw = max(2.0, 0.14 * min(x1 - x0, y1 - y0))
    e = np.clip(np.minimum(np.minimum(x - x0, x1 - 1 - x), np.minimum(y - y0, y1 - 1 - y)) / bw, 0.0, 1.0)
    e = e * e * (3.0 - 2.0 * e)
    return x + (sx - x) * e, y + (sy - y) * e


def apply_warp(frame: np.ndarray, faces: list[Face], key: str, k: float, t: float) -> np.ndarray:
    warp = WARP_BY_KEY.get(key)
    if warp is None or key == "none" or k <= 0 or not faces:
        return frame
    out = frame
    for f in faces:
        x0, y0, x1, y1 = roi = _roi(f, frame.shape)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        # The field is smooth: evaluate it on a coarse grid and upsample.
        g = int(np.clip(f.d / 48, 1, 8))
        nx, ny = (x1 - x0 + g - 1) // g, (y1 - y0 + g - 1) // g
        gx = x0 + (np.arange(nx, dtype=np.float32) + 0.5) * g - 0.5
        gy = y0 + (np.arange(ny, dtype=np.float32) + 0.5) * g - 0.5
        cx, cy = np.meshgrid(gx, gy)
        sx, sy = _sample(warp, f, k, t, cx, cy, roi)
        dx, dy = (sx - cx).astype(np.float32), (sy - cy).astype(np.float32)
        if g > 1:
            dx = cv2.resize(dx, (nx * g, ny * g), interpolation=cv2.INTER_CUBIC)
            dy = cv2.resize(dy, (nx * g, ny * g), interpolation=cv2.INTER_CUBIC)
        rw, rh = x1 - x0, y1 - y0
        mx, my = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        mx += dx[:rh, :rw]
        my += dy[:rh, :rw]
        src = out
        if out is frame:
            out = frame.copy()
        out[y0:y1, x0:x1] = cv2.remap(src, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return out


def warp_faces(faces: list[Face], shape, key: str, k: float, t: float) -> list[Face]:
    """Landmarks after the deformation (the inverse of the sampling map, by fixed-point iteration)."""
    warp = WARP_BY_KEY.get(key)
    if warp is None or key == "none" or k <= 0:
        return faces
    out = []
    for f in faces:
        roi = _roi(f, shape)
        q = f.pts[:, :2].astype(np.float32)
        px, py = q[:, 0].copy(), q[:, 1].copy()
        for _ in range(12):
            sx, sy = _sample(warp, f, k, t, px, py, roi)
            px += (q[:, 0] - sx) * 0.8
            py += (q[:, 1] - sy) * 0.8
        out.append(f.moved(np.stack([px, py], axis=1)))
    return out
