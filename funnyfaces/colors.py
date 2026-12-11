"""Color effects: some only on the skin of the face, some on the whole picture."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import landmarks as L
from .landmarks import Face


def face_mask(shape, faces: list[Face], keep_features: bool = True) -> np.ndarray:
    """Soft float mask (H x W x 1) of the face skin, optionally without eyes and mouth."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for f in faces:
        oval = f.pts[L.FACE_OVAL, :2].copy()
        # Pull the forehead points up a bit: the mesh stops below the hairline.
        c = f.mean(L.FACE_OVAL)
        oval = c + (oval - c) * 1.04
        cv2.fillPoly(m, [np.round(oval).astype(np.int32)], 255, cv2.LINE_AA)
        if keep_features:
            for idx in (L.EYE_A, L.EYE_B, L.LIPS):
                poly = f.pts[idx, :2]
                pc = poly.mean(axis=0)
                poly = pc + (poly - pc) * 1.15
                cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 0, cv2.LINE_AA)
    if faces:
        k = int(max(3, faces[0].d * 0.12)) | 1
        m = cv2.GaussianBlur(m, (k, k), 0)
    return (m.astype(np.float32) / 255.0)[..., None]


def _blend(frame, effect, mask):
    return (frame.astype(np.float32) * (1 - mask) + effect.astype(np.float32) * mask).astype(np.uint8)


def _tint(frame, faces, hue, sat_boost=1.6, val=1.0):
    if not faces:
        return frame
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = hue
    hsv[..., 1] = np.clip(hsv[..., 1] * 0.45 * sat_boost + 95, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * val, 0, 255)
    eff = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return _blend(frame, eff, face_mask(frame.shape, faces) * 0.9)


def _hulk(frame, faces, t):
    return _tint(frame, faces, 55, 1.4, 0.95)


def _smurf(frame, faces, t):
    return _tint(frame, faces, 105, 1.5, 1.05)


def _tomato(frame, faces, t):
    return _tint(frame, faces, 178, 1.9, 1.0)


def _rainbow(frame, faces, t):
    if not faces:
        return frame
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = faces[0].d
    hsv[..., 0] = ((xx + yy) / (d * 1.2) * 180 + t * 120) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.5 + 90, 0, 255)
    eff = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return _blend(frame, eff, face_mask(frame.shape, faces))


def _censored(frame, faces, t):
    out = frame.copy()
    h, w = frame.shape[:2]
    for f in faces:
        x0, y0, x1, y1 = f.bbox(pad=0.05)
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        roi = out[y0:y1, x0:x1]
        n = max(6, int((x1 - x0) / max(8, f.d * 0.16)))
        small = cv2.resize(roi, (n, max(1, int(n * (y1 - y0) / (x1 - x0)))), interpolation=cv2.INTER_AREA)
        out[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return out


def _comic(frame, faces, t):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    for _ in range(2):
        small = cv2.bilateralFilter(small, 7, 60, 7)
    col = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    col = (col // 40) * 40 + 20
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 5)
    return cv2.bitwise_and(col, col, mask=edges)


def _popart(frame, faces, t):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    base = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    tiles = []
    for i in range(4):
        hsv = base.copy()
        hsv[..., 0] = (hsv[..., 0] + i * 45) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * 2.4 + 40, 0, 255)
        tile = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        tiles.append((tile // 64) * 64 + 32)
    top = np.hstack(tiles[:2])
    bottom = np.hstack(tiles[2:])
    out = np.vstack([top, bottom])
    return cv2.resize(out, (w, h))


def _thermal(frame, faces, t):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 3)
    if faces:  # make faces "hot"
        m = face_mask(frame.shape, faces, keep_features=False)[..., 0]
        gray = np.clip(gray.astype(np.float32) * 0.6 + m * 140, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def _retro(frame, faces, t):
    img = frame.astype(np.float32)
    sepia = np.array([[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]], np.float32)
    img = img @ sepia.T
    h, w = frame.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    img *= np.clip(1.15 - 0.45 * r, 0, 1)[..., None]
    rng = np.random.default_rng(int(t * 24))
    img += rng.normal(0, 9, (h, w, 1)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def _neon(frame, faces, t):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 110)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hue = ((xx / w + yy / h) * 90 + t * 60) % 180
    hsv = np.dstack([hue, np.full_like(hue, 255), edges.astype(np.float32)]).astype(np.uint8)
    col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    glow = cv2.GaussianBlur(col, (0, 0), 6)
    base = (frame.astype(np.float32) * 0.15).astype(np.uint8)
    return cv2.add(cv2.add(base, glow), col)


@dataclass
class ColorFx:
    key: str
    name: str
    icon: str
    fn: Callable  # (frame, faces, t) -> frame
    animated: bool = False


COLORS: list[ColorFx] = [
    ColorFx("none", "Original", "🎨", lambda fr, fa, t: fr),
    ColorFx("hulk", "Grünling", "🟢", _hulk),
    ColorFx("smurf", "Blaumann", "🔵", _smurf),
    ColorFx("tomato", "Tomatenkopf", "🍅", _tomato),
    ColorFx("rainbow", "Regenbogen", "🌈", _rainbow, animated=True),
    ColorFx("thermal", "Wärmebild", "🔥", _thermal),
    ColorFx("comic", "Comic", "💥", _comic),
    ColorFx("popart", "Pop-Art", "🖼️", _popart),
    ColorFx("neon", "Neon", "✨", _neon, animated=True),
    ColorFx("retro", "Opas Foto", "📜", _retro, animated=True),
    ColorFx("censored", "Zensiert", "🔲", _censored),
]
COLOR_BY_KEY = {c.key: c for c in COLORS}


def apply_color(frame: np.ndarray, faces: list[Face], key: str, t: float) -> np.ndarray:
    fx = COLOR_BY_KEY.get(key)
    if fx is None or key == "none":
        return frame
    return fx.fn(frame, faces, t)
