"""New backgrounds behind the person: outer space, under water, jungle.

Every scene is generated in code (noise, gradients, QPainter artwork) and cached for the size of the
picture; per frame only cheap things move: stars twinkle, light rays wander, bubbles rise, leaves sway.
The person is tinted towards the light of the scene and gets a rim of background light, so the cut-out
does not look pasted on."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QTransform

_MAX_SIDE = 1600  # scenes are built at most this big and scaled up for larger photos
_cache: dict = {}


def _cached(key, build):
    if key not in _cache:
        if len(_cache) > 12:
            _cache.clear()
        _cache[key] = build()
    return _cache[key]


def _work_size(shape):
    h, w = shape[:2]
    k = min(1.0, _MAX_SIDE / max(h, w))
    return max(8, int(round(w * k))), max(8, int(round(h * k)))


def _noise(w: int, h: int, seed: int, octaves=(3, 6, 12, 24, 48), falloff: float = 0.55) -> np.ndarray:
    """Cloudy fractal noise, 0..1."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for n in octaves:
        g = rng.random((max(2, int(n * h / max(w, h)) + 2), max(2, int(n * w / max(w, h)) + 2))).astype(np.float32)
        out += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * amp
        total += amp
        amp *= falloff
    out /= total
    return np.clip((out - 0.25) / 0.5, 0.0, 1.0)


def _paint(w: int, h: int, draw) -> np.ndarray:
    """QPainter artwork as premultiplied BGRA."""
    img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    draw(p)
    p.end()
    arr = np.frombuffer(img.constBits(), np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine() // 4, 4)
    return arr[:, :w].copy()


def _over(base: np.ndarray, layer: np.ndarray, x: int = 0, y: int = 0, opacity: float = 1.0):
    """Premultiplied BGRA layer onto a BGR picture, in place, clipped."""
    h, w = base.shape[:2]
    lh, lw = layer.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + lw), min(h, y + lh)
    if x1 <= x0 or y1 <= y0:
        return
    part = layer[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) * opacity
    roi = base[y0:y1, x0:x1].astype(np.float32)
    base[y0:y1, x0:x1] = np.clip(roi * (1.0 - part[..., 3:4] / 255.0) + part[..., :3], 0, 255).astype(np.uint8)


def _straight(premult: np.ndarray):
    """Premultiplied BGRA as (colour, alpha) for cv2.blendLinear."""
    a = premult[..., 3].astype(np.float32) / 255.0
    color = np.clip(premult[..., :3].astype(np.float32) / np.maximum(a, 1e-3)[..., None], 0, 255).astype(np.uint8)
    return color, a


def _hash(i: int, k: int) -> float:
    return (math.sin(i * 127.1 + k * 311.7) * 43758.5453) % 1.0


# --- outer space -------------------------------------------------------------------------

def _space_build(w: int, h: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.zeros((h, w, 3), np.float32)
    base[..., 0] = 34 - 16 * yy / h
    base[..., 1] = 12 + 6 * xx / w
    base[..., 2] = 16 + 8 * yy / h
    # nebula: two clouds in different colours, with dark lanes
    a, b, lanes = _noise(w, h, 1), _noise(w, h, 2, (2, 5, 10, 20)), _noise(w, h, 3, (4, 9, 18, 36))
    band = np.exp(-(((yy - 0.42 * h) + 0.25 * (xx - 0.5 * w)) / (0.36 * h)) ** 2)
    c1 = (a ** 2.2) * band * (0.35 + 0.65 * lanes)
    c2 = (b ** 2.6) * band * (1.0 - 0.5 * lanes)
    base += c1[..., None] * np.array([190.0, 60.0, 150.0], np.float32)
    base += c2[..., None] * np.array([210.0, 150.0, 30.0], np.float32)
    rng = np.random.default_rng(4)
    stars = np.zeros((h, w, 3), np.float32)
    twinkle = np.zeros((h, w, 3), np.float32)
    unit = max(w, h) / 1280.0
    for layer, n in ((stars, int(900 * w * h / 921600)), (twinkle, int(160 * w * h / 921600))):
        for _ in range(n):
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            mag = float(rng.random() ** 3)
            col = np.array([255, 240 + 15 * rng.random(), 215 + 40 * rng.random()], np.float32) * (0.35 + 0.65 * mag)
            if rng.random() < 0.2:
                col = col[::-1]
            r = (0.5 + 1.6 * mag) * unit
            cv2.circle(layer, (x, y), max(1, int(round(r))), col.tolist(), -1, cv2.LINE_AA)
            if layer is twinkle or mag > 0.75:
                cv2.circle(layer, (x, y), int(r * 5) + 2, (col * 0.12).tolist(), -1, cv2.LINE_AA)
    stars = cv2.GaussianBlur(stars, (0, 0), 0.6 * unit)
    twinkle = cv2.GaussianBlur(twinkle, (0, 0), 1.1 * unit)
    # a ringed planet in the upper corner

    def planet(p: QPainter):
        from .stickers import _lin, _rad, _rgba
        r = 0.17 * h
        cx, cy = 0.82 * w, 0.24 * h
        p.translate(cx, cy)
        p.rotate(-18)
        ring = QPainterPath()
        ring.addEllipse(QPointF(0, 0), r * 2.1, r * 0.5)
        hole = QPainterPath()
        hole.addEllipse(QPointF(0, 0), r * 1.35, r * 0.3)
        ring = ring.subtracted(hole)
        back = QPainterPath()
        back.addRect(-r * 3, -r * 3, r * 6, r * 3)
        grad = _lin(-r * 2.1, 0, r * 2.1, 0, [(0, _rgba(220, 190, 150, 30)), (0.3, _rgba(240, 214, 170, 190)),
                                               (0.7, _rgba(200, 160, 120, 170)), (1, _rgba(160, 120, 90, 20))])
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawPath(ring.intersected(back))
        body = QPainterPath()
        body.addEllipse(QPointF(0, 0), r, r)
        p.setBrush(_rad(0, 0, r * 1.5, [(0, "#ffd9a0"), (0.45, "#d98a4a"), (0.8, "#5a2a3a"), (1, "#1a0e22")],
                        -r * 0.55, -r * 0.5))
        p.drawPath(body)
        p.setClipPath(body)
        for i, (y, hh, col) in enumerate(((-0.55, 0.12, (255, 236, 200, 60)), (-0.2, 0.1, (150, 70, 50, 70)),
                                          (0.12, 0.16, (255, 220, 170, 50)), (0.48, 0.1, (120, 50, 60, 70)))):
            p.setBrush(_rgba(*col))
            p.drawEllipse(QPointF(0, y * r), r * 1.2, hh * r)
        p.setClipping(False)
        front = QPainterPath()
        front.addRect(-r * 3, 0, r * 6, r * 3)
        p.setBrush(grad)
        p.drawPath(ring.intersected(front))

    img = np.clip(base + stars, 0, 255).astype(np.uint8)
    _over(img, _paint(w, h, planet))
    return img, np.clip(twinkle, 0, 255).astype(np.uint8)


def _space(shape, t: float) -> np.ndarray:
    w, h = _work_size(shape)
    base, twinkle = _cached(("space", w, h), lambda: _space_build(w, h))
    k = 0.55 + 0.45 * math.sin(t * 2.1)
    out = cv2.addWeighted(base, 1.0, twinkle, k, 0.0)
    out = cv2.addWeighted(out, 1.0, np.roll(twinkle, (h // 3, w // 2), axis=(0, 1)), 1.0 - k, 0.0)
    # a shooting star every few seconds
    period = 5.0
    n, ph = int(t / period), (t % period) / 0.7
    if ph < 1.0 and _hash(n, 3) > 0.25:
        x0, y0 = (0.15 + 0.6 * _hash(n, 1)) * w, (0.05 + 0.3 * _hash(n, 2)) * h
        dx, dy = 0.3 * w, 0.14 * h
        head = np.array([x0 + dx * ph, y0 + dy * ph])
        for i in range(12):
            a = head - np.array([dx, dy]) * 0.012 * i
            b = head - np.array([dx, dy]) * 0.012 * (i + 1)
            v = int(255 * (1 - i / 12) * math.sin(ph * math.pi))
            cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (v, v, v), max(1, w // 640), cv2.LINE_AA)
    return out


# --- under water -------------------------------------------------------------------------

def _water_build(w: int, h: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / h
    base = np.empty((h, w, 3), np.float32)
    base[..., 0] = 214 - 130 * v ** 0.8
    base[..., 1] = 190 - 152 * v ** 0.7
    base[..., 2] = 60 - 54 * v ** 0.5
    glow = np.exp(-(((xx - 0.42 * w) / (0.55 * w)) ** 2 + (yy / (0.6 * h)) ** 2))
    base += glow[..., None] * np.array([40.0, 60.0, 70.0], np.float32)
    base *= (0.86 + 0.28 * _noise(w, h, 21, (2, 4, 8)))[..., None]
    # sand and dark rocks in the depth
    floor = np.clip((yy - (0.86 + 0.05 * np.sin(xx / w * 9.0) + 0.03 * np.sin(xx / w * 23.0)) * h) / (0.02 * h), 0, 1)
    base = base * (1 - floor[..., None]) + floor[..., None] * np.array([70.0, 78.0, 58.0], np.float32) * (
        0.7 + 0.5 * _noise(w, h, 22, (20, 40, 80))[..., None])
    # light rays: a strip of noise, smeared along the slanted direction of the light
    n = 1024
    rng = np.random.default_rng(23)
    strip = cv2.GaussianBlur(rng.random((1, n)).astype(np.float32), (0, 0), 6).ravel()
    strip = np.clip((strip - strip.mean()) / (strip.std() + 1e-6) * 0.5 + 0.2, 0, 1) ** 1.5
    sw, sh = max(2, w // 2), max(2, h // 2)
    sy, sx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    idx = ((sx * 2 + sy * 2 * 0.36) * (n / (1.6 * w))).astype(np.int32)
    depth = np.clip(1.0 - sy / sh * 1.25, 0.0, 1.0) ** 1.4
    return np.clip(base, 0, 255).astype(np.uint8), strip, idx, depth


def _water(shape, t: float) -> np.ndarray:
    w, h = _work_size(shape)
    base, strip, idx, depth = _cached(("water", w, h), lambda: _water_build(w, h))
    n = len(strip)
    rays = strip[(idx + int(t * 22)) % n] * 0.6 + strip[(idx * 2 + int(t * -31) + 300) % n] * 0.4
    rays = (rays * depth * 110).astype(np.uint8)
    rays = cv2.resize(cv2.blur(rays, (5, 5)), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.add(base, cv2.merge([rays, rays, (rays * 0.75).astype(np.uint8)]))


def _bubbles(img: np.ndarray, t: float):
    h, w = img.shape[:2]
    unit = max(w, h) / 1280.0
    for i in range(30):
        speed = 0.07 + 0.1 * _hash(i, 1)
        ph = (t * speed + _hash(i, 2)) % 1.0
        r = (3 + 15 * _hash(i, 3) ** 2) * unit * (0.7 + 0.5 * ph)
        x = (_hash(i, 4) + 0.02 * math.sin(t * 2.0 + i * 1.7) + 0.03 * math.sin(ph * 14 + i)) * w
        y = (1.08 - 1.2 * ph) * h
        if not (-r < x < w + r and -r < y < h + r):
            continue
        c, ri = (int(x), int(y)), max(1, int(r))
        x0, y0, x1, y1 = max(0, c[0] - ri - 2), max(0, c[1] - ri - 2), min(w, c[0] + ri + 3), min(h, c[1] + ri + 3)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        roi = img[y0:y1, x0:x1]
        lay = np.zeros(roi.shape[:2], np.uint8)
        cc = (c[0] - x0, c[1] - y0)
        cv2.circle(lay, cc, ri, 70, -1, cv2.LINE_AA)
        cv2.circle(lay, cc, ri, 200, max(1, int(r * 0.16)), cv2.LINE_AA)
        cv2.circle(lay, (cc[0] - int(r * 0.38), cc[1] - int(r * 0.38)), max(1, int(r * 0.22)), 255, -1, cv2.LINE_AA)
        a = (lay.astype(np.float32) / 255.0 * 0.7)[..., None]
        roi[:] = np.clip(roi * (1 - a) + np.array([255.0, 250.0, 225.0], np.float32) * a, 0, 255).astype(np.uint8)


# --- jungle ------------------------------------------------------------------------------

def _leaf(length: float, width: float, kind: int, color: QColor) -> QPainterPath:
    """A leaf growing from (0, 0) along the x axis."""
    path = QPainterPath()
    if kind == 0:      # broad banana leaf
        path.moveTo(0, 0)
        path.cubicTo(length * 0.25, -width, length * 0.8, -width * 0.8, length, 0)
        path.cubicTo(length * 0.8, width * 0.8, length * 0.25, width, 0, 0)
    else:              # palm frond: many leaflets along a stem
        n = 13
        for i in range(n):
            u = (i + 1) / (n + 1)
            ln = width * 2.2 * math.sin(u * math.pi) ** 0.6 + width * 0.5
            for side in (-1, 1):
                leaflet = QPainterPath()
                leaflet.moveTo(0, 0)
                leaflet.quadTo(ln * 0.5, -ln * 0.16, ln, 0)
                leaflet.quadTo(ln * 0.5, ln * 0.16, 0, 0)
                tr = QTransform()
                tr.translate(u * length, 0)
                tr.rotate(side * (62 - 30 * u))
                path.addPath(tr.map(leaflet))
        stem = QPainterPath()
        stem.addRect(0, -width * 0.03, length, width * 0.06)
        path.addPath(stem)
        path.setFillRule(Qt.WindingFill)
    return path


def _draw_leaf(p: QPainter, x, y, angle, length, width, kind, color: str, sway: float = 0.0):
    from .stickers import _lin, _pen, _rgba
    p.save()
    p.translate(x, y)
    p.rotate(angle + sway)
    col = QColor(color)
    path = _leaf(length, width, kind, col)
    p.setPen(Qt.NoPen)
    p.setBrush(_lin(0, -width, 0, width, [(0, col.lighter(128)), (0.5, col), (1, col.darker(150))]))
    p.drawPath(path)
    if kind == 0:
        p.setPen(_pen(_rgba(255, 255, 220, 70), max(1.0, width * 0.035)))
        p.drawLine(QPointF(0, 0), QPointF(length * 0.97, 0))
        p.setPen(_pen(_rgba(10, 40, 10, 60), max(1.0, width * 0.02)))
        for i in range(1, 12):
            u = i / 12
            half = width * 0.8 * math.sin(u * math.pi) ** 0.8
            p.drawLine(QPointF(u * length, 0), QPointF(u * length + half * 0.5, -half))
            p.drawLine(QPointF(u * length, 0), QPointF(u * length + half * 0.5, half))
    p.restore()


_BACK_LEAVES = [  # x, y, angle, length, width, kind, colour  (in units of the picture height)
    (-0.05, 0.3, 20, 0.9, 0.16, 0, "#1d5a2a"), (1.85, 0.2, 165, 0.9, 0.15, 0, "#1a5126"),
    (0.25, -0.05, 70, 0.7, 0.1, 1, "#236b2c"), (1.45, -0.08, 110, 0.75, 0.1, 1, "#1f6129"),
    (-0.05, 0.9, -30, 0.8, 0.14, 0, "#174a22"), (1.8, 0.95, 205, 0.85, 0.15, 0, "#184d23"),
    (0.75, -0.1, 95, 0.55, 0.09, 1, "#2a7a33"), (1.05, 1.05, -80, 0.6, 0.1, 1, "#1b5727"),
]
_FRONT_LEAVES = [
    (-0.06, 1.02, -52, 0.62, 0.13, 0, "#2f9a3d"), (-0.1, 0.78, -18, 0.5, 0.075, 1, "#267f33"),
    (1.84, 1.04, 232, 0.66, 0.14, 0, "#2c8f39"), (1.88, 0.8, 200, 0.5, 0.075, 1, "#237a31"),
]


def _jungle_build(w: int, h: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sun = np.exp(-(((xx - 0.55 * w) / (0.5 * w)) ** 2 + ((yy - 0.3 * h) / (0.55 * h)) ** 2))
    base = np.empty((h, w, 3), np.float32)
    base[..., 0] = 22 + 70 * sun
    base[..., 1] = 52 + 150 * sun
    base[..., 2] = 20 + 120 * sun
    base *= (0.75 + 0.5 * _noise(w, h, 31, (3, 6, 12, 24)))[..., None]
    img = np.clip(base, 0, 255).astype(np.uint8)
    far = _paint(w, h, lambda p: [_draw_leaf(p, x * h * 0.9 + w * 0.08, y * h * 0.8 + 0.1 * h, a + 8, ln * h * 0.7,
                                             wd * h * 0.7, k, QColor(c).darker(120).name())
                                  for x, y, a, ln, wd, k, c in _BACK_LEAVES])
    _over(img, cv2.GaussianBlur(far, (0, 0), 0.012 * h), opacity=0.8)
    near = _paint(w, h, lambda p: [_draw_leaf(p, x * h * w / (1.78 * h), y * h, a, ln * h, wd * h, k, c)
                                   for x, y, a, ln, wd, k, c in _BACK_LEAVES])
    _over(img, cv2.GaussianBlur(near, (0, 0), 0.004 * h))
    # shafts of light through the canopy
    shafts = np.zeros((h, w), np.float32)
    for i in range(5):
        x0 = (0.2 + 0.16 * i) * w
        d = (xx - x0 - (yy - 0.0) * 0.35) / (0.035 * w * (1 + 0.4 * (i % 2)))
        shafts += np.exp(-d * d) * np.clip(1.1 - yy / h, 0, 1) * (0.5 + 0.5 * _hash(i, 7))
    img = np.clip(img.astype(np.float32) + shafts[..., None] * np.array([40.0, 70.0, 60.0], np.float32), 0,
                  255).astype(np.uint8)
    return img


def _jungle(shape, t: float) -> np.ndarray:
    w, h = _work_size(shape)
    return _cached(("jungle", w, h), lambda: _jungle_build(w, h))


def _jungle_front(img: np.ndarray, t: float):
    h, w = img.shape[:2]
    # leaves in the foreground sway; a handful of poses is painted once and reused
    poses = 12
    i = int((0.5 + 0.5 * math.sin(t * 1.3)) * (poses - 1) + 0.5)

    def build():
        return _paint(w, h, lambda p: [_draw_leaf(p, x * w / 1.78, y * h, a, ln * h, wd * h, k, c,
                                                  sway=(i / (poses - 1) - 0.5) * 7 * (1 if n % 2 else -1))
                                       for n, (x, y, a, ln, wd, k, c) in enumerate(_FRONT_LEAVES)])

    ww, hh = _work_size(img.shape)
    if (ww, hh) == (w, h):
        color, a = _cached(("jungle_front", w, h, i), lambda: _straight(build()))
        cv2.blendLinear(color, img, a, 1.0 - a, dst=img)
    # fireflies
    unit = max(w, h) / 1280.0
    for n in range(14):
        x = (_hash(n, 1) + 0.05 * math.sin(t * 0.5 + n)) * w
        y = (0.15 + 0.7 * _hash(n, 2) + 0.04 * math.sin(t * 0.8 + n * 2.1)) * h
        glow = 0.5 + 0.5 * math.sin(t * (1.5 + _hash(n, 3)) + n)
        if glow < 0.2:
            continue
        r = int((5 + 5 * _hash(n, 4)) * unit)
        x0, y0, x1, y1 = int(x) - 3 * r, int(y) - 3 * r, int(x) + 3 * r + 1, int(y) + 3 * r + 1
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h or r < 1:
            continue
        gy, gx = np.mgrid[-3 * r:3 * r + 1, -3 * r:3 * r + 1].astype(np.float32)
        spot = np.exp(-(gx * gx + gy * gy) / (r * r * 0.5)) * glow
        roi = img[y0:y1, x0:x1].astype(np.float32)
        roi += spot[..., None] * np.array([120.0, 255.0, 220.0], np.float32)
        img[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


@dataclass
class Backdrop:
    key: str
    name: str
    icon: str
    fn: Callable | None                 # (shape, t) -> picture
    front: Callable | None = None       # (picture, t): draws in front of the person, in place
    tint: tuple = (1.0, 1.0, 1.0)       # B, G, R gain on the person
    cast: tuple = (0.0, 0.0, 0.0)       # light added to the person
    animated: bool = True


BACKDROPS: list[Backdrop] = [
    Backdrop("none", "Real background", "🏠", None, animated=False),
    Backdrop("space", "Outer space", "🚀", _space, tint=(1.0, 0.92, 0.9), cast=(10, 0, 4)),
    Backdrop("water", "Under water", "🐠", _water, front=_bubbles, tint=(0.98, 0.94, 0.72), cast=(26, 20, 0)),
    Backdrop("jungle", "Jungle", "🌴", _jungle, front=_jungle_front, tint=(0.86, 1.0, 0.9), cast=(0, 8, 2)),
]
BACKDROP_BY_KEY = {b.key: b for b in BACKDROPS}


def render_backdrop(bd: Backdrop, shape, t: float) -> np.ndarray:
    h, w = shape[:2]
    img = bd.fn(shape, t)
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    return img


def compose_backdrop(bd: Backdrop, out: np.ndarray, bg: np.ndarray, subj: np.ndarray, t: float) -> np.ndarray:
    h, w = out.shape[:2]
    person = out
    if bd.tint != (1.0, 1.0, 1.0) or any(bd.cast):
        person = cv2.add(cv2.multiply(out, (*bd.tint, 1.0)), (*bd.cast, 0.0))
    res = cv2.blendLinear(person, bg, subj, 1.0 - subj)
    # light wrap: the background shines a little around the edges of the person
    k = 4
    size = (max(2, w // k), max(2, h // k))
    small_bg = cv2.GaussianBlur(cv2.resize(bg, size, interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    small_m = cv2.resize(subj, size, interpolation=cv2.INTER_LINEAR)
    rim = np.clip(small_m - cv2.GaussianBlur(small_m, (0, 0), 2.5), 0.0, 1.0) * small_m * 0.9
    wrap = (small_bg.astype(np.float32) * rim[..., None]).astype(np.uint8)
    cv2.add(res, cv2.resize(wrap, (w, h), interpolation=cv2.INTER_LINEAR), dst=res)
    if bd.front is not None:
        bd.front(res, t)
    return res
