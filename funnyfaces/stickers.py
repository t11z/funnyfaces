"""Face-tracked accessories. The artwork is drawn with QPainter at start-up (vector style,
so there are no image files to license), then placed on the face with an affine warp."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QImage, QLinearGradient, QPainter, QPainterPath,
                           QPen, QRadialGradient, QTransform)

from . import landmarks as L
from .landmarks import Face

# --- drawing helpers -----------------------------------------------------------------


def _canvas(w, h, draw) -> np.ndarray:
    img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    draw(p, w, h)
    p.end()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine() // 4, 4)
    return arr[:, :w].copy()  # B, G, R, A premultiplied


def _mirror_path(path: QPainterPath, cx: float) -> QPainterPath:
    t = QTransform()
    t.translate(cx, 0)
    t.scale(-1, 1)
    t.translate(-cx, 0)
    return t.map(path)


def _pen(color, width):
    pen = QPen(QColor(color), width)
    pen.setJoinStyle(Qt.RoundJoin)
    pen.setCapStyle(Qt.RoundCap)
    return pen


def draw_sunglasses(p: QPainter, w, h):
    lens = QPainterPath()
    lens.moveTo(60, 50)
    lens.cubicTo(150, 35, 250, 35, 292, 52)
    lens.cubicTo(300, 120, 280, 185, 200, 192)
    lens.cubicTo(120, 198, 70, 170, 56, 110)
    lens.closeSubpath()
    both = [lens, _mirror_path(lens, w / 2)]
    grad = QLinearGradient(0, 40, 0, 200)
    grad.setColorAt(0, QColor(40, 30, 70))
    grad.setColorAt(0.55, QColor(10, 10, 18))
    grad.setColorAt(1, QColor(70, 40, 90))
    p.setPen(_pen("#0b0b0f", 16))
    # bridge and temples
    p.drawLine(QPointF(292, 62), QPointF(w - 292, 62))
    p.drawLine(QPointF(14, 58), QPointF(60, 52))
    p.drawLine(QPointF(w - 14, 58), QPointF(w - 60, 52))
    for lp in both:
        p.setBrush(QBrush(grad))
        p.drawPath(lp)
    # glare
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255, 150))
    for cx in (130, w - 230):
        g = QPainterPath()
        g.moveTo(cx, 70)
        g.lineTo(cx + 40, 70)
        g.lineTo(cx + 10, 150)
        g.lineTo(cx - 25, 150)
        g.closeSubpath()
        p.drawPath(g)


def draw_nerd_glasses(p: QPainter, w, h):
    p.setPen(_pen("#2b1a10", 22))
    p.drawArc(QRectF(275, 60, w - 550, 60), 30 * 16, 120 * 16)
    p.drawLine(QPointF(12, 92), QPointF(62, 100))
    p.drawLine(QPointF(w - 12, 92), QPointF(w - 62, 100))
    for cx in (170, w - 170):
        p.setBrush(QColor(170, 220, 255, 70))
        p.drawEllipse(QPointF(cx, 112), 108, 96)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255, 170))
    for cx in (130, w - 210):
        p.drawEllipse(QRectF(cx, 52, 34, 58))


def draw_moustache(p: QPainter, w, h):
    half = QPainterPath()
    cx = w / 2
    half.moveTo(cx, 46)
    half.cubicTo(cx + 40, 18, cx + 120, 20, cx + 170, 70)
    half.cubicTo(cx + 200, 100, cx + 220, 110, cx + 240, 60)
    half.cubicTo(cx + 248, 40, cx + 236, 28, cx + 226, 34)
    half.cubicTo(cx + 244, 30, cx + 256, 70, cx + 236, 110)
    half.cubicTo(cx + 210, 160, cx + 140, 150, cx + 90, 120)
    half.cubicTo(cx + 50, 100, cx + 20, 100, cx, 112)
    half.closeSubpath()
    full = half.united(_mirror_path(half, cx))
    grad = QLinearGradient(0, 20, 0, 160)
    grad.setColorAt(0, QColor("#5a3418"))
    grad.setColorAt(1, QColor("#2a160a"))
    p.setPen(_pen("#1a0d05", 6))
    p.setBrush(QBrush(grad))
    p.drawPath(full)
    p.setPen(_pen(QColor(255, 220, 180, 70), 4))
    for i in range(6):
        x = cx + 30 + i * 28
        p.drawLine(QPointF(x, 60 + i * 4), QPointF(x + 18, 90 + i * 4))
        p.drawLine(QPointF(w - x, 60 + i * 4), QPointF(w - x - 18, 90 + i * 4))


def draw_clown_nose(p: QPainter, w, h):
    g = QRadialGradient(QPointF(w * 0.38, h * 0.36), w * 0.62)
    g.setColorAt(0, QColor("#ff8a8a"))
    g.setColorAt(0.35, QColor("#ff2030"))
    g.setColorAt(1, QColor("#8a0010"))
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(g))
    p.drawEllipse(QRectF(6, 6, w - 12, h - 12))
    p.setBrush(QColor(255, 255, 255, 200))
    p.drawEllipse(QRectF(w * 0.26, h * 0.2, w * 0.2, h * 0.14))


def draw_party_hat(p: QPainter, w, h):
    cone = QPainterPath()
    cone.moveTo(28, h - 30)
    cone.lineTo(w / 2, 70)
    cone.lineTo(w - 28, h - 30)
    cone.quadTo(w / 2, h + 4, 28, h - 30)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#7c4dff"))
    p.drawPath(cone)
    p.save()
    p.setClipPath(cone)
    colors = ["#ffd54f", "#ff4f9a", "#40e0d0"]
    for i in range(-6, 14):
        p.setBrush(QColor(colors[i % 3]))
        band = QPainterPath()
        y = 70 + i * 42
        band.moveTo(0, y)
        band.lineTo(w, y - 60)
        band.lineTo(w, y - 40)
        band.lineTo(0, y + 20)
        band.closeSubpath()
        p.drawPath(band)
    p.setBrush(QColor(255, 255, 255, 230))
    for (x, y) in [(140, 260), (220, 330), (170, 390), (250, 220), (110, 350)]:
        p.drawEllipse(QPointF(x, y), 9, 9)
    p.restore()
    p.setPen(_pen("#3b1f8a", 6))
    p.setBrush(Qt.NoBrush)
    p.drawPath(cone)
    # pompom
    p.setPen(Qt.NoPen)
    for i in range(14):
        a = i / 14 * math.tau
        p.setBrush(QColor("#ffd54f") if i % 2 else QColor("#ffb300"))
        p.drawEllipse(QPointF(w / 2 + math.cos(a) * 26, 62 + math.sin(a) * 26), 22, 22)
    p.setBrush(QColor("#fff3b0"))
    p.drawEllipse(QPointF(w / 2 - 8, 54), 12, 12)


def draw_crown(p: QPainter, w, h):
    c = QPainterPath()
    c.moveTo(30, h - 20)
    pts = [(30, 90), (125, 175), (w / 2, 30), (w - 125, 175), (w - 30, 90), (w - 30, h - 20)]
    for x, y in pts:
        c.lineTo(x, y)
    c.closeSubpath()
    g = QLinearGradient(0, 30, 0, h)
    g.setColorAt(0, QColor("#fff3a0"))
    g.setColorAt(0.5, QColor("#ffc400"))
    g.setColorAt(1, QColor("#c77800"))
    p.setPen(_pen("#8a5200", 8))
    p.setBrush(QBrush(g))
    p.drawPath(c)
    p.setBrush(QColor("#ffdd55"))
    p.drawRoundedRect(QRectF(22, h - 80, w - 44, 62), 14, 14)
    for (x, y), col in zip([(30, 90), (w / 2, 30), (w - 30, 90)], ["#ff3d6e", "#3dc6ff", "#ff3d6e"]):
        p.setBrush(QColor(col))
        p.drawEllipse(QPointF(x, y), 22, 22)
    for i, col in enumerate(["#2ecc71", "#e74c3c", "#3498db", "#e74c3c", "#2ecc71"]):
        p.setBrush(QColor(col))
        p.drawEllipse(QPointF(70 + i * (w - 140) / 4, h - 49), 17, 17)


def draw_cat_ears(p: QPainter, w, h):
    ear = QPainterPath()
    ear.moveTo(70, h - 10)
    ear.cubicTo(60, 160, 90, 40, 130, 20)
    ear.cubicTo(200, 40, 300, 130, 360, h - 40)
    ear.closeSubpath()
    inner = QPainterPath()
    inner.moveTo(120, h - 40)
    inner.cubicTo(115, 190, 130, 100, 150, 80)
    inner.cubicTo(200, 110, 260, 170, 300, h - 50)
    inner.closeSubpath()
    for path, ip in ((ear, inner), (_mirror_path(ear, w / 2), _mirror_path(inner, w / 2))):
        p.setPen(_pen("#1c1c1c", 10))
        p.setBrush(QColor("#3a3a3a"))
        p.drawPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#ff9ec4"))
        p.drawPath(ip)


def draw_cat_face(p: QPainter, w, h):
    cx, cy = w / 2, 90
    p.setPen(_pen("#202020", 7))
    for side in (-1, 1):
        for i, dy in enumerate((-30, 5, 40)):
            p.drawLine(QPointF(cx + side * 90, cy + 40 + dy * 0.3),
                       QPointF(cx + side * (330 - i * 10), cy + 30 + dy * 1.4))
    nose = QPainterPath()
    nose.moveTo(cx - 48, cy - 22)
    nose.quadTo(cx, cy - 40, cx + 48, cy - 22)
    nose.quadTo(cx + 10, cy + 30, cx, cy + 32)
    nose.quadTo(cx - 10, cy + 30, cx - 48, cy - 22)
    p.setPen(_pen("#9c2a5a", 5))
    p.setBrush(QColor("#ff7fb0"))
    p.drawPath(nose)


def draw_devil_horns(p: QPainter, w, h):
    horn = QPainterPath()
    horn.moveTo(150, h - 10)
    horn.cubicTo(110, 200, 120, 80, 60, 10)
    horn.cubicTo(200, 60, 290, 180, 300, h - 30)
    horn.closeSubpath()
    g = QLinearGradient(60, 10, 300, h)
    g.setColorAt(0, QColor("#ff6b4a"))
    g.setColorAt(1, QColor("#b3001b"))
    for path in (horn, _mirror_path(horn, w / 2)):
        p.setPen(_pen("#5c0010", 8))
        p.setBrush(QBrush(g))
        p.drawPath(path)


def draw_bunny_teeth(p: QPainter, w, h):
    p.setPen(_pen("#9a9a9a", 6))
    p.setBrush(QColor("#fffdf5"))
    p.drawRoundedRect(QRectF(10, 0, w / 2 - 12, h - 8), 18, 18)
    p.drawRoundedRect(QRectF(w / 2 + 2, 0, w / 2 - 12, h - 8), 18, 18)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255))
    p.drawRect(QRectF(16, 0, w - 32, 12))


def draw_heart(p: QPainter, w, h):
    path = QPainterPath()
    path.moveTo(w / 2, h * 0.92)
    path.cubicTo(w * 0.05, h * 0.6, w * 0.0, h * 0.2, w * 0.27, h * 0.1)
    path.cubicTo(w * 0.42, h * 0.05, w * 0.5, h * 0.2, w / 2, h * 0.28)
    path.cubicTo(w * 0.5, h * 0.2, w * 0.58, h * 0.05, w * 0.73, h * 0.1)
    path.cubicTo(w * 1.0, h * 0.2, w * 0.95, h * 0.6, w / 2, h * 0.92)
    g = QRadialGradient(QPointF(w * 0.35, h * 0.3), w * 0.7)
    g.setColorAt(0, QColor("#ff9ab8"))
    g.setColorAt(1, QColor("#e0004d"))
    p.setPen(_pen("#9a0034", 6))
    p.setBrush(QBrush(g))
    p.drawPath(path)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255, 180))
    p.drawEllipse(QRectF(w * 0.22, h * 0.2, w * 0.14, h * 0.12))


def draw_rainbow_stream(p: QPainter, w, h):
    cols = ["#ff3b30", "#ff9500", "#ffcc00", "#34c759", "#0a84ff", "#5e5ce6", "#bf5af2"]
    band = w / len(cols) * 0.8
    for i, c in enumerate(cols):
        path = QPainterPath()
        x0 = w * 0.42 + (i - 3) * band * 0.25
        path.moveTo(x0, 0)
        for y in range(0, h + 1, 20):
            spread = (i - 3) * band * (0.25 + 0.75 * y / h)
            wob = math.sin(y / 70) * 14
            path.lineTo(w / 2 + spread + wob, y)
        pen = _pen(c, band * (0.35 + 0.0))
        pen.setWidthF(band * 0.55 + 18)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)


# --- placement ------------------------------------------------------------------------

@dataclass
class Part:
    draw: Callable
    size: tuple[int, int]
    anchor: tuple[float, float]  # in canvas pixels
    # place(face, t) -> (point, width_in_px, extra_angle_rad, opacity) or None
    place: Callable
    image: np.ndarray | None = None

    def ensure(self):
        if self.image is None:
            self.image = _canvas(self.size[0], self.size[1], self.draw)
        return self.image


@dataclass
class Sticker:
    key: str
    name: str
    icon: str
    parts: list[Part] = field(default_factory=list)
    animated: bool = False


def _glasses_place(f: Face, t):
    return f.eye_mid + f.up * 0.02 * f.d, 1.8 * f.d, 0.0, 1.0


def _head_top(f: Face, lift: float):
    return f.p(L.FOREHEAD) + f.up * lift * f.d


def _mouth_center(f: Face):
    return (f.p(L.UPPER_LIP_INNER) + f.p(L.LOWER_LIP_INNER)) / 2


def _rainbow_place(f: Face, t):
    o = f.mouth_open
    if o < 0.11:
        return None
    a = min(1.0, (o - 0.11) / 0.08)
    return _mouth_center(f), 0.55 * f.d * (0.6 + 0.6 * a), math.sin(t * 3) * 0.08, a


STICKERS: list[Sticker] = [
    Sticker("sunglasses", "Sonnenbrille", "🕶️",
            [Part(draw_sunglasses, (640, 220), (320, 92), _glasses_place)]),
    Sticker("nerd", "Nerd-Brille", "🤓",
            [Part(draw_nerd_glasses, (640, 230), (320, 112), _glasses_place)]),
    Sticker("moustache", "Schnurrbart", "🥸",
            [Part(draw_moustache, (520, 170), (260, 62),
                  lambda f, t: (f.p(L.NOSE_BOTTOM) * 0.45 + f.p(L.UPPER_LIP_TOP) * 0.55,
                                1.08 * f.d, 0.0, 1.0))]),
    Sticker("clown", "Clownsnase", "🤡",
            [Part(draw_clown_nose, (200, 200), (100, 100),
                  lambda f, t: (f.p(L.NOSE_TIP), 0.42 * f.d, 0.0, 1.0))]),
    Sticker("partyhat", "Partyhut", "🥳",
            [Part(draw_party_hat, (360, 470), (180, 448),
                  lambda f, t: (_head_top(f, 0.22) + f.right * 0.08 * f.d, 1.2 * f.d, 0.15, 1.0))]),
    Sticker("crown", "Krone", "👑",
            [Part(draw_crown, (500, 300), (250, 285),
                  lambda f, t: (_head_top(f, 0.32), 1.15 * f.d, 0.0, 1.0))]),
    Sticker("cat", "Kätzchen", "🐱",
            [Part(draw_cat_ears, (900, 340), (450, 330),
                  lambda f, t: (_head_top(f, 0.25), 2.0 * f.d, 0.0, 1.0)),
             Part(draw_cat_face, (700, 220), (350, 70),
                  lambda f, t: (f.p(L.NOSE_TIP), 1.75 * f.d, 0.0, 1.0))]),
    Sticker("devil", "Teufelchen", "😈",
            [Part(draw_devil_horns, (900, 360), (450, 345),
                  lambda f, t: (_head_top(f, 0.25), 1.9 * f.d, 0.0, 1.0))]),
    Sticker("teeth", "Hasenzähne", "🐰",
            [Part(draw_bunny_teeth, (200, 170), (100, 4),
                  lambda f, t: (f.p(L.UPPER_LIP_INNER) - f.up * 0.01 * f.d, 0.34 * f.d, 0.0, 1.0))]),
    Sticker("hearts", "Verliebt", "😍",
            [Part(draw_heart, (200, 180), (100, 90),
                  (lambda i: lambda f, t: (
                      _head_top(f, 0.35)
                      + f.right * math.cos(t * 1.6 + i * math.tau / 5) * 1.05 * f.d
                      + f.up * math.sin(t * 1.6 + i * math.tau / 5) * 0.28 * f.d,
                      (0.26 + 0.06 * math.sin(t * 5 + i)) * f.d,
                      math.sin(t * 2 + i) * 0.4, 1.0))(i))
             for i in range(5)], animated=True),
    Sticker("rainbow", "Regenbogen-Spucke", "🌈",
            [Part(draw_rainbow_stream, (300, 700), (150, 8), _rainbow_place)], animated=True),
]
STICKER_BY_KEY = {s.key: s for s in STICKERS}


def prepare_all():
    """Draw all artwork once (call from the GUI thread at start-up)."""
    for s in STICKERS:
        for part in s.parts:
            part.ensure()


def _blit(frame: np.ndarray, img: np.ndarray, m: np.ndarray, opacity: float):
    h, w = frame.shape[:2]
    ih, iw = img.shape[:2]
    corners = np.array([[0, 0, 1], [iw, 0, 1], [0, ih, 1], [iw, ih, 1]], np.float32) @ m.T
    x0 = max(0, int(math.floor(corners[:, 0].min())))
    y0 = max(0, int(math.floor(corners[:, 1].min())))
    x1 = min(w, int(math.ceil(corners[:, 0].max())))
    y1 = min(h, int(math.ceil(corners[:, 1].max())))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    m2 = m.copy()
    m2[0, 2] -= x0
    m2[1, 2] -= y0
    warped = cv2.warpAffine(img, m2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = warped[..., 3:4].astype(np.float32) * (opacity / 255.0)
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(roi * (1 - a) + warped[..., :3].astype(np.float32) * opacity, 0, 255
                                  ).astype(np.uint8)


def apply_stickers(frame: np.ndarray, faces: list[Face], keys, t: float) -> np.ndarray:
    if not keys or not faces:
        return frame
    out = frame.copy()
    for f in faces:
        for key in keys:
            s = STICKER_BY_KEY.get(key)
            if not s:
                continue
            for part in s.parts:
                placed = part.place(f, t)
                if placed is None:
                    continue
                pt, width_px, extra, opacity = placed
                img = part.ensure()
                scale = width_px / part.size[0]
                ang = f.angle + extra
                ca, sa = math.cos(ang) * scale, math.sin(ang) * scale
                ax, ay = part.anchor
                m = np.array([[ca, -sa, pt[0] - (ca * ax - sa * ay)],
                              [sa, ca, pt[1] - (sa * ax + ca * ay)]], np.float32)
                _blit(out, img, m, opacity)
    return out
