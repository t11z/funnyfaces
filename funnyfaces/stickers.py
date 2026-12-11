"""Face-tracked accessories.

The artwork is painted with QPainter at start-up (vector art with gradients, highlights and
shading, so there are no image files to license) and kept as a mip pyramid. Every accessory is
placed in the 3D frame of the head, so it follows yaw, pitch and roll, casts a soft shadow on
the face and takes over the brightness of the scene."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QImage, QLinearGradient, QPainter, QPainterPath,
                           QPen, QRadialGradient, QTransform)

from . import landmarks as L
from .context import Context
from .landmarks import Face

# --- painting helpers -------------------------------------------------------------------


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
    pen = QPen(QBrush(color) if not isinstance(color, (str, QColor)) else QColor(color), width)
    pen.setJoinStyle(Qt.RoundJoin)
    pen.setCapStyle(Qt.RoundCap)
    return pen


def _lin(x0, y0, x1, y1, stops) -> QLinearGradient:
    g = QLinearGradient(x0, y0, x1, y1)
    for pos, col in stops:
        g.setColorAt(pos, QColor(col) if isinstance(col, str) else col)
    return g


def _rad(cx, cy, r, stops, fx=None, fy=None) -> QRadialGradient:
    g = QRadialGradient(QPointF(cx, cy), r, QPointF(cx if fx is None else fx, cy if fy is None else fy))
    for pos, col in stops:
        g.setColorAt(pos, QColor(col) if isinstance(col, str) else col)
    return g


def _rgba(r, g, b, a) -> QColor:
    return QColor(r, g, b, a)


def _fade_bottom(p: QPainter, w, h, start: float):
    """Let the artwork run out softly towards its lower edge (it then grows out of the hair)."""
    p.setCompositionMode(QPainter.CompositionMode_DestinationIn)
    p.fillRect(QRectF(0, 0, w, h), QBrush(_lin(0, h * start, 0, h, [(0, _rgba(0, 0, 0, 255)),
                                                                   (1, _rgba(0, 0, 0, 0))])))
    p.setCompositionMode(QPainter.CompositionMode_SourceOver)


def _sphere(p: QPainter, cx, cy, r, light, mid, dark):
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(_rad(cx, cy, r * 1.05, [(0, light), (0.45, mid), (1, dark)], cx - r * 0.35, cy - r * 0.4)))
    p.drawEllipse(QPointF(cx, cy), r, r)
    p.setBrush(QBrush(_rad(cx - r * 0.36, cy - r * 0.42, r * 0.38, [(0, _rgba(255, 255, 255, 230)),
                                                                     (1, _rgba(255, 255, 255, 0))])))
    p.drawEllipse(QPointF(cx - r * 0.36, cy - r * 0.42), r * 0.38, r * 0.38)


# --- artwork ----------------------------------------------------------------------------
# Glasses: 1200 x 460 canvas, lens centres at x = 330 and 870 (they are put on the pupils).

def _lens_path() -> QPainterPath:
    lens = QPainterPath()
    lens.moveTo(100, 112)
    lens.cubicTo(230, 74, 430, 72, 548, 98)
    lens.cubicTo(574, 200, 556, 330, 462, 394)
    lens.cubicTo(372, 440, 226, 432, 150, 362)
    lens.cubicTo(94, 304, 82, 196, 100, 112)
    lens.closeSubpath()
    return lens


def draw_sunglasses(p: QPainter, w, h):
    lens = _lens_path()
    lenses = [lens, _mirror_path(lens, w / 2)]
    frame = QPainterPath()
    for lp in lenses:
        frame.addPath(lp)
    bridge = QPainterPath()
    bridge.moveTo(540, 112)
    bridge.cubicTo(575, 96, 625, 96, 660, 112)
    bridge.lineTo(662, 186)
    bridge.cubicTo(625, 150, 575, 150, 538, 186)
    bridge.closeSubpath()
    ends = QPainterPath()
    ends.addRoundedRect(QRectF(28, 104, 96, 62), 16, 16)
    ends.addRoundedRect(QRectF(w - 124, 104, 96, 62), 16, 16)
    body = _lin(0, 60, 0, 420, [(0, "#3b3d47"), (0.25, "#15161b"), (1, "#050506")])
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(body))
    p.drawPath(bridge)
    p.drawPath(ends)
    for lp in lenses:
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(_lin(0, 80, 0, 430, [(0, _rgba(10, 11, 16, 252)), (0.55, _rgba(26, 26, 34, 244)),
                                               (1, _rgba(74, 58, 52, 226))])))
        p.drawPath(lp)
        p.save()
        p.setClipPath(lp)
        r = lp.boundingRect()
        # sky reflection: a soft diagonal band and a glow at the top
        p.setBrush(QBrush(_lin(r.left(), r.top(), r.left() + r.width() * 0.9, r.bottom(),
                               [(0.0, _rgba(255, 255, 255, 0)), (0.2, _rgba(200, 222, 255, 0)),
                                (0.36, _rgba(205, 226, 255, 74)), (0.52, _rgba(200, 222, 255, 0)),
                                (1.0, _rgba(255, 255, 255, 0))])))
        p.drawRect(r)
        p.setBrush(QBrush(_lin(0, r.top(), 0, r.top() + r.height() * 0.5,
                               [(0, _rgba(150, 190, 255, 70)), (1, _rgba(150, 190, 255, 0))])))
        p.drawRect(r)
        p.restore()
        p.setBrush(Qt.NoBrush)
        p.setPen(_pen(body, 30))
        p.drawPath(lp)
        p.setPen(_pen(_rgba(255, 255, 255, 36), 3))
        p.drawPath(lp)
    # light catching the upper edge of the frame
    hi = QPainterPath()
    hi.moveTo(120, 94)
    hi.cubicTo(240, 62, 430, 60, 536, 84)
    for path in (hi, _mirror_path(hi, w / 2)):
        p.setPen(_pen(_rgba(255, 255, 255, 105), 6))
        p.drawPath(path)
    p.setPen(Qt.NoPen)
    for x in (62, w - 62):
        p.setBrush(QBrush(_rad(x, 134, 12, [(0, "#f4f4f6"), (1, "#7d7f88")], x - 4, 130)))
        p.drawEllipse(QPointF(x, 134), 9, 9)


def draw_round_glasses(p: QPainter, w, h):
    rim = _lin(0, 0, 0, h, [(0, "#4a3020"), (0.3, "#1e130c"), (1, "#0c0704")])
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(rim, 30))
    bridge = QPainterPath()
    bridge.moveTo(536, 196)
    bridge.cubicTo(570, 150, 630, 150, 664, 196)
    p.drawPath(bridge)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(rim))
    p.drawRoundedRect(QRectF(26, 150, 100, 56), 16, 16)
    p.drawRoundedRect(QRectF(w - 126, 150, 100, 56), 16, 16)
    for cx in (330, 870):
        c = QPointF(cx, 230)
        lens = QPainterPath()
        lens.addEllipse(c, 204, 204)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(_rad(cx, 230, 210, [(0, _rgba(215, 235, 255, 8)), (0.8, _rgba(205, 228, 255, 18)),
                                              (1, _rgba(170, 200, 235, 60))])))
        p.drawPath(lens)
        p.save()
        p.setClipPath(lens)
        p.setBrush(QBrush(_lin(cx - 210, 20, cx + 150, 440,
                               [(0.0, _rgba(255, 255, 255, 0)), (0.2, _rgba(255, 255, 255, 0)),
                                (0.3, _rgba(255, 255, 255, 78)), (0.4, _rgba(255, 255, 255, 0)),
                                (1.0, _rgba(255, 255, 255, 0))])))
        p.drawRect(QRectF(cx - 210, 20, 420, 420))
        p.restore()
        p.setBrush(Qt.NoBrush)
        p.setPen(_pen(rim, 30))
        p.drawEllipse(c, 204, 204)
        p.setPen(_pen(_rgba(255, 235, 215, 90), 4))
        p.drawArc(QRectF(cx - 212, 18, 424, 424), 55 * 16, 80 * 16)
    p.setPen(Qt.NoPen)
    for x in (58, w - 58):
        p.setBrush(QBrush(_rad(x, 178, 11, [(0, "#fff1c8"), (1, "#a8833a")], x - 3, 174)))
        p.drawEllipse(QPointF(x, 178), 8, 8)


def draw_moustache(p: QPainter, w, h):
    cx = w / 2
    top = QPainterPath()
    top.moveTo(cx, 92)
    top.cubicTo(cx + 60, 34, cx + 200, 40, cx + 290, 128)
    top.cubicTo(cx + 340, 176, cx + 396, 150, cx + 412, 84)
    bottom = QPainterPath()
    bottom.moveTo(cx, 176)
    bottom.cubicTo(cx + 70, 160, cx + 150, 214, cx + 240, 232)
    bottom.cubicTo(cx + 340, 250, cx + 412, 190, cx + 412, 84)
    half = QPainterPath(top)
    half.connectPath(bottom.toReversed())
    half.closeSubpath()
    full = half.united(_mirror_path(half, cx))
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(_lin(0, 40, 0, 250, [(0, "#6a4526"), (0.5, "#3d2413"), (1, "#1d0f07")])))
    p.drawPath(full)
    # single hairs that follow the sweep of the moustache
    p.save()
    p.setClipPath(full)
    p.setBrush(Qt.NoBrush)
    rng = np.random.default_rng(3)
    for i in range(110):
        f0 = float(rng.uniform(0.02, 0.98))
        u0 = float(rng.uniform(0.0, 0.75))
        length = float(rng.uniform(0.18, 0.4))
        tone = rng.choice(["#a87646", "#8a5a30", "#c79862", "#1a0c05", "#120803", "#57351c"])
        col = QColor(tone)
        col.setAlpha(int(rng.uniform(70, 150)))
        strand = QPainterPath()
        for j in range(9):
            u = min(1.0, u0 + length * j / 8)
            f1 = f0 + (0.5 - f0) * 0.35 * (j / 8)
            a, b = top.pointAtPercent(u), bottom.pointAtPercent(u)
            x, y = a.x() + (b.x() - a.x()) * f1, a.y() + (b.y() - a.y()) * f1
            strand.moveTo(x, y) if j == 0 else strand.lineTo(x, y)
        for path in (strand, _mirror_path(strand, cx)):
            p.setPen(_pen(col, float(rng.uniform(1.6, 3.4))))
            p.drawPath(path)
    p.restore()
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(_rgba(20, 10, 4, 150), 3))
    p.drawPath(full)


def draw_clown_nose(p: QPainter, w, h):
    cx, cy, r = w / 2, h / 2, w / 2 - 14
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(_rad(cx, cy, r * 1.08, [(0, "#ff7a66"), (0.3, "#f3222b"), (0.75, "#c50a1c"),
                                              (1, "#7a0012")], cx - r * 0.3, cy - r * 0.36)))
    p.drawEllipse(QPointF(cx, cy), r, r)
    # bounce light from the skin on the lower edge
    p.setBrush(QBrush(_rad(cx + r * 0.25, cy + r * 0.62, r * 0.6, [(0, _rgba(255, 150, 120, 110)),
                                                                   (1, _rgba(255, 150, 120, 0))])))
    p.drawEllipse(QPointF(cx, cy), r, r)
    p.setBrush(QBrush(_rad(cx - r * 0.36, cy - r * 0.42, r * 0.36, [(0, _rgba(255, 255, 255, 245)),
                                                                    (0.35, _rgba(255, 255, 255, 150)),
                                                                    (1, _rgba(255, 255, 255, 0))])))
    p.drawEllipse(QPointF(cx - r * 0.36, cy - r * 0.42), r * 0.36, r * 0.3)
    p.setBrush(_rgba(255, 255, 255, 110))
    p.drawEllipse(QPointF(cx - r * 0.62, cy - r * 0.05), r * 0.05, r * 0.09)


def draw_crown(p: QPainter, w, h):
    gold = _lin(0, 0, w, 0, [(0, "#a76a08"), (0.16, "#ffd65c"), (0.34, "#e9a516"), (0.5, "#fff3b4"),
                             (0.66, "#eaa718"), (0.85, "#ffd65c"), (1, "#9c6206")])
    inside = QPainterPath()   # far side of the crown, seen through the gaps
    inside.moveTo(88, 420)
    inside.quadTo(w / 2, 330, w - 88, 420)
    inside.lineTo(w - 96, 520)
    inside.quadTo(w / 2, 440, 96, 520)
    inside.closeSubpath()
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(_lin(0, 340, 0, 520, [(0, "#8f5d0b"), (1, "#5f3c04")])))
    p.drawPath(inside)
    tips = [(64, 214), (282, 150), (500, 92), (718, 150), (936, 214)]
    valleys = [(178, 404), (392, 384), (608, 384), (822, 404)]
    front = QPainterPath()
    front.moveTo(96, 592)
    front.lineTo(*tips[0])
    for tip, valley in zip(tips[1:], valleys):
        front.lineTo(*valley)
        front.lineTo(*tip)
    front.lineTo(w - 96, 592)
    front.quadTo(w / 2, 668, 96, 592)
    front.closeSubpath()
    p.setPen(_pen("#7a4a02", 7))
    p.setBrush(QBrush(gold))
    p.drawPath(front)
    p.save()
    p.setClipPath(front)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(_lin(0, 90, 0, 660, [(0, _rgba(255, 255, 255, 40)), (0.45, _rgba(255, 255, 255, 0)),
                                           (0.75, _rgba(90, 40, 0, 0)), (1, _rgba(90, 40, 0, 110))])))
    p.drawRect(QRectF(0, 0, w, h))
    p.setBrush(Qt.NoBrush)
    for dy, col, width in ((-128, _rgba(122, 74, 2, 190), 6), (-118, _rgba(255, 244, 190, 200), 5),
                           (-22, _rgba(122, 74, 2, 190), 6), (-12, _rgba(255, 244, 190, 170), 5)):
        band = QPainterPath()
        band.moveTo(90, 592 + dy)
        band.quadTo(w / 2, 668 + dy, w - 90, 592 + dy)
        p.setPen(_pen(col, width))
        p.drawPath(band)
    p.restore()

    def band_y(x):  # middle of the band at x
        u = (x - 96) / (w - 192)
        return 592 - 68 + 2 * u * (1 - u) * 76

    gems = [(250, "#3fe08a", "#0b7a3c"), (500, "#ff5a78", "#9c0626"), (750, "#58b8ff", "#0b4aa0")]
    for x, light, dark in gems:
        y = band_y(x)
        rx, ry = (40, 46) if x == 500 else (30, 36)
        p.setPen(_pen("#7a4a02", 5))
        p.setBrush(QBrush(_rad(x, y, rx * 1.2, [(0, light), (1, dark)], x - rx * 0.3, y - ry * 0.35)))
        p.drawEllipse(QPointF(x, y), rx, ry)
        p.setPen(Qt.NoPen)
        p.setBrush(_rgba(255, 255, 255, 200))
        p.drawEllipse(QPointF(x - rx * 0.32, y - ry * 0.38), rx * 0.24, ry * 0.18)
    for x in (150, 375, 625, 850):
        _sphere(p, x, band_y(x), 15, "#ffffff", "#f3ead8", "#b9a680")
    for (x, y) in tips:
        _sphere(p, x, y - 6, 30, "#fff6c4", "#f6bd2a", "#9a6205")


def draw_party_hat(p: QPainter, w, h):
    ax, ay, by, half, sag = w / 2, 150, 690, 244, 86

    def rim(q, extra=0.0):  # curve across the cone at height q (0 = tip, 1 = brim)
        y = ay + (by - ay) * q
        path = QPainterPath()
        path.moveTo(ax - half * q - extra, y)
        path.quadTo(ax, y + sag * q * 2, ax + half * q + extra, y)
        return path, y

    cone = QPainterPath()
    cone.moveTo(ax - half, by)
    cone.lineTo(ax, ay)
    cone.lineTo(ax + half, by)
    cone.quadTo(ax, by + sag * 2, ax - half, by)
    cone.closeSubpath()
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#6d3df2"))
    p.drawPath(cone)
    p.save()
    p.setClipPath(cone)
    colors = ["#ffd447", "#ff4f9a", "#35d6c8"]
    for i, q in enumerate(np.arange(0.2, 1.2, 0.2)):
        a, _ = rim(q)
        b, _ = rim(q + 0.075)
        band = QPainterPath(a)
        band.connectPath(b.toReversed())
        band.closeSubpath()
        p.setBrush(QColor(colors[i % 3]))
        p.drawPath(band)
    p.setBrush(_rgba(255, 255, 255, 235))
    for q, u in ((0.33, 0.3), (0.34, 0.7), (0.53, 0.18), (0.54, 0.5), (0.53, 0.82), (0.73, 0.1),
                 (0.74, 0.36), (0.74, 0.64), (0.73, 0.9), (0.93, 0.22), (0.94, 0.5), (0.93, 0.78)):
        path, _ = rim(q)
        pt = path.pointAtPercent(u)
        p.drawEllipse(pt, 9, 8)
    # the cone is round: shade both flanks, leave a soft highlight
    p.setBrush(QBrush(_lin(ax - half, 0, ax + half, 0,
                           [(0, _rgba(20, 0, 60, 150)), (0.3, _rgba(255, 255, 255, 56)),
                            (0.45, _rgba(255, 255, 255, 0)), (0.7, _rgba(20, 0, 60, 40)),
                            (1, _rgba(20, 0, 60, 175))])))
    p.drawRect(QRectF(0, 0, w, h))
    p.restore()
    brim, _ = rim(1.0, 6)
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(_lin(0, 0, w, 0, [(0, "#b8860b"), (0.35, "#fff0a0"), (0.6, "#f0c030"), (1, "#a06a00")]), 20))
    p.drawPath(brim)
    rng = np.random.default_rng(5)
    for i in range(46):   # fluffy pompom
        a = rng.uniform(0, math.tau)
        r = 62 * math.sqrt(rng.uniform(0, 1))
        x, y = ax + math.cos(a) * r, ay - 34 + math.sin(a) * r
        rr = rng.uniform(16, 26)
        _sphere(p, x, y, rr, "#fffbe0", rng.choice(["#ffd447", "#ffc21f", "#ffe27a"]), "#c98a00")


def draw_cat_ear(p: QPainter, w, h):
    ear = QPainterPath()
    ear.moveTo(26, h - 6)
    ear.cubicTo(30, 300, 70, 110, 128, 26)
    ear.cubicTo(150, 10, 176, 22, 196, 52)
    ear.cubicTo(290, 170, 370, 320, 404, h - 30)
    ear.closeSubpath()
    inner = QPainterPath()
    inner.moveTo(96, h - 6)
    inner.cubicTo(96, 320, 120, 180, 152, 104)
    inner.cubicTo(230, 200, 300, 330, 330, h - 20)
    inner.closeSubpath()
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(_lin(0, 0, w, h, [(0, "#5a5a63"), (0.5, "#33333a"), (1, "#17171b")])))
    p.drawPath(ear)
    p.setBrush(QBrush(_lin(120, 100, 300, h, [(0, "#ffc4da"), (0.6, "#f58fb4"), (1, "#c9577f")])))
    p.drawPath(inner)
    p.save()
    p.setClipPath(ear)
    rng = np.random.default_rng(11)
    p.setBrush(Qt.NoBrush)
    for i in range(90):   # fur along the outline, growing towards the tip
        u = float(rng.uniform(0, 1))
        a = ear.pointAtPercent(u * 0.86)
        dx, dy = 150 - a.x(), 40 - a.y()
        n = math.hypot(dx, dy) or 1.0
        length = float(rng.uniform(22, 54))
        col = QColor(rng.choice(["#8a8a96", "#6b6b75", "#101013", "#a6a6b2"]))
        col.setAlpha(int(rng.uniform(70, 150)))
        p.setPen(_pen(col, float(rng.uniform(2, 4))))
        jx, jy = float(rng.uniform(-8, 8)), float(rng.uniform(-8, 8))
        p.drawLine(QPointF(a.x() + jx, a.y() + jy),
                   QPointF(a.x() + jx + dx / n * length + dy / n * 10, a.y() + jy + dy / n * length))
    for i in range(26):   # light tufts inside the ear
        x = float(rng.uniform(110, 300))
        col = _rgba(255, 244, 248, int(rng.uniform(70, 150)))
        p.setPen(_pen(col, float(rng.uniform(2, 4))))
        p.drawLine(QPointF(x, h - 10), QPointF(x + rng.uniform(-30, 10), h - rng.uniform(70, 170)))
    p.restore()
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(_rgba(10, 10, 12, 170), 4))
    p.drawPath(ear)
    _fade_bottom(p, w, h, 0.72)


def draw_cat_nose(p: QPainter, w, h):
    cx = w / 2
    nose = QPainterPath()
    nose.moveTo(cx - 70, 30)
    nose.cubicTo(cx - 30, 8, cx + 30, 8, cx + 70, 30)
    nose.cubicTo(cx + 84, 48, cx + 30, 104, cx, 110)
    nose.cubicTo(cx - 30, 104, cx - 84, 48, cx - 70, 30)
    p.setPen(_pen(_rgba(120, 30, 60, 190), 4))
    p.setBrush(QBrush(_rad(cx, 50, 90, [(0, "#ff9dbd"), (0.7, "#f0608e"), (1, "#b83a66")], cx - 20, 30)))
    p.drawPath(nose)
    p.setPen(Qt.NoPen)
    p.setBrush(_rgba(255, 255, 255, 170))
    p.drawEllipse(QPointF(cx - 24, 34), 20, 9)
    mouth = QPainterPath()
    mouth.moveTo(cx, 110)
    mouth.lineTo(cx, 138)
    mouth.cubicTo(cx - 6, 176, cx - 60, 180, cx - 78, 150)
    mouth.moveTo(cx, 138)
    mouth.cubicTo(cx + 6, 176, cx + 60, 180, cx + 78, 150)
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(_rgba(40, 22, 26, 215), 7))
    p.drawPath(mouth)


def draw_whiskers(p: QPainter, w, h):
    cx, cy = w / 2, h / 2
    p.setPen(Qt.NoPen)
    for side in (-1, 1):
        for y0, y1, bend, x1 in ((-34, -96, -18, 560), (0, 4, 10, 590), (34, 100, 30, 550)):
            for col, wd in ((_rgba(20, 20, 24, 210), 9.0), (_rgba(250, 250, 255, 190), 3.4)):
                hair = QPainterPath()   # tapered: thick at the cheek, a point at the end
                sx, sy = cx + side * 150, cy + y0
                ex, ey = cx + side * x1, cy + y1
                mxp, myp = (sx + ex) / 2, (sy + ey) / 2 + bend
                hair.moveTo(sx, sy - wd / 2)
                hair.quadTo(mxp, myp - wd / 3, ex, ey)
                hair.quadTo(mxp, myp + wd / 3, sx, sy + wd / 2)
                hair.closeSubpath()
                p.setBrush(col)
                p.drawPath(hair)
    for side in (-1, 1):
        for dx, dy in ((176, -22), (214, 8), (180, 36)):
            p.setBrush(_rgba(30, 20, 22, 150))
            p.drawEllipse(QPointF(cx + side * (dx - 60), cy + dy), 5, 5)


def draw_horn(p: QPainter, w, h):
    horn = QPainterPath()
    horn.moveTo(96, h - 6)
    horn.cubicTo(60, 360, 44, 190, 74, 22)
    horn.cubicTo(180, 130, 300, 300, 330, h - 14)
    horn.closeSubpath()
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(_lin(60, 0, 330, 160, [(0, "#ff6a4d"), (0.45, "#e3122a"), (1, "#7d0016")])))
    p.drawPath(horn)
    p.save()
    p.setClipPath(horn)
    p.setBrush(QBrush(_lin(0, 0, 0, h, [(0, _rgba(60, 0, 10, 170)), (0.35, _rgba(60, 0, 10, 0)),
                                        (1, _rgba(60, 0, 10, 60))])))
    p.drawRect(QRectF(0, 0, w, h))
    p.setBrush(Qt.NoBrush)
    for y in range(150, h, 62):   # growth rings
        ring = QPainterPath()
        ring.moveTo(20, y)
        ring.quadTo(w / 2, y + 46, w, y - 6)
        p.setPen(_pen(_rgba(70, 0, 12, 42), 6))
        p.drawPath(ring)
    gloss = QPainterPath()
    gloss.moveTo(118, h - 60)
    gloss.cubicTo(90, 340, 78, 210, 92, 96)
    p.setPen(_pen(_rgba(255, 235, 225, 120), 13))
    p.drawPath(gloss)
    p.restore()
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen(_rgba(70, 0, 12, 200), 5))
    p.drawPath(horn)
    _fade_bottom(p, w, h, 0.78)


def draw_heart(p: QPainter, w, h):
    path = QPainterPath()
    path.moveTo(w / 2, h * 0.94)
    path.cubicTo(w * 0.06, h * 0.62, w * 0.0, h * 0.22, w * 0.27, h * 0.1)
    path.cubicTo(w * 0.42, h * 0.04, w * 0.5, h * 0.2, w / 2, h * 0.28)
    path.cubicTo(w * 0.5, h * 0.2, w * 0.58, h * 0.04, w * 0.73, h * 0.1)
    path.cubicTo(w * 1.0, h * 0.22, w * 0.94, h * 0.62, w / 2, h * 0.94)
    p.setPen(_pen(_rgba(150, 0, 50, 200), 5))
    p.setBrush(QBrush(_rad(w / 2, h * 0.45, w * 0.7, [(0, "#ff8fb0"), (0.45, "#ff2f6c"), (1, "#c4003f")],
                           w * 0.34, h * 0.26)))
    p.drawPath(path)
    p.setPen(Qt.NoPen)
    p.save()
    p.setClipPath(path)
    p.setBrush(QBrush(_rad(w * 0.3, h * 0.27, w * 0.2, [(0, _rgba(255, 255, 255, 235)),
                                                        (1, _rgba(255, 255, 255, 0))])))
    p.drawEllipse(QPointF(w * 0.3, h * 0.27), w * 0.2, h * 0.14)
    p.setBrush(QBrush(_lin(0, h * 0.6, 0, h, [(0, _rgba(120, 0, 40, 0)), (1, _rgba(120, 0, 40, 120))])))
    p.drawRect(QRectF(0, 0, w, h))
    p.restore()


# --- compositing ------------------------------------------------------------------------

class Art:
    """Premultiplied BGRA artwork with a mip pyramid (clean when drawn small)."""

    def __init__(self, draw: Callable | None, size: tuple[int, int], anchor: tuple[float, float],
                 mirror_of: "Art | None" = None):
        self.draw, self.size, self.anchor, self.mirror_of = draw, size, anchor, mirror_of
        self.levels: list[np.ndarray] = []

    def ensure(self):
        if not self.levels:
            if self.mirror_of is not None:
                img = np.ascontiguousarray(self.mirror_of.ensure()[0][:, ::-1])
            else:
                img = _canvas(self.size[0], self.size[1], self.draw)
            levels = [img]
            while min(levels[-1].shape[:2]) > 24:
                prev = levels[-1]
                levels.append(cv2.resize(prev, (max(1, prev.shape[1] // 2), max(1, prev.shape[0] // 2)),
                                         interpolation=cv2.INTER_AREA))
            self.levels = levels
        return self.levels

    def mirrored(self) -> "Art":
        return Art(None, self.size, (self.size[0] - self.anchor[0], self.anchor[1]), mirror_of=self)


@dataclass
class Shadow:
    strength: float = 0.3
    offset: tuple[float, float] = (0.0, 0.05)   # right, down in face units
    blur: float = 0.035                         # in face units
    on_face: bool = False                       # only where the face is (glasses, noses)


class Scene:
    """One face in one frame: where to draw, how bright the scene is."""

    def __init__(self, out: np.ndarray, face: Face, t: float, base: Face | None = None, ctx=None, index: int = 0):
        self.out, self.f, self.t = out, face, t
        self.ctx = ctx if ctx is not None else Context()
        self.index = index
        # Hats sit on the skull: a deformation that pulls the forehead down must not drag them along.
        self.head = face
        if base is not None and float((base.p(L.FOREHEAD) - face.p(L.FOREHEAD)) @ base.up) > 0.02 * base.d:
            self.head = base
        h, w = out.shape[:2]
        x0, y0, x1, y1 = (int(np.clip(v, 0, lim)) for v, lim in zip(face.bbox(0.0), (w, h, w, h)))
        self.gain = 1.0
        if x1 - x0 > 4 and y1 - y0 > 4:
            step = max(1, (x1 - x0) // 24)
            mean = float(out[y0:y1:step, x0:x1:step].mean())
            self.gain = float(np.clip(0.55 + 0.45 * mean / 120.0, 0.55, 1.04))

    def trigger(self, name: str, value: float, rise: float = 0.5, fall: float = 0.14) -> float:
        """Strength of an effect that an expression sets off: it comes on quickly and dies away slowly, so
        it does not flicker.  A still photo cannot perform, there the effect simply shows."""
        ctx = self.ctx
        if not ctx.live:
            return 1.0
        key = ("trigger", name, self.index)
        old = ctx.store.get(key, (0.0, -1))
        if old[1] == ctx.frame_no:
            return old[0]
        v = old[0] + (value - old[0]) * (rise if value > old[0] else fall)
        ctx.store[key] = (v, ctx.frame_no)
        return v

    def face_clip(self, x0, y0, x1, y1) -> np.ndarray:
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        f = self.f
        oval = f.pts[L.FACE_OVAL, :2]
        c = oval.mean(axis=0)
        pts = c + (oval - c) * 1.04 - np.array([x0, y0], np.float32)
        cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        return cv2.GaussianBlur(m, (0, 0), max(1.0, f.d * 0.03)).astype(np.float32) / 255.0

    def axes(self, width: float, canvas_w: float, roll: float = 0.0, face: Face | None = None):
        """Screen vectors for one canvas pixel to the right / down, for artwork that lies in
        the plane of the face and is `width` face units wide."""
        f = face or self.f
        s = width * f.d / canvas_w
        a, b = f.R, -f.U
        ca, sa = math.cos(roll), math.sin(roll)
        return (ca * a + sa * b)[:2] * s, (-sa * a + ca * b)[:2] * s

    def draw(self, art: Art, origin3: np.ndarray, width: float, roll: float = 0.0, opacity: float = 1.0,
             shadow: Shadow | None = None, blur: float = 0.0, face: Face | None = None):
        ex, ey = self.axes(width, art.size[0], roll, face)
        self.blit(art, origin3[:2], ex, ey, opacity, shadow, blur)

    def blit(self, art: Art, p0, ex, ey, opacity=1.0, shadow: Shadow | None = None, blur: float = 0.0):
        out, f = self.out, self.f
        h, w = out.shape[:2]
        levels = art.ensure()
        scale = max(float(np.hypot(*ex)), float(np.hypot(*ey)), 1e-6)
        i = int(np.clip(math.floor(math.log2(1.0 / scale)), 0, len(levels) - 1)) if scale < 1 else 0
        img = levels[i]
        ih, iw = img.shape[:2]
        kx, ky = art.size[0] / iw, art.size[1] / ih
        ex, ey = np.asarray(ex, np.float64) * kx, np.asarray(ey, np.float64) * ky
        ax, ay = art.anchor[0] / kx, art.anchor[1] / ky
        m = np.array([[ex[0], ey[0], p0[0] - ax * ex[0] - ay * ey[0]],
                      [ex[1], ey[1], p0[1] - ax * ex[1] - ay * ey[1]]], np.float64)
        corners = np.array([[0, 0, 1], [iw, 0, 1], [0, ih, 1], [iw, ih, 1]], np.float64) @ m.T
        pad = 2
        sx = sy = sb = 0.0
        if shadow is not None:
            sx = (f.right[0] * shadow.offset[0] - f.up[0] * shadow.offset[1]) * f.d
            sy = (f.right[1] * shadow.offset[0] - f.up[1] * shadow.offset[1]) * f.d
            sb = max(0.6, shadow.blur * f.d)
            pad += int(abs(sx) + abs(sy) + 3 * sb)
        x0 = max(0, int(math.floor(corners[:, 0].min())) - pad)
        y0 = max(0, int(math.floor(corners[:, 1].min())) - pad)
        x1 = min(w, int(math.ceil(corners[:, 0].max())) + pad)
        y1 = min(h, int(math.ceil(corners[:, 1].max())) + pad)
        if x1 - x0 < 2 or y1 - y0 < 2 or opacity <= 0:
            return
        m[0, 2] -= x0
        m[1, 2] -= y0
        size = (x1 - x0, y1 - y0)
        warped = cv2.warpAffine(img, m, size, flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        if blur > 0:
            warped = cv2.GaussianBlur(warped, (0, 0), blur)
        roi = out[y0:y1, x0:x1].astype(np.float32)
        alpha = warped[..., 3].astype(np.float32) / 255.0
        if shadow is not None:
            sa = cv2.warpAffine(alpha, np.array([[1, 0, sx], [0, 1, sy]], np.float64), size)
            sa = cv2.GaussianBlur(sa, (0, 0), sb)
            if shadow.on_face:
                sa *= self.face_clip(x0, y0, x1, y1)
            roi *= (1.0 - shadow.strength * opacity * sa)[..., None]
        a = (alpha * opacity)[..., None]
        roi = roi * (1.0 - a) + warped[..., :3].astype(np.float32) * (opacity * self.gain)
        out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

    def poly(self, pts, color, opacity=1.0):
        """Anti-aliased filled polygon in screen coordinates."""
        out = self.out
        h, w = out.shape[:2]
        pts = np.asarray(pts, np.float32)
        x0, y0 = np.floor(pts.min(axis=0)).astype(int) - 2
        x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + 2
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 1 or y1 - y0 < 1 or opacity <= 0:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round((pts - (x0, y0)) * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        a = (m.astype(np.float32) / 255.0 * opacity)[..., None]
        roi = out[y0:y1, x0:x1].astype(np.float32)
        col = np.asarray(color, np.float32) * self.gain
        out[y0:y1, x0:x1] = np.clip(roi * (1 - a) + col * a, 0, 255).astype(np.uint8)


# --- the accessories --------------------------------------------------------------------

SUNGLASSES = Art(draw_sunglasses, (1200, 460), (600, 226))
ROUND_GLASSES = Art(draw_round_glasses, (1200, 460), (600, 230))
MOUSTACHE = Art(draw_moustache, (900, 290), (450, 96))
CLOWN_NOSE = Art(draw_clown_nose, (400, 400), (200, 200))
CROWN = Art(draw_crown, (1000, 680), (500, 610))
PARTY_HAT = Art(draw_party_hat, (600, 880), (300, 760))
CAT_EAR_A = Art(draw_cat_ear, (430, 470), (215, 400))
CAT_EAR_B = CAT_EAR_A.mirrored()
CAT_NOSE = Art(draw_cat_nose, (240, 200), (120, 52))
WHISKERS = Art(draw_whiskers, (1200, 300), (600, 150))
HORN_A = Art(draw_horn, (360, 520), (200, 440))
HORN_B = HORN_A.mirrored()
HEART = Art(draw_heart, (300, 280), (150, 150))
_ALL_ART = [SUNGLASSES, ROUND_GLASSES, MOUSTACHE, CLOWN_NOSE, CROWN, PARTY_HAT, CAT_EAR_A, CAT_EAR_B,
            CAT_NOSE, WHISKERS, HORN_A, HORN_B, HEART]

_LENS_SEP = 540.0  # distance of the lens centres on the glasses canvas


def _glasses(sc: Scene, art: Art, arm_color, lens_shadow: float):
    f = sc.f
    ea, eb = f.eye_a3, f.eye_b3
    ipd = float(np.linalg.norm(eb - ea)) or f.d * 0.7
    width = art.size[0] * ipd / _LENS_SEP / f.d
    origin = f.local((ea + eb) / 2, 0.0, -0.015, 0.1)
    # Temple arms run back to the ears; only the one on the side turned to the camera shows.
    half = (art.size[0] / 2 - 34) * ipd / _LENS_SEP / f.d
    for side in (-1.0, 1.0):
        hinge = f.local(origin, side * half, 0.045, 0.0)
        ear = f.local(hinge, side * 0.04, -0.03, -0.85)
        v = (ear - hinge)[:2]
        outward = float(v @ f.R[:2]) * side
        vis = float(np.clip((outward / f.d - 0.02) / 0.07, 0.0, 1.0))
        if vis <= 0:
            continue
        n = np.array([-v[1], v[0]], np.float32)
        n /= float(np.linalg.norm(n)) or 1.0
        t0, t1 = 0.034 * f.d, 0.022 * f.d
        a, b = hinge[:2], ear[:2]
        sc.poly([a + n * t0, b + n * t1, b - n * t1, a - n * t0], arm_color, vis)
    sc.draw(art, origin, width, shadow=Shadow(lens_shadow, (0.0, 0.045), 0.03, on_face=True))


def _sunglasses(sc: Scene):
    _glasses(sc, SUNGLASSES, (14, 12, 12), 0.34)


def _nerd(sc: Scene):
    _glasses(sc, ROUND_GLASSES, (18, 28, 46), 0.26)


def _moustache(sc: Scene):
    f = sc.f
    o = f.p3(L.NOSE_BOTTOM) * 0.5 + f.p3(L.UPPER_LIP_TOP) * 0.5
    sc.draw(MOUSTACHE, f.local(o, 0, 0.02, 0.03), 1.02,
            shadow=Shadow(0.3, (0.0, 0.03), 0.025, on_face=True))


def _clown(sc: Scene):
    f = sc.f
    sc.draw(CLOWN_NOSE, f.local(f.p3(L.NOSE_TIP), 0, 0.01, 0.06), 0.46,
            shadow=Shadow(0.36, (0.02, 0.06), 0.045, on_face=True))


def _crown(sc: Scene):
    f = sc.head
    sc.draw(CROWN, f.local(f.p3(L.FOREHEAD), 0, 0.2, -0.2), 1.4,
            shadow=Shadow(0.32, (0.0, 0.05), 0.04), face=f)


def _party_hat(sc: Scene):
    f = sc.head
    sc.draw(PARTY_HAT, f.local(f.p3(L.FOREHEAD), 0.16, 0.36, -0.25), 1.0, roll=0.16,
            shadow=Shadow(0.3, (0.0, 0.05), 0.04), face=f)


def _cat(sc: Scene):
    f = sc.head
    top = f.p3(L.FOREHEAD)
    sc.draw(CAT_EAR_A, f.local(top, -0.5, 0.2, -0.2), 0.62, roll=-0.16, face=f)
    sc.draw(CAT_EAR_B, f.local(top, 0.5, 0.2, -0.2), 0.62, roll=0.16, face=f)
    f = sc.f
    tip = f.p3(L.NOSE_TIP)
    sc.draw(WHISKERS, f.local(tip, 0, -0.06, -0.05), 1.75)
    sc.draw(CAT_NOSE, f.local(tip, 0, 0.0, 0.03), 0.3, shadow=Shadow(0.25, (0.0, 0.025), 0.02, on_face=True))


def _devil(sc: Scene):
    f = sc.head
    top = f.p3(L.FOREHEAD)
    sc.draw(HORN_A, f.local(top, -0.36, 0.1, -0.1), 0.36, roll=-0.1, shadow=Shadow(0.25, (0.0, 0.03), 0.03), face=f)
    sc.draw(HORN_B, f.local(top, 0.36, 0.1, -0.1), 0.36, roll=0.1, shadow=Shadow(0.25, (0.0, 0.03), 0.03), face=f)


def _hash(i: int, k: int) -> float:
    return (math.sin(i * 127.1 + k * 311.7) * 43758.5453) % 1.0


def _hearts(sc: Scene):
    f, t = sc.f, sc.t
    o = (f.eye_a3 + f.eye_b3) / 2
    n, period = 11, 3.6
    for i in range(n):
        p = (t / period + i / n + _hash(i, 0) * 0.3) % 1.0
        side = -1.0 if i % 2 else 1.0
        u = side * (0.62 + 0.55 * _hash(i, 1)) + 0.07 * math.sin(p * 9.0 + i)
        v = -0.25 + 1.0 * _hash(i, 2) + 1.15 * p
        depth = -0.3 + 0.7 * _hash(i, 3)
        pop = min(1.0, p / 0.12)
        pop = 1.0 + 0.25 * math.sin(pop * math.pi) if pop < 1 else 1.0
        size = (0.13 + 0.15 * _hash(i, 4)) * min(1.0, p / 0.08 + 0.3) * pop * (1.0 + 0.25 * depth)
        opacity = min(1.0, p / 0.08) * (1.0 - max(0.0, (p - 0.68) / 0.32)) ** 1.5
        blur = max(0.0, -depth) * 0.012 * f.d
        sc.draw(HEART, f.local(o, u, v, depth), size, roll=0.35 * math.sin(p * 6.0 + i * 1.7),
                opacity=opacity, blur=blur)


_RAINBOW = [(48, 59, 255), (0, 149, 255), (0, 204, 255), (89, 199, 52), (255, 132, 10), (242, 90, 191)]


def _rainbow(sc: Scene):
    """A rainbow pours out of the open mouth."""
    f, t, out = sc.f, sc.t, sc.out
    amount = float(np.clip((f.mouth_open - 0.1) / 0.1, 0.0, 1.0))
    if amount <= 0:
        return
    h, w = out.shape[:2]
    d = f.d
    top = f.p(L.UPPER_LIP_INNER)
    half0 = 0.4 * float(np.linalg.norm(f.p(308) - f.p(78)))
    length = (1.3 + 1.2 * amount) * d
    steps = 28
    s = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    down = np.array([0.0, 1.0], np.float32) * 0.75 - f.up * 0.25
    down /= float(np.linalg.norm(down))
    across = np.array([down[1], -down[0]], np.float32)
    sway = 0.07 * d * s * np.sin(s * 7.0 - t * 5.0)
    centre = top[None, :] + down[None, :] * (s * length)[:, None] + across[None, :] * sway[:, None]
    half = half0 * (1.0 + 0.9 * s ** 0.8) * (1.0 + 0.04 * np.sin(s * 11.0 - t * 7.0))
    x0 = int(max(0, centre[:, 0].min() - half.max() - 4))
    x1 = int(min(w, centre[:, 0].max() + half.max() + 4))
    y0 = int(max(0, centre[:, 1].min() - 4))
    y1 = int(min(h, centre[:, 1].max() + 4))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    off = np.array([x0, y0], np.float32)
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    cover = np.zeros((y1 - y0, x1 - x0), np.uint8)
    nb = len(_RAINBOW)
    for j, col in enumerate(_RAINBOW):
        a = centre + across[None, :] * (half * (2.0 * j / nb - 1.0))[:, None] - off
        b = centre + across[None, :] * (half * (2.0 * (j + 1) / nb - 1.0))[:, None] - off
        pts = np.round(np.vstack([a, b[::-1]]) * 16).astype(np.int32)
        cv2.fillPoly(layer, [pts], col, cv2.LINE_AA, shift=4)
        cv2.fillPoly(cover, [pts], 255, cv2.LINE_AA, shift=4)
    # only inside the mouth and below the lower lip, so it comes out from behind the teeth
    allowed = np.zeros_like(cover)
    cv2.fillPoly(allowed, [np.round((f.pts[L.INNER_MOUTH, :2] - off) * 16).astype(np.int32)], 255,
                 cv2.LINE_AA, shift=4)
    lip = f.pts[L.LOWER_INNER_LIP, :2] - off
    far = np.vstack([lip, lip[::-1] + down * (length + 4 * d)])
    cv2.fillPoly(allowed, [np.round(far * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    yy, xx = np.mgrid[0:y1 - y0, 0:x1 - x0].astype(np.float32)
    along = ((xx + x0 - top[0]) * down[0] + (yy + y0 - top[1]) * down[1]) / length
    side = ((xx + x0 - top[0]) * across[0] + (yy + y0 - top[1]) * across[1]) / max(half0 * 1.9, 1.0)
    fade = np.clip((1.0 - along) / 0.35, 0.0, 1.0)
    alpha = cover.astype(np.float32) / 255.0 * (allowed.astype(np.float32) / 255.0) * fade * (0.93 * amount)
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.6, 0.006 * d))
    col = layer.astype(np.float32)
    # a round, wet look: light from the upper left, darker towards the right edge
    shade = 1.0 - 0.32 * np.clip(side, 0.0, 1.0) ** 2 + 0.1 * np.clip(-side, 0.0, 1.0)
    gloss = np.exp(-((side + 0.42) / 0.11) ** 2) * 0.5
    col = col * shade[..., None] * sc.gain + 255.0 * gloss[..., None]
    roi = out[y0:y1, x0:x1].astype(np.float32)
    a = alpha[..., None]
    out[y0:y1, x0:x1] = np.clip(roi * (1 - a) + col * a, 0, 255).astype(np.uint8)


# --- set off by the expression -------------------------------------------------------------

_noise_tex: np.ndarray | None = None
_fire_lut: np.ndarray | None = None


def _flame_noise() -> np.ndarray:
    """Tileable cloud noise (256 x 256, 0..1)."""
    global _noise_tex
    if _noise_tex is None:
        rng = np.random.default_rng(42)
        out = np.zeros((256, 256), np.float32)
        amp = 1.0
        for n in (4, 8, 16, 32, 64):
            g = rng.random((n, n)).astype(np.float32)
            g = np.tile(g, (3, 3))
            big = cv2.resize(g, (768, 768), interpolation=cv2.INTER_CUBIC)[256:512, 256:512]
            out += big * amp
            amp *= 0.55
        out -= out.min()
        _noise_tex = out / out.max()
    return _noise_tex


def _fire_colors() -> np.ndarray:
    """Heat (0..255) to B, G, R, alpha."""
    global _fire_lut
    if _fire_lut is None:
        x = np.linspace(0, 1, 256, dtype=np.float32)
        stops = [(0.0, (0, 0, 0, 0)), (0.18, (10, 20, 150, 0.35)), (0.4, (20, 80, 240, 0.8)), (0.62, (40, 170, 255, 0.95)),
                 (0.82, (120, 235, 255, 1.0)), (1.0, (235, 255, 255, 1.0))]
        xs = [s[0] for s in stops]
        _fire_lut = np.stack([np.interp(x, xs, [s[1][c] for s in stops]) for c in range(4)], axis=1).astype(np.float32)
    return _fire_lut


def _fire(sc: Scene):
    """Open the mouth and breathe fire."""
    f, t, out = sc.f, sc.t, sc.out
    amount = sc.trigger("fire", f.expr.jaw)
    if amount < 0.04:
        return
    h, w = out.shape[:2]
    d = f.d
    origin = (f.p(L.UPPER_LIP_INNER) + f.p(L.LOWER_LIP_INNER)) / 2
    # out of the mouth: where the face points to, and a little downwards
    turn = f.F[:2] / (float(np.linalg.norm(f.F)) or 1.0)
    along = turn * 2.2 - f.up * 0.55
    along /= float(np.linalg.norm(along)) or 1.0
    across = np.array([-along[1], along[0]], np.float32)
    length = (1.5 + 1.6 * amount) * d
    reach = length * 1.05
    spread = 0.8 * d * (0.7 + 0.5 * amount)
    corners = np.array([origin - across * spread, origin + across * spread,
                        origin + along * reach - across * spread * 1.6, origin + along * reach + across * spread * 1.6])
    x0, y0 = max(0, int(corners[:, 0].min()) - 2), max(0, int(corners[:, 1].min()) - 2)
    x1, y1 = min(w, int(corners[:, 0].max()) + 3), min(h, int(corners[:, 1].max()) + 3)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return
    k = 2 if d > 60 else 1   # flames are soft: compute at half size
    gw, gh = (x1 - x0 + k - 1) // k, (y1 - y0 + k - 1) // k
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    px, py = xx * k + x0 - origin[0], yy * k + y0 - origin[1]
    s = (px * along[0] + py * along[1]) / length
    half = d * (0.1 + 0.68 * np.clip(s, 0, 1) ** 0.75) * (0.7 + 0.5 * amount)
    r = (px * across[0] + py * across[1]) / half
    noise = _flame_noise()
    n1 = cv2.remap(noise, (s * 150 - t * 330) % 256, (r * 34 + t * 37) % 256, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    n2 = cv2.remap(noise, (s * 330 - t * 610 + 90) % 256, (r * 70 - t * 51) % 256, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_WRAP)
    body = 1.2 - 1.1 * np.clip(s, 0, 2) - 1.25 * r * r
    heat = body + (n1 - 0.5) * (0.9 + 1.7 * np.clip(s, 0, 1)) + (n2 - 0.5) * 0.7
    heat *= np.clip(s * 14 + 0.6, 0.0, 1.0)
    heat = np.clip(heat * (0.75 + 0.45 * amount), 0.0, 1.0)
    idx = (heat * 255).astype(np.uint8)
    lut = _fire_colors()
    col = lut[idx]
    if k > 1:
        col = cv2.resize(col, (gw * k, gh * k), interpolation=cv2.INTER_LINEAR)
    col = col[: y1 - y0, : x1 - x0]
    a = col[..., 3:4] * min(1.0, amount * 3)
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi * (1.0 - 0.8 * a) + col[..., :3] * a, 0, 255).astype(np.uint8)
    # the fire lights the face from below
    gx0, gy0 = max(0, int(origin[0] - 1.3 * d)), max(0, int(origin[1] - 1.3 * d))
    gx1, gy1 = min(w, int(origin[0] + 1.3 * d)), min(h, int(origin[1] + 1.3 * d))
    if gx1 - gx0 > 4 and gy1 - gy0 > 4:
        yy, xx = np.mgrid[gy0:gy1, gx0:gx1].astype(np.float32)
        fall = np.exp(-(((xx - origin[0]) ** 2 + (yy - origin[1]) ** 2) / (0.55 * d) ** 2))
        flick = 0.7 + 0.3 * math.sin(t * 23.0) * math.sin(t * 7.3)
        glow = fall[..., None] * np.array([10.0, 70.0, 150.0], np.float32) * (amount * flick)
        roi = out[gy0:gy1, gx0:gx1].astype(np.float32)
        out[gy0:gy1, gx0:gx1] = np.clip(roi + glow * (0.35 + roi / 255.0), 0, 255).astype(np.uint8)


def _laser(sc: Scene):
    """Raise the eyebrows and the eyes shoot laser beams."""
    f, t, out = sc.f, sc.t, sc.out
    amount = sc.trigger("laser", max(f.expr.brows, 0.0), rise=0.6, fall=0.2)
    if amount < 0.04:
        return
    h, w = out.shape[:2]
    k = max(1, int(round(max(w, h) / 480)))  # light is soft: draw small, blur, scale up
    sw, sh = max(2, w // k), max(2, h // k)
    core = np.zeros((sh, sw), np.float32)
    turn = f.F[:2] / (float(np.linalg.norm(f.F)) or 1.0)
    side = float(np.linalg.norm(turn))
    aim = float(np.clip((side - 0.12) / 0.25, 0.0, 1.0))  # 0: looking into the camera, 1: turned away
    flick = 0.85 + 0.15 * math.sin(t * 41.0)
    eye_r = max(1.5, 0.075 * f.d / k)
    for eye, sgn in ((f.eye_a, -1.0), (f.eye_b, 1.0)):
        c = eye / k
        if aim > 0:
            direction = turn / max(side, 1e-3)
            end = c + direction * (w + h) / k
            cv2.line(core, (int(c[0]), int(c[1])), (int(end[0]), int(end[1])), float(aim), max(1, int(eye_r * 1.3)), cv2.LINE_AA)
        # the classic glare: a streak across the eye
        streak = (1.0 - 0.6 * aim) * f.d / k
        for vec, ln, th in ((f.right, 1.7, 0.45), (f.up, 0.55, 0.3)):
            a, b = c - vec * streak * ln, c + vec * streak * ln
            cv2.line(core, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 0.8, max(1, int(eye_r * th)), cv2.LINE_AA)
        cv2.circle(core, (int(c[0]), int(c[1])), int(eye_r * 1.25) + 1, 1.0, -1, cv2.LINE_AA)
    core *= amount * flick
    halo = cv2.GaussianBlur(core, (0, 0), eye_r * 2.2) * 1.5 + cv2.GaussianBlur(core, (0, 0), eye_r * 6.0) * 1.2
    hot = cv2.GaussianBlur(core, (0, 0), max(0.6, eye_r * 0.35))
    light = cv2.merge([cv2.convertScaleAbs(hot, alpha=225) , cv2.convertScaleAbs(hot, alpha=225),
                       cv2.convertScaleAbs(hot * 255 + halo * 235)])
    light[..., 0] = cv2.add(light[..., 0], cv2.convertScaleAbs(halo, alpha=40))
    light[..., 1] = cv2.add(light[..., 1], cv2.convertScaleAbs(halo, alpha=24))
    cv2.add(out, cv2.resize(light, (w, h), interpolation=cv2.INTER_LINEAR), dst=out)


def draw_puff(p: QPainter, w, h):
    rng = np.random.default_rng(6)
    p.setPen(Qt.NoPen)
    for _ in range(9):
        cx, cy = w / 2 + rng.normal(0, w * 0.13), h / 2 + rng.normal(0, h * 0.11)
        r = w * rng.uniform(0.17, 0.27)
        p.setBrush(_rad(cx, cy, r, [(0, _rgba(255, 255, 255, 150)), (0.6, _rgba(244, 246, 250, 90)),
                                    (1, _rgba(235, 238, 245, 0))], cx - r * 0.2, cy - r * 0.3))
        p.drawEllipse(QPointF(cx, cy), r, r)


PUFF = Art(draw_puff, (300, 300), (150, 150))
_ALL_ART.append(PUFF)


def _steam(sc: Scene):
    """Frown, and steam shoots out of the ears while the head turns red."""
    f, t, out = sc.f, sc.t, sc.out
    amount = sc.trigger("steam", f.expr.frown, rise=0.4, fall=0.08)
    if amount < 0.04:
        return
    h, w = out.shape[:2]
    # a red head
    x0, y0, x1, y1 = (int(np.clip(v, 0, lim)) for v, lim in zip(f.bbox(0.15), (w, h, w, h)))
    if x1 - x0 > 4 and y1 - y0 > 4:
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        pts = f.pts[L.FACE_OVAL, :2] - np.array([x0, y0], np.float32)
        cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.1 * f.d)).astype(np.float32) / 255.0 * (0.42 * amount)
        roi = out[y0:y1, x0:x1].astype(np.float32)
        red = roi * np.array([0.55, 0.55, 1.12], np.float32) + np.array([0.0, 0.0, 26.0], np.float32)
        out[y0:y1, x0:x1] = np.clip(roi + (red - roi) * m[..., None], 0, 255).astype(np.uint8)
    n = 8
    for side, ear in ((-1.0, L.EAR_A), (1.0, L.EAR_B)):
        o = f.p3(ear)
        for i in range(n):
            p = (t * 1.1 + i / n + _hash(i, 11) * 0.2) % 1.0
            u = side * (0.12 + 1.15 * p ** 0.8) + 0.05 * math.sin(p * 11 + i)
            v = 0.1 + 0.25 * p + 0.75 * p * p
            size = 0.3 + 0.75 * p
            opacity = min(1.0, p / 0.08) * (1.0 - p) ** 1.1 * amount * 1.25
            sc.draw(PUFF, f.local(o, u, v, -0.1), size, roll=side * p * 2.0 + i, opacity=opacity)


@dataclass
class Sticker:
    key: str
    name: str
    icon: str
    fn: Callable  # (Scene) -> None
    animated: bool = False


STICKERS: list[Sticker] = [
    Sticker("sunglasses", "Sunglasses", "🕶️", _sunglasses),
    Sticker("nerd", "Nerd glasses", "🤓", _nerd),
    Sticker("moustache", "Moustache", "🥸", _moustache),
    Sticker("clown", "Clown nose", "🤡", _clown),
    Sticker("crown", "Crown", "👑", _crown),
    Sticker("partyhat", "Party hat", "🥳", _party_hat),
    Sticker("devil", "Little devil", "😈", _devil),
    Sticker("hearts", "In love", "😍", _hearts, animated=True),
    Sticker("rainbow", "Rainbow puke", "🌈", _rainbow, animated=True),
    Sticker("fire", "Fire breath", "🔥", _fire, animated=True),
    Sticker("laser", "Laser eyes", "⚡", _laser, animated=True),
    Sticker("steam", "Steaming mad", "😤", _steam, animated=True),
]
STICKER_BY_KEY = {s.key: s for s in STICKERS}


def prepare_all():
    """Paint all artwork once (call from the GUI thread at start-up)."""
    for art in _ALL_ART:
        art.ensure()


def apply_stickers(frame: np.ndarray, faces: list[Face], keys, t: float,
                   base_faces: list[Face] | None = None, ctx=None) -> np.ndarray:
    if not keys or not faces:
        return frame
    out = frame.copy()
    for i, f in enumerate(faces):
        if f.d < 6:
            continue
        sc = Scene(out, f, t, base_faces[i] if base_faces and i < len(base_faces) else None, ctx, i)
        for key in keys:
            s = STICKER_BY_KEY.get(key)
            if s:
                s.fn(sc)
    return out
