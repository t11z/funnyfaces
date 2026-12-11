"""Masks: animals and face paint that sit on the skin and play along.

A mask has up to two parts.  The paint is artwork in the texture space of the face mesh (mesh.py), so
it stretches with every expression and takes the light of the scene.  The props (ears, noses, a tongue)
are placed in the 3D frame of the head like the accessories and are animated by time and by the
expression: ears perk up with the brows, the tongue comes out of the open mouth, frog eyes blink
with the wearer.  All artwork is painted in code."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QTransform

from . import landmarks as L
from .mesh import TEX, Texture, paint_face, ref_points
from .stickers import (CAT_EAR_A, CAT_EAR_B, CLOWN_NOSE, WHISKERS, Art, Scene, Shadow, _canvas, _hash, _lin,
                       _mirror_path, _pen, _rad, _rgba, _sphere)

CX = TEX / 2  # the face is symmetric around this column of the texture space


# --- painting in texture space -----------------------------------------------------------

def _layer(draw: Callable[[QPainter], None], blur: float = 0.0) -> np.ndarray:
    img = _canvas(TEX, TEX, lambda p, w, h: draw(p))
    return cv2.GaussianBlur(img, (0, 0), blur) if blur > 0 else img


def _over(base: np.ndarray, top: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    t = top.astype(np.float32) * opacity
    out = base.astype(np.float32) * (1.0 - t[..., 3:4] / 255.0) + t
    return np.clip(out, 0, 255).astype(np.uint8)


def _both(path: QPainterPath) -> QPainterPath:
    """The path together with its mirror image on the other half of the face."""
    out = QPainterPath(path)
    out.addPath(_mirror_path(path, CX))
    return out


def _ell(cx, cy, rx, ry, rot=0.0) -> QPainterPath:
    path = QPainterPath()
    path.addEllipse(QPointF(0, 0), rx, ry)
    t = QTransform()
    t.translate(cx, cy)
    t.rotate(rot)
    return t.map(path)


def _smooth(points, closed=True) -> QPainterPath:
    """Smooth curve through the points."""
    pts = [QPointF(*p) for p in points]
    path = QPainterPath()
    n = len(pts)
    if closed:
        mid = lambda a, b: QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)  # noqa: E731
        path.moveTo(mid(pts[-1], pts[0]))
        for i in range(n):
            path.quadTo(pts[i], mid(pts[i], pts[(i + 1) % n]))
        path.closeSubpath()
    else:
        path.moveTo(pts[0])
        for i in range(1, n - 1):
            end = pts[i + 1] if i == n - 2 else QPointF((pts[i].x() + pts[i + 1].x()) / 2,
                                                        (pts[i].y() + pts[i + 1].y()) / 2)
            path.quadTo(pts[i], end)
        if n == 2:
            path.lineTo(pts[1])
    return path


def _ring(idx, gx=1.0, gy=1.0, dx=0.0, dy=0.0) -> QPainterPath:
    """Outline through landmarks, grown around its centre."""
    pts = ref_points()[idx]
    c = pts.mean(axis=0)
    return _smooth((pts - c) * np.array([gx, gy], np.float32) + c + np.array([dx, dy], np.float32))


def _stripe(a, b, width, bend=0.0) -> QPainterPath:
    """Tapered stripe from a to b (pointed at both ends), bent sideways by `bend`."""
    ax, ay = a
    bx, by = b
    mx, my = (ax + bx) / 2, (ay + by) / 2
    length = math.hypot(bx - ax, by - ay) or 1.0
    nx, ny = -(by - ay) / length, (bx - ax) / length
    path = QPainterPath()
    path.moveTo(ax, ay)
    path.quadTo(mx + nx * (bend + width), my + ny * (bend + width), bx, by)
    path.quadTo(mx + nx * (bend - width), my + ny * (bend - width), ax, ay)
    return path


def _fill(p: QPainter, path: QPainterPath, brush):
    p.setPen(Qt.NoPen)
    p.setBrush(brush)
    p.drawPath(path)


def _oval_mask(grow: float = 1.0, blur: float = 22.0, top: float = 1.0) -> np.ndarray:
    """Soft mask of the face in texture space (float32, 0..1); the paint fades out towards the edge."""
    pts = ref_points()[L.FACE_OVAL]
    c = pts.mean(axis=0)
    pts = c + (pts - c) * grow
    m = np.zeros((TEX, TEX), np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255, cv2.LINE_AA)
    k = int(blur * 1.2) | 1
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.GaussianBlur(m, (0, 0), blur).astype(np.float32) / 255.0
    if top > 0.0:  # softer towards the hairline
        ramp = np.clip((np.arange(TEX, dtype=np.float32) - 56.0) / 110.0, 0.0, 1.0)
        ramp = (ramp * ramp * (3.0 - 2.0 * ramp)) ** top
        m *= ramp[:, None]
    return m


def _fur(img: np.ndarray, seed: int, n: int = 14000, length=(9, 22), jitter: float = 0.09,
         strength: float = 0.8) -> np.ndarray:
    """Covers the painted areas with short hairs that take the colour below them, so coats get
    structure and markings get soft, hairy edges."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(img[..., 3] > 200)
    if len(xs) == 0:
        return img
    pick = rng.integers(0, len(xs), n)
    x, y = xs[pick].astype(np.float32), ys[pick].astype(np.float32)
    # hair grows away from the nose, a little downwards
    vx, vy = x - CX, y - 470.0
    norm = np.hypot(vx, vy) + 1e-3
    ang = np.arctan2(vy / norm + 0.25, vx / norm) + rng.normal(0, 0.2, n)
    ln = rng.uniform(length[0], length[1], n)
    x2, y2 = x + np.cos(ang) * ln, y + np.sin(ang) * ln
    gain = 1.0 + rng.normal(0, jitter, n)
    col = img[ys[pick], xs[pick], :3].astype(np.float32) * gain[:, None]
    col = np.clip(col, 0, 255)
    out = img.copy()
    p1 = np.round(np.stack([x, y], 1) * 4).astype(np.int32)
    p2 = np.round(np.stack([x2, y2], 1) * 4).astype(np.int32)
    width = rng.integers(1, 3, n)
    for i in range(n):
        c = col[i]
        cv2.line(out, (int(p1[i, 0]), int(p1[i, 1])), (int(p2[i, 0]), int(p2[i, 1])),
                 (float(c[0]), float(c[1]), float(c[2]), 255.0), int(width[i]), cv2.LINE_AA, 2)
    return cv2.addWeighted(out, strength, img, 1.0 - strength, 0.0) if strength < 1.0 else out


def _finish(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.clip(img.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def _nose_pad(p: QPainter, cy=548.0, w=74.0, h=50.0, dark="#1c1210", mid="#4a3430", line=True, to=668.0):
    """Animal nose on the tip of the human nose, with the line down to the lip."""
    path = QPainterPath()
    path.moveTo(CX - w, cy - h * 0.55)
    path.cubicTo(CX - w * 0.5, cy - h * 1.0, CX + w * 0.5, cy - h * 1.0, CX + w, cy - h * 0.55)
    path.cubicTo(CX + w * 1.05, cy + h * 0.2, CX + w * 0.35, cy + h * 0.9, CX, cy + h)
    path.cubicTo(CX - w * 0.35, cy + h * 0.9, CX - w * 1.05, cy + h * 0.2, CX - w, cy - h * 0.55)
    _fill(p, path, _rad(CX, cy - h * 0.2, w * 1.3, [(0, mid), (0.75, dark), (1, dark)], CX - w * 0.2, cy - h * 0.7))
    _fill(p, _ell(CX - w * 0.2, cy - h * 0.55, w * 0.42, h * 0.16, -8), _rgba(255, 255, 255, 70))
    if line:
        p.setPen(_pen(QColor(dark), 9))
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(CX, cy + h * 0.9), QPointF(CX, to))


def _mouth_line(p: QPainter, color="#1c1210", width=9.0, reach=1.0):
    """Animal mouth: the upper lip line, curling up at the corners."""
    r = ref_points()
    pts = [r[i] for i in (61, 40, 37, 0, 267, 270, 291)]
    path = _smooth([(x, y) for x, y in pts], closed=False)
    p.setPen(_pen(QColor(color), width))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    if reach > 1.0:
        for side in (-1, 1):
            x, y = r[61] if side < 0 else r[291]
            p.drawPath(_smooth([(x, y), (x + side * 30 * reach, y + 4), (x + side * 62 * reach, y - 34 * reach)],
                               closed=False))


def _dots(p: QPainter, color, rows=((560, 640), (585, 668), (548, 690)), xs=(76, 118, 160), r=7.0):
    """Whisker dots on both sides of the muzzle."""
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    for j, (y0, y1) in enumerate(rows):
        for i, dx in enumerate(xs[: 3 - (j == 2)]):
            y = y0 + (y1 - y0) * 0.5 + (i - 1) * 10 + j * 3
            for side in (-1, 1):
                p.drawEllipse(QPointF(CX + side * (dx + j * 8), y - 20 + j * 22), r, r)


# --- the paints --------------------------------------------------------------------------

def _paint_tiger() -> np.ndarray:
    def base(p: QPainter):
        p.fillRect(0, 0, TEX, TEX, _rad(CX, 470, 620, [(0, "#f0902a"), (0.55, "#e27a16"), (1, "#b9550a")]))

    def white(p: QPainter):
        w = QColor("#fff8ec")
        _fill(p, _ell(CX, 700, 215, 150), w)                                    # muzzle
        _fill(p, _ell(CX, 900, 170, 110), w)                                    # chin
        _fill(p, _both(_ell(322, 432, 84, 34, 10)), w)                          # below the eyes
        _fill(p, _both(_ell(170, 690, 80, 170, 12)), w)                         # cheek ruff

    def stripes(p: QPainter):
        k = QColor("#17100c")
        s = QPainterPath()
        for a, b, w, bend in (((512, 60), (512, 215), 20, 0), ((455, 70), (478, 190), 13, -8),
                              ((398, 82), (440, 170), 13, -10), ((330, 100), (392, 168), 12, -12)):
            s.addPath(_stripe(a, b, w, bend))
        for y, x1, w in ((292, 262, 14), (368, 232, 13), (462, 300, 18), (548, 338, 20), (636, 318, 18),
                         (726, 336, 16), (808, 372, 13)):
            x0 = 112 + abs(y - 480) * 0.22
            s.addPath(_stripe((x0, y - 26), (x1, y + 26), w, 14))
        s.addPath(_stripe((270, 196), (420, 176), 9, -16))                        # brow mark
        s.addPath(_stripe((250, 332), (196, 300), 10, 6))                         # eye corner
        s.setFillRule(Qt.WindingFill)
        _fill(p, _both(s), k)
        _fill(p, _stripe((512, 60), (512, 215), 20, 0), k)

    def nose(p: QPainter):
        _nose_pad(p, 548, 78, 50, "#2a1512", "#b0615a")
        _mouth_line(p, "#1c1210", 9, 1.25)
        _dots(p, "#2a1a14")

    img = _layer(base)
    img = _over(img, _layer(white, 20))
    img = _over(img, _layer(stripes, 2.5))
    img = _fur(img, 7)
    img = _over(img, _layer(nose, 1.2))
    return _finish(img, _oval_mask(1.0, 20, 1.6))



def _paint_panda() -> np.ndarray:
    def base(p: QPainter):
        p.fillRect(0, 0, TEX, TEX, _rad(CX, 480, 640, [(0, "#fbf9f4"), (0.6, "#efebe2"), (1, "#cfc9bd")]))

    def patches(p: QPainter):
        _fill(p, _both(_ell(332, 368, 98, 132, 22)), QColor("#16130f"))

    def nose(p: QPainter):
        _nose_pad(p, 546, 62, 42, "#14100e", "#4d4340")
        _mouth_line(p, "#14100e", 8, 1.1)

    img = _over(_layer(base), _layer(patches, 5))
    img = _fur(img, 11, jitter=0.07)
    img = _over(img, _layer(nose, 1.2))
    return _finish(img, _oval_mask(1.0, 20, 1.6))


def _paint_dog() -> np.ndarray:
    def base(p: QPainter):
        p.fillRect(0, 0, TEX, TEX, _rad(CX, 470, 640, [(0, "#d39a5a"), (0.6, "#c1854a"), (1, "#935f30")]))

    def marks(p: QPainter):
        cream = QColor("#f7ead2")
        _fill(p, _ell(CX, 705, 215, 160), cream)
        _fill(p, _ell(CX, 910, 160, 110), cream)
        _fill(p, _ell(CX, 300, 58, 330), cream)                      # blaze up the forehead
        _fill(p, _ell(694, 338, 128, 120, -10), QColor("#6b4322"))   # patch around one eye

    def nose(p: QPainter):
        _fill(p, _ell(CX, 548, 70, 46), QColor("#1a1211"))
        p.setPen(_pen(QColor("#1a1211"), 9))
        p.drawLine(QPointF(CX, 580), QPointF(CX, 668))
        _mouth_line(p, "#1a1211", 9, 1.2)
        _dots(p, "#5a3a22")

    img = _over(_layer(base), _layer(marks, 16))
    img = _fur(img, 21, length=(10, 26))
    img = _over(img, _layer(nose, 1.2))
    return _finish(img, _oval_mask(1.0, 20, 1.6))


def _paint_bunny() -> np.ndarray:
    def base(p: QPainter):
        p.fillRect(0, 0, TEX, TEX, _rad(CX, 520, 640, [(0, "#f6f3ef"), (0.55, "#e6e0d9"), (1, "#b7aea4")]))

    def marks(p: QPainter):
        _fill(p, _both(_ell(418, 668, 112, 86)), QColor("#ffffff"))  # whisker pads
        _fill(p, _ell(CX, 900, 150, 100), QColor("#ffffff"))
        _fill(p, _both(_ell(350, 346, 118, 84)), _rgba(255, 214, 220, 120))

    def nose(p: QPainter):
        path = QPainterPath()
        path.moveTo(CX - 46, 524)
        path.cubicTo(CX - 20, 508, CX + 20, 508, CX + 46, 524)
        path.cubicTo(CX + 30, 560, CX + 10, 574, CX, 578)
        path.cubicTo(CX - 10, 574, CX - 30, 560, CX - 46, 524)
        _fill(p, path, _lin(0, 510, 0, 580, [(0, "#f7a9b6"), (1, "#d9697d")]))
        p.setPen(_pen(QColor("#8d4a55"), 7))
        p.drawLine(QPointF(CX, 578), QPointF(CX, 668))
        _mouth_line(p, "#8d4a55", 7, 1.0)
        _dots(p, "#9a8f86", r=5.5)

    img = _over(_layer(base), _layer(marks, 18))
    img = _fur(img, 31, jitter=0.06)
    img = _over(img, _layer(nose, 1.2))
    return _finish(img, _oval_mask(1.0, 20, 1.6))


def _paint_cat() -> np.ndarray:
    def base(p: QPainter):
        p.fillRect(0, 0, TEX, TEX, _rad(CX, 470, 640, [(0, "#b3b1b4"), (0.6, "#9a989d"), (1, "#6f6d74")]))

    def white(p: QPainter):
        w = QColor("#fbfaf8")
        _fill(p, _ell(CX, 700, 200, 140), w)
        _fill(p, _ell(CX, 905, 160, 105), w)
        _fill(p, _ell(CX, 400, 42, 190), w)

    def stripes(p: QPainter):
        k = QColor("#35333a")
        s = QPainterPath()
        for a, b, w, bend in (((470, 62), (486, 200), 11, -6), ((420, 74), (452, 186), 11, -8),
                              ((356, 92), (410, 172), 10, -10)):
            s.addPath(_stripe(a, b, w, bend))
        for y, x1, w in ((320, 250, 11), (455, 290, 14), (545, 320, 15), (640, 300, 13), (730, 330, 11)):
            x0 = 112 + abs(y - 480) * 0.22
            s.addPath(_stripe((x0, y - 22), (x1, y + 22), w, 12))
        s.addPath(_stripe((258, 330), (190, 296), 9, 6))
        s.setFillRule(Qt.WindingFill)
        _fill(p, _both(s), k)
        _fill(p, _stripe((512, 58), (512, 196), 13, 0), k)

    def nose(p: QPainter):
        _nose_pad(p, 548, 50, 36, "#b0566a", "#f3a3b2", to=668)
        _mouth_line(p, "#4a3238", 7, 1.15)
        _dots(p, "#55525a", r=5.5)

    img = _over(_over(_layer(base), _layer(white, 18)), _layer(stripes, 2.5))
    img = _fur(img, 41)
    img = _over(img, _layer(nose, 1.2))
    return _finish(img, _oval_mask(1.0, 20, 1.6))


def _paint_frog() -> np.ndarray:
    def base(p: QPainter):
        p.fillRect(0, 0, TEX, TEX, _rad(CX, 420, 660, [(0, "#74c53a"), (0.6, "#58a82b"), (1, "#357d1d")]))

    def belly(p: QPainter):
        _fill(p, _ell(CX, 930, 330, 215), QColor("#e4efa0"))

    def spots(p: QPainter):
        rng = np.random.default_rng(5)
        s = QPainterPath()
        for x, y, r in ((300, 150, 34), (400, 110, 22), (250, 250, 20), (180, 420, 28), (230, 520, 18),
                        (300, 610, 24), (470, 190, 16), (150, 600, 20)):
            s.addPath(_ell(x, y, r, r * rng.uniform(0.7, 1.0), rng.uniform(0, 180)))
        s.setFillRule(Qt.WindingFill)
        _fill(p, _both(s), _rgba(38, 96, 24, 210))

    def detail(p: QPainter):
        _fill(p, _both(_ell(474, 540, 13, 9, 25)), QColor("#1f3d12"))        # nostrils
        _mouth_line(p, "#1f3d12", 10, 2.3)

    img = _over(_layer(base), _layer(belly, 40))
    img = _over(img, _layer(spots, 4))
    img = _over(img, _layer(detail, 1.5))
    return _finish(img, _oval_mask(1.0, 20, 1.6))


def _paint_skull() -> np.ndarray:
    pink, teal, orange, ink = "#e6337a", "#12b0aa", "#f59c1a", "#15131a"

    def base(p: QPainter):
        p.fillRect(0, 0, TEX, TEX, _rad(CX, 470, 640, [(0, "#fbf8f0"), (0.7, "#f1ece0"), (1, "#d7d0c0")]))

    def art(p: QPainter):
        # eye sockets with a ring of petals
        for cx in (350, 674):
            for i in range(14):
                a = i / 14 * 2 * math.pi
                col = (pink, teal, orange)[i % 3]
                p.setPen(_pen(QColor(ink), 3))
                p.setBrush(QColor(col))
                p.drawEllipse(QPointF(cx + math.cos(a) * 138, 344 + math.sin(a) * 124), 27, 27)
            _fill(p, _ell(cx, 344, 122, 108), QColor(ink))
        # nose: an upside-down heart
        nose = QPainterPath()
        nose.moveTo(CX, 470)
        nose.cubicTo(CX + 26, 500, CX + 66, 540, CX + 44, 572)
        nose.cubicTo(CX + 28, 592, CX + 6, 584, CX, 562)
        nose.cubicTo(CX - 6, 584, CX - 28, 592, CX - 44, 572)
        nose.cubicTo(CX - 66, 540, CX - 26, 500, CX, 470)
        _fill(p, nose, QColor(ink))
        # stitched mouth, far out onto the cheeks
        r = ref_points()
        line = [(232, 640), (300, 690)] + [tuple(r[i]) for i in (61, 78, 13, 308, 291)] + [(724, 690), (792, 640)]
        p.setPen(_pen(QColor(ink), 8))
        p.setBrush(Qt.NoBrush)
        path = _smooth(line, closed=False)
        p.drawPath(path)
        for i in range(1, 16):
            q = path.pointAtPercent(i / 16)
            half = 30 - abs(i - 8) * 1.6
            p.drawLine(QPointF(q.x(), q.y() - half), QPointF(q.x(), q.y() + half))
        # flower on the forehead
        for i in range(8):
            a = i / 8 * 2 * math.pi
            petal = _ell(CX + math.cos(a) * 44, 178 + math.sin(a) * 44, 28, 14, math.degrees(a))
            p.setPen(_pen(QColor(ink), 3))
            p.setBrush(QColor((pink, orange)[i % 2]))
            p.drawPath(petal)
        p.setBrush(QColor(teal))
        p.drawEllipse(QPointF(CX, 178), 19, 19)
        # brows of dots, curls on the cheeks, ornaments on the chin
        p.setPen(Qt.NoPen)
        for side in (-1, 1):
            for i in range(7):
                a = math.radians(205 + i * 22) if side < 0 else math.radians(-25 - i * 22)
                p.setBrush(QColor((teal, pink)[i % 2]))
                p.drawEllipse(QPointF(CX + side * 162 + math.cos(a) * 190 * 0.98, 344 + math.sin(a) * 176), 9, 9)
        p.setBrush(Qt.NoBrush)
        curl = QPainterPath()
        curl.moveTo(238, 560)
        curl.cubicTo(180, 560, 170, 640, 226, 646)
        curl.cubicTo(262, 648, 270, 606, 240, 602)
        curl.cubicTo(222, 600, 218, 620, 232, 624)
        p.setPen(_pen(QColor(teal), 8))
        p.drawPath(_both(curl))
        p.setPen(_pen(QColor(pink), 7))
        p.drawPath(_both(_smooth([(300, 790), (340, 850), (410, 880)], closed=False)))
        p.setPen(_pen(QColor(ink), 3))
        for x, y, col in ((CX, 850, orange), (CX - 50, 884, teal), (CX + 50, 884, teal), (CX, 920, pink)):
            p.setBrush(QColor(col))
            p.drawEllipse(QPointF(x, y), 15, 15)
        for x in (CX - 150, CX + 150):
            p.setBrush(QColor(orange))
            p.drawPath(_ell(x, 245, 16, 30, 45 if x < CX else -45))

    img = _over(_layer(base), _layer(art, 1.0))
    return _finish(img, _oval_mask(1.0, 18, 1.4))


def _paint_zombie() -> np.ndarray:
    rng = np.random.default_rng(13)

    def base(p: QPainter):
        p.fillRect(0, 0, TEX, TEX, _rad(CX, 470, 640, [(0, _rgba(158, 178, 150, 232)), (1, _rgba(112, 136, 112, 240))]))

    def mottle(p: QPainter):
        for _ in range(46):
            x, y = rng.uniform(120, 900), rng.uniform(60, 960)
            col = _rgba(86, 110, 92, 90) if rng.random() < 0.6 else _rgba(196, 208, 170, 80)
            _fill(p, _ell(x, y, rng.uniform(24, 70), rng.uniform(18, 50), rng.uniform(0, 180)), col)

    def hollows(p: QPainter):
        _fill(p, _both(_ell(350, 350, 128, 104)), _rgba(52, 26, 50, 215))
        _fill(p, _both(_ell(268, 640, 62, 150, 24)), _rgba(50, 66, 56, 150))
        _fill(p, _ring(L.LIPS, 1.02, 1.05), _rgba(74, 50, 72, 230))

    def veins(p: QPainter):
        def branch(x, y, ang, length, width, depth):
            pts = [(x, y)]
            for _ in range(int(length / 16)):
                ang += rng.normal(0, 0.3)
                x, y = x + math.cos(ang) * 16, y + math.sin(ang) * 16
                pts.append((x, y))
            p.setPen(_pen(_rgba(70, 38, 84, 170), width))
            p.drawPath(_smooth(pts, closed=False) if len(pts) > 2 else QPainterPath())
            if depth > 0:
                for sgn in (-1, 1):
                    if rng.random() < 0.8:
                        i = int(rng.integers(1, len(pts)))
                        branch(*pts[i], ang + sgn * rng.uniform(0.4, 0.9), length * 0.6, width * 0.65, depth - 1)

        p.setBrush(Qt.NoBrush)
        for x, y, ang in ((130, 330, 0.3), (160, 250, 0.9), (890, 300, 2.9), (860, 520, 3.4), (420, 80, 1.4)):
            branch(x, y, ang, 150, 5.0, 2)

    def wounds(p: QPainter):
        # scar with stitches across one cheek
        a, b = (610, 470), (800, 640)
        p.setPen(_pen(QColor("#f0b4a8"), 13))
        p.drawLine(QPointF(*a), QPointF(*b))
        p.setPen(_pen(QColor("#6a1018"), 7))
        p.drawLine(QPointF(*a), QPointF(*b))
        p.setPen(_pen(QColor("#18161a"), 4))
        for i in range(1, 8):
            x, y = a[0] + (b[0] - a[0]) * i / 8, a[1] + (b[1] - a[1]) * i / 8
            p.drawLine(QPointF(x + 17, y - 19), QPointF(x - 17, y + 19))
        # a gash on the forehead
        gash = _smooth([(300, 150), (350, 132), (420, 150), (396, 178), (340, 172)])
        _fill(p, gash, QColor("#4d0b12"))
        p.setPen(_pen(QColor("#a23a3a"), 5))
        p.setBrush(Qt.NoBrush)
        p.drawPath(gash)
        # blood from the corner of the mouth
        drip = QPainterPath()
        drip.moveTo(384, 700)
        drip.cubicTo(372, 760, 384, 820, 372, 880)
        drip.cubicTo(366, 910, 402, 912, 398, 880)
        drip.cubicTo(392, 820, 410, 760, 404, 702)
        _fill(p, drip, _lin(0, 700, 0, 900, [(0, "#8d0f18"), (1, "#5c0a10")]))
        p.setPen(_pen(_rgba(255, 190, 190, 120), 4))
        p.drawLine(QPointF(388, 730), QPointF(384, 840))

    img = _over(_layer(base), _layer(mottle, 14))
    img = _over(img, _layer(hollows, 20))
    img = _over(img, _layer(veins, 1.4))
    img = _over(img, _layer(wounds, 1.2))
    return _finish(img, _oval_mask(1.0, 20, 1.5))


def _paint_clown() -> np.ndarray:
    def base(p: QPainter):
        p.fillRect(0, 0, TEX, TEX, _rad(CX, 470, 640, [(0, "#fdfcf9"), (0.7, "#f4f1ea"), (1, "#dcd6ca")]))

    def soft(p: QPainter):
        _fill(p, _both(_ell(262, 590, 64, 60)), _rgba(255, 86, 120, 215))

    def art(p: QPainter):
        ink = QColor("#17151b")
        for cx in (350, 674):
            d = QPainterPath()
            d.moveTo(cx, 176)
            d.quadTo(cx + 30, 300, cx + 70, 346)
            d.quadTo(cx + 30, 392, cx, 516)
            d.quadTo(cx - 30, 392, cx - 70, 346)
            d.quadTo(cx - 30, 300, cx, 176)
            p.setPen(_pen(ink, 5))
            p.setBrush(_lin(0, 176, 0, 516, [(0, "#3aa0ff"), (1, "#1563c9")]))
            p.drawPath(d)
        p.setBrush(Qt.NoBrush)
        p.setPen(_pen(ink, 9))
        p.drawPath(_both(_smooth([(262, 150), (340, 96), (430, 136)], closed=False)))
        smile = QPainterPath()
        smile.moveTo(268, 630)
        smile.cubicTo(330, 650, 430, 640, CX, 668)
        smile.cubicTo(594, 640, 694, 650, 756, 630)
        smile.cubicTo(740, 790, 610, 850, CX, 850)
        smile.cubicTo(414, 850, 284, 790, 268, 630)
        p.setPen(_pen(ink, 7))
        p.setBrush(_lin(0, 630, 0, 850, [(0, "#f0303a"), (1, "#c5121f")]))
        p.drawPath(smile)

    img = _over(_over(_layer(base), _layer(soft, 12)), _layer(art, 1.0))
    return _finish(img, _oval_mask(1.0, 18, 1.4))


TIGER, PANDA, DOG, BUNNY = Texture(_paint_tiger), Texture(_paint_panda), Texture(_paint_dog), Texture(_paint_bunny)
CAT, FROG, SKULL, ZOMBIE, CLOWN = (Texture(_paint_cat), Texture(_paint_frog), Texture(_paint_skull),
                                   Texture(_paint_zombie), Texture(_paint_clown))


# --- props -------------------------------------------------------------------------------

def _fuzz(p: QPainter, path: QPainterPath, color: QColor, n: int, length: float, width: float, seed: int):
    """Short hairs along the outline of a shape, pointing outwards."""
    rng = np.random.default_rng(seed)
    c = path.boundingRect().center()
    for u in rng.uniform(0, 1, n):
        q = path.pointAtPercent(float(u))
        vx, vy = q.x() - c.x(), q.y() - c.y()
        norm = math.hypot(vx, vy) or 1.0
        a = math.atan2(vy, vx) + rng.normal(0, 0.35)
        ln = length * rng.uniform(0.5, 1.0)
        col = QColor(color).lighter(int(rng.uniform(92, 118)))
        p.setPen(_pen(col, width))
        start = QPointF(q.x() - vx / norm * length * 0.5, q.y() - vy / norm * length * 0.5)
        p.drawLine(start, QPointF(q.x() + math.cos(a) * ln, q.y() + math.sin(a) * ln))


def draw_round_ear(outer: str, rim: str, inner: str):
    def draw(p: QPainter, w, h):
        cx, cy, r = w / 2, h * 0.5, w * 0.4
        body = _ell(cx, cy, r, r * 0.96)
        _fill(p, body, _rad(cx, cy, r * 1.1, [(0, outer), (0.72, outer), (1, rim)], cx - r * 0.25, cy - r * 0.45))
        _fuzz(p, body, QColor(rim if rim != outer else outer), 520, r * 0.07, w * 0.012, 3)
        hollow = _ell(cx, cy + r * 0.16, r * 0.6, r * 0.58)
        _fill(p, hollow, _rad(cx, cy + r * 0.3, r * 0.75, [(0, QColor(inner).darker(135)), (0.6, inner), (1, inner)]))
        _fuzz(p, hollow, QColor(inner), 260, r * 0.1, w * 0.012, 4)
    return draw


def draw_dog_ear(p: QPainter, w, h):
    path = QPainterPath()
    path.moveTo(w * 0.3, h * 0.04)
    path.cubicTo(w * 0.75, -h * 0.02, w * 1.0, h * 0.2, w * 0.93, h * 0.55)
    path.cubicTo(w * 0.88, h * 0.82, w * 0.62, h * 1.0, w * 0.42, h * 0.96)
    path.cubicTo(w * 0.12, h * 0.9, 0.02 * w, h * 0.55, w * 0.08, h * 0.25)
    path.cubicTo(w * 0.1, h * 0.12, w * 0.18, h * 0.06, w * 0.3, h * 0.04)
    _fill(p, path, _lin(0, 0, w, h, [(0, "#8a5a30"), (0.5, "#6f4424"), (1, "#4c2c15")]))
    _fuzz(p, path, QColor("#6f4424"), 420, w * 0.07, w * 0.012, 8)
    p.setClipPath(path)
    _fill(p, _ell(w * 0.36, h * 0.3, w * 0.2, h * 0.34, 14), _rgba(255, 220, 170, 46))
    rng = np.random.default_rng(9)
    for _ in range(500):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        p.setPen(_pen(_rgba(*((150, 100, 56) if rng.random() < 0.5 else (60, 34, 16)), 90), w * 0.008))
        p.drawLine(QPointF(x, y), QPointF(x + rng.normal(0, 6), y + rng.uniform(16, 40)))
    p.setClipping(False)


def draw_dog_nose(p: QPainter, w, h):
    path = QPainterPath()
    path.moveTo(w * 0.06, h * 0.32)
    path.cubicTo(w * 0.2, h * 0.0, w * 0.8, h * 0.0, w * 0.94, h * 0.32)
    path.cubicTo(w * 1.0, h * 0.62, w * 0.68, h * 0.94, w * 0.5, h * 0.96)
    path.cubicTo(w * 0.32, h * 0.94, 0.0, h * 0.62, w * 0.06, h * 0.32)
    _fill(p, path, _rad(w * 0.5, h * 0.4, w * 0.62, [(0, "#4a3d3d"), (0.5, "#231a1a"), (1, "#0c0808")],
                        w * 0.4, h * 0.2))
    _fill(p, _ell(w * 0.36, h * 0.2, w * 0.2, h * 0.09, -10), _rgba(255, 255, 255, 150))
    _fill(p, _ell(w * 0.3, h * 0.6, w * 0.1, h * 0.12, 20), QColor("#050303"))
    _fill(p, _ell(w * 0.7, h * 0.6, w * 0.1, h * 0.12, -20), QColor("#050303"))


def draw_tongue(p: QPainter, w, h):
    path = QPainterPath()
    path.moveTo(w * 0.12, 0)
    path.lineTo(w * 0.88, 0)
    path.cubicTo(w * 0.98, h * 0.45, w * 0.95, h * 0.98, w * 0.5, h * 0.99)
    path.cubicTo(w * 0.05, h * 0.98, w * 0.02, h * 0.45, w * 0.12, 0)
    _fill(p, path, _lin(0, 0, w, 0, [(0, "#d9506a"), (0.3, "#ff8ea0"), (0.7, "#ff8ea0"), (1, "#d9506a")]))
    _fill(p, path, _lin(0, 0, 0, h, [(0, _rgba(120, 20, 40, 170)), (0.25, _rgba(120, 20, 40, 0))]))
    p.setPen(_pen(_rgba(190, 60, 86, 200), w * 0.035))
    p.drawPath(_smooth([(w * 0.5, h * 0.05), (w * 0.48, h * 0.4), (w * 0.5, h * 0.8)], closed=False))
    _fill(p, _ell(w * 0.32, h * 0.6, w * 0.09, h * 0.2, 8), _rgba(255, 255, 255, 80))


def draw_bunny_ear(p: QPainter, w, h):
    outer = QPainterPath()
    outer.moveTo(w * 0.5, h * 0.01)
    outer.cubicTo(w * 0.95, h * 0.15, w * 1.0, h * 0.62, w * 0.76, h * 0.98)
    outer.lineTo(w * 0.24, h * 0.98)
    outer.cubicTo(0.0, h * 0.62, w * 0.05, h * 0.15, w * 0.5, h * 0.01)
    _fill(p, outer, _lin(0, 0, w, 0, [(0, "#c9c1b8"), (0.35, "#f6f3ef"), (0.7, "#f6f3ef"), (1, "#bdb4aa")]))
    _fuzz(p, outer, QColor("#e9e4dd"), 420, w * 0.08, w * 0.014, 12)
    inner = QPainterPath()
    inner.moveTo(w * 0.5, h * 0.12)
    inner.cubicTo(w * 0.78, h * 0.25, w * 0.8, h * 0.62, w * 0.62, h * 0.94)
    inner.lineTo(w * 0.38, h * 0.94)
    inner.cubicTo(w * 0.2, h * 0.62, w * 0.22, h * 0.25, w * 0.5, h * 0.12)
    _fill(p, inner, _lin(0, 0, 0, h, [(0, "#f7b8c4"), (0.7, "#ee96a8"), (1, "#c96a80")]))
    _fill(p, _ell(w * 0.42, h * 0.45, w * 0.06, h * 0.25), _rgba(255, 255, 255, 60))


def draw_bunny_teeth(p: QPainter, w, h):
    for x0 in (w * 0.06, w * 0.52):
        tooth = QPainterPath()
        tooth.addRoundedRect(QRectF(x0, -h * 0.1, w * 0.42, h * 1.05), w * 0.1, w * 0.1)
        _fill(p, tooth, _lin(x0, 0, x0 + w * 0.42, 0, [(0, "#e6e0d0"), (0.3, "#ffffff"), (0.8, "#fbf8ee"), (1, "#d6ceba")]))
        p.setPen(_pen(_rgba(120, 104, 84, 150), w * 0.015))
        p.setBrush(Qt.NoBrush)
        p.drawPath(tooth)


def draw_frog_eye(p: QPainter, w, h):
    cx, cy, r = w / 2, h / 2, w * 0.46
    _sphere(p, cx, cy, r, "#9fe060", "#58a82b", "#2c6a17")
    _sphere(p, cx, cy + r * 0.04, r * 0.72, "#fffbe0", "#f2e27a", "#b89a28")
    _fill(p, _ell(cx, cy + r * 0.04, r * 0.5, r * 0.26), QColor("#101010"))
    _fill(p, _ell(cx - r * 0.24, cy - r * 0.3, r * 0.16, r * 0.1, -20), _rgba(255, 255, 255, 230))


def draw_frog_lid(p: QPainter, w, h):
    cx, cy, r = w / 2, h / 2, w * 0.46
    _sphere(p, cx, cy, r, "#9fe060", "#58a82b", "#2c6a17")
    p.setPen(_pen(QColor("#2c6a17"), w * 0.03))
    p.drawPath(_smooth([(cx - r * 0.7, cy + r * 0.2), (cx, cy + r * 0.42), (cx + r * 0.7, cy + r * 0.2)], closed=False))


TIGER_EAR = Art(draw_round_ear("#e27a16", "#1b120d", "#fff1dc"), (400, 400), (200, 320))
PANDA_EAR = Art(draw_round_ear("#1c1916", "#1c1916", "#3a3430"), (400, 400), (200, 320))
DOG_EAR_A = Art(draw_dog_ear, (360, 560), (120, 50))
DOG_EAR_B = DOG_EAR_A.mirrored()
DOG_NOSE = Art(draw_dog_nose, (360, 280), (180, 130))
TONGUE = Art(draw_tongue, (300, 460), (150, 8))
BUNNY_EAR = Art(draw_bunny_ear, (300, 780), (150, 740))
BUNNY_TEETH = Art(draw_bunny_teeth, (220, 170), (110, 6))
FROG_EYE = Art(draw_frog_eye, (360, 360), (180, 180))
FROG_LID = Art(draw_frog_lid, (360, 360), (180, 180))


def _twitch(t: float, seed: int, every: float = 2.6) -> float:
    """A short flick now and then (animals move their ears like that): 0 most of the time."""
    x = t / every + _hash(seed, 9)
    if _hash(int(x), seed) < 0.35:
        return 0.0
    x = (x % 1.0) / 0.16
    return math.sin(x * math.pi * 2) * (1 - x) if x < 1 else 0.0


def _ears(sc: Scene, art_a: Art, art_b: Art, u=0.5, v=0.2, width=0.62, roll=0.16, shadow=None, perk=0.12):
    f = sc.head
    top = f.p3(L.FOREHEAD)
    up = perk * f.expr.brows
    for side, art, seed in ((-1.0, art_a, 1), (1.0, art_b, 2)):
        tw = 0.2 * _twitch(sc.t, seed)
        sc.draw(art, f.local(top, side * u, v, -0.2), width * (1 + up * 0.5),
                roll=side * (roll - up) + tw, shadow=shadow, face=f)


def _whiskers(sc: Scene, width=1.75):
    f = sc.f
    sway = 0.03 * math.sin(sc.t * 2.3) + 0.07 * _twitch(sc.t, 5, 1.9)
    sc.draw(WHISKERS, f.local(f.p3(L.NOSE_TIP), 0, -0.06, -0.05), width, roll=sway)


def _tongue(sc: Scene, width=0.36):
    """Hangs out of the open mouth, the further the wider it opens, and dangles."""
    f = sc.f
    out = sc.ctx.trigger(f.expr.jaw)
    if out <= 0.05:
        return
    ex, ey = sc.axes(width, TONGUE.size[0], roll=0.1 * math.sin(sc.t * 5.0) * out)
    origin = f.local(f.p3(L.LOWER_LIP_INNER), 0, 0.03, 0.0)
    sc.blit(TONGUE, origin[:2], ex, ey * (0.25 + 0.75 * out), opacity=min(1.0, out * 4),
            shadow=Shadow(0.25, (0.0, 0.03), 0.02, on_face=True))


def _tiger(sc: Scene):
    paint_face(sc.out, sc.f, TIGER)
    _ears(sc, TIGER_EAR, TIGER_EAR, 0.56, 0.1, 0.6, 0.3)
    _whiskers(sc)


def _panda(sc: Scene):
    paint_face(sc.out, sc.f, PANDA, lit=0.75)
    _ears(sc, PANDA_EAR, PANDA_EAR, 0.56, 0.12, 0.6, 0.3)


def _dog(sc: Scene):
    f, t = sc.head, sc.t
    paint_face(sc.out, sc.f, DOG)
    top = f.p3(L.FOREHEAD)
    lift = 0.3 * f.expr.brows
    for side, art, seed in ((-1.0, DOG_EAR_A, 1), (1.0, DOG_EAR_B, 2)):
        swing = 0.05 * math.sin(t * 2.1 + seed) + 0.2 * _twitch(t, seed, 3.1)
        sc.draw(art, f.local(top, side * 0.98, 0.16 + 0.1 * lift, -0.3), 0.68,
                roll=side * (0.5 + lift) + swing, shadow=Shadow(0.3, (0.0, 0.04), 0.04), face=f)
    f = sc.f
    _tongue(sc)
    sniff = 1.0 + 0.04 * max(0.0, math.sin(t * 9.0)) * (1.0 if _twitch(t, 7, 2.2) else 0.0)
    sc.draw(DOG_NOSE, f.local(f.p3(L.NOSE_TIP), 0, -0.03, 0.05), 0.4 * sniff,
            shadow=Shadow(0.36, (0.0, 0.05), 0.04, on_face=True))


def _bunny(sc: Scene):
    f, t = sc.head, sc.t
    paint_face(sc.out, sc.f, BUNNY, lit=0.7)
    top = f.p3(L.FOREHEAD)
    up = f.expr.brows
    # one ear flops until the brows go up, then both stand to attention
    for side, rest, seed in ((-1.0, 0.2, 1), (1.0, 0.75, 2)):
        roll = side * (rest * (1 - up) + 0.06 * up) + 0.12 * _twitch(t, seed, 3.3)
        sc.draw(BUNNY_EAR, f.local(top, side * 0.3, 0.12, -0.25), 0.42 * (1 + 0.08 * up), roll=roll,
                shadow=Shadow(0.25, (0.0, 0.04), 0.04), face=f)
    f = sc.f
    sc.draw(BUNNY_TEETH, f.local(f.p3(L.UPPER_LIP_INNER), 0, 0.015, 0.02), 0.2,
            shadow=Shadow(0.3, (0.0, 0.02), 0.015, on_face=True))


def _cat(sc: Scene):
    paint_face(sc.out, sc.f, CAT, lit=0.8)
    _ears(sc, CAT_EAR_A, CAT_EAR_B, 0.5, 0.2, 0.62, 0.16)
    _whiskers(sc)


def _frog(sc: Scene):
    f, t = sc.f, sc.t
    paint_face(sc.out, f, FROG)
    _tongue(sc, 0.3)
    h = sc.head
    top = h.p3(L.FOREHEAD)
    for side, blink in ((-1.0, f.expr.blink_a), (1.0, f.expr.blink_b)):
        o = h.local(top, side * 0.36, 0.14, -0.05)
        sc.draw(FROG_EYE, o, 0.52, shadow=Shadow(0.3, (0.0, 0.05), 0.04), face=h)
        if blink > 0.05:
            sc.draw(FROG_LID, o, 0.52, opacity=min(1.0, blink * 1.6), face=h)


def _skull(sc: Scene):
    paint_face(sc.out, sc.f, SKULL, lit=0.85)


def _zombie(sc: Scene):
    paint_face(sc.out, sc.f, ZOMBIE)


def _clown(sc: Scene):
    f = sc.f
    paint_face(sc.out, f, CLOWN, lit=0.7)
    sc.draw(CLOWN_NOSE, f.local(f.p3(L.NOSE_TIP), 0, 0.01, 0.06), 0.46,
            shadow=Shadow(0.36, (0.02, 0.06), 0.045, on_face=True))


@dataclass
class Mask:
    key: str
    name: str
    icon: str
    fn: Callable | None  # (Scene) -> None
    animated: bool = True


MASKS: list[Mask] = [
    Mask("none", "No mask", "🙂", None, animated=False),
    Mask("dog", "Puppy", "🐶", _dog),
    Mask("tiger", "Tiger", "🐯", _tiger),
    Mask("panda", "Panda", "🐼", _panda),
    Mask("bunny", "Bunny", "🐰", _bunny),
    Mask("cat", "Kitty", "🐱", _cat),
    Mask("frog", "Frog", "🐸", _frog),
    Mask("skull", "Sugar skull", "💀", _skull, animated=False),
    Mask("zombie", "Zombie", "🧟", _zombie, animated=False),
    Mask("clown", "Clown", "🤡", _clown, animated=False),
]
MASK_BY_KEY = {m.key: m for m in MASKS}


def apply_mask(frame: np.ndarray, faces, key: str, t: float, base_faces=None, ctx=None) -> np.ndarray:
    m = MASK_BY_KEY.get(key)
    if m is None or m.fn is None or not faces:
        return frame
    out = frame.copy()
    for i, f in enumerate(faces):
        if f.d < 6:
            continue
        m.fn(Scene(out, f, t, base_faces[i] if base_faces and i < len(base_faces) else None, ctx))
    return out
