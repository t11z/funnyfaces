"""Picture frames: the finished picture is set into a scene (a gilded frame, an instant photo, a wanted
poster, a magazine cover, a news broadcast, a stamp).

A frame keeps the size of the picture.  It consists of artwork below the picture (wall, paper), a
window the picture is fitted into (centred on the faces), and artwork above it (frame, type, shadows).
The artwork is painted with QPainter for the size at hand and cached; texts are translated."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QTransform

from . import landmarks as L
from .i18n import language, tr

_cache: dict = {}

SLAB = ["Rockwell Extra Bold", "Rockwell", "Georgia", "DejaVu Serif", "Times New Roman"]
SERIF = ["Georgia", "Cambria", "DejaVu Serif", "Times New Roman"]
SANS = ["Segoe UI", "Arial", "DejaVu Sans"]
NARROW = ["Impact", "Bahnschrift Condensed", "Arial Narrow", "Haettenschweiler", "DejaVu Sans Condensed"]
SCRIPT = ["Segoe Script", "Ink Free", "Bradley Hand ITC", "Segoe Print", "Comic Sans MS", "DejaVu Serif"]


def _cached(key, build):
    if key not in _cache:
        if len(_cache) > 10:
            _cache.clear()
        _cache[key] = build()
    return _cache[key]


def _paint(w: int, h: int, draw, opaque: bool = False) -> np.ndarray:
    img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.black if opaque else Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    draw(p)
    p.end()
    arr = np.frombuffer(img.constBits(), np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine() // 4, 4)
    arr = arr[:, :w]
    return arr[..., :3].copy() if opaque else arr.copy()


class Layer:
    """Artwork above the picture, prepared for fast blending."""

    def __init__(self, premult: np.ndarray):
        a = premult[..., 3].astype(np.float32) / 255.0
        self.alpha = a
        self.inv = 1.0 - a
        self.color = np.clip(premult[..., :3].astype(np.float32) / np.maximum(a, 1e-3)[..., None], 0, 255).astype(np.uint8)
        self.empty = not bool(premult[..., 3].any())

    def onto(self, img: np.ndarray, hide: np.ndarray | None = None) -> np.ndarray:
        if self.empty:
            return img
        if hide is None:
            return cv2.blendLinear(self.color, img, self.alpha, self.inv)
        a = self.alpha * (1.0 - hide)
        return cv2.blendLinear(self.color, img, a, 1.0 - a)


def _font(families, px: float, weight=QFont.Normal, italic=False, spacing: float = 0.0, stretch: int = 0) -> QFont:
    f = QFont()
    f.setFamilies(list(families))
    f.setPixelSize(max(4, int(px)))
    f.setWeight(weight)
    f.setItalic(italic)
    if spacing:
        f.setLetterSpacing(QFont.PercentageSpacing, 100 + spacing)
    if stretch:
        f.setStretch(stretch)
    return f


def _text(p: QPainter, rect: QRectF, text: str, font: QFont, color, align=Qt.AlignCenter, outline=None):
    """Draws one line, shrunk if needed so it fits the width of rect."""
    font = QFont(font)
    for _ in range(8):
        if QFontMetricsF(font).horizontalAdvance(text) <= rect.width() or font.pixelSize() <= 6:
            break
        font.setPixelSize(max(6, int(font.pixelSize() * 0.92)))
    p.setFont(font)
    if outline is not None:
        fm = QFontMetricsF(font)
        tw = fm.horizontalAdvance(text)
        x = rect.left() if align & Qt.AlignLeft else rect.right() - tw if align & Qt.AlignRight else rect.center().x() - tw / 2
        y = rect.center().y() + (fm.ascent() - fm.descent()) / 2
        path = QPainterPath()
        path.addText(QPointF(x, y), font, text)
        pen = QPen(QColor(outline[0]), outline[1])
        pen.setJoinStyle(Qt.RoundJoin)
        p.strokePath(path, pen)
        p.fillPath(path, QColor(color))
        return
    p.setPen(QColor(color))
    p.drawText(rect, int(align) | int(Qt.TextSingleLine), text)


def _focus(faces, w: int, h: int):
    if faces:
        c = np.mean([f.p(L.NOSE_BRIDGE) for f in faces], axis=0)
        return float(c[0]), float(c[1])
    return w / 2, h / 2


def _fit(img: np.ndarray, size, focus, zoom: float = 1.0) -> np.ndarray:
    """Cuts the picture to the aspect of `size` (w, h) around the focus and scales it."""
    tw, th = int(size[0]), int(size[1])
    h, w = img.shape[:2]
    k = max(tw / w, th / h) * zoom
    cw, ch = min(w, tw / k), min(h, th / k)
    x0 = float(np.clip(focus[0] - cw / 2, 0, w - cw))
    y0 = float(np.clip(focus[1] - ch * 0.46, 0, h - ch))
    crop = img[int(y0):int(y0 + ch), int(x0):int(x0 + cw)]
    return cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


def _paper(w: int, h: int, color, seed: int, grain: float = 10.0, stains: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.float32)
    img[:] = np.array(color, np.float32)
    fine = rng.normal(0, grain, (h, w)).astype(np.float32)
    img += cv2.GaussianBlur(fine, (0, 0), 0.8)[..., None]
    if stains:
        blot = cv2.resize(rng.random((6, 9)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        img *= (1.0 - stains * np.clip(blot - 0.45, 0, 1) * 1.6)[..., None]
    return img


def _vignette(img: np.ndarray, strength: float, power: float = 2.2) -> np.ndarray:
    h, w = img.shape[:2]
    y = np.abs(np.linspace(-1, 1, h, dtype=np.float32))[:, None]
    x = np.abs(np.linspace(-1, 1, w, dtype=np.float32))[None, :]
    v = 1.0 - strength * np.clip(np.maximum(x, y) ** power * 0.6 + (x * x + y * y) ** (power / 2) * 0.3, 0, 1)
    return img * v[..., None]


def _u8(img) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def _today() -> str:
    return time.strftime("%d.%m.%Y" if language() == "de" else "%Y-%m-%d")


# --- gilded museum frame -------------------------------------------------------------------

def _gold_art(w: int, h: int) -> Layer:
    m = 0.1 * min(w, h)

    def draw(p: QPainter):
        outer = QRectF(0, 0, w, h)
        # profile of the moulding from outside to inside: (share of the width, light, dark)
        bands = [(0.1, "#7a5510", "#3a2706"), (0.3, "#f4d679", "#8a6418"), (0.12, "#5f420c", "#f1cf6a"),
                 (0.3, "#e9c45c", "#7b5912"), (0.18, "#fff0b0", "#a67a22")]
        r = QRectF(outer)
        for share, light, dark in bands:
            d = share * m
            inner = r.adjusted(d, d, -d, -d)
            for pts, col in (((r.topLeft(), r.topRight(), inner.topRight(), inner.topLeft()), QColor(light)),
                             ((r.topLeft(), inner.topLeft(), inner.bottomLeft(), r.bottomLeft()),
                              QColor(light).darker(118)),
                             ((r.bottomLeft(), inner.bottomLeft(), inner.bottomRight(), r.bottomRight()), QColor(dark)),
                             ((r.topRight(), r.bottomRight(), inner.bottomRight(), inner.topRight()),
                              QColor(dark).lighter(125))):
                path = QPainterPath()
                path.moveTo(pts[0])
                for q in pts[1:]:
                    path.lineTo(q)
                path.closeSubpath()
                p.fillPath(path, col)
            r = inner
        # a row of pearls in the groove, leaves in the corners
        from .stickers import _rad, _rgba
        groove = 0.46 * m
        step = 0.085 * m
        p.setPen(Qt.NoPen)
        for horizontal, length in ((True, w), (False, h)):
            n = int((length - 2 * m) / (step * 2.2))
            for i in range(n + 1):
                u = m + (length - 2 * m) * i / max(n, 1)
                for far in (False, True):
                    c = QPointF(u, h - groove if far else groove) if horizontal else QPointF(w - groove if far else groove, u)
                    p.setBrush(_rad(c.x(), c.y(), step, [(0, "#fff6c8"), (0.5, "#d9a93a"), (1, "#5a3d0a")],
                                    c.x() - step * 0.35, c.y() - step * 0.35))
                    p.drawEllipse(c, step, step)
        for cx, cy, rot in ((0, 0, 0), (w, 0, 90), (w, h, 180), (0, h, 270)):
            p.save()
            p.translate(cx, cy)
            p.rotate(rot)
            for ang, ln in ((45, 1.25), (20, 0.95), (70, 0.95)):
                leaf = QPainterPath()
                leaf.moveTo(0, 0)
                leaf.quadTo(m * ln * 0.5, -m * 0.2, m * ln, 0)
                leaf.quadTo(m * ln * 0.5, m * 0.2, 0, 0)
                t = QTransform()
                t.translate(m * 0.12, m * 0.12)
                t.rotate(ang)
                p.setBrush(_rad(m * 0.5, m * 0.5, m, [(0, "#fff3b8"), (0.6, "#d6a332"), (1, "#6a480c")]))
                p.setPen(QPen(QColor("#5a3d0a"), max(1.0, m * 0.015)))
                p.drawPath(t.map(leaf))
            p.setPen(Qt.NoPen)
            p.setBrush(_rad(m * 0.2, m * 0.2, m * 0.2, [(0, "#fff6c8"), (0.5, "#d9a93a"), (1, "#5a3d0a")], m * 0.14, m * 0.14))
            p.drawEllipse(QPointF(m * 0.2, m * 0.2), m * 0.17, m * 0.17)
            p.restore()
        # the frame throws a shadow onto the canvas
        win = QRectF(m, m, w - 2 * m, h - 2 * m)
        for i in range(10):
            d = i * m * 0.012
            p.setPen(QPen(_rgba(0, 0, 0, int(70 * (1 - i / 10) ** 2)), m * 0.014))
            p.setBrush(Qt.NoBrush)
            p.drawRect(win.adjusted(d, d, -d, -d))
        # brass plate
        pw, ph = max(0.2 * w, 4.2 * m), 0.52 * m
        plate = QRectF(w / 2 - pw / 2, h - m * 0.5 - ph / 2, pw, ph)
        p.setPen(QPen(QColor("#4a3508"), max(1.0, m * 0.02)))
        from .stickers import _lin
        p.setBrush(_lin(0, plate.top(), 0, plate.bottom(), [(0, "#f7e29a"), (0.5, "#c99a2e"), (1, "#8f6a18")]))
        p.drawRoundedRect(plate, ph * 0.12, ph * 0.12)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#5a3d0a"))
        for x in (plate.left() + ph * 0.28, plate.right() - ph * 0.28):
            p.drawEllipse(QPointF(x, plate.center().y()), ph * 0.07, ph * 0.07)
        _text(p, plate.adjusted(ph * 0.5, 0, -ph * 0.5, 0), tr("Masterpiece · {year}").format(year=time.strftime("%Y")),
              _font(SERIF, ph * 0.5, QFont.DemiBold, italic=True), "#3a2906")

    return Layer(_paint(w, h, draw))


def _gold(out, t, faces, ctx):
    h, w = out.shape[:2]
    m = int(0.1 * min(w, h))
    res = np.empty_like(out)
    res[m:h - m, m:w - m] = _fit(out, (w - 2 * m, h - 2 * m), _focus(faces, w, h))
    return _cached(("gold", w, h, language(), time.strftime("%Y")), lambda: _gold_art(w, h)).onto(res)


# --- instant photo ---------------------------------------------------------------------------

def _instant_geometry(w: int, h: int):
    ch = 0.9 * h
    cw = min(ch * 0.84, 0.9 * w)
    ch = cw / 0.84
    side = 0.06 * cw
    win = (cw - 2 * side, ch - side - 0.215 * ch)
    t = QTransform()
    t.translate(w / 2, h / 2)
    t.rotate(-3.5)
    t.translate(-cw / 2, -ch / 2)
    return cw, ch, side, win, t


def _instant_art(w: int, h: int):
    cw, ch, side, win, t = _instant_geometry(w, h)
    table = _u8(_vignette(_paper(w, h, (132, 160, 186), 3, 5.0, stains=0.1), 0.5))
    from .stickers import _rgba

    def shadow(p: QPainter):
        p.setTransform(t)
        p.setPen(Qt.NoPen)
        p.setBrush(_rgba(0, 0, 0, 150))
        p.drawRect(QRectF(cw * 0.015, ch * 0.025, cw, ch))

    sh = cv2.GaussianBlur(_paint(w, h, shadow), (0, 0), 0.018 * h)
    table = Layer(sh).onto(table)

    def card(p: QPainter):
        p.setTransform(t)
        path = QPainterPath()
        path.addRect(QRectF(0, 0, cw, ch))
        hole = QPainterPath()
        hole.addRect(QRectF(side, side, win[0], win[1]))
        p.fillPath(path.subtracted(hole), QColor("#f6f3ec"))
        p.setPen(QPen(_rgba(0, 0, 0, 60), max(1.0, cw * 0.004)))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(side, side, win[0], win[1]))
        cap = QRectF(side, side + win[1], win[0], ch - side - win[1])
        _text(p, cap.adjusted(0, 0, 0, -cap.height() * 0.1), tr("Funny Faces, {date}").format(date=_today()),
              _font(SCRIPT, cap.height() * 0.3), "#2b3a67")
        # a strip of tape holds it
        p.setPen(Qt.NoPen)
        p.setBrush(_rgba(236, 222, 170, 190))
        p.save()
        p.translate(cw / 2, -ch * 0.012)
        p.rotate(2.5)
        p.drawRect(QRectF(-cw * 0.14, -ch * 0.03, cw * 0.28, ch * 0.06))
        p.restore()

    m = np.array([[t.m11(), t.m21(), t.m31()], [t.m12(), t.m22(), t.m32()]], np.float64)
    return table, Layer(_paint(w, h, card)), m


def _instant(out, t, faces, ctx):
    h, w = out.shape[:2]
    table, card, m = _cached(("instant", w, h, language(), _today()), lambda: _instant_art(w, h))
    cw, ch, side, win, _ = _instant_geometry(w, h)
    pic = _fit(out, (int(win[0]), int(win[1])), _focus(faces, w, h))
    # the look of instant film: soft contrast, lifted shadows, warm
    pic = cv2.convertScaleAbs(pic, alpha=0.9, beta=18)
    pic = cv2.multiply(pic, np.array([0.93, 1.0, 1.05, 1.0]))
    m2 = m.copy()
    m2[:, 2] += m[:, 0] * side + m[:, 1] * side
    res = cv2.warpAffine(pic, m2, (w, h), dst=table.copy(), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return card.onto(res)


# --- wanted poster ---------------------------------------------------------------------------

def _wanted_geometry(w: int, h: int):
    ph = 0.5 * h
    pw = min(ph * 1.05, 0.7 * w)
    return int(w / 2 - pw / 2), int(0.255 * h), int(pw), int(ph)


def _wanted_art(w: int, h: int):
    paper = _paper(w, h, (150, 200, 226), 11, 9.0, stains=0.3)
    paper = _u8(_vignette(paper, 0.7, 3.0))
    x, y, pw, ph = _wanted_geometry(w, h)
    ink = "#2a1a0c"

    def draw(p: QPainter):
        _text(p, QRectF(0.08 * w, 0.02 * h, 0.84 * w, 0.2 * h), tr("WANTED"),
              _font(SLAB, 0.19 * h, QFont.Black, spacing=6), ink)
        p.setPen(QPen(QColor(ink), max(2.0, h * 0.008)))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(x, y, pw, ph).adjusted(-h * 0.012, -h * 0.012, h * 0.012, h * 0.012))
        p.setPen(QPen(QColor(ink), max(1.0, h * 0.003)))
        p.drawRect(QRectF(x, y, pw, ph))
        _text(p, QRectF(0.1 * w, 0.775 * h, 0.8 * w, 0.075 * h), tr("FOR GROSS MISCHIEF"),
              _font(SLAB, 0.062 * h, QFont.Bold, spacing=4), ink)
        _text(p, QRectF(0.1 * w, 0.85 * h, 0.8 * w, 0.085 * h), tr("REWARD: 10,000 GUMMY BEARS"),
              _font(SLAB, 0.07 * h, QFont.Black), "#7a1d10")
        p.setPen(QPen(QColor(ink), max(1.0, h * 0.004)))
        for yy in (0.23 * h, 0.945 * h):
            p.drawLine(QPointF(0.12 * w, yy), QPointF(0.88 * w, yy))
        # nails
        from .stickers import _rad
        p.setPen(Qt.NoPen)
        for cx in (0.05 * w, 0.95 * w):
            r = 0.014 * h
            p.setBrush(_rad(cx, 0.06 * h, r, [(0, "#b9b9b9"), (0.6, "#555"), (1, "#222")], cx - r * 0.3, 0.06 * h - r * 0.3))
            p.drawEllipse(QPointF(cx, 0.06 * h), r, r)

    return paper, Layer(_paint(w, h, draw))


def _sepia(pic: np.ndarray, seed_t: float = 0.0) -> np.ndarray:
    g = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(2.0, (4, 4)).apply(g).astype(np.float32)
    g = np.clip((g - 20) * 1.15, 0, 255)
    rng = np.random.default_rng(5)
    g += rng.normal(0, 7, g.shape).astype(np.float32)
    tone = np.array([0.62, 0.82, 0.95], np.float32)
    return _u8(g[..., None] * tone + np.array([20.0, 30.0, 40.0], np.float32) * (1 - g[..., None] / 255.0))


def _wanted(out, t, faces, ctx):
    h, w = out.shape[:2]
    paper, art = _cached(("wanted", w, h, language()), lambda: _wanted_art(w, h))
    x, y, pw, ph = _wanted_geometry(w, h)
    res = paper.copy()
    pic = _sepia(_fit(out, (pw, ph), _focus(faces, w, h), zoom=1.25))
    res[y:y + ph, x:x + pw] = cv2.multiply(pic, paper[y:y + ph, x:x + pw], scale=1 / 215.0)
    return art.onto(res)


# --- magazine cover --------------------------------------------------------------------------

def _magazine_art(w: int, h: int):
    from .stickers import _lin, _rgba
    u = min(w, h)

    def title(p: QPainter):
        _text(p, QRectF(0.04 * w, 0.005 * h, 0.92 * w, 0.3 * h), "FUNNY",
              _font(NARROW, 0.31 * h, QFont.Black, spacing=4), "#ffffff")

    def front(p: QPainter):
        p.fillRect(QRectF(0, 0.55 * h, w, 0.45 * h), _lin(0, 0.55 * h, 0, h, [(0, _rgba(0, 0, 0, 0)), (1, _rgba(0, 0, 0, 170))]))
        p.fillRect(QRectF(0, 0, w, 0.035 * h), QColor("#e3162b"))
        _text(p, QRectF(0.04 * w, 0, 0.6 * w, 0.035 * h), tr("THE MAGAZINE FOR GRIMACES"),
              _font(SANS, 0.022 * h, QFont.Bold, spacing=12), "#ffffff", Qt.AlignLeft | Qt.AlignVCenter)
        _text(p, QRectF(0.5 * w, 0, 0.46 * w, 0.035 * h), tr("No. {n} · {date}").format(n=time.strftime("%j"), date=_today()),
              _font(SANS, 0.02 * h, QFont.DemiBold), "#ffffff", Qt.AlignRight | Qt.AlignVCenter)
        left = QRectF(0.04 * w, 0.6 * h, 0.5 * w, 0.05 * h)
        p.fillRect(QRectF(left.left(), left.top(), 0.2 * u, 0.045 * h), QColor("#ffd400"))
        _text(p, QRectF(left.left(), left.top(), 0.2 * u, 0.045 * h).adjusted(u * 0.01, 0, -u * 0.01, 0), tr("EXCLUSIVE"),
              _font(SANS, 0.03 * h, QFont.Black), "#111111")
        _text(p, QRectF(left.left(), 0.655 * h, 0.62 * w, 0.085 * h), tr("The face everyone"),
              _font(SERIF, 0.075 * h, QFont.Bold), "#ffffff", Qt.AlignLeft | Qt.AlignVCenter)
        _text(p, QRectF(left.left(), 0.735 * h, 0.62 * w, 0.085 * h), tr("is talking about"),
              _font(SERIF, 0.075 * h, QFont.Bold, italic=True), "#ffd400", Qt.AlignLeft | Qt.AlignVCenter)
        _text(p, QRectF(left.left(), 0.835 * h, 0.5 * w, 0.04 * h), tr("10 grimaces you need to know"),
              _font(SANS, 0.03 * h, QFont.DemiBold), "#ffffff", Qt.AlignLeft | Qt.AlignVCenter)
        _text(p, QRectF(left.left(), 0.88 * h, 0.5 * w, 0.04 * h), tr("Bug eyes are back"),
              _font(SANS, 0.03 * h), "#ffffff", Qt.AlignLeft | Qt.AlignVCenter)
        # barcode and price
        bw, bh = 0.17 * u, 0.1 * u
        box = QRectF(w - bw - 0.04 * w, h - bh - 0.04 * h, bw, bh)
        p.fillRect(box, QColor("#ffffff"))
        rng = np.random.default_rng(8)
        x = box.left() + bw * 0.07
        while x < box.right() - bw * 0.07:
            bar = bw * float(rng.choice([0.008, 0.014, 0.022]))
            p.fillRect(QRectF(x, box.top() + bh * 0.1, bar, bh * 0.62), QColor("#111111"))
            x += bar + bw * float(rng.choice([0.008, 0.014]))
        _text(p, QRectF(box.left(), box.top() + bh * 0.72, bw, bh * 0.26), tr("€ 4.90"),
              _font(SANS, bh * 0.2, QFont.DemiBold), "#111111")

    return Layer(_paint(w, h, title)), Layer(_paint(w, h, front))


def _magazine(out, t, faces, ctx):
    h, w = out.shape[:2]
    title, front = _cached(("magazine", w, h, language(), _today()), lambda: _magazine_art(w, h))
    # the title stands behind the head, like on a real cover
    res = title.onto(out, hide=np.clip(ctx.person() * 1.4, 0.0, 1.0))
    return front.onto(res)


# --- breaking news ---------------------------------------------------------------------------

_TICKER_SPEED = 0.16  # widths of the picture per second


def _news_art(w: int, h: int):
    from .stickers import _lin, _rgba
    bar_y, bar_h = 0.74 * h, 0.115 * h

    def draw(p: QPainter):
        p.fillRect(QRectF(0, bar_y - 0.02 * h, w, 0.3 * h), _lin(0, bar_y - 0.02 * h, 0, h, [(0, _rgba(0, 0, 0, 0)),
                                                                                         (0.2, _rgba(0, 0, 0, 120))]))
        tab = QRectF(0.035 * w, bar_y - 0.052 * h, 0.27 * w, 0.052 * h)
        p.fillRect(tab, _lin(0, tab.top(), 0, tab.bottom(), [(0, "#f0303a"), (1, "#b80f1c")]))
        _text(p, tab.adjusted(0.012 * w, 0, -0.012 * w, 0), tr("BREAKING NEWS"), _font(SANS, 0.036 * h, QFont.Black, spacing=4),
              "#ffffff")
        head = QRectF(0.035 * w, bar_y, 0.93 * w, bar_h)
        p.fillRect(head, _lin(0, head.top(), 0, head.bottom(), [(0, "#ffffff"), (1, "#dfe3ea")]))
        p.fillRect(QRectF(head.left(), head.top(), 0.008 * w, bar_h), QColor("#b80f1c"))
        _text(p, head.adjusted(0.025 * w, 0, -0.02 * w, 0), tr("Local hero pulls world-class grimace"),
              _font(SANS, 0.066 * h, QFont.Bold), "#101622", Qt.AlignLeft | Qt.AlignVCenter)
        p.fillRect(QRectF(0.035 * w, bar_y + bar_h, 0.93 * w, 0.052 * h), QColor("#101622"))
        # station logo
        logo = QRectF(w - 0.035 * w - 0.15 * w, 0.045 * h, 0.15 * w, 0.07 * h)
        p.fillRect(logo, _rgba(16, 22, 34, 215))
        p.fillRect(QRectF(logo.left(), logo.bottom() - 0.008 * h, logo.width(), 0.008 * h), QColor("#e3162b"))
        _text(p, logo.adjusted(0.01 * w, 0, -0.01 * w, -0.006 * h), "FF NEWS", _font(SANS, 0.042 * h, QFont.Black), "#ffffff")

    return Layer(_paint(w, h, draw))


def _news(out, t, faces, ctx):
    h, w = out.shape[:2]
    res = _cached(("news", w, h, language()), lambda: _news_art(w, h)).onto(out)
    # the moving parts are painted per frame, they are small: ticker, clock, the blinking LIVE dot
    y0, sh = int((0.74 + 0.115) * h), max(4, int(0.052 * h))
    x0, sw = int(0.035 * w), int(0.93 * w)
    text = tr("+++ Experts agree: this face is funny +++ Mirror declines to comment "
              "+++ Neighbours report loud giggling +++ More at eleven ") * 2
    clock_w = int(0.09 * w)

    def strip(p: QPainter):
        font = _font(SANS, sh * 0.62, QFont.DemiBold)
        p.setFont(font)
        tw = QFontMetricsF(font).horizontalAdvance(text) / 2
        x = -((t * _TICKER_SPEED * w) % max(tw, 1.0))
        p.setClipRect(QRectF(clock_w, 0, sw - clock_w, sh))
        p.setPen(QColor("#ffffff"))
        while x < sw:
            p.drawText(QRectF(x, 0, tw * 2 + 10, sh), int(Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine), text)
            x += tw * 2
        p.setClipping(False)
        p.fillRect(QRectF(0, 0, clock_w, sh), QColor("#e3162b"))
        _text(p, QRectF(0, 0, clock_w, sh), time.strftime("%H:%M"), _font(SANS, sh * 0.66, QFont.Bold), "#ffffff")

    art = _paint(sw, sh, strip)
    if y0 + sh <= h:
        roi = res[y0:y0 + sh, x0:x0 + sw]
        a = art[..., 3:4].astype(np.float32) / 255.0
        roi[:] = _u8(roi * (1 - a) + art[..., :3])
    lh, lw = max(4, int(0.07 * h)), int(0.15 * w)

    def live(p: QPainter):
        from .stickers import _rgba
        p.fillRect(QRectF(0, 0, lw, lh), _rgba(16, 22, 34, 215))
        p.setPen(Qt.NoPen)
        p.setBrush(_rgba(240, 48, 58, 255 if (t % 1.2) < 0.75 else 70))
        p.drawEllipse(QPointF(lh * 0.5, lh * 0.5), lh * 0.2, lh * 0.2)
        _text(p, QRectF(lh * 0.85, 0, lw - lh * 1.0, lh), tr("LIVE"), _font(SANS, lh * 0.58, QFont.Black, spacing=6), "#ffffff",
              Qt.AlignLeft | Qt.AlignVCenter)

    art = _paint(lw, lh, live)
    ly, lx = int(0.045 * h), int(0.035 * w)
    roi = res[ly:ly + lh, lx:lx + lw]
    a = art[..., 3:4].astype(np.float32) / 255.0
    roi[:] = _u8(roi * (1 - a) + art[..., :3])
    return res


# --- postage stamp ---------------------------------------------------------------------------

def _stamp_geometry(w: int, h: int):
    sh = 0.86 * h
    sw = min(sh * 0.8, 0.86 * w)
    sh = sw / 0.8
    edge = 0.07 * sw
    win = (sw - 2 * edge, sh - 2 * edge - 0.12 * sh)
    t = QTransform()
    t.translate(w / 2, h / 2)
    t.rotate(3.0)
    t.translate(-sw / 2, -sh / 2)
    return sw, sh, edge, win, t


def _stamp_art(w: int, h: int):
    from .stickers import _rgba
    sw, sh, edge, win, t = _stamp_geometry(w, h)
    paper = _u8(_vignette(_paper(w, h, (214, 226, 234), 17, 6.0, stains=0.12), 0.3))

    def body() -> QPainterPath:
        path = QPainterPath()
        path.addRect(QRectF(0, 0, sw, sh))
        r = sw * 0.017
        nx, ny = int(sw / (r * 3.4)), int(sh / (r * 3.4))
        holes = QPainterPath()
        for i in range(nx + 1):
            for y in (0, sh):
                holes.addEllipse(QPointF(sw * i / nx, y), r, r)
        for i in range(ny + 1):
            for x in (0, sw):
                holes.addEllipse(QPointF(x, sh * i / ny), r, r)
        return path.subtracted(holes)

    shape = body()

    def shadow(p: QPainter):
        p.setTransform(t)
        p.translate(sw * 0.012, sh * 0.014)
        p.fillPath(shape, _rgba(0, 0, 0, 120))

    paper = Layer(cv2.GaussianBlur(_paint(w, h, shadow), (0, 0), 0.008 * h)).onto(paper)

    def draw(p: QPainter):
        p.setTransform(t)
        hole = QPainterPath()
        hole.addRect(QRectF(edge, edge, win[0], win[1]))
        p.fillPath(shape.subtracted(hole), QColor("#fbf8f0"))
        p.setPen(QPen(QColor("#2f4f6f"), max(1.0, sw * 0.006)))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(edge, edge, win[0], win[1]))
        base = QRectF(edge, edge + win[1], win[0], sh - 2 * edge - win[1] + edge * 0.35)
        _text(p, base.adjusted(0, 0, -win[0] * 0.3, 0), tr("FUNNYLAND"), _font(SERIF, base.height() * 0.5, QFont.Bold, spacing=14),
              "#2f4f6f", Qt.AlignLeft | Qt.AlignVCenter)
        _text(p, base.adjusted(win[0] * 0.7, 0, 0, 0), "85", _font(SERIF, base.height() * 0.8, QFont.Black), "#b3261e",
              Qt.AlignRight | Qt.AlignVCenter)
        # postmark: ring with date and wavy lines, half on the stamp
        p.resetTransform()
        c = t.map(QPointF(sw * 0.02, sh * 0.86))
        r = sw * 0.2
        ink = _rgba(20, 20, 30, 150)
        p.setPen(QPen(ink, max(1.5, r * 0.035)))
        p.drawEllipse(c, r, r)
        p.drawEllipse(c, r * 0.68, r * 0.68)
        _text(p, QRectF(c.x() - r * 0.6, c.y() - r * 0.2, r * 1.2, r * 0.4), _today(), _font(SANS, r * 0.2, QFont.Bold), ink)
        font = _font(SANS, r * 0.15, QFont.Bold, spacing=20)
        p.setFont(font)
        label = "FUNNY FACES · POST ·"
        for i, ch in enumerate(label):
            a = math.radians(-200 + i * (220 / len(label)))
            p.save()
            p.translate(c.x() + math.cos(a) * r * 0.84, c.y() + math.sin(a) * r * 0.84)
            p.rotate(math.degrees(a) + 90)
            p.setPen(ink)
            p.drawText(QRectF(-r * 0.1, -r * 0.1, r * 0.2, r * 0.2), int(Qt.AlignCenter), ch)
            p.restore()
        p.setPen(QPen(ink, max(1.5, r * 0.035)))
        for i in range(5):
            y = c.y() - r * 0.5 + i * r * 0.25
            wave = QPainterPath()
            wave.moveTo(c.x() + r * 1.1, y)
            for k in range(1, 30):
                wave.lineTo(c.x() + r * 1.1 + k * r * 0.09, y + math.sin(k * 0.8) * r * 0.05)
            p.drawPath(wave)

    m = np.array([[t.m11(), t.m21(), t.m31()], [t.m12(), t.m22(), t.m32()]], np.float64)
    return paper, Layer(_paint(w, h, draw)), m


def _stamp(out, t, faces, ctx):
    h, w = out.shape[:2]
    paper, art, m = _cached(("stamp", w, h, language(), _today()), lambda: _stamp_art(w, h))
    sw, sh, edge, win, _ = _stamp_geometry(w, h)
    pic = _fit(out, (int(win[0]), int(win[1])), _focus(faces, w, h))
    m2 = m.copy()
    m2[:, 2] += m[:, 0] * edge + m[:, 1] * edge
    res = cv2.warpAffine(pic, m2, (w, h), dst=paper.copy(), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return art.onto(res)


@dataclass
class Frame:
    key: str
    name: str
    icon: str
    fn: Callable | None  # (picture, t, faces, ctx) -> picture
    animated: bool = False


FRAMES: list[Frame] = [
    Frame("none", "No frame", "▫️", None),
    Frame("gold", "Museum", "🖼️", _gold),
    Frame("instant", "Instant photo", "📸", _instant),
    Frame("wanted", "Wanted", "🤠", _wanted),
    Frame("magazine", "Cover star", "📰", _magazine),
    Frame("news", "Breaking news", "📺", _news, animated=True),
    Frame("stamp", "Stamp", "✉️", _stamp),
]
FRAME_BY_KEY = {f.key: f for f in FRAMES}


def apply_frame(out: np.ndarray, key: str, t: float, faces, ctx) -> np.ndarray:
    fr = FRAME_BY_KEY.get(key)
    if fr is None or fr.fn is None or min(out.shape[:2]) < 32:
        return out
    return fr.fn(out, t, faces, ctx)
