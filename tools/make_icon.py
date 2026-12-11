"""Draws the app icon (funnyfaces/assets/icon.ico) with QPainter."""
import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen

OUT = Path(__file__).resolve().parents[1] / "funnyfaces" / "assets"


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 256
    g = QLinearGradient(0, 0, size, size)
    g.setColorAt(0, QColor("#8b5cf6"))
    g.setColorAt(1, QColor("#ec4899"))
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawRoundedRect(QRectF(8 * s, 8 * s, 240 * s, 240 * s), 56 * s, 56 * s)
    # face
    p.setBrush(QColor("#ffd54f"))
    p.drawEllipse(QPointF(128 * s, 134 * s), 84 * s, 84 * s)
    # eyes: one big, one small
    p.setBrush(QColor("white"))
    p.drawEllipse(QPointF(96 * s, 112 * s), 26 * s, 26 * s)
    p.drawEllipse(QPointF(162 * s, 116 * s), 15 * s, 15 * s)
    p.setBrush(QColor("#1b1b22"))
    p.drawEllipse(QPointF(102 * s, 116 * s), 12 * s, 12 * s)
    p.drawEllipse(QPointF(160 * s, 118 * s), 7 * s, 7 * s)
    # moustache
    m = QPainterPath()
    m.moveTo(128 * s, 160 * s)
    m.cubicTo(150 * s, 140 * s, 190 * s, 150 * s, 196 * s, 172 * s)
    m.cubicTo(176 * s, 166 * s, 150 * s, 178 * s, 128 * s, 170 * s)
    m.cubicTo(106 * s, 178 * s, 80 * s, 166 * s, 60 * s, 172 * s)
    m.cubicTo(66 * s, 150 * s, 106 * s, 140 * s, 128 * s, 160 * s)
    p.setBrush(QColor("#4a2a12"))
    p.drawPath(m)
    # tongue smile
    p.setPen(QPen(QColor("#1b1b22"), 7 * s, Qt.SolidLine, Qt.RoundCap))
    p.setBrush(Qt.NoBrush)
    p.drawArc(QRectF(96 * s, 160 * s, 64 * s, 40 * s), 200 * 16, 140 * 16)
    p.end()
    return img


def main():
    app = QGuiApplication(sys.argv)  # noqa: F841
    OUT.mkdir(parents=True, exist_ok=True)
    draw(256).save(str(OUT / "icon.png"))
    draw(256).save(str(OUT / "icon.ico"))


if __name__ == "__main__":
    main()
