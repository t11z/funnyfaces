"""Custom painted widgets in Windows 11 (Fluent) style."""
from __future__ import annotations

from PySide6.QtCore import (Property, QEasingCurve, QPointF, QPropertyAnimation, QRectF, QSize, Qt,
                            QTimer, Signal)
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QSizePolicy, QWidget

from ..i18n import tr
from .theme import icon_font, tokens, ui_font


def _hover_mixin_init(w):
    w._hover = False
    w.setCursor(Qt.PointingHandCursor)
    w.setAttribute(Qt.WA_Hover, True)


class _Hoverable(QAbstractButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        _hover_mixin_init(self)

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()


class CommandButton(_Hoverable):
    """Subtle Fluent button: icon glyph plus optional text, transparent until hovered."""

    def __init__(self, glyph: str, text: str = "", tooltip: str = "", parent=None):
        super().__init__(parent)
        self.glyph = glyph
        self.label = text
        self.setToolTip(tooltip or text)
        self.setFixedHeight(36)
        fm_w = self.fontMetrics().horizontalAdvance(text) if text else 0
        self.setFixedWidth(36 if not text else 44 + fm_w + 14)

    def paintEvent(self, e):
        t = tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self._hover or self.isChecked() or self.isDown():
            p.setPen(Qt.NoPen)
            c = QColor(t.control_hover)
            if self.isDown():
                c.setAlpha(int(c.alpha() * 0.6))
            p.setBrush(c)
            p.drawRoundedRect(r, 6, 6)
        col = t.text if self.isEnabled() else t.text3
        if self.isChecked():
            col = t.accent
        p.setPen(col)
        p.setFont(icon_font(16))
        p.drawText(QRectF(0, 0, 36 if not self.label else 40, self.height()), Qt.AlignCenter, self.glyph)
        if self.label:
            p.setFont(ui_font(14))
            p.setPen(t.text if self.isEnabled() else t.text3)
            p.drawText(QRectF(38, 0, self.width() - 38, self.height()), Qt.AlignVCenter | Qt.AlignLeft,
                       self.label)


class SelectorBar(QWidget):
    """Fluent SelectorBar / Pivot: text items, the selected one gets an accent pill underneath."""

    changed = Signal(int)

    def __init__(self, items: list[tuple[str, str]], size=14, parent=None):
        super().__init__(parent)
        self.items = items  # (glyph or "", text)
        self.index = 0
        self.size = size
        self._hover = -1
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(40)
        self._rects: list[QRectF] = []
        self._layout()

    def _layout(self):
        x = 0
        self._rects = []
        f = ui_font(self.size, QFont.DemiBold)
        from PySide6.QtGui import QFontMetrics

        fm = QFontMetrics(f)
        for g, text in self.items:
            w = fm.horizontalAdvance(text) + 28 + (24 if g else 0)
            self._rects.append(QRectF(x, 0, w, 40))
            x += w + 4
        self.setFixedWidth(int(x))

    def set_index(self, i: int, emit=False):
        if i != self.index:
            self.index = i
            self.update()
            if emit:
                self.changed.emit(i)

    def _hit(self, pos):
        for i, r in enumerate(self._rects):
            if r.contains(pos):
                return i
        return -1

    def mouseMoveEvent(self, e):
        h = self._hit(e.position())
        if h != self._hover:
            self._hover = h
            self.update()

    def leaveEvent(self, e):
        self._hover = -1
        self.update()

    def mouseReleaseEvent(self, e):
        i = self._hit(e.position())
        if i >= 0:
            self.set_index(i, emit=True)

    def paintEvent(self, e):
        t = tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        for i, ((g, text), r) in enumerate(zip(self.items, self._rects)):
            sel = i == self.index
            if i == self._hover and not sel:
                p.setPen(Qt.NoPen)
                p.setBrush(t.control_hover)
                p.drawRoundedRect(r.adjusted(0, 4, 0, -4), 6, 6)
            col = t.text if sel else t.text2
            p.setPen(col)
            x = r.left() + 14
            if g:
                p.setFont(icon_font(16))
                p.drawText(QRectF(x, 0, 20, 40), Qt.AlignCenter, g)
                x += 24
            p.setFont(ui_font(self.size, QFont.DemiBold if sel else QFont.Normal))
            p.drawText(QRectF(x, 0, r.right() - x, 40), Qt.AlignVCenter | Qt.AlignLeft, text)
            if sel:
                p.setPen(Qt.NoPen)
                p.setBrush(t.accent)
                bw = 16
                p.drawRoundedRect(QRectF(r.center().x() - bw / 2, 34, bw, 3), 1.5, 1.5)


class FilterChip(_Hoverable):
    """Round live thumbnail of a filter with its name below (like a camera app effect picker)."""

    SIZE = 64

    def __init__(self, label: str, emoji: str, parent=None):
        super().__init__(parent)
        self.label = label
        self.emoji = emoji
        self.thumb: QPixmap | None = None
        self.setCheckable(True)
        self.setToolTip(label)
        self.setFixedSize(94, 100)

    def set_thumb(self, img: QImage | None):
        self.thumb = QPixmap.fromImage(img) if img is not None else None
        self.update()

    def paintEvent(self, e):
        t = tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        s = self.SIZE
        c = QRectF((self.width() - s) / 2, 6, s, s)
        circle = QPainterPath()
        circle.addEllipse(c)
        if self.thumb is not None:
            p.save()
            p.setClipPath(circle)
            p.drawPixmap(c.toRect(), self.thumb)
            p.restore()
        else:
            p.fillPath(circle, t.control_hover)
        # small emoji badge for recognisability
        f = QFont("Segoe UI Emoji")
        f.setPixelSize(15)
        p.setFont(f)
        badge = QRectF(c.right() - 20, c.bottom() - 20, 24, 24)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#2b2b2b") if t.dark else QColor("#ffffff"))
        p.drawEllipse(badge)
        p.setPen(QColor("white"))
        p.drawText(badge, Qt.AlignCenter, self.emoji)
        if self.isChecked():
            p.setPen(QPen(t.accent, 3))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c.adjusted(-4, -4, 4, 4))
        elif self._hover:
            p.setPen(QPen(t.text3, 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c.adjusted(-3, -3, 3, 3))
        p.setFont(ui_font(12, QFont.DemiBold if self.isChecked() else QFont.Normal))
        p.setPen(t.text if self.isChecked() else t.text2)
        p.drawText(QRectF(0, c.bottom() + 8, self.width(), 20), Qt.AlignHCenter | Qt.AlignTop,
                   self.fontMetrics().elidedText(self.label, Qt.ElideRight, self.width()))


class ShutterButton(QAbstractButton):
    """Windows Camera style shutter: white ring, filled circle; shows a glyph in photo mode."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(68, 68)
        self.setCursor(Qt.PointingHandCursor)
        self._press = 0.0
        self.glyph = ""

    def _gp(self):
        return self._press

    def _sp(self, v):
        self._press = v
        self.update()

    press = Property(float, _gp, _sp)

    def _anim(self, to):
        a = QPropertyAnimation(self, b"press", self)
        a.setDuration(110)
        a.setEndValue(to)
        a.setEasingCurve(QEasingCurve.OutCubic)
        a.start(QPropertyAnimation.DeleteWhenStopped)

    def mousePressEvent(self, e):
        self._anim(1.0)
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        self._anim(0.0)
        super().mouseReleaseEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        p.setPen(QPen(QColor(255, 255, 255, 235), 3))
        p.setBrush(QColor(0, 0, 0, 40))
        p.drawEllipse(r)
        k = 6 + 4 * self._press
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255))
        inner = r.adjusted(k, k, -k, -k)
        p.drawEllipse(inner)
        if self.glyph:
            p.setPen(QColor("#1a1a1a"))
            p.setFont(icon_font(20))
            p.drawText(inner, Qt.AlignCenter, self.glyph)


class OverlayButton(_Hoverable):
    """Round translucent button that floats on top of the preview."""

    def __init__(self, glyph: str, tooltip: str, checkable=False, parent=None):
        super().__init__(parent)
        self.glyph = glyph
        self.setToolTip(tooltip)
        self.setCheckable(checkable)
        self.setFixedSize(40, 40)

    def paintEvent(self, e):
        t = tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(Qt.NoPen)
        if self.isChecked():
            p.setBrush(t.accent)
        else:
            p.setBrush(QColor(0, 0, 0, 150 if self._hover else 105))
        p.drawEllipse(r)
        p.setPen(t.on_accent if self.isChecked() else QColor("white"))
        p.setFont(icon_font(16))
        p.drawText(r, Qt.AlignCenter, self.glyph)


class PillButton(_Hoverable):
    """Translucent button with icon and text that floats on top of the preview."""

    def __init__(self, glyph: str, text: str, tooltip: str = "", parent=None):
        super().__init__(parent)
        self.glyph = glyph
        self.setToolTip(tooltip or text)
        self.setFixedHeight(40)
        self.set_label(text)

    def set_label(self, text: str):
        self.label = text
        from PySide6.QtGui import QFontMetrics

        self.setFixedWidth(QFontMetrics(ui_font(13, QFont.DemiBold)).horizontalAdvance(text) + (56 if self.glyph else 32))
        self.update()

    def paintEvent(self, e):
        t = tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 170 if self._hover else 125))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        p.setPen(QColor("white"))
        x = 16.0
        if self.glyph:
            p.setFont(icon_font(16))
            p.drawText(QRectF(12, 0, 24, self.height()), Qt.AlignCenter, self.glyph)
            x = 40.0
        p.setFont(ui_font(13, QFont.DemiBold))
        p.drawText(QRectF(x, 0, self.width() - x - 8, self.height()), Qt.AlignVCenter | Qt.AlignLeft, self.label)


class PreviewWidget(QWidget):
    """Shows the rendered frame with rounded corners plus overlays (countdown, flash, toast)."""

    clicked_empty = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image: QImage | None = None
        self.countdown = 0
        self.recording = 0.0  # seconds left while a clip is recorded
        self.flash = 0.0
        self.toast = ""
        self.hint = ""
        self.empty_glyph = ""
        self.empty_title = tr("Starting camera …")
        self.empty_text = ""
        self.empty_action = ""
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._toast_timer = QTimer(self, singleShot=True, timeout=self._clear_toast)
        self._flash_timer = QTimer(self, interval=16, timeout=self._fade_flash)
        self._action_rect = QRectF()

    def set_image(self, img: QImage | None):
        self.image = img
        self.update()

    def show_toast(self, text: str, ms: int = 2600):
        self.toast = text
        self._toast_timer.start(ms)
        self.update()

    def _clear_toast(self):
        self.toast = ""
        self.update()

    def do_flash(self):
        self.flash = 1.0
        self._flash_timer.start()

    def _fade_flash(self):
        self.flash = max(0.0, self.flash - 0.07)
        if self.flash <= 0:
            self._flash_timer.stop()
        self.update()

    def image_rect(self) -> QRectF:
        r = QRectF(self.rect())
        if not self.image:
            return r
        iw, ih = self.image.width(), self.image.height()
        s = max(r.width() / iw, r.height() / ih) if self.fill_mode() else min(r.width() / iw, r.height() / ih)
        w, h = iw * s, ih * s
        return QRectF(r.center().x() - w / 2, r.center().y() - h / 2, w, h)

    def fill_mode(self) -> bool:
        return False

    def mousePressEvent(self, e):
        if self.image is None and (self._action_rect.contains(e.position()) or not self.empty_action):
            self.clicked_empty.emit()

    def paintEvent(self, e):
        t = tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        full = QRectF(self.rect())
        stage = QPainterPath()
        stage.addRoundedRect(full, 8, 8)
        p.fillPath(stage, t.stage)

        if self.image is None:
            cy = full.center().y()
            p.setPen(t.text3)
            p.setFont(icon_font(48))
            p.drawText(QRectF(full.left(), cy - 110, full.width(), 60), Qt.AlignCenter, self.empty_glyph)
            p.setPen(t.text)
            p.setFont(ui_font(20, QFont.DemiBold, display=True))
            p.drawText(QRectF(full.left(), cy - 40, full.width(), 30), Qt.AlignCenter, self.empty_title)
            p.setPen(t.text2)
            p.setFont(ui_font(14))
            p.drawText(QRectF(full.left() + 60, cy, full.width() - 120, 50),
                       Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self.empty_text)
            if self.empty_action:
                p.setFont(ui_font(14, QFont.DemiBold))
                w = p.fontMetrics().horizontalAdvance(self.empty_action) + 40
                self._action_rect = QRectF(full.center().x() - w / 2, cy + 62, w, 34)
                p.setPen(Qt.NoPen)
                p.setBrush(t.accent)
                p.drawRoundedRect(self._action_rect, 5, 5)
                p.setPen(t.on_accent)
                p.drawText(self._action_rect, Qt.AlignCenter, self.empty_action)
        else:
            ir = self.image_rect()
            clip = QPainterPath()
            clip.addRoundedRect(ir.intersected(full), 8, 8)
            p.save()
            p.setClipPath(clip)
            p.drawImage(ir, self.image)
            if self.flash > 0:
                p.fillRect(ir, QColor(255, 255, 255, int(255 * self.flash)))
            p.restore()

        if self.hint and self.image is not None:
            self._pill(p, self.hint, full.center().x(), full.bottom() - 32)
        if self.countdown > 0:
            f = ui_font(int(min(full.width(), full.height()) * 0.3), QFont.DemiBold, display=True)
            path = QPainterPath()
            text = str(self.countdown)
            from PySide6.QtGui import QFontMetricsF

            fw = QFontMetricsF(f).horizontalAdvance(text)
            path.addText(QPointF(full.center().x() - fw / 2, full.center().y() + f.pixelSize() * 0.36), f, text)
            p.setPen(QPen(QColor(0, 0, 0, 60), 8))
            p.drawPath(path)
            p.fillPath(path, QColor(255, 255, 255))
        if self.recording > 0:
            text = tr("Recording … {seconds} s").format(seconds=max(1, int(self.recording + 0.999)))
            p.setFont(ui_font(13, QFont.DemiBold))
            w = p.fontMetrics().horizontalAdvance(text) + 52
            r = QRectF(full.left() + 16, full.top() + 16, w, 32)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(32, 32, 32, 210))
            p.drawRoundedRect(r, 16, 16)
            p.setBrush(QColor(240, 48, 58))
            p.drawEllipse(QPointF(r.left() + 18, r.center().y()), 6, 6)
            p.setPen(QColor("white"))
            p.drawText(r.adjusted(34, 0, -12, 0), Qt.AlignVCenter | Qt.AlignLeft, text)
        if self.toast:
            self._pill(p, self.toast, full.center().x(), full.top() + 30)

    def _pill(self, p: QPainter, text: str, cx: float, cy: float):
        p.setFont(ui_font(13))
        w = p.fontMetrics().horizontalAdvance(text) + 32
        r = QRectF(cx - w / 2, cy - 16, w, 32)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(32, 32, 32, 210))
        p.drawRoundedRect(r, 16, 16)
        p.setPen(QColor("white"))
        p.drawText(r, Qt.AlignCenter, text)


class LastPhotoButton(_Hoverable):
    """Round thumbnail of the latest photo, opens it on click."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(44, 44)
        self.pix: QPixmap | None = None
        self.setToolTip(tr("Open latest photo"))
        self.hide()

    def set_image(self, img: QImage):
        self.pix = QPixmap.fromImage(img)
        self.show()
        self.update()

    def paintEvent(self, e):
        if self.pix is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        r = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        path = QPainterPath()
        path.addRoundedRect(r, 8, 8)
        p.save()
        p.setClipPath(path)
        p.drawPixmap(r.toRect(), self.pix)
        p.restore()
        p.setPen(QPen(QColor(255, 255, 255, 230 if self._hover else 170), 2))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r, 8, 8)


def hbox(*widgets, spacing=8, margins=(0, 0, 0, 0)):
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    lay.setContentsMargins(*margins)
    for w in widgets:
        if w is None:
            lay.addStretch(1)
        elif isinstance(w, int):
            lay.addSpacing(w)
        else:
            lay.addWidget(w)
    return lay

