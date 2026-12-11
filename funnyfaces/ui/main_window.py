"""Main window of Funny Faces (Windows 11 style)."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QScrollArea,
                               QSlider, QStackedWidget, QVBoxLayout, QWidget)

from ..colors import COLORS
from ..i18n import tr
from ..paths import asset, output_dir
from ..pipeline import Pipeline, to_qimage
from ..render import FilterState, render
from ..safety import may_save, protect_window
from ..stickers import STICKERS
from ..warps import WARPS
from .theme import Glyph, apply_mica, rgba, tokens, ui_font
from .widgets import (CommandButton, FilterChip, LastPhotoButton, OverlayButton, PreviewWidget, SelectorBar,
                      ShutterButton, hbox)

IMAGE_FILTER = tr("Images") + " (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
THUMB = 128


def read_image(path: str) -> np.ndarray | None:
    # cv2.imread cannot handle non-ASCII paths on Windows; decode from bytes instead.
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


BLOCKED_TEXT = tr("Content filter: this picture cannot be saved.")


def write_image(path: Path, img: np.ndarray) -> bool:
    ok, buf = cv2.imencode(path.suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if ok:
        buf.tofile(str(path))
    return ok


class Root(QWidget):
    """Window background: transparent over Mica, solid color otherwise."""

    def __init__(self, mica: bool):
        super().__init__()
        self.mica = mica

    def paintEvent(self, e):
        if not self.mica:
            QPainter(self).fillRect(self.rect(), tokens().fallback_bg)


class Card(QWidget):
    def paintEvent(self, e):
        t = tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(t.stroke, 1))
        p.setBrush(t.layer)
        p.drawRoundedRect(r, 8, 8)


class Stage(PreviewWidget):
    """Preview with floating camera controls on the right edge."""

    def __init__(self):
        super().__init__()
        self.btn_timer = OverlayButton(Glyph.TIMER, tr("Self-timer, 3 seconds"), checkable=True, parent=self)
        self.btn_mirror = OverlayButton(Glyph.MIRROR, tr("Mirror"), checkable=True, parent=self)
        self.btn_mirror.setChecked(True)
        self.shutter = ShutterButton(self)
        self.last_photo = LastPhotoButton(self)

    def resizeEvent(self, e):
        w, h = self.width(), self.height()
        x = w - 16
        self.btn_timer.move(x - 40, 16)
        self.btn_mirror.move(x - 40, 64)
        self.shutter.move(x - 54, h // 2 - 34)
        self.last_photo.move(x - 42, h - 60)
        super().resizeEvent(e)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Funny Faces")
        self.resize(1280, 860)
        self.setMinimumSize(960, 680)
        self.setAcceptDrops(True)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.mica = apply_mica(self, tokens().dark)
        if not self.mica:
            self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.state = FilterState()
        self.pipeline: Pipeline | None = None
        self.photo_path: str | None = None
        self.last_saved: Path | None = None
        self.countdown_left = 0
        self._build()
        self._shortcuts()
        self._thumb_timer = QTimer(self, interval=1200, timeout=self.refresh_thumbs)
        self._thumb_timer.start()
        # Youth protection: while the preview looks explicit, the window cannot be captured.
        self._capture_blocked = False
        self._explicit_until = 0.0
        self._guard_timer = QTimer(self, interval=300, timeout=self._guard_preview)
        self._guard_timer.start()
        self._load_last_photo()
        QTimer.singleShot(0, self.start_live)

    # ---------------------------------------------------------------- layout
    def _build(self):
        root = Root(self.mica)
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(16, 10, 16, 16)
        v.setSpacing(12)

        icon = QLabel()
        icon.setPixmap(QPixmap(asset("icon.png")).scaled(20, 20, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        title = QLabel("Funny Faces")
        title.setFont(ui_font(14, display=True))
        self.mode = SelectorBar([(Glyph.CAMERA, tr("Camera")), (Glyph.PHOTO, tr("Edit photo"))])
        self.mode.changed.connect(lambda i: self.start_live() if i == 0 else self.open_photo())
        self.btn_open = CommandButton(Glyph.OPEN, tr("Open"), tr("Open photo (Ctrl+O)"))
        self.btn_open.clicked.connect(lambda: self.open_photo())
        self.btn_gallery = CommandButton(Glyph.FOLDER, tr("My photos"), tr("Open the folder with your photos"))
        self.btn_gallery.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(output_dir()))))
        top = hbox(icon, 4, title, None, self.mode, None, self.btn_open, self.btn_gallery, spacing=6)
        # keep the selector centered: equal side widths
        v.addLayout(top)

        self.stage = Stage()
        self.stage.clicked_empty.connect(lambda: self.open_photo())
        self.stage.btn_mirror.toggled.connect(lambda on: self.state.update(mirror=on))
        self.stage.shutter.clicked.connect(self.on_shutter)
        self.stage.last_photo.clicked.connect(self._open_last)
        v.addWidget(self.stage, 1)

        card = Card()
        cv = QVBoxLayout(card)
        cv.setContentsMargins(12, 6, 12, 8)
        cv.setSpacing(2)
        self.cats = SelectorBar([("", tr("Warp face")), ("", tr("Colors")), ("", tr("Accessories"))])
        self.cats.changed.connect(self._set_category)
        self.strength_label = QLabel(tr("Strength"))
        self.strength_label.setStyleSheet(f"color: {rgba(tokens().text2)}; font-size: 13px;")
        self.strength = QSlider(Qt.Horizontal)
        self.strength.setRange(10, 100)
        self.strength.setValue(int(self.state.strength * 100))
        self.strength.setFixedWidth(160)
        self.strength.valueChanged.connect(lambda val: self.state.update(strength=val / 100))
        self.btn_random = CommandButton(Glyph.SHUFFLE, tr("Random"), tr("Random combination (R)"))
        self.btn_random.clicked.connect(self.randomize)
        self.btn_reset = CommandButton(Glyph.RESET, tr("Reset"), tr("Remove all filters (Esc)"))
        self.btn_reset.clicked.connect(self.reset_filters)
        cv.addLayout(hbox(self.cats, None, self.strength_label, self.strength, 16, self.btn_random,
                          self.btn_reset, spacing=6))

        self.strips = QStackedWidget()
        self.strips.setFixedHeight(120)
        self.warp_group, self.warp_chips = self._strip([(tr(w.name), w.icon) for w in WARPS], True)
        self.warp_group.idClicked.connect(lambda i: self.state.update(warp=WARPS[i].key))
        self.color_group, self.color_chips = self._strip([(tr(c.name), c.icon) for c in COLORS], True)
        self.color_group.idClicked.connect(lambda i: self.state.update(color=COLORS[i].key))
        self.sticker_group, self.sticker_chips = self._strip([(tr(s.name), s.icon) for s in STICKERS], False)
        self.sticker_group.idToggled.connect(lambda i, on: self.state.toggle_sticker(STICKERS[i].key, on))
        self.warp_chips[0].setChecked(True)
        self.color_chips[0].setChecked(True)
        cv.addWidget(self.strips)
        v.addWidget(card)

    def _strip(self, items, exclusive):
        group = QButtonGroup(self)
        group.setExclusive(exclusive)
        holder = QWidget()
        lay = QHBoxLayout(holder)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        chips = []
        for i, (name, emoji) in enumerate(items):
            c = FilterChip(name, emoji)
            group.addButton(c, i)
            lay.addWidget(c)
            chips.append(c)
        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(holder)
        self.strips.addWidget(scroll)
        return group, chips

    def _set_category(self, i):
        self.strips.setCurrentIndex(i)
        self.strength.setVisible(i == 0)
        self.strength_label.setVisible(i == 0)
        self.refresh_thumbs()

    def set_page(self, i: int):
        self.cats.set_index(i)
        self._set_category(i)

    def _shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.on_shutter)
        QShortcut(QKeySequence.Open, self, activated=lambda: self.open_photo())
        QShortcut(QKeySequence.Save, self, activated=self.save_current)
        QShortcut(QKeySequence(Qt.Key_R), self, activated=self.randomize)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.reset_filters)

    # ---------------------------------------------------------------- content filter
    def _guard_preview(self):
        if not self.pipeline:
            return
        raw = self.pipeline.last_raw()
        now = time.monotonic()
        if not may_save(self.pipeline.last_frame(), raw[0] if raw else None):
            self._explicit_until = now + 3.0  # stay protected a little longer than the picture
        block = now < self._explicit_until
        if block != self._capture_blocked and (protect_window(int(self.winId()), block) or not block):
            self._capture_blocked = block

    # ---------------------------------------------------------------- thumbnails
    def refresh_thumbs(self):
        if not self.pipeline:
            return
        raw = self.pipeline.last_raw()
        if raw is None:
            return
        frame, faces = raw
        h, w = frame.shape[:2]
        if faces:
            f = faces[0]
            x0, y0 = f[:, 0].min(), f[:, 1].min()
            x1, y1 = f[:, 0].max(), f[:, 1].max()
            size = max(x1 - x0, y1 - y0) * 1.9
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - size * 0.06
        else:
            size = min(h, w)
            cx, cy = w / 2, h / 2
        size = min(size, w, h)
        x0 = int(np.clip(cx - size / 2, 0, w - size))
        y0 = int(np.clip(cy - size / 2, 0, h - size))
        size = int(size)
        s = THUMB / max(size, 1)
        crop = cv2.resize(frame[y0:y0 + size, x0:x0 + size], (THUMB, THUMB), interpolation=cv2.INTER_AREA)
        fs = [(ff - np.array([x0, y0, 0], np.float32)) * s for ff in faces]
        tnow = time.monotonic()
        page = self.strips.currentIndex()
        if page == 0:
            jobs = [(c, FilterState(warp=w.key, strength=0.9)) for c, w in zip(self.warp_chips, WARPS)]
        elif page == 1:
            jobs = [(c, FilterState(color=col.key)) for c, col in zip(self.color_chips, COLORS)]
        else:
            jobs = [(c, FilterState(stickers={st.key})) for c, st in zip(self.sticker_chips, STICKERS)]
        for chip, st in jobs:
            try:
                chip.set_thumb(to_qimage(render(crop, fs, st, tnow)))
            except Exception:
                chip.set_thumb(to_qimage(crop))

    # ---------------------------------------------------------------- sources
    def _stop_pipeline(self):
        if self.pipeline:
            self.pipeline.frame_ready.disconnect()
            self.pipeline.requestInterruption()
            self.pipeline.wait(3000)
            self.pipeline = None

    def _start(self, photo: np.ndarray | None):
        if photo is not None and not may_save(photo):  # protect before the first frame is shown
            self._explicit_until = time.monotonic() + 3.0
            self._capture_blocked = protect_window(int(self.winId()), True)
        self._stop_pipeline()
        self.stage.set_image(None)
        self.pipeline = Pipeline(self.state, photo=photo)
        self.pipeline.frame_ready.connect(self.on_frame)
        self.pipeline.failed.connect(self.on_failed)
        self.pipeline.start()
        QTimer.singleShot(700, self.refresh_thumbs)

    def start_live(self):
        self.mode.set_index(0)
        self.photo_path = None
        self.stage.btn_mirror.show()
        self.stage.btn_timer.show()
        self.stage.shutter.glyph = ""
        self.stage.shutter.setToolTip(tr("Take photo (Space)"))
        self.stage.empty_glyph = Glyph.CAMERA
        self.stage.empty_title = tr("Starting camera …")
        self.stage.empty_text = ""
        self.stage.empty_action = ""
        self._thumb_timer.start()
        self._start(None)

    def open_photo(self, path: str | None = None):
        if not path:
            start = str(Path.home() / "Pictures")
            path, _ = QFileDialog.getOpenFileName(self, tr("Open photo"), start, IMAGE_FILTER)
            if not path:
                self.mode.set_index(1 if self.photo_path else 0)
                return
        img = read_image(path)
        if img is None:
            self.stage.show_toast(tr("Sorry, this picture cannot be opened"))
            return
        self.photo_path = path
        self.mode.set_index(1)
        self.stage.btn_mirror.hide()
        self.stage.btn_timer.hide()
        self.stage.shutter.glyph = Glyph.SAVE
        self.stage.shutter.setToolTip(tr("Save edited photo (Ctrl+S)"))
        self.stage.empty_glyph = Glyph.PHOTO
        self.stage.empty_title = tr("Looking for faces …")
        self.stage.empty_text = ""
        self.stage.empty_action = ""
        self._thumb_timer.stop()  # a still photo only needs its thumbnails once
        self._start(img)
        QTimer.singleShot(1500, self.refresh_thumbs)

    def on_frame(self, img: QImage, n_faces: int):
        if n_faces:
            self.stage.hint = ""
        elif self.photo_path is None:
            self.stage.hint = tr("No face detected – look into the camera")
        else:
            self.stage.hint = tr("No face was found in this photo")
        self.stage.set_image(img)

    def on_failed(self, msg: str):
        self.stage.set_image(None)
        if self.photo_path is None:
            self.stage.empty_glyph = Glyph.CAMERA
            self.stage.empty_title = tr("No camera found")
            self.stage.empty_text = tr("Connect a webcam, or allow desktop apps to use the camera "
                                       "under Settings › Privacy & security › Camera.")
            self.stage.empty_action = tr("Open photo")
        else:
            self.stage.empty_title = tr("That did not work")
            self.stage.empty_text = msg
        self.stage.update()

    # ---------------------------------------------------------------- actions
    def on_shutter(self):
        if not self.pipeline:
            return
        if self.photo_path is not None:
            self.save_current()
            return
        if self.countdown_left:
            return
        if self.stage.btn_timer.isChecked():
            self.countdown_left = 3
            self.stage.countdown = 3
            self.stage.update()
            QTimer.singleShot(1000, self._tick)
        else:
            self._capture()

    def _tick(self):
        self.countdown_left -= 1
        self.stage.countdown = self.countdown_left
        self.stage.update()
        if self.countdown_left > 0:
            QTimer.singleShot(1000, self._tick)
        else:
            self._capture()

    def _capture(self):
        frame = self.pipeline.last_frame() if self.pipeline else None
        if frame is None:
            return
        raw = self.pipeline.last_raw()
        if not may_save(frame, raw[0] if raw else None):
            self.stage.show_toast(BLOCKED_TEXT)
            return
        self.stage.do_flash()
        path = output_dir() / time.strftime("FunnyFace_%Y-%m-%d_%H-%M-%S.jpg")
        if write_image(path, frame):
            self._set_last(path, frame)
            self.stage.show_toast(tr("Saved to Pictures › Funny Faces"))

    def save_current(self):
        if not self.pipeline:
            return
        if self.photo_path is None:
            self._capture()
            return
        img = self.pipeline.render_full_photo()
        if img is None:
            return
        if not may_save(img, self.pipeline.photo):  # the filtered and the original picture
            self.stage.show_toast(BLOCKED_TEXT)
            return
        default = str(output_dir() / f"{Path(self.photo_path).stem}_funny.jpg")
        path, _ = QFileDialog.getSaveFileName(self, tr("Save photo"), default, "JPEG (*.jpg);;PNG (*.png)")
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            p = p.with_suffix(".jpg")
        if write_image(p, img):
            self._set_last(p, img)
            self.stage.do_flash()
            self.stage.show_toast(tr("Saved: {name}").format(name=p.name))
        else:
            self.stage.show_toast(tr("Saving failed"))

    def randomize(self):
        wi = random.randrange(1, len(WARPS))
        ci = random.choice([0, 0, random.randrange(1, len(COLORS))])
        self.warp_chips[wi].setChecked(True)
        self.color_chips[ci].setChecked(True)
        picks = set(random.sample(range(len(STICKERS)), random.randint(1, 2)))
        for i, c in enumerate(self.sticker_chips):
            c.setChecked(i in picks)
        self.state.update(warp=WARPS[wi].key, color=COLORS[ci].key)

    def reset_filters(self):
        self.warp_chips[0].setChecked(True)
        self.color_chips[0].setChecked(True)
        for c in self.sticker_chips:
            c.setChecked(False)
        self.state.update(warp="none", color="none", stickers=set())

    # ---------------------------------------------------------------- last photo
    def _set_last(self, path: Path, img: np.ndarray):
        self.last_saved = path
        h, w = img.shape[:2]
        side = min(h, w)
        sq = img[(h - side) // 2:(h + side) // 2, (w - side) // 2:(w + side) // 2]
        self.stage.last_photo.set_image(to_qimage(cv2.resize(sq, (88, 88), interpolation=cv2.INTER_AREA)))

    def _load_last_photo(self):
        try:
            files = sorted((p for p in output_dir().iterdir() if p.suffix.lower() in IMAGE_EXT),
                           key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            return
        if files:
            img = read_image(str(files[0]))
            if img is not None:
                self._set_last(files[0], img)

    def _open_last(self):
        if self.last_saved:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_saved)))

    # ---------------------------------------------------------------- misc
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            p = url.toLocalFile()
            if os.path.splitext(p)[1].lower() in IMAGE_EXT:
                self.open_photo(p)
                break

    def closeEvent(self, e):
        self._stop_pipeline()
        super().closeEvent(e)

