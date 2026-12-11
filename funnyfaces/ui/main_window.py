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

from .. import clip
from ..backdrops import BACKDROPS
from ..colors import COLORS
from ..context import Context
from ..frames import FRAMES
from ..i18n import tr
from ..magic import MAGIC_BY_KEY, MAGICS
from ..masks import MASKS
from ..paths import asset, output_dir
from ..pipeline import Pipeline, to_qimage
from ..render import FilterState, render
from ..safety import may_save, protect_window
from ..stickers import STICKERS
from ..warps import WARPS
from .theme import Glyph, apply_mica, rgba, tokens, ui_font
from .widgets import (CommandButton, FilterChip, LastPhotoButton, OverlayButton, PillButton, PreviewWidget,
                      SelectorBar, ShutterButton, hbox)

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
        self.btn_clip = OverlayButton(Glyph.VIDEO, tr("Record a clip, 3 seconds"), parent=self)
        self.btn_format = PillButton("", "MP4", tr("Clip format: MP4 or GIF"), parent=self)
        self.btn_plate = PillButton(Glyph.BACKGROUND, tr("Record background"),
                                    tr("Step out of the picture for a moment: ghost, cloak and invisible head "
                                       "then show what is really behind you"), parent=self)
        self.btn_plate.hide()
        self.shutter = ShutterButton(self)
        self.last_photo = LastPhotoButton(self)

    def resizeEvent(self, e):
        w, h = self.width(), self.height()
        x = w - 16
        self.btn_timer.move(x - 40, 16)
        self.btn_mirror.move(x - 40, 64)
        self.btn_clip.move(x - 40, h // 2 + 52)
        self.btn_format.move(x - 20 - self.btn_format.width() // 2, h // 2 + 100)
        self.btn_plate.move(16, h - 56)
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
        self._countdown_then = None
        self._clip_end = 0.0
        self.plate: np.ndarray | None = None      # recorded background, kept while the app runs
        self.clip_format = "mp4"
        self._thumb_ctx = Context(live=False)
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
        self.stage.btn_clip.clicked.connect(self.record_clip)
        self.stage.btn_format.clicked.connect(self._toggle_format)
        self.stage.btn_plate.clicked.connect(self.record_plate)
        v.addWidget(self.stage, 1)

        card = Card()
        cv = QVBoxLayout(card)
        cv.setContentsMargins(12, 6, 12, 8)
        cv.setSpacing(2)
        self.cats = SelectorBar([("", tr("Warp face")), ("", tr("Colors")), ("", tr("Accessories")), ("", tr("Masks")),
                                 ("", tr("Magic")), ("", tr("Backdrops")), ("", tr("Frames"))])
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
        self.mask_group, self.mask_chips = self._strip([(tr(m.name), m.icon) for m in MASKS], True)
        self.mask_group.idClicked.connect(lambda i: self.state.update(mask=MASKS[i].key))
        self.magic_group, self.magic_chips = self._strip([(tr(m.name), m.icon) for m in MAGICS], True)
        self.magic_group.idClicked.connect(lambda i: self._set_magic(MAGICS[i].key))
        self.backdrop_group, self.backdrop_chips = self._strip([(tr(b.name), b.icon) for b in BACKDROPS], True)
        self.backdrop_group.idClicked.connect(lambda i: self.state.update(backdrop=BACKDROPS[i].key))
        self.frame_group, self.frame_chips = self._strip([(tr(f.name), f.icon) for f in FRAMES], True)
        self.frame_group.idClicked.connect(lambda i: self.state.update(frame=FRAMES[i].key))
        for chips in (self.warp_chips, self.color_chips, self.mask_chips, self.magic_chips, self.backdrop_chips,
                      self.frame_chips):
            chips[0].setChecked(True)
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
        elif page == 2:
            jobs = [(c, FilterState(stickers={st.key})) for c, st in zip(self.sticker_chips, STICKERS)]
        elif page == 3:
            jobs = [(c, FilterState(mask=m.key)) for c, m in zip(self.mask_chips, MASKS)]
        elif page == 4:
            jobs = [(c, FilterState(magic=m.key)) for c, m in zip(self.magic_chips, MAGICS)]
        elif page == 5:
            jobs = [(c, FilterState(backdrop=b.key)) for c, b in zip(self.backdrop_chips, BACKDROPS)]
        else:
            jobs = [(c, FilterState(frame=f.key)) for c, f in zip(self.frame_chips, FRAMES)]
        ctx = self._thumb_ctx
        ctx.set_expressions(self.pipeline.blend)
        ctx.person_override = None
        if page >= 4:  # these need to know where the person is: find out once for all thumbnails
            try:
                ctx.begin(crop, False, tnow)
                ctx.person_override = ctx.person()
            except Exception:
                pass
        for chip, st in jobs:
            st.mirror = False
            try:
                chip.set_thumb(to_qimage(render(crop, fs, st, tnow, ctx)))
            except Exception:
                chip.set_thumb(to_qimage(crop))
        ctx.person_override = None

    # ---------------------------------------------------------------- sources
    def _stop_pipeline(self):
        if self.pipeline:
            for sig in (self.pipeline.frame_ready, self.pipeline.plate_done, self.pipeline.clip_done):
                sig.disconnect()
            self.stage.recording = 0.0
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
        if photo is None and self.plate is not None:
            self.pipeline.ctx.set_plate(self.plate)
        self.pipeline.frame_ready.connect(self.on_frame)
        self.pipeline.failed.connect(self.on_failed)
        self.pipeline.plate_done.connect(self._on_plate)
        self.pipeline.clip_done.connect(self._on_clip)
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
        self._set_live_only(True)
        self._start(None)
        self._update_plate_button()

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
        self._set_live_only(False)
        self._start(img)
        self._update_plate_button()
        QTimer.singleShot(1500, self.refresh_thumbs)

    def on_frame(self, img: QImage, n_faces: int):
        if self.state.magic == "swap" and n_faces < 2:
            self.stage.hint = tr("Face swap needs two faces in the picture")
        elif n_faces:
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
            self._countdown(self._capture)
        else:
            self._capture()

    def _countdown(self, then, seconds: int = 3):
        self._countdown_then = then
        self.countdown_left = seconds
        self.stage.countdown = seconds
        self.stage.update()
        QTimer.singleShot(1000, self._tick)

    def _tick(self):
        self.countdown_left -= 1
        self.stage.countdown = self.countdown_left
        self.stage.update()
        if self.countdown_left > 0:
            QTimer.singleShot(1000, self._tick)
        elif self._countdown_then:
            then, self._countdown_then = self._countdown_then, None
            then()

    # ---------------------------------------------------------------- magic: recording the background
    def _set_magic(self, key: str):
        self.state.update(magic=key)
        if self.pipeline:
            self.pipeline.reset_effects()
        self._update_plate_button()
        fx = MAGIC_BY_KEY.get(key)
        if fx and fx.plate and self.photo_path is None and self.plate is None:
            self.stage.show_toast(tr("Tip: record the background for real transparency"), 4200)
        elif fx and fx.plate and self.photo_path is not None:
            self.stage.show_toast(tr("In a photo, what is behind you can only be guessed"), 4200)

    def _set_live_only(self, live: bool):
        """Effects that need a moving picture cannot be chosen for a photo."""
        for chip, fx in zip(self.magic_chips, MAGICS):
            chip.setEnabled(live or not fx.live_only)
            if not chip.isEnabled() and chip.isChecked():
                self.magic_chips[0].setChecked(True)
                self.state.update(magic="none")

    def _update_plate_button(self):
        btn = self.stage.btn_plate
        btn.set_label(tr("Record background again") if self.plate is not None else tr("Record background"))
        btn.move(16, self.stage.height() - 56)
        btn.setVisible(self.photo_path is None and self.state.wants_plate())

    def record_plate(self):
        if not self.pipeline or self.photo_path is not None or self.countdown_left:
            return
        self.stage.show_toast(tr("Step out of the picture …"), 3200)
        self._countdown(lambda: self.pipeline and self.pipeline.request_plate())

    def _on_plate(self, ok: bool):
        if ok and self.pipeline:
            self.plate = self.pipeline.ctx.plate
            self.stage.do_flash()
            self.stage.show_toast(tr("Background recorded – come back in!"), 3200)
        else:
            self.stage.show_toast(tr("Somebody is still in the picture. Step out and try again."), 4200)
        self._update_plate_button()

    # ---------------------------------------------------------------- clips
    def _toggle_format(self):
        self.clip_format = "gif" if self.clip_format == "mp4" else "mp4"
        btn = self.stage.btn_format
        btn.set_label(self.clip_format.upper())
        btn.move(self.stage.width() - 36 - btn.width() // 2, btn.y())

    def record_clip(self):
        if not self.pipeline or self.pipeline.recording or self.countdown_left:
            return
        self.pipeline.start_recording(clip.SECONDS)
        self._clip_end = time.monotonic() + clip.SECONDS
        self._clip_tick()

    def _clip_tick(self):
        left = self._clip_end - time.monotonic()
        self.stage.recording = max(0.0, left) if self.pipeline and self.pipeline.recording else 0.0
        self.stage.update()
        if self.stage.recording > 0:
            QTimer.singleShot(100, self._clip_tick)

    def _on_clip(self, frames):
        self.stage.recording = 0.0
        if not frames:
            return
        # youth protection: every fifth frame is checked, like a photo
        raw = self.pipeline.last_raw() if self.pipeline else None
        if not may_save(*frames[::5], raw[0] if raw else None):
            self.stage.show_toast(BLOCKED_TEXT)
            return
        fps = len(frames) / clip.SECONDS
        path = output_dir() / time.strftime(f"FunnyFace_%Y-%m-%d_%H-%M-%S.{self.clip_format}")
        ok = (clip.write_gif if self.clip_format == "gif" else clip.write_mp4)(path, frames, fps)
        if ok:
            self._set_last(path, frames[len(frames) // 2])
            self.stage.show_toast(tr("Clip saved to Pictures › Funny Faces"))
        else:
            self.stage.show_toast(tr("Saving failed"))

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
        mi = 0
        if random.random() < 0.4:  # a mask instead of a deformation and accessories
            mi, wi, picks = random.randrange(1, len(MASKS)), 0, set()
            self.warp_chips[0].setChecked(True)
        fi = random.choice([0, 0, 0, random.randrange(1, len(FRAMES))])
        for i, c in enumerate(self.sticker_chips):
            c.setChecked(i in picks)
        self.mask_chips[mi].setChecked(True)
        self.frame_chips[fi].setChecked(True)
        self.state.update(warp=WARPS[wi].key, color=COLORS[ci].key, mask=MASKS[mi].key, frame=FRAMES[fi].key)

    def reset_filters(self):
        self.warp_chips[0].setChecked(True)
        self.color_chips[0].setChecked(True)
        for c in self.sticker_chips:
            c.setChecked(False)
        for chips in (self.mask_chips, self.magic_chips, self.backdrop_chips, self.frame_chips):
            chips[0].setChecked(True)
        self.state.update(warp="none", color="none", stickers=set(), mask="none", magic="none", backdrop="none",
                          frame="none")
        if self.pipeline:
            self.pipeline.reset_effects()
        self._update_plate_button()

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
        self._thumb_ctx.close()
        super().closeEvent(e)

