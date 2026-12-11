"""Background thread: grabs frames (camera or still photo), tracks faces and renders filters."""
from __future__ import annotations

import math
import os
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from . import clip
from .context import Context, Segmenter
from .i18n import tr
from .landmarks import Smoother
from .render import FilterState, render
from .tracker import FaceTracker

PREVIEW_MAX = 1600


def to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class _FakeCamera:
    """Plays a photo as if it were a webcam (gentle sway), for testing without a camera.
    Enabled with the environment variable FUNNYFACES_FAKE_CAM=<image path>."""

    def __init__(self, path: str):
        self.img = cv2.imread(path)
        if self.img is None:
            raise RuntimeError(f"Cannot read test image: {path}")
        s = 1280 / max(self.img.shape[:2])
        self.img = cv2.resize(self.img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        self.t0 = time.monotonic()

    def isOpened(self):
        return True

    def read(self):
        time.sleep(1 / 30)
        t = time.monotonic() - self.t0
        h, w = self.img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 6 * math.sin(t * 0.9), 1.0 + 0.04 * math.sin(t * 0.5))
        m[0, 2] += 25 * math.sin(t * 0.7)
        return True, cv2.warpAffine(self.img, m, (w, h), borderMode=cv2.BORDER_REFLECT)

    def release(self):
        pass


def open_camera(index: int = 0):
    fake = os.environ.get("FUNNYFACES_FAKE_CAM")
    if fake:
        return _FakeCamera(fake)
    for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


class Pipeline(QThread):
    frame_ready = Signal(QImage, int)  # rendered frame, number of faces
    failed = Signal(str)
    plate_done = Signal(bool)          # background recorded (False: somebody was still in the picture)
    clip_done = Signal(object)         # list of recorded frames
    PLATE_FRAMES = 6

    def __init__(self, state: FilterState, photo: np.ndarray | None = None, camera_index: int = 0):
        super().__init__()
        self.state = state
        self.photo = photo
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._last: np.ndarray | None = None
        self._raw: tuple[np.ndarray, list[np.ndarray]] | None = None
        self.photo_faces_full: list[np.ndarray] = []
        self.ctx = Context(live=photo is None)
        self.blend: list[dict] = []          # expression scores of the faces in _raw
        self._plate_frames: list[np.ndarray] | None = None
        self._reset = False
        self._rec: list[np.ndarray] | None = None
        self._rec_next = 0.0
        self._rec_end = 0.0

    # ------------------------------------------------------------------ requests from the GUI thread
    def request_plate(self):
        """Record the background from the next frames (nobody may be in the picture)."""
        self._plate_frames = []

    def reset_effects(self):
        """Forget trails and remembered frames, e.g. after another effect was chosen."""
        self._reset = True

    def start_recording(self, seconds: float = clip.SECONDS):
        now = time.monotonic()
        self._rec_next, self._rec_end = now, now + seconds
        self._rec = []

    @property
    def recording(self) -> bool:
        return self._rec is not None

    def _collect_plate(self, frame: np.ndarray, n_faces: int):
        frames = self._plate_frames
        if frames is None:
            return
        frames.append(frame.astype(np.float32))
        if len(frames) < self.PLATE_FRAMES:
            return
        self._plate_frames = None
        plate = np.clip(np.mean(frames, axis=0), 0, 255).astype(np.uint8)
        seg = Segmenter()
        try:
            covered = float((seg(plate) > 0.5).mean())
        finally:
            seg.close()
        ok = n_faces == 0 and covered < 0.015
        if ok:
            self.ctx.set_plate(plate)
        self.plate_done.emit(ok)

    @property
    def is_live(self) -> bool:
        return self.photo is None

    def last_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._last is None else self._last.copy()

    def last_raw(self):
        """Latest unfiltered frame and its face landmarks (for the filter thumbnails)."""
        with self._lock:
            return self._raw

    def run(self):
        try:
            if self.is_live:
                self._run_live()
            else:
                self._run_photo()
        except Exception as e:  # surface errors in the UI instead of dying silently
            self.failed.emit(str(e))

    def _publish(self, out: np.ndarray, n_faces: int):
        with self._lock:
            self._last = out
        rec = self._rec
        if rec is not None:
            now = time.monotonic()
            if now >= self._rec_next:
                rec.append(clip.shrink(out))
                self._rec_next += 1.0 / clip.FPS
            if now >= self._rec_end:
                self._rec = None
                self.clip_done.emit(rec)
        self.frame_ready.emit(to_qimage(out), n_faces)

    def _housekeeping(self):
        if self._reset:
            self._reset = False
            self.ctx.reset_time()

    def _run_live(self):
        cap = open_camera(self.camera_index)
        if cap is None:
            self.failed.emit(tr("No camera found."))
            return
        tracker = FaceTracker(video=True)
        smooth = Smoother()
        t0 = time.monotonic()
        misses = 0
        try:
            while not self.isInterruptionRequested():
                ok, frame = cap.read()
                if not ok or frame is None:
                    misses += 1
                    if misses > 50:
                        self.failed.emit(tr("The camera delivers no pictures."))
                        return
                    time.sleep(0.02)
                    continue
                misses = 0
                camera_frame = frame
                if self.state.mirror:
                    frame = cv2.flip(frame, 1)
                t = time.monotonic() - t0
                faces = smooth(tracker.detect(frame, int(t * 1000)), t)
                self.ctx.set_expressions(tracker.blend)
                with self._lock:
                    self._raw = (frame, faces)
                    self.blend = tracker.blend
                self._housekeeping()
                self._collect_plate(camera_frame, len(faces))
                self._publish(render(frame, faces, self.state, t, self.ctx), len(faces))
        finally:
            cap.release()
            tracker.close()
            self.ctx.close()

    def _run_photo(self):
        full = self.photo
        tracker = FaceTracker(video=False)
        try:
            # Detect on a moderately sized copy (more reliable for huge photos), then scale up.
            h, w = full.shape[:2]
            s_det = min(1.0, 1920 / max(h, w))
            det_img = cv2.resize(full, None, fx=s_det, fy=s_det, interpolation=cv2.INTER_AREA) if s_det < 1 else full
            faces_det = tracker.detect(det_img)
            self.blend = tracker.blend
        finally:
            tracker.close()
        self.ctx.set_expressions(self.blend)
        self.photo_faces_full = [f / s_det for f in faces_det]
        s_prev = min(1.0, PREVIEW_MAX / max(h, w))
        preview = cv2.resize(full, None, fx=s_prev, fy=s_prev, interpolation=cv2.INTER_AREA) if s_prev < 1 else full
        faces_prev = [f * s_prev for f in self.photo_faces_full]
        with self._lock:
            self._raw = (preview, faces_prev)
        t0 = time.monotonic()
        last_version = -1
        try:
            while not self.isInterruptionRequested():
                v = self.state.version
                if v != last_version or self.state.animated() or self.recording:
                    last_version = v
                    self._housekeeping()
                    self._publish(render(preview, faces_prev, self.state, time.monotonic() - t0, self.ctx),
                                  len(faces_prev))
                time.sleep(1 / 30)
        finally:
            self.ctx.close()

    def render_full_photo(self) -> np.ndarray | None:
        """Full-resolution render of the loaded photo (for saving)."""
        if self.photo is None:
            return None
        ctx = Context(live=False)   # its own: this runs in the GUI thread
        ctx.set_expressions(self.blend)
        try:
            return render(self.photo, self.photo_faces_full, self.state, 0.5, ctx)
        finally:
            ctx.close()
