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

    def __init__(self, state: FilterState, photo: np.ndarray | None = None, camera_index: int = 0):
        super().__init__()
        self.state = state
        self.photo = photo
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._last: np.ndarray | None = None
        self._raw: tuple[np.ndarray, list[np.ndarray]] | None = None
        self.photo_faces_full: list[np.ndarray] = []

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
        self.frame_ready.emit(to_qimage(out), n_faces)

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
                if self.state.mirror:
                    frame = cv2.flip(frame, 1)
                t = time.monotonic() - t0
                faces = smooth(tracker.detect(frame, int(t * 1000)), t)
                with self._lock:
                    self._raw = (frame, faces)
                self._publish(render(frame, faces, self.state, t), len(faces))
        finally:
            cap.release()
            tracker.close()

    def _run_photo(self):
        full = self.photo
        tracker = FaceTracker(video=False)
        try:
            # Detect on a moderately sized copy (more reliable for huge photos), then scale up.
            h, w = full.shape[:2]
            s_det = min(1.0, 1920 / max(h, w))
            det_img = cv2.resize(full, None, fx=s_det, fy=s_det, interpolation=cv2.INTER_AREA) if s_det < 1 else full
            faces_det = tracker.detect(det_img)
        finally:
            tracker.close()
        self.photo_faces_full = [f / s_det for f in faces_det]
        s_prev = min(1.0, PREVIEW_MAX / max(h, w))
        preview = cv2.resize(full, None, fx=s_prev, fy=s_prev, interpolation=cv2.INTER_AREA) if s_prev < 1 else full
        faces_prev = [f * s_prev for f in self.photo_faces_full]
        with self._lock:
            self._raw = (preview, faces_prev)
        t0 = time.monotonic()
        last_version = -1
        while not self.isInterruptionRequested():
            v = self.state.version
            if v != last_version or self.state.animated():
                last_version = v
                self._publish(render(preview, faces_prev, self.state, time.monotonic() - t0), len(faces_prev))
            time.sleep(1 / 30)

    def render_full_photo(self) -> np.ndarray | None:
        """Full-resolution render of the loaded photo (for saving)."""
        if self.photo is None:
            return None
        return render(self.photo, self.photo_faces_full, self.state, 0.5)
