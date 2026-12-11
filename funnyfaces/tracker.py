"""Face landmark detection with MediaPipe Tasks."""
from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402

from .paths import asset  # noqa: E402


class FaceTracker:
    def __init__(self, video: bool, max_faces: int = 4):
        self.video = video
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=asset("face_landmarker.task")),
            running_mode=mode,
            num_faces=max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._last_ts = -1
        self.blend: list[dict[str, float]] = []  # expression scores of the faces of the last detect()

    def detect(self, frame_bgr: np.ndarray, ts_ms: int = 0) -> list[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            ts_ms = max(int(ts_ms), self._last_ts + 1)
            self._last_ts = ts_ms
            res = self._lm.detect_for_video(img, ts_ms)
        else:
            res = self._lm.detect(img)
        faces = []
        shapes = getattr(res, "face_blendshapes", None) or []
        for i, lms in enumerate(res.face_landmarks):
            arr = np.array([(p.x * w, p.y * h, p.z * w) for p in lms], np.float32)
            blend = {c.category_name: float(c.score) for c in shapes[i]} if i < len(shapes) else {}
            faces.append((arr, blend))
        # Stable order (left to right) so smoothing matches faces between frames.
        faces.sort(key=lambda a: float(a[0][1, 0]))
        self.blend = [b for _, b in faces]
        return [a for a, _ in faces]

    def close(self):
        try:
            self._lm.close()
        except Exception:
            pass
