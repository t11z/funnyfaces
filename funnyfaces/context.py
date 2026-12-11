"""What effects need to know beyond one frame and its landmarks.

A Context belongs to one picture source (the camera, a photo, the thumbnails).  It offers
  * the person mask (MediaPipe selfie segmentation, refined along the edges of the picture),
  * the backdrop: what is behind the person.  Live, that is the "clean plate" the user records by
    stepping out of the picture for a moment; without one it is estimated by filling the person in,
  * the expressions of the faces (smoothed, brows relative to the resting face),
  * a store where effects keep their state between frames (trails, time effects).
"""
from __future__ import annotations

import os
import threading
from collections import deque

import cv2
import numpy as np

from .landmarks import Expr, Face
from .paths import asset

os.environ.setdefault("GLOG_minloglevel", "2")


def guided(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Guided filter (He et al.): smooths src but keeps the edges of guide. Both float32, 0..1."""
    k = (2 * r + 1, 2 * r + 1)
    mean_i = cv2.blur(guide, k)
    mean_p = cv2.blur(src, k)
    cov = cv2.blur(guide * src, k) - mean_i * mean_p
    var = cv2.blur(guide * guide, k) - mean_i * mean_i
    a = cov / (var + eps)
    b = mean_p - a * mean_i
    return cv2.blur(a, k) * guide + cv2.blur(b, k)


class Segmenter:
    """Person / background segmentation.  One instance per thread that uses it."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=asset("selfie_segmenter.tflite")),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._seg = vision.ImageSegmenter.create_from_options(opts)

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Soft mask (float32, 0..1): 1 where a person is.  At most 512 px wide, scale it up to the frame."""
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (256, 256), interpolation=cv2.INTER_LINEAR)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        res = self._seg.segment(img)
        m = np.array(res.confidence_masks[0].numpy_view(), np.float32).reshape(256, 256)
        # Refine at a moderate size: the mask follows the edges of the picture (hair, shoulders).
        s = min(1.0, 448 / max(h, w))
        ww, wh = max(8, int(round(w * s))), max(8, int(round(h * s)))
        guide = cv2.cvtColor(cv2.resize(frame_bgr, (ww, wh), interpolation=cv2.INTER_LINEAR),
                             cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        m = cv2.resize(m, (ww, wh), interpolation=cv2.INTER_LINEAR)
        m = guided(guide, m, max(2, ww // 64), 1e-3)
        m = np.clip((m - 0.25) / 0.5, 0.0, 1.0)
        return m * m * (3.0 - 2.0 * m)

    def close(self):
        try:
            self._seg.close()
        except Exception:
            pass


_BLEND_KEYS = {
    "jaw": ("jawOpen",),
    "brows": ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    "frown": ("browDownLeft", "browDownRight"),
    "blink_a": ("eyeBlinkRight",),   # mesh side A (landmark 33) is the person's right eye
    "blink_b": ("eyeBlinkLeft",),
    "smile": ("mouthSmileLeft", "mouthSmileRight"),
    "pucker": ("mouthPucker",),
    "puff": ("cheekPuff",),
}


class Context:
    HISTORY = 48  # frames kept for the time effects (about 1.6 s)

    def __init__(self, live: bool = False):
        self.live = live
        self.lock = threading.Lock()
        self.plate: np.ndarray | None = None      # clean background, as the camera delivers it (not mirrored)
        self.store: dict = {}
        self.history: deque = deque(maxlen=self.HISTORY)
        self.exprs: list[Expr] = []
        self._rest: list[dict[str, float]] = []   # per face: resting value of brows and frown
        self._smooth: list[dict[str, float]] = []
        self._seg: Segmenter | None = None
        self._seg_thread = None
        self.raw: np.ndarray | None = None
        self.mirror = False
        self.t = 0.0
        self.frame_no = 0
        self._person: np.ndarray | None = None
        self._person_prev: np.ndarray | None = None
        self._backdrop: tuple[np.ndarray, bool] | None = None
        self._gain = np.ones(3, np.float32)
        self.person_override: np.ndarray | None = None

    # ------------------------------------------------------------------ per frame
    def begin(self, raw: np.ndarray, mirror: bool, t: float):
        """Call once per rendered frame with the unfiltered picture."""
        self.raw, self.mirror, self.t = raw, mirror, t
        self.frame_no += 1
        self._person = None
        self._backdrop = None

    def apply_expressions(self, faces: list[Face]):
        for i, f in enumerate(faces):
            if i < len(self.exprs):
                f.expr = self.exprs[i]

    def set_expressions(self, blend: list[dict[str, float]]):
        """Takes the blendshape scores of the tracker (one dict per face, same order as the faces)."""
        if len(self._smooth) != len(blend):
            self._smooth = [{} for _ in blend]
            self._rest = [{} for _ in blend]
        out = []
        for i, b in enumerate(blend):
            if not b:
                out.append(None)
                continue
            vals = {k: float(np.mean([b.get(n, 0.0) for n in names])) for k, names in _BLEND_KEYS.items()}
            sm, rest = self._smooth[i], self._rest[i]
            for k, v in vals.items():
                sm[k] = v if k not in sm or not self.live else sm[k] + 0.55 * (v - sm[k])
            e = Expr(**sm)
            # Brows differ from person to person (arched brows read as "raised"): measure against the
            # resting value, which follows quickly downwards and very slowly upwards.
            for k, lo, span in (("brows", 0.1, 0.3), ("frown", 0.08, 0.3)):
                if self.live:
                    r = rest.get(k, sm[k])
                    r += (sm[k] - r) * (0.25 if sm[k] < r else 0.004)
                    rest[k] = r
                    setattr(e, k, float(np.clip((sm[k] - r - lo) / span, 0.0, 1.0)))
                else:
                    setattr(e, k, float(np.clip((sm[k] - 0.5) / 0.4, 0.0, 1.0)))
            e.jaw = float(np.clip((sm["jaw"] - 0.08) / 0.5, 0.0, 1.0))
            e.blink_a = float(np.clip((sm["blink_a"] - 0.35) / 0.3, 0.0, 1.0))
            e.blink_b = float(np.clip((sm["blink_b"] - 0.35) / 0.3, 0.0, 1.0))
            out.append(e)
        self.exprs = out

    def trigger(self, value: float) -> float:
        """Strength of an effect that an expression sets off. A still photo cannot perform, so there
        (and in the thumbnails) such effects always show."""
        return float(value) if self.live else 1.0

    # ------------------------------------------------------------------ person and backdrop
    def person(self) -> np.ndarray:
        """Soft mask of the people in the unfiltered frame (float32, 0..1)."""
        if self._person is None:
            if self.person_override is not None:
                self._person = self.person_override
                return self._person
            me = threading.get_ident()
            if self._seg is None or self._seg_thread != me:
                self._seg, self._seg_thread = Segmenter(), me
            m = self._seg(self.raw)
            if self.live and self._person_prev is not None and self._person_prev.shape == m.shape:
                # a little temporal smoothing against flicker, but no trailing on fast motion
                k = np.clip(np.abs(m - self._person_prev) * 4.0, 0.45, 1.0)
                m = self._person_prev + k * (m - self._person_prev)
            self._person_prev = m
            h, w = self.raw.shape[:2]
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            self._person = m
        return self._person

    @property
    def has_plate(self) -> bool:
        return self.plate is not None

    def set_plate(self, plate: np.ndarray | None):
        with self.lock:
            self.plate = plate
            self._gain = np.ones(3, np.float32)

    def backdrop(self) -> tuple[np.ndarray, bool]:
        """The picture without the people, and whether it is a real recording (True) or an estimate."""
        if self._backdrop is None:
            raw = self.raw
            h, w = raw.shape[:2]
            with self.lock:
                plate = self.plate
            if plate is not None:
                if plate.shape[:2] != (h, w):
                    plate = cv2.resize(plate, (w, h), interpolation=cv2.INTER_AREA)
                if self.mirror:
                    plate = cv2.flip(plate, 1)
                self._backdrop = (self._match_exposure(plate, raw), True)
            else:
                self._backdrop = (self._estimate(raw), False)
        return self._backdrop

    def _match_exposure(self, plate: np.ndarray, raw: np.ndarray) -> np.ndarray:
        """The camera changes its exposure when the person comes back: follow it per channel."""
        step = max(1, min(raw.shape[:2]) // 90)
        free = self.person()[::step, ::step] < 0.04
        if int(free.sum()) > 200:
            a = raw[::step, ::step][free].astype(np.float32).mean(axis=0)
            b = plate[::step, ::step][free].astype(np.float32).mean(axis=0)
            gain = np.clip((a + 4.0) / (b + 4.0), 0.6, 1.6)
            self._gain += (gain - self._gain) * (0.15 if self.live else 1.0)
        if float(np.abs(self._gain - 1.0).max()) < 0.015:
            return plate
        return cv2.convertScaleAbs(cv2.multiply(plate.astype(np.float32), self._gain.reshape(1, 1, 3)))

    def _estimate(self, raw: np.ndarray) -> np.ndarray:
        """Fills the people in from their surroundings: blurry, but it lets the effects work at once."""
        h, w = raw.shape[:2]
        old = self.store.get("_estimate")
        if self.live and old is not None and old[0].shape[:2] == (h, w) and self.frame_no - old[2] < 5:
            fill, a = old[0], old[1]
        else:
            s = min(1.0, 112 / max(h, w))
            sw, sh = max(8, int(w * s)), max(8, int(h * s))
            small = cv2.resize(raw, (sw, sh), interpolation=cv2.INTER_AREA)
            m = cv2.resize(self.person(), (sw, sh), interpolation=cv2.INTER_AREA)
            hole = cv2.dilate((m > 0.08).astype(np.uint8), np.ones((5, 5), np.uint8))
            if not hole.any():
                return raw
            fill = cv2.inpaint(small, hole, 3, cv2.INPAINT_TELEA) if not hole.all() else small
            fill = cv2.resize(cv2.GaussianBlur(fill, (0, 0), 1.5), (w, h), interpolation=cv2.INTER_CUBIC)
            a = cv2.resize(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.2), (w, h))
            a = np.clip(a * 1.5, 0.0, 1.0)
            self.store["_estimate"] = (fill, a, self.frame_no)
        return cv2.blendLinear(fill, raw, a, 1.0 - a)

    def grid(self, h: int, w: int):
        """Pixel coordinates (xx, yy) as float32, cached."""
        g = self.store.get("_grid")
        if g is None or g[0].shape != (h, w):
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            g = self.store["_grid"] = (xx, yy)
        return g

    # ------------------------------------------------------------------ misc
    def reset_time(self):
        """Forget trails and recorded frames (new source, effect switched)."""
        self.history.clear()
        self.store.clear()
        self._person_prev = None

    def close(self):
        if self._seg is not None:
            self._seg.close()
            self._seg = None
