"""Combines deformation, color effect and accessories into one picture."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from .colors import COLOR_BY_KEY, apply_color
from .landmarks import Face
from .stickers import STICKER_BY_KEY, STICKERS, apply_stickers
from .warps import WARP_BY_KEY, apply_warp, warp_faces

_STICKER_ORDER = {s.key: i for i, s in enumerate(STICKERS)}


@dataclass
class FilterState:
    warp: str = "none"
    strength: float = 0.7
    color: str = "none"
    stickers: set[str] = field(default_factory=set)
    mirror: bool = True
    version: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)
            self.version += 1

    def toggle_sticker(self, key: str, on: bool):
        with self.lock:
            (self.stickers.add if on else self.stickers.discard)(key)
            self.version += 1

    def snapshot(self):
        with self.lock:
            return self.warp, self.strength, self.color, sorted(self.stickers, key=_STICKER_ORDER.get), self.mirror

    def animated(self) -> bool:
        with self.lock:
            w = WARP_BY_KEY.get(self.warp)
            c = COLOR_BY_KEY.get(self.color)
            keys = list(self.stickers)
        return bool((w and w.animated) or (c and c.animated)
                    or any(STICKER_BY_KEY[k].animated for k in keys if k in STICKER_BY_KEY))

    def is_empty(self) -> bool:
        return self.warp == "none" and self.color == "none" and not self.stickers


def render(frame: np.ndarray, faces_raw: list[np.ndarray], state: FilterState, t: float) -> np.ndarray:
    warp, strength, color, stickers, _ = state.snapshot()
    faces = [Face(f) for f in faces_raw]
    out = apply_warp(frame, faces, warp, strength, t)
    base = faces
    faces = warp_faces(faces, frame.shape, warp, strength, t)  # effects follow the deformed face
    out = apply_color(out, faces, color, t)
    out = apply_stickers(out, faces, stickers, t, base)
    return out
