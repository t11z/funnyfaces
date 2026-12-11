"""Combines all effects into one picture.

Order: face swap, deformation, color look, masks and accessories on the faces; then the layer effects
that need to tell the person from the background (new backdrop, ghost, cloak, clones); the picture
frame comes last."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from .backdrops import BACKDROP_BY_KEY, compose_backdrop, render_backdrop
from .colors import COLOR_BY_KEY, apply_color
from .context import Context
from .frames import FRAME_BY_KEY, apply_frame
from .landmarks import Face
from .magic import MAGIC_BY_KEY, swap_faces
from .masks import MASK_BY_KEY, apply_mask
from .stickers import STICKER_BY_KEY, STICKERS, apply_stickers
from .warps import WARP_BY_KEY, apply_warp, warp_faces

_STICKER_ORDER = {s.key: i for i, s in enumerate(STICKERS)}


@dataclass
class FilterState:
    warp: str = "none"
    strength: float = 0.7
    color: str = "none"
    stickers: set[str] = field(default_factory=set)
    mask: str = "none"
    magic: str = "none"
    backdrop: str = "none"
    frame: str = "none"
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
            return (self.warp, self.strength, self.color, sorted(self.stickers, key=_STICKER_ORDER.get), self.mirror,
                    self.mask, self.magic, self.backdrop, self.frame)

    def animated(self) -> bool:
        with self.lock:
            keys = list(self.stickers)
            picks = [WARP_BY_KEY.get(self.warp), COLOR_BY_KEY.get(self.color), MASK_BY_KEY.get(self.mask),
                     MAGIC_BY_KEY.get(self.magic), BACKDROP_BY_KEY.get(self.backdrop), FRAME_BY_KEY.get(self.frame)]
        return (any(p is not None and p.animated for p in picks)
                or any(STICKER_BY_KEY[k].animated for k in keys if k in STICKER_BY_KEY))

    def wants_plate(self) -> bool:
        """True if the chosen magic looks best with a recorded background."""
        with self.lock:
            m = MAGIC_BY_KEY.get(self.magic)
        return bool(m and m.plate)

    def is_empty(self) -> bool:
        return (self.warp == "none" and self.color == "none" and not self.stickers and self.mask == "none"
                and self.magic == "none" and self.backdrop == "none" and self.frame == "none")


_fallback = threading.local()


def _default_context() -> Context:
    if not hasattr(_fallback, "ctx"):
        _fallback.ctx = Context(live=False)
    return _fallback.ctx


def _subject(ctx: Context, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The people plus everything drawn onto them (hats and ears reach beyond the person mask)."""
    subj = ctx.person()
    if after is not before:
        h, w = after.shape[:2]
        k = max(1, min(h, w) // 360)
        diff = cv2.absdiff(after[::k, ::k], before[::k, ::k]).max(axis=2)
        drawn = (diff > 10).astype(np.float32)
        if drawn.any():
            drawn = cv2.GaussianBlur(cv2.dilate(drawn, np.ones((3, 3), np.uint8)), (0, 0), 1.0)
            if k > 1:
                drawn = cv2.resize(drawn, (w, h), interpolation=cv2.INTER_LINEAR)
            subj = np.maximum(subj, np.clip(drawn * 1.5, 0.0, 1.0))
    return subj


def render(frame: np.ndarray, faces_raw: list[np.ndarray], state: FilterState, t: float,
           ctx: Context | None = None) -> np.ndarray:
    warp, strength, color, stickers, mirror, mask, magic, backdrop, frame_key = state.snapshot()
    ctx = ctx if ctx is not None else _default_context()
    ctx.begin(frame, mirror, t)
    faces = [Face(f) for f in faces_raw]
    ctx.apply_expressions(faces)
    fx = MAGIC_BY_KEY.get(magic)
    swap = fx is not None and fx.stage == "swap"
    bd = BACKDROP_BY_KEY.get(backdrop)
    if bd is not None and bd.fn is None:
        bd = None
    out = frame
    if swap:
        out = swap_faces(out, faces)
    out = apply_warp(out, faces, warp, strength, t)
    base = faces
    faces = warp_faces(faces, frame.shape, warp, strength, t)  # effects follow the deformed face
    out = apply_color(out, faces, color, t)
    if fx is not None and fx.fn is None:
        fx = None
    bg = None
    if bd is not None:
        bg = render_backdrop(bd, frame.shape, t)
    elif fx is not None and fx.plate:
        bg = ctx.backdrop()[0]
    if fx is not None and fx.stage == "pre":
        out = fx.fn(out, bg, None, faces, ctx, t)
    plain = out
    out = apply_mask(out, faces, mask, t, base, ctx)
    out = apply_stickers(out, faces, stickers, t, base, ctx)
    if bd is not None or (fx is not None and fx.stage == "post"):
        subj = _subject(ctx, plain, out) if bd is not None or fx.subject else None
        if bd is not None:
            out = compose_backdrop(bd, out, bg, subj, t)
        if fx is not None and fx.stage == "post":
            out = fx.fn(out, bg, subj, faces, ctx, t)
    return apply_frame(out, frame_key, t, faces, ctx)
