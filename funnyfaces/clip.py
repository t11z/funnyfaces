"""Short clips of the animated preview: MP4 (small, for sharing) or GIF (plays everywhere, loops)."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

SECONDS = 3.0
FPS = 15
MAX_SIDE = 960      # frames are kept at most this big while recording
GIF_SIDE = 480


def shrink(frame: np.ndarray, side: int = MAX_SIDE) -> np.ndarray:
    h, w = frame.shape[:2]
    k = min(1.0, side / max(h, w))
    w2, h2 = int(w * k) // 2 * 2, int(h * k) // 2 * 2   # video codecs want even sizes
    if (w2, h2) == (w, h):
        return frame.copy()
    return cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA)


def write_mp4(path: Path, frames: list[np.ndarray], fps: float = FPS) -> bool:
    if not frames:
        return False
    h, w = frames[0].shape[:2]
    # OpenCV cannot open paths with non-ASCII characters on Windows: write to a temporary file and move it.
    fd, tmp = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            return False
        for f in frames:
            writer.write(f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h)))
        writer.release()
        if os.path.getsize(tmp) < 1024:
            return False
        shutil.copyfile(tmp, path)   # not os.replace: the temp folder may be on another drive
        return True
    except Exception:
        return False
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def write_gif(path: Path, frames: list[np.ndarray], fps: float = FPS) -> bool:
    if not frames:
        return False
    try:
        from PIL import Image

        images = []
        for f in frames:
            rgb = cv2.cvtColor(shrink(f, GIF_SIDE), cv2.COLOR_BGR2RGB)
            images.append(Image.fromarray(rgb).quantize(colors=255, method=Image.Quantize.MEDIANCUT,
                                                        dither=Image.Dither.FLOYDSTEINBERG))
        images[0].save(str(path), save_all=True, append_images=images[1:], duration=int(round(1000 / fps)), loop=0,
                       optimize=False, disposal=1)
        return True
    except Exception:
        return False
