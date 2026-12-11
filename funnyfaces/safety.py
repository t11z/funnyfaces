"""Youth protection: pictures with explicit content cannot be saved, and while such a picture is
on screen the window is hidden from screenshots and screen recordings.

Uses Yahoo's Open NSFW model (ResNet-50 thin, BSD 2-Clause, see assets/nsfw/LICENSE.md) as an
ONNX file through OpenCV's dnn module. Everything runs locally, no picture leaves the computer."""
from __future__ import annotations

import ctypes
import sys
import threading

import cv2
import numpy as np

from .paths import asset

THRESHOLD = 0.8  # Yahoo: below 0.2 is safe, above 0.8 very likely explicit

_lock = threading.Lock()
_net = None


def _load():
    global _net
    if _net is None:
        _net = cv2.dnn.readNetFromONNX(asset("nsfw/open_nsfw.onnx"))
    return _net


def _views(img: np.ndarray):
    """The whole picture, and its middle square (for very wide or tall pictures)."""
    yield img
    h, w = img.shape[:2]
    if max(h, w) > 1.25 * min(h, w):
        s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
        yield img[y:y + s, x:x + s]


def nsfw_score(img: np.ndarray) -> float:
    """Probability (0..1) that a BGR picture shows explicit content."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    best = 0.0
    with _lock:
        net = _load()
        for view in _views(img):
            # Same preparation as the reference script: 256 x 256, middle 224 x 224, mean removed.
            small = cv2.resize(view, (256, 256), interpolation=cv2.INTER_AREA)[16:240, 16:240]
            blob = small.astype(np.float32) - np.array([104, 117, 123], np.float32)  # BGR means
            net.setInput(np.ascontiguousarray(blob[None]))  # the model takes N x H x W x C
            best = max(best, float(net.forward().reshape(-1)[1]))
    return best


def may_save(*images: np.ndarray | None) -> bool:
    """False if one of the pictures looks explicit. Without a working model nothing is saved."""
    try:
        return all(nsfw_score(im) < THRESHOLD for im in images if im is not None)
    except Exception:
        return False


WDA_NONE, WDA_MONITOR, WDA_EXCLUDEFROMCAPTURE = 0x0, 0x1, 0x11


def protect_window(hwnd: int, on: bool) -> bool:
    """Hide a window from screenshots, screen recording and screen sharing (or show it again).
    Windows only; returns False where the system does not support it."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        user32.SetWindowDisplayAffinity.restype = ctypes.c_int
        if not on:
            return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_NONE))
        # EXCLUDEFROMCAPTURE needs Windows 10 2004; older systems black the window out instead.
        return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
                    or user32.SetWindowDisplayAffinity(hwnd, WDA_MONITOR))
    except Exception:
        return False


def window_protection(hwnd: int) -> int:
    """Current display affinity of a window (0 = can be captured)."""
    try:
        value = ctypes.c_uint32(0)
        ctypes.windll.user32.GetWindowDisplayAffinity(ctypes.c_void_p(hwnd), ctypes.byref(value))
        return value.value
    except Exception:
        return 0
