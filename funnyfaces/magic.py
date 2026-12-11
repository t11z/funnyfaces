"""Magic: effects that treat the person and the background as two layers.

Ghost, invisible head and cloak show what is *behind* the person.  That picture (the "backdrop") comes
from the Context: the clean plate recorded while the user stepped out of the frame, or an estimate.
The time effects (clones, time scan) remember earlier frames; face swap moves faces between people."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import landmarks as L
from .context import Context
from .landmarks import Face
from .mesh import dense_map


def _f32(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32)


def _u8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def _small_blur(mask: np.ndarray, sigma: float, k: int = 4) -> np.ndarray:
    """Wide blur of a mask, computed at 1/k size."""
    h, w = mask.shape[:2]
    s = cv2.resize(mask, (max(2, w // k), max(2, h // k)), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s, (0, 0), max(0.5, sigma / k))
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)


# --- ghost -------------------------------------------------------------------------------

def _ghost(out, bg, subj, faces, ctx: Context, t):
    h, w = out.shape[:2]
    xx, yy = ctx.grid(h, w)
    rows = yy[:, 0]
    # pale, bluish, a little overexposed
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    soft = cv2.resize(cv2.GaussianBlur(cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0),
                                       max(1.0, w / 640)), (w, h), interpolation=cv2.INTER_LINEAR)
    gray = cv2.addWeighted(gray, 0.85, soft, 0.35, 26)
    ghost = cv2.merge([cv2.convertScaleAbs(gray, alpha=1.12, beta=14), cv2.convertScaleAbs(gray, alpha=1.03, beta=6),
                       cv2.convertScaleAbs(gray, alpha=0.84)])
    # the body sways like a reflection on water
    dx = (0.005 * w) * np.sin(rows / (0.045 * h) + t * 2.6) + (0.003 * w) * np.sin(rows / (0.019 * h) - t * 4.1)
    mx = xx + dx[:, None]
    ghost = cv2.remap(ghost, mx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.remap(subj, mx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # ghosts have no feet: fade out below the shoulders
    if faces:
        f = max(faces, key=lambda q: q.p(L.CHIN)[1])
        y0, span = float(f.p(L.CHIN)[1]) + 0.9 * f.d, 2.6 * f.d
    else:
        y0, span = 0.5 * h, 0.5 * h
    fade = np.clip(1.0 - (rows - y0) / max(span, 1.0), 0.0, 1.0)
    op = 0.5 + 0.07 * math.sin(t * 1.9)
    alpha *= (fade * fade * (3 - 2 * fade) * op)[:, None]
    # where the ghost was a moment ago, a mist lingers
    k = 4
    small = cv2.resize(alpha, (max(2, w // k), max(2, h // k)), interpolation=cv2.INTER_AREA)
    trail = ctx.store.get("ghost_trail")
    if trail is None or trail.shape != small.shape or not ctx.live:
        trail = small
    trail = np.maximum(cv2.GaussianBlur(trail, (0, 0), 1.2) * 0.9, small)
    ctx.store["ghost_trail"] = trail
    mist = np.clip(cv2.GaussianBlur(trail, (0, 0), max(1.0, 0.009 * w / k)) - small, 0.0, 1.0)
    mist *= 1.1 + 0.3 * math.sin(t * 3.1)
    glow = cv2.merge([cv2.convertScaleAbs(mist, alpha=150), cv2.convertScaleAbs(mist, alpha=128),
                      cv2.convertScaleAbs(mist, alpha=92)])
    res = cv2.blendLinear(ghost, bg, alpha, 1.0 - alpha)
    return cv2.add(res, cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR))


# --- invisible head ----------------------------------------------------------------------

def _head_region(f: Face, x0, y0, x1, y1) -> np.ndarray:
    """Soft mask of head and hair above the chin, for the given part of the picture (float32)."""
    d = f.d
    k = max(1, int(d / 50))  # the mask is soft: compute it small
    yy, xx = np.mgrid[y0:y1:k, x0:x1:k].astype(np.float32)
    m = np.zeros(xx.shape, np.uint8)
    c = f.p(L.NOSE_BRIDGE) + f.up * 0.3 * d
    cv2.circle(m, (int((c[0] - x0) / k), int((c[1] - y0) / k)), int(1.75 * d / k), 255, -1, cv2.LINE_AA)
    # cut along the jaw: below the chin the body stays, further out a little more is taken (the jaw is curved)
    chin = f.p(L.CHIN) + f.up * 0.02 * d
    below = (xx - chin[0]) * (-f.up[0]) + (yy - chin[1]) * (-f.up[1])
    side = np.abs((xx - chin[0]) * f.right[0] + (yy - chin[1]) * f.right[1]) / d
    keep = np.clip((-(below + np.minimum(side, 1.2) ** 2 * 0.42 * d)) / (0.07 * d) + 0.5, 0.0, 1.0)
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.05 * d / k)).astype(np.float32) / 255.0 * keep
    return cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) if k > 1 else m


def _headless(out, bg, subj, faces, ctx: Context, t):
    if not faces:
        return out
    person = ctx.person()
    h, w = out.shape[:2]
    res = out.copy()
    for f in faces:
        if f.d < 8:
            continue
        c = f.p(L.NOSE_BRIDGE)
        r = int(2.2 * f.d)
        x0, y0, x1, y1 = max(0, int(c[0]) - r), max(0, int(c[1]) - r), min(w, int(c[0]) + r), min(h, int(c[1]) + r)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        who = cv2.dilate(person[y0:y1, x0:x1], np.ones((5, 5), np.uint8))
        who = np.clip(who * 2.0, 0.0, 1.0)
        m = _head_region(f, x0, y0, x1, y1) * who
        m = np.clip(cv2.GaussianBlur(m, (0, 0), max(0.8, 0.012 * f.d)) * 1.2, 0.0, 1.0)
        part = cv2.blendLinear(bg[y0:y1, x0:x1], res[y0:y1, x0:x1], m, 1.0 - m)
        # the empty collar: a dark opening where the neck ends
        cc = f.p(L.CHIN) - f.up * 0.2 * f.d
        hole = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.ellipse(hole, (int(cc[0]) - x0, int(cc[1]) - y0), (int(0.42 * f.d), int(0.13 * f.d)),
                    math.degrees(f.angle), 0, 360, 255, -1, cv2.LINE_AA)
        hole = cv2.GaussianBlur(hole, (0, 0), max(1.0, 0.035 * f.d)).astype(np.float32) / 255.0
        dark = 1.0 - 0.8 * hole * who
        res[y0:y1, x0:x1] = _u8(_f32(part) * dark[..., None])
    return res


# --- cloak -------------------------------------------------------------------------------

def _cloak(out, bg, subj, faces, ctx: Context, t):
    h, w = out.shape[:2]
    xx, yy = ctx.grid(h, w)
    k = 4
    sw, sh = max(2, w // k), max(2, h // k)
    soft = cv2.GaussianBlur(cv2.resize(subj, (sw, sh), interpolation=cv2.INTER_AREA), (0, 0), max(0.8, 0.007 * w / k))
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip(np.hypot(gx, gy) * 2.2, 0.0, 1.0)
    rows = np.arange(sh, dtype=np.float32)[:, None]
    bend = 0.085 * w   # how far the glass body bends the light
    dx = cv2.resize(-gx * bend + np.sin(rows * (40.0 / sh) + t * 2.4) * (0.003 * w) * soft, (w, h))
    dy = cv2.resize(-gy * bend, (w, h))
    refr = cv2.remap(bg, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    res = cv2.blendLinear(refr, out, subj, 1.0 - subj)
    glint = edge * (0.5 + 0.3 * np.sin(rows * (26.0 / sh) - t * 5.0)) * np.clip(soft * 4, 0, 1) * 0.5
    shade = cv2.resize(cv2.convertScaleAbs(soft * (1.0 - edge), alpha=22), (w, h))
    res = cv2.subtract(res, cv2.merge([shade, shade, shade]))   # glass swallows a little light
    light = cv2.resize(cv2.merge([cv2.convertScaleAbs(glint, alpha=255), cv2.convertScaleAbs(glint, alpha=240),
                                  cv2.convertScaleAbs(glint, alpha=215)]), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.add(res, light)


# --- clones ------------------------------------------------------------------------------

_CLONE_DELAYS = ((16, 1.0), (32, -1.0))  # frames back, side


def _clone(out, bg, subj, faces, ctx: Context, t):
    h, w = out.shape[:2]
    ys, xs = np.nonzero(subj[::4, ::4] > 0.08)
    hist = ctx.history
    res = out
    if len(xs) and len(hist):
        cx = float(xs.mean()) * 4
        shift = 0.3 * w
        resf = None
        for delay, side in reversed(_CLONE_DELAYS):  # the older clone first, it stands behind
            if len(hist) < delay:
                continue
            x0, y0, img, m = hist[-delay]
            if img.shape[0] + y0 > h or img.shape[1] > w:
                continue
            dx = int(side * shift + (w / 2 - cx) * 0.35)
            a0, a1 = x0 + dx, x0 + dx + img.shape[1]
            c0, c1 = max(0, a0), min(w, a1)
            if c1 - c0 < 4:
                continue
            piece = img[:, c0 - a0:c1 - a0]
            a = (m[:, c0 - a0:c1 - a0].astype(np.float32) / 255.0) * (1.0 - subj[y0:y0 + img.shape[0], c0:c1]) * 0.96
            if resf is None:
                resf = out.copy()
            roi = resf[y0:y0 + img.shape[0], c0:c1]
            roi[:] = _u8(_f32(roi) * (1.0 - a[..., None]) + _f32(piece) * a[..., None])
        if resf is not None:
            res = resf
    if ctx.live:
        if len(xs):
            ys4, xs4 = ys * 4, xs * 4
            x0, x1 = max(0, int(xs4.min()) - 12), min(w, int(xs4.max()) + 16)
            y0, y1 = max(0, int(ys4.min()) - 12), min(h, int(ys4.max()) + 16)
            hist.append((x0, y0, out[y0:y1, x0:x1].copy(), (subj[y0:y1, x0:x1] * 255).astype(np.uint8)))
        else:
            hist.append((0, 0, np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1), np.uint8)))
    return res


# --- time scan ---------------------------------------------------------------------------

_SCAN_TIME, _SCAN_HOLD = 4.5, 3.0


def _scan(out, bg, subj, faces, ctx: Context, t):
    """A line travels down the picture and freezes what it passes: move while it scans."""
    if not ctx.live:
        return out
    h, w = out.shape[:2]
    st = ctx.store.get("scan")
    if st is None or st["img"].shape != out.shape or t - st["t0"] > _SCAN_TIME + _SCAN_HOLD or t < st["t0"]:
        st = ctx.store["scan"] = {"t0": t, "img": out.copy(), "row": 0}
    row = int(np.clip((t - st["t0"]) / _SCAN_TIME, 0.0, 1.0) * h)
    if row > st["row"]:
        st["img"][st["row"]:row] = out[st["row"]:row]
        st["row"] = row
    res = out.copy()
    res[:row] = st["img"][:row]
    if row < h:
        y0, y1 = max(0, row - 14), min(h, row + 14)
        glow = np.exp(-((np.arange(y0, y1, dtype=np.float32) - row) / 5.0) ** 2)[:, None, None]
        band = _f32(res[y0:y1]) * (1.0 - 0.7 * glow) + np.array([255.0, 230.0, 80.0], np.float32) * glow
        res[y0:y1] = _u8(band)
    return res


# --- face swap ---------------------------------------------------------------------------

def swap_faces(frame: np.ndarray, faces: list[Face]) -> np.ndarray:
    """Everybody gets the face of the neighbour (works on the unfiltered picture)."""
    n = len(faces)
    if n < 2:
        return frame
    out = frame.copy()
    for i, f in enumerate(faces):
        src = faces[(i + 1) % n]
        if f.d < 12 or src.d < 12 or len(f.pts) < 468:
            continue
        dm = dense_map(f.pts, src.pts[:, :2], frame.shape)
        if dm is None:
            continue
        x0, y0, mx, my, cov = dm
        h, w = mx.shape
        moved = cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        # blend mask: the inner part of the face, soft towards the edge
        oval = f.pts[L.FACE_OVAL, :2]
        c = oval.mean(axis=0)
        m = np.zeros((h, w), np.uint8)
        pts = c + (oval - c) * 0.9 - np.array([x0, y0], np.float32)
        cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.07 * f.d)).astype(np.float32) / 255.0
        m *= cv2.erode(cov, np.ones((3, 3), np.uint8))
        roi = _f32(out[y0:y0 + h, x0:x0 + w])
        mv = _f32(moved)
        # take the light and the skin tone of the new head: swap the low frequencies
        sig = max(2.0, 0.22 * f.d)
        k = min(1.0, 8.0 / sig)
        size = (max(2, int(w * k)), max(2, int(h * k)))

        def low(img):
            s = cv2.resize(img * m[..., None], size, interpolation=cv2.INTER_AREA)
            wgt = cv2.resize(m, size, interpolation=cv2.INTER_AREA)
            s = cv2.GaussianBlur(s, (0, 0), sig * k) / (cv2.GaussianBlur(wgt, (0, 0), sig * k)[..., None] + 1e-3)
            return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)

        mv = mv + (low(roi) - low(mv)) * 0.9
        a = m[..., None]
        out[y0:y0 + h, x0:x0 + w] = _u8(roi * (1.0 - a) + mv * a)
    return out


@dataclass
class Magic:
    key: str
    name: str
    icon: str
    fn: Callable | None          # (out, backdrop, subject, faces, ctx, t) -> out
    stage: str = "post"          # "pre": before masks and accessories, so those stay visible
    plate: bool = False          # shows what is behind the person: looks best with a recorded background
    subject: bool = True         # needs the mask of the person
    live_only: bool = False      # needs a moving picture
    animated: bool = True


MAGICS: list[Magic] = [
    Magic("none", "No magic", "🪄", None, animated=False),
    Magic("ghost", "Ghost", "👻", _ghost, plate=True),
    Magic("headless", "Invisible head", "🫥", _headless, stage="pre", plate=True, animated=False),
    Magic("cloak", "Cloak", "🫧", _cloak, plate=True),
    Magic("swap", "Face swap", "🔁", None, stage="swap", animated=False),
    Magic("clone", "Clones", "👯", _clone, live_only=True),
    Magic("scan", "Time scan", "⏳", _scan, live_only=True, subject=False),
]
MAGIC_BY_KEY = {m.key: m for m in MAGICS}
