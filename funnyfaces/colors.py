"""Color effects: skin dyes that only touch the skin of the face, and looks for the whole picture."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import landmarks as L
from .landmarks import Face


# --- helpers --------------------------------------------------------------------------

def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _odd(v) -> int:
    return max(3, int(v)) | 1


def _guided(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Guided filter (gray guide, both float32 in 0..1): snaps a rough mask to image edges."""
    k = (2 * r + 1, 2 * r + 1)
    mean_i = cv2.blur(guide, k)
    mean_p = cv2.blur(src, k)
    cov = cv2.blur(guide * src, k) - mean_i * mean_p
    var = cv2.blur(guide * guide, k) - mean_i * mean_i
    a = cov / (var + eps)
    b = mean_p - a * mean_i
    return cv2.blur(a, k) * guide + cv2.blur(b, k)


def _poly(mask, pts, value):
    cv2.fillPoly(mask, [np.round(pts * 16).astype(np.int32)], value, cv2.LINE_AA, shift=4)


def _grown(pts, factor):
    c = pts.mean(axis=0)
    return c + (pts - c) * factor


def face_mask(shape, faces: list[Face], keep_features: bool = True) -> np.ndarray:
    """Soft float mask (H x W) of the mesh area of the faces (cheap, no color test)."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for f in faces:
        _poly(m, _grown(f.pts[L.FACE_OVAL, :2], 1.03), 255)
        if keep_features:
            for idx in (L.EYE_A, L.EYE_B, L.LIPS):
                _poly(m, _grown(f.pts[idx, :2], 1.15), 0)
    if faces:
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, faces[0].d * 0.035))
    return m.astype(np.float32) / 255.0


@dataclass
class Skin:
    roi: tuple[int, int, int, int]
    mask: np.ndarray        # float32 0..1 in the roi; eyes are 0, lips reduced
    mean_lab: np.ndarray    # typical skin color (OpenCV 8 bit Lab)


def skin_of(frame: np.ndarray, f: Face, lips: float = 0.45) -> Skin | None:
    """Skin of one face: forehead up to the hairline, ears and neck included, hair, brows and
    background cut out by a color model that is learned from the middle of the face."""
    h, w = frame.shape[:2]
    d = f.d
    x0, y0, x1, y1 = f.bbox(pad=0.0)
    x0, x1 = int(max(0, x0 - 0.35 * d)), int(min(w, x1 + 0.35 * d))
    y0, y1 = int(max(0, y0 - 0.6 * d)), int(min(h, y1 + 1.0 * d))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    full_roi = frame[y0:y1, x0:x1]
    # The mask is smooth, so work on a small copy of the face (also keeps live video fast).
    k = min(1.0, 110.0 / f.d)
    roi = cv2.resize(full_roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else full_roi
    if k < 1:
        pts = f.pts.copy()
        pts[:, :2] = (pts[:, :2] - (x0, y0)) * k
        pts[:, 2] *= k
        f = Face(pts)
        d = f.d
        off = np.zeros(2, np.float32)
    else:
        off = np.array([x0, y0], np.float32)
    rh, rw = roi.shape[:2]
    oval = f.pts[L.FACE_OVAL, :2] - off
    eye_mid = f.eye_mid - off
    hgt = (oval - eye_mid) @ f.up / d      # height above the eye line, in face units
    side = (oval - eye_mid) @ f.right / d

    # Where skin may be: mesh outline, stretched up to the hairline, out to the ears, down the neck.
    wide = oval + f.up * (d * 0.45 * _smoothstep(0.1, 0.7, hgt))[:, None]
    wide = wide + f.right * (np.sign(side) * d * 0.2 * _smoothstep(-1.1, -0.2, hgt)
                             * (1 - _smoothstep(0.2, 0.7, hgt)))[:, None]
    region = np.zeros((rh, rw), np.uint8)
    _poly(region, wide, 255)
    chin = f.p(L.CHIN) - off
    jaw_a, jaw_b = f.p(172) - off, f.p(397) - off
    neck = np.array([jaw_a, jaw_b, jaw_b - f.up * 0.95 * d + f.right * 0.05 * d,
                     jaw_a - f.up * 0.95 * d - f.right * 0.05 * d], np.float32)
    _poly(region, neck, 255)
    # Where it certainly is skin: the mesh below the brows.
    core = np.zeros((rh, rw), np.uint8)
    low = oval - f.up * (d * np.maximum(hgt - 0.12, 0.0))[:, None]
    _poly(core, _grown(low, 0.94), 255)

    # Color model from nose and upper cheeks.
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    sample = np.zeros((rh, rw), np.uint8)
    idx = [116, 123, 50, 205, 36, 142, 126, 217, 6, 437, 355, 371, 266, 425, 280, 352, 345]
    _poly(sample, f.pts[idx, :2] - off, 255)
    px = lab[sample > 0]
    if len(px) < 30:
        return None
    med = np.median(px, axis=0)
    keep = px[np.abs(px - med).sum(axis=1) < 60]
    px = keep if len(keep) > 30 else px
    mean = px.mean(axis=0)
    std = np.maximum(px.std(axis=0), np.array([26.0, 5.0, 6.0], np.float32))
    z = (lab - mean) / std
    z[..., 0] = np.where(z[..., 0] < 0, z[..., 0] * 0.6, z[..., 0] * 0.6)  # shadows, highlights
    dist2 = (z * z).sum(axis=2)
    prob = np.exp(-dist2 / (2 * 2.1 ** 2)).astype(np.float32)
    soft = max(1.0, 0.05 * d)
    # Inside the mesh almost everything is skin (also in shadow); outside it the test is strict.
    inside = np.zeros((rh, rw), np.uint8)
    _poly(inside, _grown(oval, 0.97), 255)
    inside_f = cv2.GaussianBlur(inside, (0, 0), soft).astype(np.float32) / 255.0
    prob = _smoothstep(0.25, 0.65, prob) * (1 - inside_f) + _smoothstep(0.03, 0.3, prob) * inside_f

    region_f = cv2.GaussianBlur(region, (0, 0), soft).astype(np.float32) / 255.0
    core_f = cv2.GaussianBlur(core, (0, 0), soft).astype(np.float32) / 255.0
    # The dye runs out softly down the neck.
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    below = ((xx - chin[0]) * -f.up[0] + (yy - chin[1]) * -f.up[1]) / d
    region_f *= 1.0 - _smoothstep(-0.05, 0.7, below)
    mask = region_f * np.maximum(prob, core_f * 0.9)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    r = max(2, int(0.035 * d))
    mask = np.clip(_guided(gray, mask.astype(np.float32), r, 2e-3), 0.0, 1.0)
    mask = _smoothstep(0.2, 0.85, mask)

    cut = np.zeros((rh, rw), np.uint8)
    for e in (L.EYE_A, L.EYE_B):
        _poly(cut, _grown(f.pts[e, :2] - off, 1.12), 255)
    if f.mouth_open > 0.04:
        _poly(cut, f.pts[L.INNER_MOUTH, :2] - off, 255)
    lip = np.zeros((rh, rw), np.uint8)
    _poly(lip, _grown(f.pts[L.LIPS, :2] - off, 1.03), 255)
    fs = max(0.8, 0.012 * d)
    cut_f = cv2.GaussianBlur(cut, (0, 0), fs).astype(np.float32) / 255.0
    lip_f = cv2.GaussianBlur(lip, (0, 0), fs).astype(np.float32) / 255.0
    mask = np.maximum(mask, lip_f * core_f)  # lips are part of the face, just dyed less
    mask = (mask * (1 - lip_f * (1 - lips)) * (1 - cut_f)).astype(np.float32)
    if k < 1:
        mask = cv2.resize(mask, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        mask = np.clip(mask, 0.0, 1.0)
    return Skin((x0, y0, x1, y1), mask, mean)


def _lut(points) -> np.ndarray:
    xs, ys = zip(*points)
    return np.clip(np.interp(np.arange(256), xs, ys), 0, 255).astype(np.uint8)


def _apply_luts(frame, b, g, r):
    return cv2.merge([cv2.LUT(frame[..., 0], b), cv2.LUT(frame[..., 1], g), cv2.LUT(frame[..., 2], r)])


_S_CURVE = [(0, 0), (48, 34), (128, 128), (208, 224), (255, 255)]
_vig_cache: dict = {}


def _vignette(img: np.ndarray, strength: float, start: float = 0.45) -> np.ndarray:
    h, w = img.shape[:2]
    key = (h, w, round(strength, 3), start)
    v = _vig_cache.get(key)
    if v is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 1.414
        v = (1.0 - strength * _smoothstep(start, 1.0, r)).astype(np.float32)
        if len(_vig_cache) > 6:
            _vig_cache.clear()
        _vig_cache[key] = v
    if img.ndim == 3:
        v = cv2.merge([v, v, v])
    return cv2.multiply(img, v, dtype=cv2.CV_8U)


_grain_cache: dict = {}


def _grain(img: np.ndarray, amount: float, t: float) -> np.ndarray:
    """Film grain on a uint8 picture: a fixed noise field, shifted from frame to frame."""
    h, w = img.shape[:2]
    key = (h, w, img.ndim, round(amount, 2))
    g = _grain_cache.get(key)
    if g is None:
        rng = np.random.default_rng(7)
        n = rng.normal(0, 1, (h + 64, w + 64)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), 0.7) * 1.6 * amount
        pos, neg = np.clip(n, 0, 255).astype(np.uint8), np.clip(-n, 0, 255).astype(np.uint8)
        if img.ndim == 3:
            pos, neg = cv2.merge([pos] * 3), cv2.merge([neg] * 3)
        if len(_grain_cache) > 6:
            _grain_cache.clear()
        g = _grain_cache[key] = (pos, neg)
    rng = np.random.default_rng(int(t * 24) & 0xFFFF)
    oy, ox = (int(v) for v in rng.integers(0, 64, 2))
    return cv2.subtract(cv2.add(img, g[0][oy:oy + h, ox:ox + w]), g[1][oy:oy + h, ox:ox + w])


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def _work_scale(frame, target=720):
    """Scale at which the stylizing filters work, so they look the same at every resolution."""
    return min(1.0, target / max(frame.shape[:2]))


# --- skin dyes --------------------------------------------------------------------------

def _dye(frame, faces, target_lab, keep=0.5, lift=0.35, strength=0.94):
    """Dye the skin: the color changes, light, shadow and skin texture stay."""
    if not faces:
        return frame
    out = frame.copy()
    for f in faces:
        skin = skin_of(out, f)
        if skin is None:
            continue
        x0, y0, x1, y1 = skin.roi
        roi = out[y0:y1, x0:x1]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        m = skin.mean_lab
        lab[..., 0] = lab[..., 0] + (target_lab[0] - m[0]) * lift
        lab[..., 1] = target_lab[1] + (lab[..., 1] - m[1]) * keep
        lab[..., 2] = target_lab[2] + (lab[..., 2] - m[2]) * keep
        dyed = cv2.cvtColor(_u8(lab), cv2.COLOR_LAB2BGR).astype(np.float32)
        a = (skin.mask * strength)[..., None]
        out[y0:y1, x0:x1] = _u8(roi.astype(np.float32) * (1 - a) + dyed * a)
    return out


def _hulk(frame, faces, t):
    return _dye(frame, faces, (150, 128 - 46, 128 + 46))


def _smurf(frame, faces, t):
    return _dye(frame, faces, (140, 128 + 2, 128 - 52))


def _tomato(frame, faces, t):
    return _dye(frame, faces, (128, 128 + 62, 128 + 40), keep=0.35)


# --- looks for the whole picture -------------------------------------------------------------

def _glow(frame, faces, t):
    """Beauty look: smooth skin, soft bloom, warm grade."""
    h, w = frame.shape[:2]
    out = frame.copy()
    for f in faces:
        x0, y0, x1, y1 = f.bbox(pad=0.1)
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        roi = out[y0:y1, x0:x1]
        k = min(1.0, 150.0 / f.d)
        small = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else roi
        smooth = cv2.bilateralFilter(small, 9, 30, 6)
        if k < 1:
            smooth = cv2.resize(smooth, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        m = np.zeros(roi.shape[:2], np.uint8)
        off = np.array([x0, y0], np.float32)
        _poly(m, _grown(f.pts[L.FACE_OVAL, :2], 1.02) - off, 190)
        for idx in (L.EYE_A, L.EYE_B, L.LIPS, L.BROW_A, L.BROW_B):
            _poly(m, _grown(f.pts[idx, :2], 1.2) - off, 0)
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, f.d * 0.04)).astype(np.float32) / 255.0
        m = cv2.merge([m, m, m])
        out[y0:y1, x0:x1] = cv2.add(cv2.multiply(roi, 1.0 - m, dtype=cv2.CV_8U),
                                    cv2.multiply(smooth, m, dtype=cv2.CV_8U))
    k = min(1.0, 320 / max(h, w))
    small = cv2.resize(out, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    bloom = cv2.convertScaleAbs(cv2.GaussianBlur(small, (0, 0), 7), alpha=0.3)
    bloom = cv2.resize(bloom, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.subtract(cv2.add(out, bloom), cv2.multiply(out, bloom, scale=1 / 255.0))  # screen
    r = _lut([(0, 6), (64, 68), (128, 136), (200, 208), (255, 250)])
    g = _lut([(0, 4), (64, 62), (128, 128), (200, 200), (255, 246)])
    b = _lut([(0, 8), (64, 58), (128, 116), (200, 184), (255, 232)])
    return _vignette(_apply_luts(out, b, g, r), 0.22)


def _cinema(frame, faces, t):
    """Teal and orange grade like a movie still."""
    r = _lut([(0, 0), (40, 22), (128, 136), (210, 232), (255, 255)])
    g = _lut([(0, 6), (40, 34), (128, 128), (210, 218), (255, 250)])
    b = _lut([(0, 22), (40, 52), (128, 122), (210, 190), (255, 228)])
    out = _apply_luts(frame, b, g, r)
    gray = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(out, 0.9, gray, 0.1, 0)
    return _grain(_vignette(out, 0.42, 0.4), 3.5, t)


def _noir(frame, faces, t):
    gray = cv2.transform(frame, np.array([[0.08, 0.52, 0.40]], np.float32))
    gray = cv2.LUT(gray, _lut([(0, 0), (50, 22), (120, 120), (190, 222), (255, 255)]))
    return cv2.cvtColor(_grain(_vignette(gray, 0.6, 0.35), 5.0, t), cv2.COLOR_GRAY2BGR)


def _retro(frame, faces, t):
    """Old photo: faded sepia print, soft, with grain."""
    h, w = frame.shape[:2]
    gray = cv2.transform(frame, np.array([[0.2, 0.55, 0.25]], np.float32))
    gray = cv2.GaussianBlur(gray, (0, 0), max(0.6, max(h, w) / 1400))
    gray = _grain(_vignette(gray, 0.5, 0.35), 4.5, t)
    r = _lut([(0, 38), (70, 112), (150, 198), (255, 248)])
    g = _lut([(0, 28), (70, 88), (150, 172), (255, 234)])
    b = _lut([(0, 22), (70, 62), (150, 132), (255, 200)])
    return cv2.merge([cv2.LUT(gray, b), cv2.LUT(gray, g), cv2.LUT(gray, r)])


def _ink(gray_f: np.ndarray, sigma: float, lo: float, hi: float) -> np.ndarray:
    """Soft ink lines (0..1) from a difference of Gaussians."""
    g1 = cv2.GaussianBlur(gray_f, (0, 0), sigma)
    g2 = cv2.GaussianBlur(gray_f, (0, 0), sigma * 1.6)
    return _smoothstep(lo, hi, g2 - g1)


def _comic(frame, faces, t):
    h, w = frame.shape[:2]
    s = _work_scale(frame)
    small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
    flat = cv2.bilateralFilter(small, 7, 45, 6)
    flat = cv2.bilateralFilter(flat, 7, 45, 6)
    lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Soft posterization of the lightness: flat areas with anti-aliased borders.
    q = lab[..., 0] / 255.0 * 5.0
    base = np.floor(q)
    lab[..., 0] = (base + _smoothstep(0.38, 0.62, q - base)) / 5.0 * 255.0 * 0.92 + 20
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 1.45
    col = cv2.cvtColor(_u8(lab), cv2.COLOR_LAB2BGR).astype(np.float32)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ink = _ink(gray, 1.1, 0.012, 0.04)
    col *= (1.0 - 0.92 * ink)[..., None]
    out = _u8(col)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC) if s < 1 else out


_POP = [  # dark, mid, light, highlight (hex)
    ("#1b1464", "#e8308c", "#ffd23f", "#fff6d6"),
    ("#2a0a4a", "#0aa6a6", "#a6f0c6", "#fff8e8"),
    ("#4a0d2a", "#f26419", "#f6ae2d", "#e8f7ff"),
    ("#0b3142", "#5b5bd6", "#ff9ecf", "#fff4f8"),
]


def _hex_bgr(c: str) -> np.ndarray:
    return np.array([int(c[5:7], 16), int(c[3:5], 16), int(c[1:3], 16)], np.float32)


def _popart(frame, faces, t):
    h, w = frame.shape[:2]
    th, tw = h // 2, w // 2
    small = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 40, 5)
    gray = cv2.GaussianBlur(gray, (0, 0), max(0.8, tw / 500))
    t1, t2, t3 = np.percentile(gray[::4, ::4], [24, 52, 80])
    e = 3.0  # softness of the borders in gray levels
    lv = np.arange(256, dtype=np.float32)
    w1 = _smoothstep(t1 - e, t1 + e, lv)[:, None]
    w2 = _smoothstep(t2 - e, t2 + e, lv)[:, None]
    w3 = _smoothstep(t3 - e, t3 + e, lv)[:, None]
    out = np.zeros((th * 2, tw * 2, 3), np.uint8)
    for i, pal in enumerate(_POP):
        c0, c1, c2, c3 = (_hex_bgr(c) for c in pal)
        lut = _u8(c0 + (c1 - c0) * w1 + (c2 - c1) * w2 + (c3 - c2) * w3)  # gray level -> color
        r, c = divmod(i, 2)
        out[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = lut[gray]
    if out.shape[:2] != (h, w):
        out = cv2.copyMakeBorder(out, 0, h - th * 2, 0, w - tw * 2, cv2.BORDER_REPLICATE)
    return out


def _thermal(frame, faces, t):
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), max(1.5, max(h, w) / 320))
    heat = gray * 0.55
    if faces:  # skin is warm
        m = face_mask(frame.shape, faces, keep_features=False)
        m = cv2.GaussianBlur(m, (0, 0), max(2.0, faces[0].d * 0.1))
        heat = heat + m * (95 + gray * 0.25)
    return cv2.applyColorMap(_u8(heat), cv2.COLORMAP_INFERNO)


def _neon(frame, faces, t):
    h, w = frame.shape[:2]
    s = _work_scale(frame, 800)
    small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(cv2.bilateralFilter(small, 7, 40, 5), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.2), 30, 80)
    line = np.clip(cv2.GaussianBlur(edges.astype(np.float32), (0, 0), 1.0) * 2.2, 0, 255)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    hue = ((xx / sw + yy / sh) * 80 + t * 40 + 130) % 180
    hsv = np.dstack([hue, np.full_like(hue, 200), np.full_like(hue, 255)]).astype(np.uint8)
    col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    core = line[..., None] * (col * 0.75 + 0.25)
    glow = (cv2.GaussianBlur(line, (0, 0), 5) * 1.1 + cv2.GaussianBlur(line, (0, 0), 16) * 0.9)[..., None] * col
    base = small.astype(np.float32) * np.array([0.16, 0.1, 0.1], np.float32)
    out = _u8(base + glow + core)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC) if s < 1 else out


def _censored(frame, faces, t):
    if not faces:
        return frame
    out = frame.copy()
    h, w = frame.shape[:2]
    for f in faces:
        x0, y0, x1, y1 = f.bbox(pad=0.3)
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        roi = out[y0:y1, x0:x1]
        block = max(4.0, f.d * 0.17)
        n = (max(2, round((x1 - x0) / block)), max(2, round((y1 - y0) / block)))
        pix = cv2.resize(cv2.resize(roi, n, interpolation=cv2.INTER_AREA), (x1 - x0, y1 - y0),
                         interpolation=cv2.INTER_NEAREST)
        m = np.zeros(roi.shape[:2], np.uint8)
        _poly(m, _grown(f.pts[L.FACE_OVAL, :2], 1.12) - np.array([x0, y0], np.float32), 255)
        m = (cv2.GaussianBlur(m, (0, 0), max(1.0, f.d * 0.02)).astype(np.float32) / 255.0)[..., None]
        out[y0:y1, x0:x1] = _u8(roi.astype(np.float32) * (1 - m) + pix.astype(np.float32) * m)
    return out


@dataclass
class ColorFx:
    key: str
    name: str
    icon: str
    fn: Callable  # (frame, faces, t) -> frame
    animated: bool = False


COLORS: list[ColorFx] = [
    ColorFx("none", "Original", "🎨", lambda fr, fa, t: fr),
    ColorFx("glow", "Glow", "✨", _glow),
    ColorFx("cinema", "Kino", "🎬", _cinema),
    ColorFx("noir", "Film Noir", "🎩", _noir),
    ColorFx("retro", "Opas Foto", "📜", _retro),
    ColorFx("comic", "Comic", "💥", _comic),
    ColorFx("popart", "Pop-Art", "🖼️", _popart),
    ColorFx("neon", "Neon", "🌃", _neon, animated=True),
    ColorFx("thermal", "Wärmebild", "🔥", _thermal),
    ColorFx("hulk", "Grünling", "🟢", _hulk),
    ColorFx("smurf", "Blaumann", "🔵", _smurf),
    ColorFx("tomato", "Tomatenkopf", "🍅", _tomato),
    ColorFx("censored", "Zensiert", "🔲", _censored),
]
COLOR_BY_KEY = {c.key: c for c in COLORS}


def apply_color(frame: np.ndarray, faces: list[Face], key: str, t: float) -> np.ndarray:
    fx = COLOR_BY_KEY.get(key)
    if fx is None or key == "none":
        return frame
    return fx.fn(frame, faces, t)
