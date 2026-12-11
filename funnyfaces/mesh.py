"""The face as a triangle mesh: paint on it, or move one face onto another.

MediaPipe's landmarks 0..467 are the vertices of its canonical face model; `assets/face_mesh.npz` holds
that model (vertex positions and triangles).  The front view of the model is the "texture space": artwork
painted there (see masks.py) is stretched over the tracked face triangle by triangle, so it follows the
expression.  The same machinery maps the picture of one face onto another (face swap)."""
from __future__ import annotations

import cv2
import numpy as np

from . import landmarks as L
from .landmarks import Face
from .paths import asset

TEX = 1024           # size of the texture space
_SCALE = TEX / 20.0  # canonical model units (about centimetres) to texture pixels

_model = None


def model():
    """(reference points in texture space, triangles, orientation of each triangle in the front view)"""
    global _model
    if _model is None:
        with np.load(asset("face_mesh.npz")) as z:
            verts, tris = z["verts"].astype(np.float32), z["tris"].astype(np.int32)
        ref = np.empty((len(verts), 2), np.float32)
        ref[:, 0] = TEX / 2 + verts[:, 0] * _SCALE
        ref[:, 1] = TEX / 2 - (verts[:, 1] + 0.6) * _SCALE
        _model = (ref, tris, np.sign(_area(ref, tris)))
    return _model


def ref_points() -> np.ndarray:
    """Positions of the landmarks 0..467 in texture space (TEX x TEX)."""
    return model()[0]


def _area(p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def dense_map(dst: np.ndarray, src: np.ndarray, shape, max_side: int = 256):
    """For every pixel that the mesh with vertices `dst` (screen) covers: where it comes from in a
    picture in which the same vertices lie at `src`.

    Returns (x0, y0, map_x, map_y, cover) for the bounding box of the mesh, or None.  Triangles that
    face away from the camera are left out."""
    _, tris, front = model()
    h, w = shape[:2]
    dst = np.asarray(dst, np.float32)[:468, :2]
    src = np.asarray(src, np.float32)[:468, :2]
    x0 = max(0, int(np.floor(dst[:, 0].min())) - 1)
    y0 = max(0, int(np.floor(dst[:, 1].min())) - 1)
    x1 = min(w, int(np.ceil(dst[:, 0].max())) + 2)
    y1 = min(h, int(np.ceil(dst[:, 1].max())) + 2)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    # The map is piecewise linear, so a big face is computed smaller and scaled up.
    k = min(1.0, max_side / max(x1 - x0, y1 - y0))
    gw, gh = max(4, int(np.ceil((x1 - x0) * k))), max(4, int(np.ceil((y1 - y0) * k)))
    p = (dst - np.array([x0, y0], np.float32)) * k
    area = _area(p, tris)
    keep = np.nonzero((area * front > 0.25))[0]
    if len(keep) < 20:
        return None
    ids = np.full((gh, gw), -1, np.int32)
    fixed = np.round(p * 16.0).astype(np.int32)
    for i in keep:
        cv2.fillConvexPoly(ids, fixed[tris[i]], int(i), lineType=cv2.LINE_8, shift=4)
    # per triangle: affine map screen -> source
    t = tris[keep]
    d = np.concatenate([p[t], np.ones((len(t), 3, 1), np.float32)], axis=2).astype(np.float64)
    m = np.zeros((len(tris), 3, 2), np.float32)
    m[keep] = np.linalg.solve(d, src[t].astype(np.float64)).astype(np.float32)
    cover = ids >= 0
    mi = m[np.where(cover, ids, 0)]
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    mx = xx * mi[..., 0, 0] + yy * mi[..., 1, 0] + mi[..., 2, 0]
    my = xx * mi[..., 0, 1] + yy * mi[..., 1, 1] + mi[..., 2, 1]
    cov = cover.astype(np.float32)
    if k < 1.0:
        size = (x1 - x0, y1 - y0)
        # fill the outside with the nearest values first, so scaling up does not smear the border
        mx, my = _bleed(mx, cover), _bleed(my, cover)
        mx = cv2.resize(mx, size, interpolation=cv2.INTER_LINEAR)
        my = cv2.resize(my, size, interpolation=cv2.INTER_LINEAR)
        cov = cv2.resize(cov, size, interpolation=cv2.INTER_LINEAR)
    return x0, y0, mx, my, cov


def _bleed(a: np.ndarray, cover: np.ndarray) -> np.ndarray:
    out = a.copy()
    grown = cv2.dilate(a * cover, np.ones((5, 5), np.float32))
    weight = cv2.dilate(cover.astype(np.float32), np.ones((5, 5), np.float32))
    # dilate picks maxima; good enough for the two pixel rim that interpolation looks at
    out[~cover] = (grown / np.maximum(weight, 1e-6))[~cover]
    return out


def holes(f: Face, x0: int, y0: int, size, eyes: float = 1.0, mouth: float = 1.0) -> np.ndarray:
    """Soft mask (1 = keep) that leaves the eyes and the open mouth free."""
    w, h = size
    m = np.zeros((h, w), np.uint8)
    off = np.array([x0, y0], np.float32)
    if eyes > 0:
        for idx in (L.EYE_A, L.EYE_B):
            pts = f.pts[idx, :2]
            c = pts.mean(axis=0)
            pts = c + (pts - c) * np.array([1.08, 1.25], np.float32) - off
            cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], int(255 * eyes), cv2.LINE_AA, shift=4)
    if mouth > 0:
        pts = f.pts[L.INNER_MOUTH, :2] - off
        cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], int(255 * mouth), cv2.LINE_AA, shift=4)
    m = cv2.GaussianBlur(m, (0, 0), max(0.6, f.d * 0.012))
    return 1.0 - m.astype(np.float32) / 255.0


class Texture:
    """Premultiplied BGRA artwork in texture space, with a mip pyramid."""

    def __init__(self, paint):
        self.paint = paint
        self.levels: list[np.ndarray] = []

    def ensure(self):
        if not self.levels:
            img = self.paint()
            levels = [img]
            while levels[-1].shape[0] > 64:
                levels.append(cv2.resize(levels[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            self.levels = levels
        return self.levels


def skin_shading(roi: np.ndarray, f: Face, cov: np.ndarray):
    """How the light falls on the face: (shade, gloss).  Paint multiplied with `shade` keeps the form
    of the face and its fine structure; `gloss` puts the highlights of the skin back on top."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0
    sigma = max(1.5, f.d * 0.09)
    k = min(1.0, 6.0 / sigma)  # the wide blur at a small size
    if k < 1.0:
        small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        low = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma * k), (gray.shape[1], gray.shape[0]),
                         interpolation=cv2.INTER_LINEAR)
    else:
        low = cv2.GaussianBlur(gray, (0, 0), sigma)
    weight = float(cov.sum())
    mean = float((low * cov).sum() / weight) if weight > 1 else float(low.mean())
    form = np.clip(low / max(mean, 1.0), 0.45, 1.22) ** 0.85
    fine = cv2.GaussianBlur(gray, (0, 0), max(0.8, f.d * 0.012))
    detail = np.clip(fine / low, 0.78, 1.2)
    gloss = np.clip((fine - low * 1.3) / 255.0, 0.0, 0.5)
    return form * detail, gloss


def paint_face(out: np.ndarray, f: Face, tex: Texture, opacity: float = 1.0, eyes: float = 1.0,
               mouth: float = 1.0, lit: float = 1.0):
    """Draws the texture onto the face in `out` (in place)."""
    if f.d < 6 or len(f.pts) < 468:
        return
    ref = ref_points()
    dm = dense_map(f.pts, ref, out.shape)
    if dm is None:
        return
    x0, y0, mx, my, cov = dm
    h, w = mx.shape
    levels = tex.ensure()
    # texture pixels per screen pixel decide the mip level
    scale = float(np.linalg.norm(ref[L.EYE_B_OUTER] - ref[L.EYE_A_OUTER])) / f.d
    lv = int(np.clip(np.floor(np.log2(max(scale, 1.0))), 0, len(levels) - 1))
    img = levels[lv]
    k = img.shape[0] / TEX
    paint = cv2.remap(img, mx * k + (k - 1) * 0.5, my * k + (k - 1) * 0.5, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)).astype(np.float32)
    keep = cov * holes(f, x0, y0, (w, h), eyes, mouth) * opacity
    a = paint[..., 3:4] / 255.0 * keep[..., None]
    roi = out[y0:y0 + h, x0:x0 + w]
    shade, gloss = skin_shading(roi, f, cov)
    shade = 1.0 + (shade - 1.0) * lit
    col = paint[..., :3] * (keep * shade)[..., None] + (gloss * (255.0 * lit))[..., None] * a
    res = roi.astype(np.float32) * (1.0 - a) + col
    out[y0:y0 + h, x0:x0 + w] = np.clip(res, 0, 255).astype(np.uint8)
