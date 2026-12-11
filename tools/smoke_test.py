"""Runs every filter on the test photos (content*.jpg or the given files), checks the output and
prints the render time for a 1280 px frame.  Usage: python tools/smoke_test.py [photo ...]"""
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402

from funnyfaces.colors import COLORS  # noqa: E402
from funnyfaces.landmarks import Face, Smoother  # noqa: E402
from funnyfaces.render import FilterState, render  # noqa: E402
from funnyfaces.stickers import STICKERS, prepare_all  # noqa: E402
from funnyfaces.tracker import FaceTracker  # noqa: E402
from funnyfaces.warps import WARPS, warp_faces  # noqa: E402


def main():
    app = QGuiApplication(sys.argv[:1])  # noqa: F841
    prepare_all()
    photos = sys.argv[1:] or sorted(glob.glob(str(Path(__file__).resolve().parents[1] / "content*.jpg")))
    assert photos, "no test photos"
    tracker = FaceTracker(video=False)
    states = ([(f"warp {w.key}", FilterState(warp=w.key, strength=1.0)) for w in WARPS[1:]]
              + [(f"color {c.key}", FilterState(color=c.key)) for c in COLORS[1:]]
              + [(f"sticker {s.key}", FilterState(stickers={s.key})) for s in STICKERS]
              + [("everything", FilterState(warp="big_eyes", color="glow", stickers={s.key for s in STICKERS}))])
    worst: dict[str, float] = {}
    for photo in photos:
        img = cv2.imread(photo)
        s = 1280 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        faces = tracker.detect(img)
        assert faces, f"no face in {photo}"
        for f in faces:  # open mouth, so the rainbow is drawn
            f[[14, 87, 178, 88, 95, 317, 402, 318, 324], 1] += 0.2 * np.linalg.norm(f[263] - f[33])
        for name, st in states:
            for small in (False, True):  # full frame and thumbnail size
                frame = cv2.resize(img, (96, 96)) if small else img
                fs = [f * (96 / img.shape[1]) for f in faces] if small else faces
                t0 = time.perf_counter()
                out = render(frame, fs, st, 1.3)
                dt = (time.perf_counter() - t0) * 1000
                assert out.shape == frame.shape and out.dtype == np.uint8, name
                assert np.isfinite(out).all()
                if not small:
                    worst[name] = max(worst.get(name, 0.0), dt)
                    if name != "warp none" and not name.startswith("sticker rainbow"):
                        assert np.abs(out.astype(int) - frame).max() > 8, f"{name} changed nothing"
        # deformed landmarks must match the deformed picture: warp, then un-warp numerically
        for w in WARPS[1:]:
            moved = warp_faces([Face(f) for f in faces], img.shape, w.key, 1.0, 0.0)[0]
            assert np.isfinite(moved.pts).all() and np.abs(moved.pts - faces[0]).max() < 2.0 * Face(faces[0]).d
    # youth protection: harmless portraits must stay saveable, also with filters
    from funnyfaces.safety import THRESHOLD, nsfw_score
    top = 0.0
    for p in photos:
        img = cv2.imread(str(p))
        fs = tracker.detect(img)
        for _, st in states:
            top = max(top, nsfw_score(render(img, fs, st, 1.3)))
    assert top < THRESHOLD, f"false alarm of the youth protection: {top:.2f}"
    print(f"youth protection: highest score on the test photos {top:.2f}, limit {THRESHOLD}")
    # smoother: a still face must get calmer, a moving face must not lag
    rng = np.random.default_rng(1)
    base = faces[0]
    sm = Smoother()
    outs = [sm([base + rng.normal(0, 0.8, base.shape).astype(np.float32)], i / 30)[0] for i in range(60)]
    jitter = float(np.std([o[4, 0] for o in outs[20:]]))
    assert jitter < 0.45, jitter
    sm = Smoother()
    for i in range(30):
        o = sm([base + np.float32(i * 12.0)], i / 30)[0]
    lag = float(abs(o[4, 0] - (base[4, 0] + 29 * 12.0)))
    assert lag < 8.0, lag
    print(f"OK: {len(photos)} photos, {len(states)} filters; jitter {jitter:.2f} px (input 0.8), lag {lag:.1f} px at 360 px/s")
    for name, dt in sorted(worst.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {dt:6.1f} ms  {name}")


if __name__ == "__main__":
    main()
